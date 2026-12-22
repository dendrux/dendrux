"""In-process asyncio task lifecycle for agent runs.

Used by :meth:`Agent.cancel_run` for same-process cancellation:
the task is tracked at spawn, cancel() is best-effort cooperative
cancellation against an in-flight run, and finished tasks are removed
from tracking automatically.

It also holds one interrupt signal per streamed run owned by this
process. :meth:`cancel` sets the signal so the loop driving the stream
can abandon an in-flight provider call between tokens.

Batch ``run()`` registers the task it executes on (:meth:`register_current`).
:meth:`cancel` cancels that task and records the run as interrupted, so the
runner can tell a ``cancel_run`` interrupt from a caller's own
``task.cancel()`` (:meth:`take_interrupt`). Several runs can share one task
(a child run awaited inside its parent's tool); the task is cancelled once
and every interrupted run on it is recorded.

Cross-process cancellation is not handled here — that requires the run
to be executing in this process. Runs on other workers can still be
CAS-finalized in the DB; they just won't be preempted mid-call.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from itertools import islice
from typing import TYPE_CHECKING, Any, TypeVar
from weakref import ReferenceType, WeakKeyDictionary, WeakSet, WeakValueDictionary, ref

from dendrux import _codes
from dendrux.runtime._capabilities import _cancel_claim_binding, _capability_target
from dendrux.runtime.state import unclaimed_store

if TYPE_CHECKING:
    from collections.abc import Callable, Coroutine

    from dendrux.runtime._scoped_cancel import CancelMark, CancelTenant
    from dendrux.runtime.state import RunRecord, StateStore


logger = logging.getLogger(__name__)

T = TypeVar("T")


def _resolve_drained(
    task: asyncio.Task[T], cancellation: asyncio.CancelledError | None, run_id: str | None
) -> T:
    try:
        return task.result()
    except BaseException as error:
        if cancellation is None:
            raise
        if not isinstance(error, asyncio.CancelledError):
            _codes.log_code(logger, _codes.PERSISTENCE_ERROR, run_id=run_id)
        raise cancellation from None


async def _drain_cleanup(
    coro: Coroutine[Any, Any, T], *, name: str | None = None, run_id: str | None = None
) -> tuple[T, asyncio.CancelledError | None]:
    import anyio

    cancellation = None
    with anyio.CancelScope(shield=True):
        task = asyncio.create_task(coro, name=name)
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                if cancellation is None:
                    cancellation = exc
            except Exception:  # noqa: S110 - task.result() below rethrows failures or preserves retained cancellation.
                pass  # task.result() resolves failures against the retained cancellation.
        result = _resolve_drained(task, cancellation, run_id)
    return result, cancellation


def _forget_current(tasks: dict[str, asyncio.Task[Any]], run_id: str) -> asyncio.Task[Any] | None:
    task = asyncio.current_task()
    if tasks.get(run_id) is task:
        tasks.pop(run_id, None)
    return task


@dataclass(frozen=True)
class _CancelRegistration:
    tenant_id: CancelTenant
    claim_epoch: int
    owner: ReferenceType[asyncio.Task[Any]]
    interrupt: asyncio.Event | None
    manager: ReferenceType[RunTaskManager]
    store: ReferenceType[object] | None

    def current_manager(self, run_id: str) -> RunTaskManager | None:
        manager = self.manager()
        return (
            manager
            if manager is not None and manager._cancel_registrations.get(run_id) is self
            else None
        )


# The key owns no task. Entries only describe process-local interrupt eligibility.
_CancelKey = tuple[object, str, asyncio.Event | None]
_LiveCancelOwners = dict[_CancelKey, _CancelRegistration | int | None]
_LIVE_CANCEL_OWNERS: WeakKeyDictionary[asyncio.Task[Any], _LiveCancelOwners] = WeakKeyDictionary()


class _ScopedSignals:
    """Proofs collected only by one cancellation invocation."""

    def __init__(
        self, manager: RunTaskManager, store: StateStore | None, *, max_nodes: int = 1
    ) -> None:
        self.manager = manager
        self.store = _capability_target(unclaimed_store(store)) if store is not None else None
        self.max_nodes = max_nodes
        self.indexed: WeakSet[asyncio.Task[Any]] = WeakSet()
        self.peers: dict[str, _CancelRegistration | None] = {}
        self.matched: WeakKeyDictionary[
            asyncio.Task[Any], dict[_CancelKey, _CancelRegistration]
        ] = WeakKeyDictionary()

    def _index_owner(self, owner: asyncio.Task[Any]) -> None:
        if owner not in self.indexed:
            self.indexed.add(owner)
            entries = _LIVE_CANCEL_OWNERS.get(owner, {})
            room = self.max_nodes - len(self.peers)
            # The undispatched prefix must not consume the bounded suffix lookup.
            for (_, peer_id, _), peer in islice(reversed(entries.items()), room):
                self.peers[peer_id] = (
                    peer
                    if isinstance(peer, _CancelRegistration) and peer_id not in self.peers
                    else None
                )

    def capture(self, tenant_id: CancelTenant, run_id: str) -> Callable[[CancelMark], None] | None:
        registration = self.manager._cancel_registrations.get(run_id) or self.peers.get(run_id)
        if registration is None or registration.tenant_id != tenant_id:
            return None
        store = registration.store() if registration.store is not None else None
        owner = registration.owner()
        manager = registration.current_manager(run_id)
        if store is not self.store or owner is None or manager is None or not _local_owner(owner):
            return None
        self._index_owner(owner)
        key = (manager._registry_identity, run_id, registration.interrupt)

        def prove(mark: CancelMark) -> None:
            if mark.run_id == run_id and mark.claim_epoch == registration.claim_epoch:
                self._acknowledge(key, registration)

        return prove

    def _acknowledge(self, key: _CancelKey, registration: _CancelRegistration) -> None:
        owner = registration.owner()
        if owner is None or not _local_owner(owner):
            return
        live = _LIVE_CANCEL_OWNERS.get(owner, {})
        if live.get(key) is not registration or registration.current_manager(key[1]) is None:
            return
        if registration.interrupt is not None:
            registration.interrupt.set()
            return
        matches = self.matched.setdefault(owner, {})
        matches[key] = registration
        if len(matches) == len(live) and self._cancel_batch(owner, live, matches):
            del self.matched[owner]

    def flush(self) -> None:
        for owner, matches in self.matched.items():
            if _local_owner(owner) and not self._cancel_batch(
                owner, _LIVE_CANCEL_OWNERS.get(owner, {}), matches
            ):
                _codes.log_code(
                    logger, _codes.CANCEL_SIGNAL_DEFERRED, run_id=next(iter(matches))[1]
                )
        self.matched.clear()

    def _cancel_batch(
        self,
        owner: asyncio.Task[Any],
        live: _LiveCancelOwners,
        matches: dict[_CancelKey, _CancelRegistration],
    ) -> bool:
        # Batch frames register on entry and release in their own finally blocks.
        # A task cancel must be consumed before unwinding into the unmatched prefix.
        suffix = tuple(islice(reversed(live), len(matches)))
        if (
            not suffix
            or suffix[-1][0] is not self.manager._registry_identity
            or owner.cancelling()
            or set(suffix) != matches.keys()
            or not self._verified_stack(owner, live)
            or any(live[key] is not reg for key, reg in matches.items())
        ):
            return False
        self.manager._pending[owner] = {
            key[1] for key in suffix if key[0] is self.manager._registry_identity
        }
        owner.cancel()
        return True

    def _verified_stack(self, owner: asyncio.Task[Any], live: _LiveCancelOwners) -> bool:
        for key, registration in live.items():
            if key[2] is not None or not isinstance(registration, _CancelRegistration):
                return False
            manager = registration.current_manager(key[1])
            if manager is None or registration.owner() is not owner or owner in manager._pending:
                return False
        return True


def _local_owner(owner: asyncio.Task[Any]) -> bool:
    return not owner.done() and owner.get_loop() is asyncio.get_running_loop()


class RunTaskManager:
    """Tracks background asyncio.Tasks for agent runs in the current process.

    Usage::

        manager = RunTaskManager()
        manager.spawn(run_id, coro)
        manager.cancel(run_id)  # best-effort cooperative cancel
    """

    def __init__(self) -> None:
        self._tasks: dict[str, asyncio.Task[Any]] = {}
        self._interrupts: dict[str, asyncio.Event] = {}
        self._owned: dict[str, asyncio.Task[Any]] = {}
        self._cancel_registrations: dict[str, _CancelRegistration] = {}
        self._registry_identity = object()
        self._stream_owners: WeakValueDictionary[asyncio.Event, asyncio.Task[Any]] = (
            WeakValueDictionary()
        )
        # Runs whose owned task this manager cancelled and that have not yet
        # observed it, per task.
        self._pending: dict[asyncio.Task[Any], set[str]] = {}

    def spawn(self, run_id: str, coro: Coroutine[Any, Any, T]) -> asyncio.Task[T]:
        """Spawn a background task for ``run_id`` and track it.

        The returned task resolves to the coroutine's result, so callers
        can ``await`` it to get the typed return value (e.g.
        :class:`~dendrux.types.RunResult`). Tasks auto-remove themselves
        from tracking on completion.
        """
        task: asyncio.Task[T] = asyncio.create_task(
            self._run_wrapper(run_id, coro), name=f"run:{run_id}"
        )

        def finished(done: asyncio.Task[T]) -> None:
            # A cancelled task may never enter its wrapper. Close the unused
            # inner coroutine and release tracking in that case as well.
            coro.close()
            if self._tasks.get(run_id) is done:
                self._tasks.pop(run_id, None)
            _retrieve_exception(done)

        task.add_done_callback(finished)
        self._tasks[run_id] = task
        return task

    async def _run_wrapper(self, run_id: str, coro: Coroutine[Any, Any, T]) -> T:
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error_type = next(
                (
                    name
                    for kind, name in (
                        (ValueError, "ValueError"),
                        (TypeError, "TypeError"),
                        (TimeoutError, "TimeoutError"),
                    )
                    if isinstance(exc, kind)
                ),
                "RuntimeError",
            )
            _codes.log_code(logger, _codes.RUN_FAILED, run_id=run_id, error_type=error_type)
            raise
        finally:
            _forget_current(self._tasks, run_id)

    def cancel(self, run_id: str) -> bool:
        """Cancel the tracked task and/or set the interrupt signal for ``run_id``.

        A spawned coroutine that has not entered the runner's ownership
        guard is left alive to observe the durable cancellation request.
        Cancelling it before that guard could discard a committed claim.

        Returns True if a task is tracked or an interrupt was set; False
        if nothing is tracked for this run in this process.
        """
        delivered = False
        task = self._tasks.get(run_id)
        if task is not None and self._owned.get(run_id) is not task:
            # A committed claim may exist before its coroutine has entered
            # the runner's cancellation guard. Let it reach that guard first.
            delivered = True
        signal = self._interrupts.get(run_id)
        if signal is not None:
            signal.set()
            delivered = True
        owned = self._owned.get(run_id)
        if owned is not None and not owned.done():
            pending = self._pending.setdefault(owned, set())
            if run_id not in pending:
                if not pending:
                    owned.cancel()
                sharing = [rid for rid, t in self._owned.items() if t is owned]
                pending.update(sharing[sharing.index(run_id) :])
            delivered = True
        return delivered

    def register_current(self, run_id: str) -> None:
        """Track the current task as the one executing ``run_id`` (batch run())."""
        task = asyncio.current_task()
        if task is not None:
            self._cancel_registrations.pop(run_id, None)
            self._owned[run_id] = task
            self._track_cancel_owner(task, run_id)

    def _track_cancel_owner(
        self, task: asyncio.Task[Any], run_id: str, interrupt: asyncio.Event | None = None
    ) -> None:
        live = _LIVE_CANCEL_OWNERS.setdefault(task, {})
        key = (self._registry_identity, run_id, interrupt)
        previous = live.get(key)
        # Re-entering the same run on this task loses its distinct frame order.
        if isinstance(previous, int):
            live[key] = previous + 1
        else:
            live[key] = 2 if key in live else None

    def _forget_cancel_owner(
        self, task: asyncio.Task[Any], run_id: str, interrupt: asyncio.Event | None = None
    ) -> None:
        registrations = _LIVE_CANCEL_OWNERS.get(task)
        if registrations is not None:
            key = (self._registry_identity, run_id, interrupt)
            entry = registrations.get(key)
            if isinstance(entry, int):
                registrations[key] = entry - 1 if entry > 2 else None
            else:
                registrations.pop(key, None)
            if not registrations:
                del _LIVE_CANCEL_OWNERS[task]

    def _register_resume_claim(
        self, run_id: str, store: StateStore, record: RunRecord | None
    ) -> None:
        self.register_current(run_id)
        if record is not None:
            self._bind_cancel_claim(run_id, store, tenant_id=record.tenant_id)

    def _resume_interrupt(
        self, run_id: str, store: StateStore, record: RunRecord | None
    ) -> asyncio.Event:
        if record is None:
            return self._acquire_stream_interrupt(run_id)
        return self._stream_interrupt(run_id, store, record.tenant_id)

    def _stream_interrupt(
        self, run_id: str, store: StateStore | None, tenant_id: CancelTenant
    ) -> asyncio.Event:
        interrupt = self._acquire_stream_interrupt(run_id)
        try:
            self._bind_cancel_claim(run_id, store, tenant_id=tenant_id, interrupt=interrupt)
        except BaseException:
            self._release_stream_interrupt(run_id, interrupt)
            raise
        return interrupt

    def _bind_cancel_claim(
        self,
        run_id: str,
        store: StateStore | None,
        *,
        tenant_id: CancelTenant,
        interrupt: asyncio.Event | None = None,
    ) -> None:
        binding = _cancel_claim_binding(store, run_id)
        if binding is None:
            return
        claim_epoch, store_ref = binding
        self._bind_scoped_cancel(
            run_id,
            tenant_id=tenant_id,
            claim_epoch=claim_epoch,
            interrupt=interrupt,
            store_ref=store_ref,
        )

    def _bind_scoped_cancel(
        self,
        run_id: str,
        *,
        tenant_id: CancelTenant,
        claim_epoch: int,
        interrupt: asyncio.Event | None = None,
        store_ref: ReferenceType[object] | None = None,
    ) -> None:
        owner = asyncio.current_task()
        if owner is None:
            return
        tracked = (
            self._owned.get(run_id) is owner
            if interrupt is None
            else self._interrupts.get(run_id) is interrupt
            and self._stream_owners.get(interrupt) is owner
        )
        key = (self._registry_identity, run_id, interrupt)
        live = _LIVE_CANCEL_OWNERS.setdefault(owner, {})
        if tracked and not isinstance(live.get(key), int):
            registration = _CancelRegistration(
                tenant_id, claim_epoch, ref(owner), interrupt, ref(self), store_ref
            )
            self._cancel_registrations[run_id] = registration
            live[key] = registration

    def take_interrupt(self, run_id: str) -> tuple[bool, bool]:
        """Consume a pending :meth:`cancel` interrupt for ``run_id``.

        Called by the runner when it catches ``CancelledError``. Returns
        ``(interrupted, others_pending)``: whether this manager cancelled the
        run's task for ``run_id``, and whether it still owes the same task's
        cancellation to another run (an ancestor sharing the task), in which
        case the runner must keep propagating it.
        """
        task = asyncio.current_task()
        if task is None:
            return False, False
        pending = self._pending.get(task)
        if not pending or run_id not in pending:
            return False, bool(pending)
        pending.discard(run_id)
        if not pending:
            del self._pending[task]
        return True, bool(pending)

    def release_current(self, run_id: str) -> None:
        """Forget ``run_id``'s task only if the current task still owns it.

        An interrupt still pending here was never observed (the tool that
        received the ``CancelledError`` swallowed it); its cancel request is
        withdrawn so it cannot leak into the caller's later awaits.
        """
        task = self._release_batch_registration(run_id)
        if task is None:
            return
        # A newer claim may already own this run. Pending cancellation still
        # belongs to the old task and must be withdrawn from that task only.
        pending = self._pending.get(task)
        if pending and run_id in pending:
            pending.discard(run_id)
            if not pending:
                del self._pending[task]
                if task.cancelling():
                    task.uncancel()

    def _release_batch_registration(self, run_id: str) -> asyncio.Task[Any] | None:
        current = asyncio.current_task()
        if current is not None:
            self._forget_cancel_owner(current, run_id)
        task = _forget_current(self._owned, run_id)
        if task is None:
            return None
        registration = self._cancel_registrations.get(run_id)
        if (
            registration is not None
            and registration.interrupt is None
            and registration.owner() is task
        ):
            self._cancel_registrations.pop(run_id, None)
        return task

    def register_interrupt(self, run_id: str) -> asyncio.Event:
        """Return the interrupt signal for a streamed run, creating it if needed.

        The runner registers before driving the loop and releases in its
        cleanup; :meth:`cancel` sets it.
        """
        signal = self._interrupts.get(run_id)
        return signal if signal is not None else self._acquire_stream_interrupt(run_id)

    def _acquire_stream_interrupt(self, run_id: str) -> asyncio.Event:
        interrupt = asyncio.Event()
        registration = self._cancel_registrations.get(run_id)
        if registration is not None and registration.interrupt is not None:
            self._cancel_registrations.pop(run_id, None)
        self._interrupts[run_id] = interrupt
        try:
            owner = asyncio.current_task()
        except RuntimeError:
            # The legacy API can allocate an event before an event loop starts.
            owner = None
        if owner is not None:
            self._stream_owners[interrupt] = owner
            self._track_cancel_owner(owner, run_id, interrupt)
        return interrupt

    def release_interrupt(self, run_id: str) -> None:
        """Forget the interrupt signal for ``run_id``. No-op if unknown."""
        self._release_stream_interrupt(run_id, self._interrupts.get(run_id))

    def _release_stream_interrupt(self, run_id: str, interrupt: asyncio.Event | None) -> None:
        if interrupt is None:
            return
        owner = self._stream_owners.pop(interrupt, None)
        if owner is not None:
            self._forget_cancel_owner(owner, run_id, interrupt)
        if self._interrupts.get(run_id) is interrupt:
            self._interrupts.pop(run_id, None)
            registration = self._cancel_registrations.get(run_id)
            if registration is not None and registration.interrupt is interrupt:
                self._cancel_registrations.pop(run_id, None)

    def has_interrupt(self, run_id: str) -> bool:
        """Return True if a streamed run's interrupt is registered here."""
        return run_id in self._interrupts

    def is_running(self, run_id: str) -> bool:
        """Return True if ``run_id`` has a tracked task in this process."""
        return run_id in self._tasks

    def __len__(self) -> int:
        return len(self._tasks)


def _retrieve_exception(task: asyncio.Task[Any]) -> None:
    """Consume failures without changing what a later awaiter receives."""
    if not task.cancelled():
        task.exception()
