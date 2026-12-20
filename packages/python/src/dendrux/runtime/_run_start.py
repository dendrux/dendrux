"""Own fresh-run claim/startup and exactly-once lifecycle unwinding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import dendrux.loops._helpers as _hooks
import dendrux.runtime.state as _state
from dendrux import _codes
from dendrux._lifecycle import (
    STORAGE_FORMAT_CHECKPOINTED,
    StoredEventType,
)
from dendrux.errors import (
    safe_exception_info,
)
from dendrux.loops._helpers import (
    record_run_started,
)
from dendrux.runtime import (
    _managed,
    _managed_budget,
    _run_entry,
    _run_errors,
    _run_events,
    _run_images,
    _run_observers,
    _run_pending,
)
from dendrux.runtime._managed import DESCEND_KEY as MANAGED_DESCEND_KEY
from dendrux.runtime._managed_cancel import (
    ManagedStopLifecycle,
    managed_child_header,
)
from dendrux.runtime._run_errors import logger
from dendrux.runtime.context import reset_delegation_context
from dendrux.runtime.state import (
    ClaimResult,
    _initial_loop_state,
)
from dendrux.types import (
    IdempotencyConflictError,
    RunAlreadyActiveError,
    RunEvent,
    RunEventType,
    RunResult,
    RunStatus,
)

if TYPE_CHECKING:
    import asyncio
    from collections.abc import (
        Awaitable,
        Callable,
    )
    from contextvars import Token

    from dendrux.agent import Agent
    from dendrux.llm.base import LLMProvider
    from dendrux.loops.base import Loop, LoopNotifier, LoopRecorder
    from dendrux.runtime.context import DelegationContext
    from dendrux.runtime.state import RunRecord, StateStore
    from dendrux.runtime.tasks import RunTaskManager
    from dendrux.types import (
        CreateRunResult,
        Limits,
    )


async def _persist_run_failure(
    store: StateStore,
    run_id: str,
    exc: Exception | None,
    *,
    safe_event: bool = False,
    payload: dict[str, Any] | None = None,
    finalize: dict[str, Any] | None = None,
    strict: bool = False,
    optional_failure_reason: str | None = None,
) -> bool:
    """Finalize a running run as ERROR and write its ``run.error`` under one rule.

    Without ``payload``/``finalize`` both derive from ``exc``. A caller with its own
    safe event data and terminal fields passes them with ``exc=None``. With ``strict``
    a failed finalize propagates. An optional reason is stored when the writer supports it.
    """
    try:
        # Deriving text from ``exc`` can itself raise; it fails like the write does.
        payload, finalize = _failure_fields(store, exc, payload, finalize)
        won, needs_event = await _run_events._finalize_running_event(
            store,
            run_id,
            RunStatus.ERROR.value,
            StoredEventType.RUN_ERROR.value,
            payload,
            optional_failure_reason=optional_failure_reason,
            **finalize,
        )
    except Exception:
        if strict:
            raise
        logger.error(  # noqa: TRY400 - Keep safe_exception_info() to exclude vendor text and exception chains.
            "Failed to persist ERROR status for run %s", run_id, exc_info=safe_exception_info()
        )
        return False
    if needs_event:
        emit = _run_events._emit_event_safe if safe_event else _run_events._emit_event
        await emit(store, run_id, StoredEventType.RUN_ERROR.value, payload)
    return bool(won)


def _failure_fields(
    store: StateStore,
    exc: Exception | None,
    payload: dict[str, Any] | None,
    finalize: dict[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if exc is not None:
        payload = _run_errors._error_payload(exc) if payload is None else payload
        finalize = _failure_finalize_fields(store, exc) if finalize is None else finalize
    return payload or {}, finalize or {}


def _failure_finalize_fields(store: StateStore, exc: Exception) -> dict[str, Any]:
    return {
        "error": _run_errors._safe_error(exc),
        **_run_errors._error_store_kwargs(store, exc),
        "total_usage": None,
    }


async def _persist_child_failure(
    store: StateStore, run_id: str, exc: Exception, *, safe_event: bool = False
) -> bool:
    """``_persist_run_failure`` for a managed child: its error text is a kind, not ``str(exc)``.

    Both the event payload and the terminal fields come straight from safe fields.
    """
    return await _persist_run_failure(
        store,
        run_id,
        None,
        safe_event=safe_event,
        payload=_run_errors._child_error_payload(exc),
        finalize={
            "error": _run_errors._safe_child_error(exc),
            **_run_errors._error_store_kwargs(store, exc),
            "total_usage": None,
        },
    )


async def _persist_root_failure(
    store: StateStore, run_id: str, exc: Exception, *, safe_event: bool = False
) -> bool:
    """A root's failure: ``_persist_run_failure`` resolved when called, like the child's.

    Both handlings then go through the one module-level writer, which stays a single seam.
    """
    return await _persist_run_failure(store, run_id, exc, safe_event=safe_event)


@dataclass(frozen=True)
class FailureHandling:
    """How a run's ordinary failure is persisted and shown: ``persist`` writes it, ``error_text``
    is what a stream result carries. A managed child entry injects ``CHILD_FAILURES``."""

    persist: Callable[..., Awaitable[bool]]
    error_text: Callable[[Exception], str]

    def error_event(self, run_id: str, exc: Exception, meta: dict[str, Any]) -> RunEvent:
        """The RUN_ERROR event a stream ends with, carrying this handling's error text."""
        error = self.error_text(exc)
        result = RunResult(
            run_id=run_id,
            status=RunStatus.ERROR,
            error=error,
            error_info=_run_errors._provider_error_info(exc),
            meta=meta,
        )
        return RunEvent(type=RunEventType.RUN_ERROR, run_result=result, run_id=run_id, error=error)


ROOT_FAILURES = FailureHandling(_persist_root_failure, _run_errors._safe_error)
CHILD_FAILURES = FailureHandling(_persist_child_failure, _run_errors._safe_child_error)


def failures_of(managed_child: bool) -> FailureHandling:
    """The one rule: a managed child's failure shows its kind; any other run's, its text.

    Every failure writer gets its handling here, from what the finalized run's *own*
    binding says (the helpers below), never from another run of the tree.
    """
    return CHILD_FAILURES if managed_child else ROOT_FAILURES


def entry_failures(invocation: object | None) -> FailureHandling:
    """A fresh run's handling: a managed child's when it runs under an invocation."""
    return failures_of(invocation is not None)


def parent_failures(invocation: Any) -> FailureHandling:
    """The handling of an invocation's parent: a child's unless the parent is the root.

    Read from the invocation in hand (``parent_run_id`` against ``root_run_id``), no read.
    """
    return failures_of(invocation.parent_run_id != invocation.root_run_id)


def failures_from_header(loop_state: dict[str, Any] | None) -> FailureHandling:
    """Child handling when a loaded checkpoint's managed header names an invocation.

    Reads only what the caller already holds, so it adds no store read.
    """
    header = (loop_state or {}).get(_state.MANAGED_HEADER_KEY)
    return failures_of(isinstance(header, dict) and "invocation" in header)


async def claimed_failures(store: StateStore, run_id: str, claim: object) -> FailureHandling:
    """The handling of a claimed run finalized without its record in hand (failure paths).

    A ``ClaimResult`` carries the checkpoint, so its header decides (no read). A bare
    epoch does not: the run is read once, and its header only when it has a parent link.
    An unreadable or missing run fails closed to a child's.
    """
    if isinstance(claim, ClaimResult) and claim.loop_state is not None:
        return failures_from_header(claim.loop_state)
    try:
        record = await store.get_run(run_id)
    except Exception:  # noqa: BLE001, RUF100 - isolation point: an unreadable run fails closed.
        record = None
    if record is None:
        _codes.log_code(
            logger, _codes.MANAGED_STATE_INVALID, run_id=run_id, managed_reason="header_invalid"
        )
        return failures_of(managed_child=True)
    return await failures_for(store, record)


def remember_failures(exc: Exception, failures: FailureHandling) -> None:
    """Record on ``exc`` the handling its run was finalized under, for a later display of it."""
    exc.__dict__["_dendrux_failures"] = failures  # like _attach_run_error_meta: no __setattr__


def failures_applied(exc: Exception) -> FailureHandling:
    """The handling ``exc``'s run was finalized under; a root's when none was recorded."""
    applied = exc.__dict__.get("_dendrux_failures")
    return applied if isinstance(applied, FailureHandling) else ROOT_FAILURES


async def failures_for(store: StateStore, record: RunRecord | None) -> FailureHandling:
    """The failure handling for a continued run: a managed child's, else a root's.

    Read from the run's persisted managed header. A header that cannot be read for a run
    with a parent link counts as a child's, so an unreadable store never widens what is shown.
    """
    if record is None or getattr(record, "parent_run_id", None) is None:
        return ROOT_FAILURES
    try:
        child = await managed_child_header(store, record)
    except Exception:  # noqa: BLE001, RUF100 - isolation point: an unreadable header fails closed.
        _codes.log_code(
            logger, _codes.MANAGED_STATE_INVALID, run_id=record.id, managed_reason="header_invalid"
        )
        return failures_of(managed_child=True)
    return failures_of(child)


async def _stream_run_failure(
    store: StateStore | None,
    shared: dict[str, Any],
    recorder: LoopRecorder | None,
    notifier: LoopNotifier | None,
    run_id: str,
    exc: Exception,
    failures: FailureHandling = ROOT_FAILURES,
) -> None:
    if store is not None and shared.get("claimed"):
        await failures.persist(store, run_id, exc, safe_event=True)
    if not shared.get("existing_run"):
        try:
            await _hooks.record_run_failed(recorder, run_id, exc)
            await _hooks.notify_run_failed(notifier, run_id, exc)
        except Exception:
            logger.warning(
                "Lifecycle hooks failed during stream error handler for run %s",
                run_id,
                exc_info=safe_exception_info(),
            )


def _creation_claim(loop: Loop, created: CreateRunResult) -> ClaimResult:
    """The creator's epoch-0 claim, with a fresh checkpoint for a format-2 run."""
    state = (
        _initial_loop_state(_run_entry._recovery_loop_name(loop))
        if created.storage_format == STORAGE_FORMAT_CHECKPOINTED
        else None
    )
    return ClaimResult(0, created.storage_format, state, None)


async def _finish_lifecycle(
    lifecycle: Any, recorder: LoopRecorder | None, notifier: LoopNotifier | None, result: RunResult
) -> None:
    """Close the run's sinks unless it exits at a managed handoff (0.7)."""
    if MANAGED_DESCEND_KEY in result.meta:
        return  # Not finished: the parent continues after its child is adopted.
    lifecycle.recorder_closed = True
    await _hooks.record_run_finished(recorder, lifecycle.run_id, result)
    lifecycle.notifier_closed = True
    await _hooks.notify_run_finished(notifier, lifecycle.run_id, result)


async def _record_finished(
    recorder: LoopRecorder | None, notifier: LoopNotifier | None, run_id: str, result: RunResult
) -> None:
    """Record and notify a finished run; a managed handoff is not finished (0.7)."""
    if MANAGED_DESCEND_KEY in result.meta:
        return  # The parent exits at a managed handoff (0.7 driver).
    await _hooks.record_run_finished(recorder, run_id, result)
    await _hooks.notify_run_finished(notifier, run_id, result)


@dataclass
class _RunLifecycle(ManagedStopLifecycle):
    run_id: str
    store: StateStore | None
    manager: RunTaskManager | None
    owned: bool = False
    registered: bool = False
    started: bool = False
    recorder_closed: bool = False
    notifier_closed: bool = False
    recorder: LoopRecorder | None = None
    recorder_started: bool = False
    notifier_started: bool = False
    context_token: Token[DelegationContext | None] | None = None
    failure_write_started: bool = False
    failures: FailureHandling = ROOT_FAILURES

    def _mark_notifier_started(self) -> None:
        self.notifier_started = True

    def _claim(
        self,
        store: StateStore,
        loop: Loop,
        created: CreateRunResult,
        claim: ClaimResult | None = None,
        root_limits: Limits | None = None,
    ) -> StateStore:
        self.run_id = created.run_id
        # A managed child's token comes from its bind and carries its header.
        self.store = _state.claimed_store(
            store, self.run_id, claim or _creation_claim(loop, created)
        )
        _managed.stamp_root_header(self.store, self.run_id, limits=root_limits)
        self.owned = True
        if self.manager is not None:
            self.manager.register_current(self.run_id)
            self.registered = True
        return self.store

    def _bind_registered_cancel_claim(self, tenant_id: str | None) -> None:
        if self.registered and self.manager is not None:
            self.manager._bind_cancel_claim(self.run_id, self.store, tenant_id=tenant_id)

    async def _finish(
        self, recorder: LoopRecorder | None, notifier: LoopNotifier | None, result: RunResult
    ) -> None:
        await _finish_lifecycle(self, recorder, notifier, result)

    async def _failed(
        self,
        exc: Exception,
        meta: dict[str, Any],
        recorder: LoopRecorder | None,
        notifier: LoopNotifier | None,
    ) -> None:
        if not self.started and isinstance(exc, (RunAlreadyActiveError, IdempotencyConflictError)):
            return
        _run_observers._attach_run_error_meta(exc, self.run_id, meta)
        if self.owned and self.store is not None and not self.failure_write_started:
            await self.failures.persist(self.store, self.run_id, exc)
        if self.started:
            await self._fail_sinks(exc, recorder, notifier)

    async def _fail_sinks(
        self, exc: Exception, recorder: LoopRecorder | None, notifier: LoopNotifier | None
    ) -> None:
        if not self.recorder_closed:
            self.recorder_closed = True
            await _hooks.record_run_failed(recorder, self.run_id, exc)
        if not self.notifier_closed:
            self.notifier_closed = True
            await _hooks.notify_run_failed(notifier, self.run_id, exc)

    async def _fenced(
        self, recorder: LoopRecorder | None, notifier: LoopNotifier | None
    ) -> RunResult:
        assert self.store is not None
        result = await _run_pending._build_cached_result(self.store, self.run_id)
        if self.started:
            open_recorder = None if self.recorder_closed else recorder
            open_notifier = None if self.notifier_closed else notifier
            self.recorder_closed = self.notifier_closed = True
            await _run_events._finish_fenced_lifecycle(
                self.run_id, result, open_recorder, open_notifier
            )
        return result

    async def _cancel_finish(
        self, recorder: LoopRecorder | None, notifier: LoopNotifier | None, result: RunResult
    ) -> None:
        if not self.recorder_closed:
            self.recorder_closed = True
            try:
                await _hooks.record_run_finished(recorder, self.run_id, result)
            except Exception:
                logger.warning(
                    "Recorder finish failed for run %s", self.run_id, exc_info=safe_exception_info()
                )
        if not self.notifier_closed:
            self.notifier_closed = True
            await _hooks.notify_run_finished(notifier, self.run_id, result)

    async def _cancelled(
        self,
        cancellation: asyncio.CancelledError,
        result: RunResult | None,
        meta: dict[str, Any],
        recorder: LoopRecorder | None,
        notifier: LoopNotifier | None,
    ) -> RunResult:
        manager = self.manager if self.registered else None
        interrupted, swallow = _run_events._take_task_interrupt(manager, self.run_id)
        cancelled = await _run_events._drain_task_cancellation(
            self.store if self.owned else None, self.run_id, interrupted
        )
        if result is not None and (
            self.store is None
            or (result.status == cancelled.status and result.meta.get("_finalize_won"))
        ):
            cancelled = result
        _run_observers._attach_mcp_meta(cancelled, meta)
        if self.started:
            await self._cancel_finish(recorder, notifier, cancelled)
        if _run_events._may_swallow_cancellation(swallow):
            return cancelled
        raise cancellation

    def _release(self) -> None:
        if self.registered and self.manager is not None:
            self.manager.release_current(self.run_id)
        if self.context_token is not None:
            reset_delegation_context(self.context_token)
            self.context_token = None


def _recorder_tool_defs(agent: Agent) -> list[Any]:
    """The run's tool definitions, generated subagent calls included (0.7)."""
    from dendrux.runtime._subagents import subagent_tool_def
    from dendrux.tool import get_tool_def

    definitions = [get_tool_def(fn) for fn in agent.tools]
    definitions.extend(subagent_tool_def(child) for child in agent.subagents)
    return definitions


def _runtime_recorder(
    store: StateStore,
    agent: Agent,
    provider: LLMProvider,
    run_id: str,
    tenant_id: str | None,
    seeds: dict[str, Any],
    guardrails: Any,
) -> LoopRecorder:
    from dendrux.runtime.persistence import PersistenceRecorder

    definitions = _recorder_tool_defs(agent)
    recorder = PersistenceRecorder(
        store,
        run_id,
        model=provider.model,
        provider_name=type(provider).__name__,
        target_lookup={td.name: td.target for td in definitions},
        seed_traces=seeds.get("seed_traces"),
        guardrail_engine=guardrails,
        **_run_images._recorder_image_kwargs(tenant_id, provider),
    )
    _managed_budget.configure_recorder(recorder, agent)
    return recorder


async def _start_new_run(
    lifecycle: _RunLifecycle,
    agent: Agent,
    provider: LLMProvider,
    tenant_id: str | None,
    seeds: dict[str, Any],
    guardrails: Any,
    notifier: LoopNotifier | None,
    parent: DelegationContext | None,
    event_data: dict[str, Any],
    *,
    before_event: Callable[[], None] | None = None,
) -> tuple[Any, LoopNotifier | None]:
    lifecycle._bind_registered_cancel_claim(tenant_id)
    if lifecycle.store is not None:
        lifecycle.recorder = _runtime_recorder(
            lifecycle.store, agent, provider, lifecycle.run_id, tenant_id, seeds, guardrails
        )
    if before_event is not None:
        before_event()
    await _run_events._emit_event(
        lifecycle.store, lifecycle.run_id, StoredEventType.RUN_STARTED.value, event_data
    )
    lifecycle.started = True
    await record_run_started(
        lifecycle.recorder, lifecycle.run_id, agent_name=agent.name, agent_model=provider.model
    )
    lifecycle.recorder_started = True
    return await _run_observers._start_trace(
        notifier,
        lifecycle.store,
        lifecycle.run_id,
        agent_name=agent.name,
        agent_model=provider.model,
        parent=parent,
        on_started=lifecycle._mark_notifier_started,
    )


_RunLifecycle.__module__ = "dendrux.runtime.runner"
