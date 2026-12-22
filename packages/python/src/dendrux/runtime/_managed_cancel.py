"""Implement managed cancellation contracts, traversal, admission checks and settlement."""

from __future__ import annotations

import importlib
import logging
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any, Protocol, cast

from dendrux import _codes
from dendrux._lifecycle import STORAGE_FORMAT_CHECKPOINTED, CancelReason
from dendrux.errors import (
    ManagedChildControlError,
    ManagedStateError,
    RunCancelledError,
    RunFencedError,
)
from dendrux.runtime._bounds import MAX_SMALL_PAGE
from dendrux.runtime._managed_tree import WaitNode, _descend
from dendrux.types import RunResult, RunStatus, ToolResult, _usage_from_dict

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Sequence

    from dendrux.agent import Agent
    from dendrux.loops.base import LoopNotifier, LoopRecorder
    from dendrux.runtime._managed_pending import ManagedHop, ReadHop, Workflow
    from dendrux.runtime._managed_tree import WalkTree, WorkflowTree
    from dendrux.runtime._scoped_cancel import ScopedCancelStore
    from dendrux.runtime.state import (
        BindManagedChildRequest,
        BindManagedChildResult,
        RunControl,
        RunRecord,
        StateStore,
        TenantScope,
    )

logger = logging.getLogger(__name__)
_CANCEL_OUTCOME_LIMIT = 999


class PauseWorkflowReader(Protocol):
    """Read the existing pending workflow through an injected, scoped hop reader."""

    async def __call__(
        self, state: StateStore, run_id: str, tenant_id: TenantScope, *, read_hop: ReadHop
    ) -> Workflow | None: ...


def _state() -> Any:
    # Cycle: state -> _managed_cancel -> state; TODO(T5a-F4): separate the managed contract.
    return importlib.import_module(".state", __package__)


def _runner() -> Any:
    # Cycle: runner -> _managed_cancel -> runner; TODO(T5a-F6): share terminal finalization.
    return importlib.import_module(".runner", __package__)


class ManagedStoreCapability(Protocol):
    """The atomic bind and cancel-read contracts required by managed workflows."""

    async def bind_managed_child(
        self, request: BindManagedChildRequest
    ) -> BindManagedChildResult: ...

    async def get_managed_cancel_children_page(
        self, parent_ids: Sequence[str], *, after: str | None, limit: int, tenant_id: TenantScope
    ) -> list[tuple[str, str | None, Any]]:
        """Project child id, parent id and raw managed header without loading history.

        Return distinct child IDs in ascending order, strictly after the keyset
        cursor, scoped to the explicit tenant (None means only the null tenant;
        UNSCOPED is an explicit administrative scope). Return at most min(limit,
        500) rows; a non-positive or non-integer limit refuses. Empty parents
        return an empty page. Keep malformed non-null headers in the projection
        so the cancellation caller can skip and report them.
        """
        ...

    async def is_managed_root_stopped(self, run_id: str) -> bool:
        """Read root eligibility without histories, using the own row's tenant.

        Missing own rows fail closed. A missing, foreign-tenant, marked or terminal
        referenced root is stopped; a legacy row with no managed root is not.
        """
        ...

    async def get_managed_run_control(self, run_id: str) -> RunControl:
        """Read own control/ownership and root stop in one admission snapshot.

        Preserve own pause, pending-note, epoch and status fields. Cancel is own
        cancellation OR root stopped, using the same tenant rule as the root read.
        A missing own row returns cancel_requested=True, failing closed.
        """
        ...


class ManagedRootStoppedError(RunCancelledError):
    """Managed execution reached a checkpoint after its root stopped."""


@dataclass(frozen=True)
class CancelPage:
    """One normalized frontier page; the cursor advances across filtered-out rows too."""

    run_ids: tuple[str, ...]
    after: str | None
    has_more: bool
    skipped_ids: tuple[str, ...] = ()


class CancelPageReader(Protocol):
    """Read bounded child IDs while preserving the underlying keyset cursor."""

    @property
    def skipped_run_ids(self) -> list[str]: ...

    async def read(
        self,
        parent_ids: Sequence[str],
        *,
        after: str | None,
        limit: int,
        tenant_id: str | None,
    ) -> CancelPage: ...


@dataclass(frozen=True)
class LegacyCancelPages:
    """Adapt the existing legacy ID page without changing its query or membership."""

    store: Any
    skipped_run_ids: list[str] = field(default_factory=list)

    async def read(
        self,
        parent_ids: Sequence[str],
        *,
        after: str | None,
        limit: int,
        tenant_id: str | None,
    ) -> CancelPage:
        rows = await self.store.get_children_page(
            parent_ids, after=after, limit=limit, tenant_id=tenant_id
        )
        return CancelPage(tuple(rows), rows[-1] if rows else after, len(rows) >= limit)


@dataclass(frozen=True)
class ManagedCancelPages:
    """Filter explicit managed edges, retaining the projected page's raw cursor."""

    store: Any
    root_run_id: str
    skipped_run_ids: list[str] = field(default_factory=list)

    def _child_id(self, row: Any) -> str | None:
        return cancel_child_id(row, self.root_run_id)

    async def read(
        self,
        parent_ids: Sequence[str],
        *,
        after: str | None,
        limit: int,
        tenant_id: str | None,
    ) -> CancelPage:
        rows = await self.store.get_managed_cancel_children_page(
            parent_ids, after=after, limit=limit, tenant_id=tenant_id
        )
        return _filtered_cancel_page(rows, after, limit, self._child_id)


def _filtered_cancel_page(
    rows: Sequence[Any], after: str | None, limit: int, child_id: Callable[[Any], str | None]
) -> CancelPage:
    ids, skipped = [], []
    for row in rows:
        try:
            child = child_id(row)
        except ManagedStateError:
            skipped.append(str(row[0]))
        else:
            if child is not None:
                ids.append(child)
    return CancelPage(
        tuple(ids), rows[-1][0] if rows else after, len(rows) >= limit, tuple(skipped)
    )


class AllCancelPages(ManagedCancelPages):
    """Include legacy edges while validating every non-null managed child header."""

    def _child_id(self, row: Any) -> str:
        return _all_cancel_child_id(row)


def _all_cancel_child_id(row: Any) -> str:
    if row[2] is not None:
        _state().ManagedHeader.from_dict(row[2], run_id=row[0])
    return str(row[0])


@dataclass(frozen=True)
class ScopedCancelPages:
    """Read scoped children and preserve the legacy and managed edge policies."""

    store: ScopedCancelStore
    child_id: Callable[[Any], str | None]
    skipped_run_ids: list[str] = field(default_factory=list)

    async def read(
        self, parent_ids: Sequence[str], *, after: str | None, limit: int, tenant_id: str | None
    ) -> CancelPage:
        rows = await self.store.get_scoped_cancel_children_page(
            parent_ids, after=after, limit=limit, tenant_id=tenant_id
        )
        return _filtered_cancel_page(
            [(row.child_id, row.parent_id, row.header) for row in rows], after, limit, self.child_id
        )


def scoped_cancel_pages(
    store: ScopedCancelStore, record: RunRecord, header: object, *, cascade: bool
) -> ScopedCancelPages | None:
    """Choose the existing traversal policy using the scoped root projection."""
    if record.storage_format == STORAGE_FORMAT_CHECKPOINTED and header is not None:
        _check_cancel_root_header(record.id, header)
        if cascade:
            return ScopedCancelPages(store, _all_cancel_child_id)
        return ScopedCancelPages(store, partial(cancel_child_id, root_run_id=record.id))
    if cascade:
        return ScopedCancelPages(store, _legacy_cancel_child_id)
    return None


def _legacy_cancel_child_id(row: tuple[str, object, object]) -> str:
    return row[0]


def can_mark_cancel(store: Any) -> bool:
    """Whether cancellation can mark each frontier before scanning its child pages."""
    return all(
        callable(getattr(store, name, None))
        for name in ("mark_cancel_requested", "get_children_page")
    )


async def cancel_scope(
    store: Any, record: RunRecord, *, cascade: bool
) -> tuple[bool, CancelPageReader | None]:
    """Force managed traversal; legacy inclusion is still caller-selected."""
    if record.storage_format != STORAGE_FORMAT_CHECKPOINTED:
        return cascade, None
    getter = getattr(store, "get_loop_state", None)
    value = (await getter(record.id) or {}).get(_state().MANAGED_HEADER_KEY) if getter else None
    if value is None:
        return cascade, None
    _check_cancel_root_header(record.id, value)
    require_cancellation(store, record.id)
    pages: CancelPageReader = (
        AllCancelPages(store, record.id) if cascade else ManagedCancelPages(store, record.id)
    )
    return True, pages


def _check_cancel_root_header(run_id: str, value: object) -> None:
    header = _state().ManagedHeader.from_dict(value, run_id=run_id)
    if header.parent_run_id is not None:
        raise ManagedChildControlError(run_id)
    if header.root_run_id != run_id:
        raise ManagedStateError(reason="header_invalid", run_id=run_id)


def cancel_child_id(item: Any, root_run_id: str) -> str | None:
    """Filter an explicit managed edge from a bounded projected child page."""
    run_id, parent_id, value = item
    if value is None:
        return None
    header = _state().ManagedHeader.from_dict(value, run_id=run_id)
    if header.root_run_id != root_run_id or header.parent_run_id != parent_id:
        return None
    return str(run_id)


async def checkpoint(
    store: Any, run_id: str, state: dict[str, Any], *, claim_epoch: int | None = None
) -> RunControl | None:
    """One managed admission read; None preserves ordinary legacy control reads."""
    if _state().MANAGED_HEADER_KEY not in state:
        return None
    header = _state().ManagedHeader.from_dict(state[_state().MANAGED_HEADER_KEY], run_id=run_id)
    control = await _managed_control(store, run_id, claim_epoch=claim_epoch)
    if control.cancel_requested:
        raise ManagedRootStoppedError(run_id, header.root_run_id)
    return control


async def _managed_control(
    store: Any, run_id: str, *, claim_epoch: int | None = None
) -> RunControl:
    control: RunControl = await _state().require_store_method(store, "get_managed_run_control")(
        run_id
    )
    if claim_epoch is not None and (
        control.claim_epoch != claim_epoch or control.status != RunStatus.RUNNING.value
    ):
        _codes.log_code(logger, _codes.RUN_FENCED, run_id=run_id)
        raise RunFencedError(run_id, claim_epoch=claim_epoch)
    return control


async def cancellation_requested(store: Any, run_id: str) -> bool:
    return (
        await _managed_control(store, run_id, claim_epoch=getattr(store, "claim_epoch", None))
    ).cancel_requested


async def cancelled_result(
    store: Any,
    run_id: str,
    recorder: Any,
    notifier: Any,
    *,
    recorder_started: bool = False,
    notifier_started: bool = False,
) -> RunResult:
    source = getattr(recorder, "_loop_source", None)
    data = source() if source is not None else {}
    state = getattr(recorder, "_loop_state", None) or getattr(store, "loop_state", None) or {}
    result = RunResult(
        run_id=run_id,
        status=RunStatus.CANCELLED,
        steps=list(data.get("steps", ())),
        iteration_count=int(state.get("iteration", 0)),
        usage=replace(data["usage"])
        if "usage" in data
        else _usage_from_dict(state.get("usage") or {}),
    )
    result = await _runner()._finalize_loop_cancelled(
        store,
        run_id,
        result,
        None,
        {},
        [RunStatus.RUNNING.value],
        {"reason": CancelReason.CANCEL_REQUESTED.value},
    )
    await _runner()._finish_fenced_lifecycle(
        run_id,
        result,
        recorder if recorder_started else None,
        notifier if notifier_started else None,
    )
    return cast("RunResult", result)


def require_cancellation(store: Any, run_id: str | None = None) -> None:
    # Cycle: _capabilities -> state -> _managed_cancel -> _capabilities.
    # TODO(T5a-F4): separate the managed store contract.
    importlib.import_module("._capabilities", __package__).require_managed_subagents(store)


def outcome_code(report: ToolResult) -> str:
    if report.meta.get("code") == _codes.MANAGED_CHILD_CANCELLED.name:
        return "cancelled"
    return "succeeded" if report.success else "failed"


def pause_order(tree: WorkflowTree) -> list[str]:
    """Flag every bound run deepest first, retaining the one-child order."""
    nodes = (node for node, _ in _descend(tree.root))
    return [
        node.run_id for node in sorted(nodes, key=lambda node: len(node.agent_path), reverse=True)
    ]


async def workflow_pause_order(
    agent: Agent,
    store: StateStore,
    record: RunRecord,
    *,
    walk_tree: WalkTree,
    read_hop: ReadHop,
    read_workflow: PauseWorkflowReader,
) -> list[str]:
    """Keep v3 binding-only control; use the validated tree for workflows with fan-out."""
    hops: list[ManagedHop] = []

    async def tracked_hop(run_id: str, tenant_id: TenantScope) -> ManagedHop | None:
        hop = await read_hop(run_id, tenant_id)
        if hop is not None:
            hops.append(hop)
        return hop

    if not await _needs_pause_tree(read_workflow, store, record, tracked_hop, hops):
        return [hop.run_id for hop in reversed(hops)]
    tree = await walk_tree(agent, store, record.id, tenant_id=record.tenant_id)
    return _checked_pause_order(tree, hops)


def _checked_pause_order(tree: WorkflowTree, hops: Sequence[ManagedHop]) -> list[str]:
    if _v3_pause_binding_changed(tree, hops):
        raise ManagedStateError(reason="binding_conflict", run_id=tree.root_run_id)
    return pause_order(tree)


def _v3_pause_binding_changed(tree: WorkflowTree, hops: Sequence[ManagedHop]) -> bool:
    bindings = {
        hop.run_id: hop.binding.get("child_run_id")
        for hop in hops
        if hop.waiting and not hop.fanout
    }
    return any(
        node.children[0].run_id != bindings[node.run_id]
        for node, _ in _descend(tree.root)
        if isinstance(node, WaitNode) and node.version == 3 and node.run_id in bindings
    )


async def _needs_pause_tree(
    read_workflow: PauseWorkflowReader,
    store: StateStore,
    record: RunRecord,
    read_hop: ReadHop,
    hops: Sequence[ManagedHop],
) -> bool:
    try:
        workflow = await read_workflow(store, record.id, record.tenant_id, read_hop=read_hop)
    except ManagedStateError as error:
        if error.reason != "binding_conflict" or not any(hop.fanout for hop in hops):
            raise
        # The pending view has a fixed read bound; the tree validates the saved root cap.
        return True
    return workflow is not None and len(workflow.leaves) > 1


async def legacy_cancel_levels(
    store: Any, run_id: str, tenant_id: str | None, limit: int
) -> tuple[list[list[str]], bool]:
    subtree = await _state().require_store_method(store, "get_subtree")(run_id, tenant_id=tenant_id)
    nodes = (
        sorted(
            (node for node in subtree.nodes if node.run.id != run_id), key=lambda node: node.depth
        )
        if subtree is not None
        else []
    )
    by_depth = {0: [run_id]}
    for node in nodes[: limit - 1]:
        by_depth.setdefault(node.depth, []).append(node.run.id)
    return [by_depth[depth] for depth in sorted(by_depth)], len(nodes) + 1 > limit


class CancelAdmission:
    """Apply managed admission control through the recorder's borrowed store and state."""

    async def on_run_started(
        self: Any, run_id: str, *, agent_name: str | None = None, agent_model: str | None = None
    ) -> None:
        """Check managed root control after creation or continuation claims."""
        await self._managed_checkpoint(run_id)

    async def _managed_checkpoint(self: Any, run_id: str) -> RunControl | None:
        return await checkpoint(
            self._store_calls,
            run_id,
            self._loop_state,
            claim_epoch=getattr(self._store, "claim_epoch", None),
        )

    async def _admission_control(
        self: Any, run_id: str, control: RunControl | None = None
    ) -> RunControl:
        if control is None:
            control = await self._managed_checkpoint(run_id)
        if control is None:
            control = await _state().read_run_control(self._store_calls, run_id)
        return control


class ManagedStopLifecycle:
    """Settle an owned managed stop using the lifecycle's existing start flags."""

    async def _stopped(
        self: Any,
        stop: ManagedRootStoppedError | RunFencedError,
        recorder: LoopRecorder | None,
        notifier: LoopNotifier | None,
    ) -> RunResult:
        if isinstance(stop, ManagedRootStoppedError):
            return await cancelled_result(
                self.store,
                self.run_id,
                recorder,
                notifier,
                recorder_started=self.recorder_started,
                notifier_started=self.notifier_started,
            )
        return cast("RunResult", await self._fenced(recorder, notifier))


async def stopped_resume_result(
    stop: ManagedRootStoppedError | RunFencedError,
    store: Any,
    run_id: str,
    ctx: Any,
) -> RunResult:
    """Settle a resume stop while pairing only the sinks whose starts completed."""
    if not isinstance(stop, ManagedRootStoppedError):
        return cast("RunResult", await _runner()._fenced_resume_result(store, run_id, ctx))
    recorder, notifier = (ctx.recorder, ctx.notifier) if ctx is not None else (None, None)
    return await cancelled_result(
        store,
        run_id,
        recorder,
        notifier,
        recorder_started=ctx is not None and ctx.recorder_started,
        notifier_started=ctx is not None and ctx.notifier_started,
    )


async def enter_child(invocation: Any, store: Any) -> bool:
    """Refuse a stopped parent's child entry before its bind or other writes."""
    if await cancellation_requested(store, invocation.parent_run_id):
        raise RunCancelledError(invocation.child_run_id, invocation.root_run_id)
    return False


async def route_checkpoint(store: Any, record: RunRecord) -> None:
    """Keep terminal replay available while refusing continuation of a stopped root."""
    if record.status not in _state()._TERMINAL_STATUS_VALUES and await cancellation_requested(
        store, record.id
    ):
        raise RunCancelledError(record.id, record.id)


async def managed_child_header(store: Any, record: RunRecord) -> bool:
    """True when ``record`` is a managed child (its header names an invocation)."""
    if getattr(record, "parent_run_id", None) is None:
        return False
    header = (await store.get_loop_state(record.id) or {}).get(_state().MANAGED_HEADER_KEY)
    return isinstance(header, dict) and "invocation" in header


async def mark_subtree(
    store: Any,
    run_id: str,
    *,
    tenant_id: str | None,
    limit: int,
    signal: Callable[[str], object],
    pages: CancelPageReader | None = None,
) -> tuple[list[list[str]], bool]:
    """Mark before scanning each bounded frontier, and retain skipped-child diagnostics.

    ``limit`` bounds the visited runs; ``signal`` interrupts local work for each marked run.
    """
    if not can_mark_cancel(store):
        return await legacy_cancel_levels(store, run_id, tenant_id, limit)
    mark = _state().require_store_method(store, "mark_cancel_requested")

    async def mark_frontier(frontier: list[str]) -> None:
        if await mark(frontier, tenant_id=tenant_id):
            for rid in frontier:
                signal(rid)

    return await walk_cancel_frontiers(
        run_id,
        tenant_id=tenant_id,
        limit=limit,
        pages=pages or LegacyCancelPages(store),
        mark_frontier=mark_frontier,
    )


async def walk_cancel_frontiers(
    run_id: str,
    *,
    tenant_id: str | None,
    limit: int,
    pages: CancelPageReader,
    mark_frontier: Callable[[list[str]], Awaitable[None]],
) -> tuple[list[list[str]], bool]:
    """Mark each frontier before scanning children, preserving root-inclusive admission."""
    levels, visited, frontier = [[run_id]], {run_id}, [run_id]
    truncated = False
    while frontier:
        # Wait for creators holding parent FOR SHARE before scanning committed children.
        await mark_frontier(frontier)
        if truncated:
            break
        following, truncated = await _scan_frontier(pages, frontier, tenant_id, visited, limit)
        if following:
            levels.append(following)
        frontier = following
    if truncated:
        _codes.log_code(
            logger,
            _codes.CASCADE_TRUNCATED,
            run_id=run_id,
            limit=limit,
            count=sum(len(level) for level in levels),
        )
    return levels, truncated or bool(pages.skipped_run_ids)


async def _scan_frontier(
    pages: CancelPageReader,
    frontier: list[str],
    tenant_id: str | None,
    visited: set[str],
    limit: int,
) -> tuple[list[str], bool]:
    following: list[str] = []
    after = None
    while True:
        page = await pages.read(frontier, after=after, limit=MAX_SMALL_PAGE, tenant_id=tenant_id)
        skipped = set(page.skipped_ids)
        for child in sorted((*page.run_ids, *page.skipped_ids)):
            if child in visited:
                continue
            if len(visited) >= limit:
                return following, True
            visited.add(child)
            _record_child(pages, child, skipped, following)
        if not page.has_more:
            return following, False
        after = page.after


def _record_child(
    pages: CancelPageReader, child: str, skipped: set[str], following: list[str]
) -> None:
    if child in skipped:
        if len(pages.skipped_run_ids) < _CANCEL_OUTCOME_LIMIT:
            pages.skipped_run_ids.append(child)
        _codes.log_code(logger, _codes.CASCADE_CHILD_SKIPPED, run_id=child)
    else:
        following.append(child)
