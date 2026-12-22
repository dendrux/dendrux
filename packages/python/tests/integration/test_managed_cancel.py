"""Managed root cancellation, interrupted propagation and Postgres contenders."""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from contextlib import AsyncExitStack
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial, wraps
from typing import TYPE_CHECKING, Any

import pytest
from sqlalchemy import text, update
from sqlalchemy.ext.asyncio import create_async_engine

import dendrux
from dendrux import Agent, sweep, tool
from dendrux.db.models import AgentRun, TokenUsage, ToolCallRecord
from dendrux.errors import ManagedChildControlError, RunCancelledError, RunControlError
from dendrux.runtime import _managed, _managed_cancel
from dendrux.runtime.persistence import PersistenceRecorder
from dendrux.runtime.state import claimed_store
from dendrux.runtime.stores._factory import store_for_engine
from dendrux.types import (
    Budget,
    LLMResponse,
    RunStatus,
    ToolCall,
    ToolResult,
    UsageStats,
    generate_ulid,
)
from tests._helpers.recovery_checkpoint import expire
from tests._helpers.scripted_provider import ScriptedLLM, tool_call
from tests.integration.test_managed_adoption import (
    child_agent,
    crash_before_adoption,
    fresh_root,
    rows,
    settle_all,
    terminal_history,
)
from tests.integration.test_managed_bind import bind_request, managed_parent
from tests.integration.test_managed_routing import ContextLLM, call, read_sheet

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

TENANT = "t1"


def controller(store: Any, **kwargs: Any) -> Agent:
    return Agent(
        name="lead",
        prompt="Lead.",
        provider=ContextLLM([]),
        state_store=store,
        strict_tenancy=False,
        **kwargs,
    )


def cancel_via(kind: str, store: Any, run_id: str) -> Any:
    """Cancel through an Agent or the standalone entry; both share one administrative service."""
    if kind == "agent":
        return controller(store).cancel_run(run_id)
    return dendrux.cancel_run(run_id, tenant_id=TENANT, state_store=store)


async def chain(store: Any) -> tuple[str, str, str]:
    root, call_id = await managed_parent(store)
    next_call = generate_ulid()
    first = bind_request(
        root,
        call_id,
        child_loop_state={
            "v": 1,
            "loop": "react",
            "phase": "dispatch",
            "pending": [
                {
                    "call_id": next_call,
                    "tool": "reviewer",
                    "phase": "dispatchable",
                    "order_index": 3,
                }
            ],
        },
    )
    await store.bind_managed_child(first)
    second = bind_request(first.child_run_id, next_call, root=root, path=("reviewer", "reviewer"))
    await store.bind_managed_child(second)
    await store.pause_run(second.child_run_id, status="paused", pause_data={})
    return root, first.child_run_id, second.child_run_id


@pytest.mark.parametrize("cascade", [None, False, True])
async def test_managed_root_always_cascades_only_explicit_edges(store: Any, cascade: Any) -> None:
    root, child, leaf = await chain(store)
    legacy = generate_ulid()
    await store.create_run(legacy, "legacy", parent_run_id=root, tenant_id=TENANT)
    foreign = generate_ulid()
    await store.create_run(foreign, "foreign", tenant_id="foreign")
    async with store._session_factory() as session:
        await session.execute(
            update(AgentRun).where(AgentRun.id == foreign).values(parent_run_id=root)
        )
        await session.commit()
    result = await controller(store).cancel_run(
        root, **({} if cascade is None else {"cascade": cascade})
    )
    assert result.status == RunStatus.CANCELLED
    assert [(await store.get_run(rid)).status for rid in (child, leaf)] == [
        "cancelled",
        "cancelled",
    ]
    assert (await store.get_run(legacy)).cancel_requested is (cascade is True)
    assert not (await store.get_run(foreign)).cancel_requested
    assert result.meta["cascade_count"] == (4 if cascade is True else 3)


@pytest.mark.parametrize("cascade", [False, True])
async def test_legacy_root_cancel_golden(store: Any, cascade: bool) -> None:
    root, child = generate_ulid(), generate_ulid()
    await store.create_run(root, "lead", tenant_id=TENANT)
    await store.create_run(child, "legacy", tenant_id=TENANT, parent_run_id=root)
    await controller(store).cancel_run(root, cascade=cascade)
    assert (await store.get_run(root)).cancel_requested
    assert (await store.get_run(child)).cancel_requested is cascade


async def test_repeat_terminal_cancel_finishes_truncated_walk(store: Any) -> None:
    root, child, leaf = await chain(store)
    first = await controller(
        store, budget=Budget(max_tokens=10000, max_subtree_nodes=2)
    ).cancel_run(root)
    assert first.meta["cascade_truncated"]
    assert (await store.get_run(root)).status == "cancelled"
    assert (await store.get_run(leaf)).status == "paused"
    again = await controller(store).cancel_run(root)
    assert not again.meta["cascade_truncated"]
    assert (await store.get_run(leaf)).status == "cancelled"
    assert {r["run_id"] for r in again.meta["cascade"]} == {root, child, leaf}


@pytest.mark.parametrize("scoped", [True, False], ids=["scoped", "legacy-forwarding"])
async def test_repeat_cancel_after_interrupted_mark(
    store: Any, monkeypatch: Any, scoped: bool
) -> None:
    class ForwardingStore:
        capabilities = None

        def __getattr__(self, method: str) -> Any:
            return getattr(store, method)

    if scoped:
        root, child, leaf = await chain(store)
        target, method = store, "mark_scoped_cancel_requested"
    else:
        root, child, leaf = generate_ulid(), generate_ulid(), generate_ulid()
        for run_id, parent in ((root, None), (child, root), (leaf, child)):
            await store.create_run(run_id, "legacy", parent_run_id=parent, tenant_id=TENANT)
            await store.finalize_run(run_id, status="paused")
        target, method = ForwardingStore(), "mark_cancel_requested"
    original = getattr(target, method)

    async def interrupted(ids: Any, *, tenant_id: str | None) -> None:
        await original(ids, tenant_id=tenant_id)
        raise OSError("interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(target, method, interrupted)
        with pytest.raises(OSError):
            await controller(target).cancel_run(root, cascade=not scoped)
    assert (await store.get_run(root)).cancel_requested
    assert not (await store.get_run(child)).cancel_requested
    await controller(target).cancel_run(root, cascade=not scoped)
    assert [(await store.get_run(r)).status for r in (root, child, leaf)] == ["cancelled"] * 3


@pytest.mark.parametrize("terminal", [False, True])
async def test_descendant_checkpoint_reads_persisted_root_stop(store: Any, terminal: bool) -> None:
    root, child, leaf = await chain(store)
    await store.request_cancel(root)
    if terminal:
        await store.finalize_run(root, status="cancelled")
    assert not (await store.get_run(leaf)).cancel_requested
    assert await _managed_cancel.cancellation_requested(store, leaf)
    assert await _managed_cancel.cancellation_requested(store, child)


async def test_marked_parent_refuses_bind_without_orphans(store: Any, engine: Any) -> None:
    root, call_id = await managed_parent(store)
    await store.mark_cancel_requested([root], tenant_id=TENANT)
    with pytest.raises(RunCancelledError):
        await store.bind_managed_child(bind_request(root, call_id))
    assert await rows(engine, ToolCallRecord) == []
    assert await rows(engine, AgentRun, AgentRun.parent_run_id == root) == []


async def test_cancelled_root_cannot_be_revived_by_adoption(
    store: Any, engine: Any, monkeypatch: Any
) -> None:
    root, child = await crash_before_adoption(store, engine, monkeypatch)
    await controller(store).cancel_run(root)
    agent, llm, child_llm = fresh_root(store)
    result = await agent.reclaim(root, tenant_id=TENANT)
    assert result.status == RunStatus.CANCELLED
    assert (await store.get_run(child)).status == "success"
    assert llm.calls == child_llm.calls == 0
    assert len(await rows(engine, TokenUsage, TokenUsage.agent_run_id == child)) == 1


async def paused_workflow(store: Any) -> tuple[Agent, str, str, Any]:
    leaf = child_agent(
        ContextLLM([call("read_sheet", {"sheet": "a"}, "s1"), LLMResponse(text="done")]),
        tools=[read_sheet],
    )
    root = Agent(
        name="lead",
        prompt="Lead.",
        provider=ContextLLM([call("reviewer", {"task": "go"}, "c1"), LLMResponse(text="done")]),
        subagents=[leaf],
        state_store=store,
    )
    result = await root.run("go", tenant_id=TENANT)
    return root, result.run_id, result.pending.origin_run_id, result.pending


async def test_direct_managed_child_cancel_stays_refused(store: Any) -> None:
    root, child, _ = await chain(store)
    before = await store.get_run(child)
    with pytest.raises(ManagedChildControlError) as info:
        await controller(store).cancel_run(child, cascade=True, tenant_id=TENANT)
    assert info.value.code == "managed_root_required"
    assert (await store.get_run(child)).status == before.status
    assert not (await store.get_run(root)).cancel_requested


async def test_root_entry_refuses_leaf_submit_after_interrupted_propagation(store: Any) -> None:
    agent, root, child, pending = await paused_workflow(store)
    await store.request_cancel(root)
    result = ToolResult(name="read_sheet", call_id=pending.tool_calls[0].id, payload='"ok"')
    with pytest.raises(RunCancelledError):
        await agent.submit_tool_results(
            root, [result], expected_pause_id=pending.pause_id, tenant_id=TENANT
        )
    assert (await store.get_run(child)).status == "waiting_client_tool"


@pytest.mark.parametrize("admission", ["tool", "provider", "started"])
async def test_effect_admission_stops_on_terminal_root(store: Any, admission: str) -> None:
    root, call_id = await managed_parent(store)
    tool_call = ToolCall(name="worker", params={"task": "t"}, id=generate_ulid())
    request = bind_request(
        root,
        call_id,
        child_loop_state={
            "v": 1,
            "loop": "react",
            "pending": [
                {
                    "call_id": tool_call.id,
                    "tool": "worker",
                    "target": "server",
                    "phase": "dispatchable",
                    "order_index": 3,
                }
            ],
        },
    )
    created = await store.bind_managed_child(request)
    owned = claimed_store(store, request.child_run_id, created.child_claim)
    recorder = PersistenceRecorder(owned, request.child_run_id, model="m")
    await store.finalize_run(root, status="cancelled")
    with pytest.raises(RunCancelledError):
        if admission == "provider":
            await recorder.on_llm_call_started(request.child_run_id, 1)
        elif admission == "started":
            await recorder.on_run_started(request.child_run_id)
        else:
            await recorder.on_tool_started(request.child_run_id, tool_call, 1)


async def test_intermediate_bind_stops_when_root_mark_committed(store: Any, engine: Any) -> None:
    root, call_id = await managed_parent(store)
    next_call = generate_ulid()
    request = bind_request(
        root,
        call_id,
        child_loop_state={
            "v": 1,
            "loop": "react",
            "pending": [{"call_id": next_call, "order_index": 3}],
        },
    )
    await store.bind_managed_child(request)
    await store.request_cancel(root)
    with pytest.raises(RunCancelledError):
        await store.bind_managed_child(
            bind_request(request.child_run_id, next_call, root=root, path=("reviewer", "reviewer"))
        )
    assert len(await rows(engine, AgentRun)) == 2
    assert len(await rows(engine, ToolCallRecord)) == 1


async def test_intermediate_adoption_does_not_resume_under_cancelled_root(store: Any) -> None:
    root, parent, leaf = await chain(store)
    await store.finalize_run(leaf, status="cancelled")
    await store.finalize_run(root, status="cancelled")
    wait = _managed._Waiting(
        child_agent(ContextLLM([])),
        parent,
        child_agent(ContextLLM([])),
        ("reviewer", "reviewer"),
        ToolCall(**(await store.get_pause_state(parent))["pending_tool_calls"][0]),
        leaf,
    )
    # The stop is checked before the report, so no report transform or claim occurs.
    claim = await _managed.claim_adoption(wait, store)
    assert claim is None
    assert (await store.get_run(parent)).status == "paused"


async def parallel_stores(engine: Any, stack: AsyncExitStack, count: int = 8) -> list[Any]:
    if engine.dialect.name != "postgresql":
        pytest.skip("independent pools and real row-lock races require Postgres")
    stores = []
    for _ in range(count):
        other = create_async_engine(engine.url, pool_size=1, max_overflow=0)
        stack.push_async_callback(other.dispose)
        async with other.connect() as conn:  # warm the one pooled connection before the race
            await conn.execute(text("SELECT 1"))
        stores.append(store_for_engine(other))
    return stores


async def together(*calls: Callable[[], Awaitable[Any]]) -> list[Any]:
    """Release every call through one barrier and join them all; return results or errors."""
    ready = asyncio.Event()

    async def gated(call: Callable[[], Awaitable[Any]]) -> Any:
        await ready.wait()
        return await call()

    tasks = [asyncio.create_task(gated(call)) for call in calls]
    await asyncio.sleep(0)  # every task is parked on the barrier
    ready.set()
    return await settle_all(*tasks)


async def settled_histories(engine: Any, *run_ids: str) -> list[Any]:
    return [await terminal_history(engine, run_id) for run_id in run_ids]


async def later_cancel_changes_nothing(engine: Any, store: Any, root: str, *run_ids: str) -> None:
    """A follow-up control attempt appends no event and revives no run."""
    before = await settled_histories(engine, root, *run_ids)
    statuses = [(await store.get_run(rid)).status for rid in (root, *run_ids)]
    await dendrux.cancel_run(root, tenant_id=TENANT, state_store=store)
    assert await settled_histories(engine, root, *run_ids) == before
    assert [(await store.get_run(rid)).status for rid in (root, *run_ids)] == statuses


@pytest.mark.parametrize("canceller", ["agent", "module"])
@pytest.mark.parametrize("round_", range(3))
async def test_pg_cancel_versus_eight_binders_has_no_orphans(
    store: Any, engine: Any, round_: int, canceller: str
) -> None:
    async with AsyncExitStack() as stack:
        *stores, cancel_store = await parallel_stores(engine, stack, count=9)
        root, call_id = await managed_parent(store)
        results = await together(
            *(partial(other.bind_managed_child, bind_request(root, call_id)) for other in stores),
            partial(cancel_via, canceller, cancel_store, root),
        )
    for result in results:
        assert not isinstance(result, BaseException) or isinstance(result, RunCancelledError), (
            result
        )
    created = [r for r in results if getattr(r, "outcome", None) == "created"]
    children = await rows(engine, AgentRun, AgentRun.parent_run_id == root)
    intents = await rows(engine, ToolCallRecord, ToolCallRecord.agent_run_id == root)
    assert len(created) == len(children) == len(intents) <= 1
    root_row = await store.get_run(root)
    assert root_row.cancel_requested or root_row.status == "cancelled"
    if children:
        assert intents[0].meta["managed"]["child_run_id"] == children[0].id
        assert children[0].cancel_requested


@pytest.mark.parametrize("canceller", ["agent", "module"])
@pytest.mark.parametrize("first", ["cancel", "bind"])
async def test_pg_cancel_and_bind_in_a_fixed_order(
    store: Any, engine: Any, first: str, canceller: str
) -> None:
    """Both orders, made explicit: a marked parent refuses the bind; a bound child is marked."""
    async with AsyncExitStack() as stack:
        binder, cancel_store = await parallel_stores(engine, stack, count=2)
        root, call_id = await managed_parent(store)
        if first == "cancel":
            await cancel_via(canceller, cancel_store, root)
            with pytest.raises(RunCancelledError):
                await binder.bind_managed_child(bind_request(root, call_id))
        else:
            bound = await binder.bind_managed_child(bind_request(root, call_id))
            assert bound.outcome == "created"
            await cancel_via(canceller, cancel_store, root)
    children = await rows(engine, AgentRun, AgentRun.parent_run_id == root)
    intents = await rows(engine, ToolCallRecord, ToolCallRecord.agent_run_id == root)
    assert len(children) == len(intents) == (0 if first == "cancel" else 1)
    root_row = await store.get_run(root)
    assert root_row.cancel_requested or root_row.status == "cancelled"
    if children:
        assert intents[0].meta["managed"]["child_run_id"] == children[0].id
        assert children[0].cancel_requested or children[0].status == "cancelled"


def submission_root(store: Any) -> Agent:
    return Agent(
        name="lead",
        prompt="Lead.",
        state_store=store,
        provider=ContextLLM([LLMResponse(text="done")]),
        subagents=[child_agent(ContextLLM([LLMResponse(text="done")]), tools=[read_sheet])],
    )


@pytest.mark.parametrize("canceller", ["agent", "module"])
@pytest.mark.parametrize("round_", range(3))
async def test_pg_cancel_versus_eight_leaf_submissions(
    store: Any, engine: Any, round_: int, canceller: str
) -> None:
    async with AsyncExitStack() as stack:
        *stores, cancel_store = await parallel_stores(engine, stack, count=9)
        _, root, child, pending = await paused_workflow(store)
        agents = [submission_root(other) for other in stores]
        result = ToolResult(name="read_sheet", call_id=pending.tool_calls[0].id, payload='"ok"')
        results = await together(
            *(
                partial(
                    a.submit_tool_results,
                    root,
                    [result],
                    tenant_id=TENANT,
                    expected_pause_id=pending.pause_id,
                )
                for a in agents
            ),
            partial(cancel_via, canceller, cancel_store, root),
        )
    for outcome in results:
        assert not isinstance(outcome, BaseException) or isinstance(outcome, RunControlError), (
            outcome
        )
    row = await store.get_run(child)
    assert row.claim_epoch in {0, 1}
    assert row.status in {"cancelled", "success"}
    assert (await store.get_run(root)).status in {"cancelled", "success"}
    assert len(await rows(engine, AgentRun)) == 2
    assert sum(a.subagents[0].provider.calls for a in agents) <= 1
    assert sum(a.provider.calls for a in agents) <= 1
    calls = [(a.provider.calls, a.subagents[0].provider.calls) for a in agents]
    await later_cancel_changes_nothing(engine, store, root, child)
    assert [(a.provider.calls, a.subagents[0].provider.calls) for a in agents] == calls


@pytest.mark.parametrize("canceller", ["agent", "module"])
@pytest.mark.parametrize("round_", range(3))
async def test_pg_cancel_versus_eight_reclaims(
    store: Any, engine: Any, round_: int, canceller: str
) -> None:
    from tests.integration.test_managed_recovery import _dead_child, lead, reviewer

    async with AsyncExitStack() as stack:
        *stores, cancel_store = await parallel_stores(engine, stack, count=9)
        root, child = await _dead_child(store, engine)
        await expire(store, engine, child.id)
        before = await store.get_run(child.id)
        agents = [
            lead(
                other,
                ContextLLM([LLMResponse(text="done")]),
                reviewer(ContextLLM([LLMResponse(text="done")])),
            )
            for other in stores
        ]
        results = await together(
            *(partial(a.reclaim, root, tenant_id=TENANT) for a in agents),
            partial(cancel_via, canceller, cancel_store, root),
        )
    for outcome in results:
        assert not isinstance(outcome, BaseException) or isinstance(outcome, RunControlError), (
            outcome
        )
    row = await store.get_run(child.id)
    assert row.claim_epoch - before.claim_epoch <= 1
    assert row.reclaim_attempts <= 1
    assert row.status in {"cancelled", "success"} or (
        row.status == "running" and row.cancel_requested
    )
    assert (await store.get_run(root)).status in {"cancelled", "success"}
    assert len(await rows(engine, AgentRun)) == 2
    assert sum(a.subagents[0].provider.calls for a in agents) <= 1
    assert sum(a.provider.calls for a in agents) <= 1
    calls = [(a.provider.calls, a.subagents[0].provider.calls) for a in agents]
    await later_cancel_changes_nothing(engine, store, root, child.id)
    assert [(a.provider.calls, a.subagents[0].provider.calls) for a in agents] == calls


@pytest.mark.parametrize("canceller", ["agent", "module"])
@pytest.mark.parametrize("round_", range(3))
async def test_pg_cancel_versus_eight_adoptions(
    store: Any, engine: Any, monkeypatch: Any, round_: int, canceller: str
) -> None:
    from dendrux.db.models import ReactTrace, RunEvent

    async with AsyncExitStack() as stack:
        *stores, cancel_store = await parallel_stores(engine, stack, count=9)
        root, child = await crash_before_adoption(store, engine, monkeypatch)
        agents = [fresh_root(other, LLMResponse(text="done"))[0] for other in stores]
        results = await together(
            *(partial(a.reclaim, root, tenant_id=TENANT) for a in agents),
            partial(cancel_via, canceller, cancel_store, root),
        )
    for outcome in results:
        assert not isinstance(outcome, BaseException) or isinstance(outcome, RunControlError), (
            outcome
        )
    row = await store.get_run(root)
    assert row.status in {"cancelled", "success"}
    assert row.claim_epoch in {1, 2}
    traces = await rows(
        engine, ReactTrace, ReactTrace.agent_run_id == root, ReactTrace.role == "tool"
    )
    events = await rows(
        engine, RunEvent, RunEvent.agent_run_id == root, RunEvent.event_type == "tool.completed"
    )
    assert len(traces) == len(events) <= 1
    assert len(await rows(engine, AgentRun)) == 2
    assert len(await rows(engine, TokenUsage, TokenUsage.agent_run_id == child)) == 1
    assert sum(a.provider.calls for a in agents) <= 1
    assert sum(a.subagents[0].provider.calls for a in agents) == 0
    calls = [(a.provider.calls, a.subagents[0].provider.calls) for a in agents]
    await later_cancel_changes_nothing(engine, store, root, child)
    assert [(a.provider.calls, a.subagents[0].provider.calls) for a in agents] == calls


async def run_events(engine: Any, run_id: str) -> list[Any]:
    from dendrux.db.models import RunEvent

    events = await rows(engine, RunEvent, RunEvent.agent_run_id == run_id)
    return sorted(events, key=lambda event: event.sequence_index)


@tool()
async def noop() -> str:
    """Return at once."""
    return "ok"


@pytest.mark.parametrize(("gate_at", "expected"), [(0, "cancelled"), (1, "success")])
async def test_pg_module_cancels_versus_live_running_owner(
    store: Any, engine: Any, gate_at: int, expected: str
) -> None:
    """Checkpoint orders, made explicit: cancels finish while the owner waits in a model call."""
    async with AsyncExitStack() as stack:
        owner_store, *stores = await parallel_stores(engine, stack, count=5)
        llm = ScriptedLLM([tool_call("noop", pid="n1"), LLMResponse(text="done")], gate_at=gate_at)
        owner = Agent(name="owner", prompt="p", provider=llm, tools=[noop], state_store=owner_store)
        task = asyncio.create_task(owner.run("go", tenant_id=TENANT))
        cancels: list[asyncio.Task[Any]] = []
        try:
            await asyncio.wait_for(llm.entered.wait(), 10)
            run_id = (await store.list_runs())[0].id
            before = await store.get_run(run_id)
            cancels = [
                asyncio.create_task(dendrux.cancel_run(run_id, tenant_id=TENANT, state_store=s))
                for s in stores
            ]
            results = await asyncio.gather(*cancels)
            during = await store.get_run(run_id)
        finally:
            # Join every task on every path before the engines are disposed.
            llm.gate.set()
            *_, outcome = await settle_all(*cancels, task)
    assert {(r.status, r.meta["cancel_requested"]) for r in results} == {(RunStatus.RUNNING, True)}
    assert (during.status, during.claim_epoch) == ("running", before.claim_epoch)
    if isinstance(outcome, BaseException):
        raise outcome  # the owner's own failure, after every task was joined
    assert outcome.status.value == expected
    final = await store.get_run(run_id)
    assert (final.status, final.claim_epoch) == (expected, before.claim_epoch)
    events = [e.event_type for e in await run_events(engine, run_id)]
    terminal = [e for e in events if e in {"run.cancelled", "run.completed"}]
    assert terminal == [f"run.{'completed' if expected == 'success' else 'cancelled'}"]
    assert events[-1] == terminal[0]
    again = await dendrux.cancel_run(run_id, tenant_id=TENANT, state_store=store)
    assert again.status.value == expected
    assert [e.event_type for e in await run_events(engine, run_id)] == events


# Canceller start relative to the owner's release, in ms (negative: owner released later).
# Two anchors make each order certain even on a slow machine: "before" finishes every cancel
# before the owner is released; "after" cancels only once the owner has finished.
RACE_OFFSETS_MS: tuple[float | str, ...] = (
    "before",
    *(-6, -3, -2, -1, -0.5, 0, 0, 0, 0.5, 1, 2, 3, 4, 6, 9, 14, 20, 30, 45, 70, 100),
    "after",
)


_GATED_CALL: ContextVar[str | None] = ContextVar("gated_call", default=None)

# Backends blocking the opposing writers, following each blocker's own blockers.
_BLOCKED_BY_FIRST = text(
    "WITH RECURSIVE chain(pid) AS ("
    " SELECT unnest(pg_blocking_pids(o.pid)) FROM unnest(CAST(:opposing AS integer[])) AS o(pid)"
    " UNION SELECT unnest(pg_blocking_pids(chain.pid)) FROM chain"
    ") SELECT count(*) FROM chain WHERE pid = CAST(:first AS integer)"
)


@dataclass
class OrderGate:
    """Make one racing iteration's write order certain, with real row-lock contention.

    The first writer executes its UPDATE (taking the run's row lock) and then holds its
    commit until Postgres reports that exact backend in ``pg_blocking_pids`` of the
    designated opposing writer, directly or through a writer queued ahead of it on the
    same row (Postgres reports the queue head, not the lock holder); only then does it
    commit. ``cancel_first``: a canceller's
    ``mark_scoped_cancel_requested`` is first and the owner's finalize must be blocked by it.
    ``finalize_first``: the owner's finalize is first and a canceller's write must be
    blocked by it. Each store has one pooled connection, so its backend PID identifies
    its writer. Waits elsewhere in the database never count. If the opposing writer is
    not blocked by the first while it is uncommitted (for example, writes serialized in
    the client), ``contended`` stays False and the iteration fails.
    """

    observer: Any
    mode: str | None = None
    delay: float = 0.0
    owner_pids: tuple[int, ...] = ()
    cancel_pids: tuple[int, ...] = ()
    holding: asyncio.Event = field(default_factory=asyncio.Event)
    contended: bool = False

    def reset(self, mode: str | None) -> None:
        self.mode, self.holding, self.contended = mode, asyncio.Event(), False

    def first_writer(self, call: str | None) -> bool:
        return (self.mode == "cancel_first" and call == "mark_scoped_cancel_requested") or (
            self.mode == "finalize_first" and call == "finalize_with_event"
        )

    async def before_write(self, *, owner: bool) -> None:
        """The second writer starts its statement only once the first holds the row lock."""
        second = (self.mode == "cancel_first" and owner) or (
            self.mode == "finalize_first" and not owner
        )
        if second:
            await asyncio.wait_for(self.holding.wait(), 10)
        await asyncio.sleep(self.delay)  # an injected slow database, for the speed proof

    async def hold_commit(self, session: Any) -> None:
        """Inside the first writer's transaction: wait until it blocks the opposing writer."""
        first = int(await session.scalar(text("SELECT pg_backend_pid()")))
        opposing = list(self.owner_pids if self.mode == "cancel_first" else self.cancel_pids)
        self.holding.set()
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            async with self.observer.connect() as conn:
                blocked = await conn.scalar(
                    _BLOCKED_BY_FIRST, {"opposing": opposing, "first": first}
                )
            if blocked:
                self.contended = True
                return
            await asyncio.sleep(0.005)


async def backend_pid(store: Any) -> int:
    """The backend of a store's single pooled connection (``parallel_stores``)."""
    async with store._engine.connect() as conn:
        return int(await conn.scalar(text("SELECT pg_backend_pid()")))


def gated_write(method: Any, gate: OrderGate, *, owner: bool) -> Any:
    """Run a store write under the gate (signature kept for capability checks)."""

    @wraps(method)
    async def call(*args: Any, **kwargs: Any) -> Any:
        token = _GATED_CALL.set(method.__name__)
        try:
            await gate.before_write(owner=owner)
            return await method(*args, **kwargs)
        finally:
            _GATED_CALL.reset(token)

    return call


def gated_commit(write_tx: Any, gate: OrderGate) -> Any:
    """Hold the first writer's commit (its row lock is held) until contention is seen."""

    @wraps(write_tx)
    async def call(session: Any, *args: Any, **kwargs: Any) -> Any:
        if gate.first_writer(_GATED_CALL.get()):
            await gate.hold_commit(session)
        return await write_tx(session, *args, **kwargs)

    return call


@pytest.mark.parametrize("delay_ms", [0, 50])
@pytest.mark.parametrize("script", ["final", "tool_then_final"])
async def test_pg_module_cancels_race_owner_finalization(
    store: Any, engine: Any, monkeypatch: Any, script: str, delay_ms: int
) -> None:
    """Owner and cancellers are released together, so cancel writes race the owner's finalize.

    Either the request lands first (the owner then completes, or stops at a checkpoint) or the
    owner's finalize wins (the canceller finds a terminal row). Each racing (timed-offset)
    iteration is gated to one order, alternating, with the second writer's statement
    observed waiting on the first writer's uncommitted row lock (see ``OrderGate``): so both
    orders occur with real database contention on any machine (``delay_ms`` slows every
    gated write to prove it). The sequential anchors are checked on their own and never
    count. No iteration may revive the run, change its epoch or write a second terminal
    event.
    """
    racing: Counter[str] = Counter()
    contended = 0
    async with AsyncExitStack() as stack:
        owner_store, *cancel_stores = await parallel_stores(engine, stack, count=3)
        gate = OrderGate(
            observer=engine,
            delay=delay_ms / 1000,
            owner_pids=(await backend_pid(owner_store),),
            cancel_pids=tuple([await backend_pid(other) for other in cancel_stores]),
        )
        monkeypatch.setattr(
            owner_store,
            "finalize_with_event",
            gated_write(owner_store.finalize_with_event, gate, owner=True),
        )
        for target in (owner_store, *cancel_stores):
            monkeypatch.setattr(target, "_write_tx", gated_commit(target._write_tx, gate))
        for other in cancel_stores:
            monkeypatch.setattr(
                other,
                "mark_scoped_cancel_requested",
                gated_write(other.mark_scoped_cancel_requested, gate, owner=False),
            )
        racing_index = 0
        for offset in RACE_OFFSETS_MS:
            mode = None
            if not isinstance(offset, str):
                mode = ("cancel_first", "finalize_first")[racing_index % 2]
                racing_index += 1
            gate.reset(mode)
            order = await race_once(store, engine, owner_store, cancel_stores, offset, script)
            if mode is None:
                expected = "cancel_first" if offset == "before" else "finalize_first"
                assert order.startswith(expected), (offset, order)
                continue
            assert order.startswith(mode), (offset, mode, order)
            assert gate.contended, f"no row-lock contention: {offset=} {mode=} {order=}"
            racing[order] += 1
            contended += 1
    print(
        f"\nRACE {script} delay={delay_ms}ms: racing_orders={dict(racing)} "
        f"row_lock_contention={contended}"
    )
    assert contended > 0, f"no racing iteration contended on the row lock: {dict(racing)}"
    assert both_orders(racing), f"racing iterations missed an order: {dict(racing)}"


def both_orders(orders: Counter[str]) -> bool:
    return {key.split(":")[0] for key in orders} == {"cancel_first", "finalize_first"}


async def owner_entered(llm: Any, run_task: asyncio.Task[Any], timeout: float = 30) -> None:
    """Wait for the owner's gated model call; if it never comes, say what the owner did."""
    entered = asyncio.create_task(llm.entered.wait())
    done, _ = await asyncio.wait(
        {entered, run_task}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
    )
    if entered not in done:
        entered.cancel()
        detail = run_task.exception() if run_task.done() else "still starting"
        raise AssertionError(f"owner never reached its model call: {detail!r}")


async def race_once(
    store: Any,
    engine: Any,
    owner_store: Any,
    cancel_stores: list[Any],
    offset: float | str,
    script: str,
) -> str:
    responses = [LLMResponse(text="done")]
    if script == "tool_then_final":
        responses.insert(0, tool_call("noop", pid="n1"))
    llm = ContextLLM(responses)
    llm.gate_at = 0  # hold the owner in its first model call; both start from there
    owner = Agent(name="owner", prompt="p", provider=llm, tools=[noop], state_store=owner_store)
    start = asyncio.Event()
    run_task = asyncio.create_task(owner.run("go", tenant_id=TENANT))
    tasks: list[asyncio.Task[Any]] = []
    try:
        await owner_entered(llm, run_task)
        run_id = llm.served[-1]
        epoch = (await store.get_run(run_id)).claim_epoch

        async def release(cancels: list[asyncio.Task[Any]]) -> None:
            await start.wait()
            if offset == "before":
                await asyncio.wait(cancels)
            elif isinstance(offset, float | int) and offset < 0:
                await asyncio.sleep(-offset / 1000)
            llm.gate.set()

        async def cancel(other: Any) -> Any:
            await start.wait()
            if offset == "after":
                await asyncio.wait([run_task])
            elif isinstance(offset, float | int) and offset > 0:
                await asyncio.sleep(offset / 1000)
            return await dendrux.cancel_run(run_id, tenant_id=TENANT, state_store=other)

        tasks = [asyncio.create_task(cancel(other)) for other in cancel_stores]
        tasks.append(asyncio.create_task(release(list(tasks))))
        start.set()
        results = await asyncio.gather(*tasks[:-1])
    finally:
        llm.gate.set()
        *_, outcome = await settle_all(*tasks, run_task)
    if isinstance(outcome, BaseException):
        raise outcome  # the owner's own failure, after every task was joined
    outcomes = {item["outcome"] for r in results for item in r.meta["cascade"]}
    assert outcomes <= {"terminal", "cancel_requested"}, outcomes
    final = await store.get_run(run_id)
    assert final.status == outcome.status.value
    assert final.status in {"success", "cancelled"}
    assert final.claim_epoch == epoch
    history = await terminal_history(engine, run_id)
    again = await dendrux.cancel_run(run_id, tenant_id=TENANT, state_store=store)
    assert again.status.value == final.status
    assert await terminal_history(engine, run_id) == history
    # The request landed first if the owner stopped on it, or a canceller saw it RUNNING.
    landed = final.status == "cancelled" or "cancel_requested" in outcomes
    order = "cancel_first" if landed else "finalize_first"
    return f"{order}:{final.status}"


@pytest.mark.parametrize("callers", ["module", "mixed"])
@pytest.mark.parametrize("round_", range(3))
async def test_pg_concurrent_cancels_settle_each_run_once(
    store: Any, engine: Any, callers: str, round_: int
) -> None:
    """Eight parallel cancellers: one CAS winner per run and one ordered run.cancelled event."""
    async with AsyncExitStack() as stack:
        stores = await parallel_stores(engine, stack)
        _, root, child, _ = await paused_workflow(store)
        kinds = ["module"] * 8 if callers == "module" else ["agent", "module"] * 4
        ready = asyncio.Event()

        async def cancel(kind: str, other: Any) -> Any:
            await ready.wait()
            return await cancel_via(kind, other, root)

        tasks = [asyncio.create_task(cancel(k, o)) for k, o in zip(kinds, stores, strict=True)]
        ready.set()
        results = await asyncio.gather(*tasks)
    assert {r.status for r in results} == {RunStatus.CANCELLED}
    for run_id in (root, child):
        winners = [
            item
            for r in results
            for item in r.meta["cascade"]
            if item == {"run_id": run_id, "outcome": "cancelled"}
        ]
        assert len(winners) == 1, (run_id, [r.meta["cascade"] for r in results])
        assert (await store.get_run(run_id)).status == "cancelled"
        events = await run_events(engine, run_id)
        cancelled = [e for e in events if e.event_type == "run.cancelled"]
        assert len(cancelled) == 1
        assert events[-1] is cancelled[0]
        # The leaf paused through run.paused; the root's managed wait is a bind, not an event.
        if run_id == child:
            assert any(e.event_type == "run.paused" for e in events[:-1])


async def stale(engine: Any, run_id: str) -> None:
    async with engine.begin() as conn:
        await conn.execute(
            update(AgentRun)
            .where(AgentRun.id == run_id)
            .values(last_progress_at=datetime.now(UTC) - timedelta(minutes=10))
        )


@pytest.mark.parametrize("canceller", ["agent", "module"])
@pytest.mark.parametrize("shape", ["legacy", "managed"])
async def test_pg_flagged_dead_owner_is_settled_cancelled_by_sweep(
    store: Any, engine: Any, canceller: str, shape: str
) -> None:
    """A RUNNING owner died after the request; concurrent sweeps settle it CANCELLED once."""
    from tests.integration.test_managed_recovery import _dead_child

    async with AsyncExitStack() as stack:
        stores = await parallel_stores(engine, stack, count=4)
        if shape == "managed":
            root, dead = await _dead_child(store, engine)
            target = dead.id
        else:
            root = target = generate_ulid()
            await store.create_run(root, "dead", tenant_id=TENANT)
        await cancel_via(canceller, store, root)
        flagged = await store.get_run(target)
        assert (flagged.status, flagged.cancel_requested) == ("running", True)
        await stale(engine, target)
        results = await asyncio.gather(
            *(sweep(state_store=s, stale_running=timedelta(minutes=1)) for s in stores)
        )
    settled = [r for result in results for r in result.stale_running if r.run_id == target]
    assert len(settled) == 1, results
    assert all(r.run_id != target for result in results for r in result.reclaimable)
    final = await store.get_run(target)
    assert final.status == "cancelled"
    assert final.claim_epoch > flagged.claim_epoch
    events = await run_events(engine, target)
    assert [e.event_type for e in events].count("run.cancelled") == 1
    assert events[-1].event_type == "run.cancelled"
    assert (await store.get_run(root)).status == "cancelled"


@pytest.mark.parametrize("entry", ["run", "stream", "resume", "resume_stream"])
async def test_cancelled_root_stops_child_before_tool_admission(
    store: Any, engine: Any, entry: str
) -> None:
    from dendrux import tool

    effects = []

    @tool()
    async def effect() -> str:
        """Record an effect."""
        effects.append("effect")
        return "ok"

    async def cancel_root(index: int, child_id: str) -> None:
        if entry in {"resume", "resume_stream"} and index == 0:
            return
        state = await store.get_loop_state(child_id)
        root_id = state["managed"]["root_run_id"]
        await controller(store, budget=Budget(max_tokens=10000, max_subtree_nodes=1)).cancel_run(
            root_id
        )

    responses = [call("effect", {}, "e1")]
    if entry in {"resume", "resume_stream"}:
        responses.insert(0, call("read_sheet", {"sheet": "a"}, "s1"))
    for response in responses:
        response.usage = UsageStats(input_tokens=10, output_tokens=1, total_tokens=11)
    child_llm = ContextLLM(responses, on_call=cancel_root)
    child = child_agent(child_llm, tools=[effect, read_sheet])
    root = Agent(
        name="lead",
        prompt="Lead.",
        state_store=store,
        subagents=[child],
        provider=ContextLLM([call("reviewer", {"task": "go"}, "c1")]),
    )
    if entry == "stream":
        stream = root.stream("go", tenant_id=TENANT)
        async with stream:
            events = [event async for event in stream]
        result = stream.result
        assert events[-1].type.value == "run_cancelled"
    elif entry in {"resume", "resume_stream"}:
        paused = await root.run("go", tenant_id=TENANT)
        report = ToolResult(
            name="read_sheet", call_id=paused.pending.tool_calls[0].id, payload='"ok"'
        )
        if entry == "resume":
            result = await root.resume(
                paused.run_id,
                tool_results=[report],
                expected_pause_id=paused.pause_id,
                tenant_id=TENANT,
            )
        else:
            stream = root.resume_stream(
                paused.run_id,
                tool_results=[report],
                expected_pause_id=paused.pause_id,
                tenant_id=TENANT,
            )
            async with stream:
                events = [event async for event in stream]
            result = stream.result
            assert events[-1].type.value == "run_cancelled"
    else:
        result = await root.run("go", tenant_id=TENANT)
    assert result.status == RunStatus.CANCELLED
    assert effects == []
    children = await rows(engine, AgentRun, AgentRun.parent_run_id == result.run_id)
    assert len(children) == 1 and children[0].status == "cancelled"
    assert children[0].total_input_tokens > 0
    intents = await rows(
        engine,
        ToolCallRecord,
        ToolCallRecord.agent_run_id == children[0].id,
        ToolCallRecord.tool_name == "effect",
    )
    assert intents == []


async def test_managed_store_without_cancel_projection_refuses_before_creation(
    store: Any, engine: Any, monkeypatch: Any
) -> None:
    from dendrux.errors import StoreCapabilityError
    from dendrux.runtime._capabilities import _CACHE

    monkeypatch.setattr(store, "get_managed_cancel_children_page", None)
    _CACHE.pop(id(store), None)
    with pytest.raises(StoreCapabilityError):
        await submission_root(store).run("go", tenant_id=TENANT)
    assert await rows(engine, AgentRun) == []


async def test_filtered_full_page_does_not_hide_a_later_managed_child(
    store: Any, engine: Any
) -> None:
    root, call_id = await managed_parent(store)
    bound = await store.bind_managed_child(bind_request(root, call_id))
    async with engine.begin() as conn:
        await conn.execute(
            AgentRun.__table__.insert(),
            [
                {
                    "id": f"{i:026d}",
                    "agent_name": "legacy",
                    "tenant_id": TENANT,
                    "parent_run_id": root,
                }
                for i in range(501)
            ],
        )
    result = await controller(store).cancel_run(root)
    assert result.meta["cascade_count"] == 2
    assert (await store.get_run(bound.child_run_id)).cancel_requested
    legacy = await rows(engine, AgentRun, AgentRun.agent_name == "legacy")
    assert len(legacy) == 501 and not any(r.cancel_requested for r in legacy)


async def test_already_admitted_effect_finishes_and_provider_checkpoint_stops(
    store: Any, engine: Any
) -> None:
    from dendrux import tool
    from dendrux.runtime.context import get_delegation_context

    effects = []

    @tool()
    async def effect() -> str:
        """Complete an already admitted operation."""
        state = await store.get_loop_state(get_delegation_context().run_id)
        await controller(store, budget=Budget(max_tokens=10000, max_subtree_nodes=1)).cancel_run(
            state["managed"]["root_run_id"]
        )
        effects.append("completed")
        return "ok"

    response = call("effect", {}, "e1")
    response.usage = UsageStats(input_tokens=10, output_tokens=1, total_tokens=11)
    llm = ContextLLM([response, LLMResponse(text="never")])
    root = Agent(
        name="lead",
        prompt="Lead.",
        state_store=store,
        subagents=[child_agent(llm, tools=[effect])],
        provider=ContextLLM([call("reviewer", {"task": "go"}, "c1")]),
    )
    result = await root.run("go", tenant_id=TENANT)
    assert result.status == RunStatus.CANCELLED
    assert effects == ["completed"] and llm.calls == 1
    children = await rows(engine, AgentRun, AgentRun.parent_run_id == result.run_id)
    assert len(children) == 1 and children[0].status == "cancelled"
    assert children[0].total_input_tokens == 10
    intents = await rows(engine, ToolCallRecord, ToolCallRecord.agent_run_id == children[0].id)
    assert len(intents) == 1 and intents[0].outcome == "completed"
    assert len(await rows(engine, TokenUsage, TokenUsage.agent_run_id == children[0].id)) == 1


@pytest.mark.parametrize("read", ["root", "children", "combined_control"])
async def test_cancel_projection_database_errors_are_safe(
    store: Any, engine: Any, read: str, caplog: Any
) -> None:
    from sqlalchemy import event
    from sqlalchemy.exc import OperationalError

    from dendrux.errors import PersistenceError

    root, _, leaf = await chain(store)
    sentinel = "SENTINEL-database-vendor-cancel"

    def fail(conn, cursor, statement, parameters, context, executemany):
        raise OperationalError("query", {}, RuntimeError(sentinel))

    event.listen(engine.sync_engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(PersistenceError) as info:
            if read == "root":
                await store.is_managed_root_stopped(leaf)
            elif read == "combined_control":
                await store.get_managed_run_control(leaf)
            else:
                await store.get_managed_cancel_children_page(
                    [root], after=None, limit=500, tenant_id=TENANT
                )
        assert sentinel not in str(info.value)
        assert sentinel not in caplog.text
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", fail)


async def test_marked_root_reclaim_refuses_before_descendant_claim(store: Any, engine: Any) -> None:
    from tests.integration.test_managed_recovery import _dead_child, lead, reviewer

    root, child = await _dead_child(store, engine)
    await expire(store, engine, child.id)
    before = await store.get_run(child.id)
    await store.request_cancel(root)
    agent = lead(
        store,
        ContextLLM([LLMResponse(text="done")]),
        reviewer(ContextLLM([LLMResponse(text="done")])),
    )
    with pytest.raises(RunCancelledError):
        await agent.reclaim(root, tenant_id=TENANT)
    after = await store.get_run(child.id)
    assert after.claim_epoch == before.claim_epoch
    assert after.reclaim_attempts == before.reclaim_attempts


async def test_root_checkpoint_result_keeps_completed_usage(store: Any, engine: Any) -> None:
    from dendrux import tool

    effects = []

    @tool()
    async def effect() -> str:
        """Record an effect."""
        effects.append("effect")
        return "ok"

    async def cancel(index: int, run_id: str) -> None:
        await store.request_cancel(run_id)

    response = call("effect", {}, "e1")
    response.usage = UsageStats(input_tokens=10, output_tokens=1, total_tokens=11)
    root = Agent(
        name="lead",
        prompt="Lead.",
        state_store=store,
        tools=[effect],
        provider=ContextLLM([response], on_call=cancel),
        subagents=[child_agent(ContextLLM([]))],
    )
    result = await root.run("go", tenant_id=TENANT)
    assert result.status == RunStatus.CANCELLED
    assert effects == []
    assert "pause_state" not in result.meta
    assert result.usage.input_tokens == 10
    assert (await store.get_run(result.run_id)).total_input_tokens == 10


async def test_format_one_cancel_never_reads_a_checkpoint(
    store: Any, engine: Any, monkeypatch: Any
) -> None:
    from tests._fixtures.storage import pin_storage_format

    await pin_storage_format(engine, 1)
    root = generate_ulid()
    await store.create_run(root, "lead", tenant_id=TENANT)
    await store.pause_run(root, status="paused", pause_data={})

    async def unsupported(run_id: str) -> Any:
        raise NotImplementedError("format one has no checkpoint reader")

    monkeypatch.setattr(store, "get_loop_state", unsupported)
    result = await controller(store).cancel_run(root)
    assert result.status == RunStatus.CANCELLED


@pytest.mark.parametrize("read", ["root", "combined_control"])
async def test_pg_root_stop_reads_at_most_one_root_row(store: Any, engine: Any, read: str) -> None:
    import json

    from sqlalchemy import event

    if engine.dialect.name != "postgresql":
        pytest.skip("actual Postgres root probe work")
    async with engine.begin() as conn:
        await conn.execute(
            AgentRun.__table__.insert(),
            [
                {
                    "id": generate_ulid(),
                    "agent_name": "history",
                    "tenant_id": TENANT,
                    "status": "success",
                }
                for _ in range(10000)
            ],
        )
    root, call_id = await managed_parent(store)
    bound = await store.bind_managed_child(bind_request(root, call_id))
    await store.finalize_run(root, status="cancelled")
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append((statement, parameters))

    event.listen(engine.sync_engine, "before_cursor_execute", capture)
    try:
        if read == "root":
            assert await store.is_managed_root_stopped(bound.child_run_id)
        else:
            assert (await store.get_managed_run_control(bound.child_run_id)).cancel_requested
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture)
    assert len(statements) == 1
    sql, parameters = statements[0]
    async with engine.connect() as conn:
        plan = (
            await conn.exec_driver_sql("EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + sql, parameters)
        ).scalar_one()
    if isinstance(plan, str):
        plan = json.loads(plan)
    pending = [plan[0]["Plan"]]
    probes = []
    while pending:
        node = pending.pop()
        if node.get("Alias") == "managed_root":
            probes.append(node)
        pending.extend(node.get("Plans", []))
    assert len(probes) == 1
    assert probes[0]["Actual Rows"] + probes[0].get("Rows Removed by Filter", 0) <= 1, probes[0]


@pytest.mark.parametrize("admission", ["provider", "tool"])
async def test_fix1_managed_admission_has_one_control_select(
    store: Any, engine: Any, monkeypatch: Any, admission: str
) -> None:
    from unittest.mock import AsyncMock

    from sqlalchemy import event

    root, call_id = await managed_parent(store)
    bound = await store.bind_managed_child(bind_request(root, call_id))
    owned = claimed_store(store, bound.child_run_id, bound.child_claim)
    recorder = PersistenceRecorder(owned, bound.child_run_id)
    monkeypatch.setattr(recorder, "_write_tool_intent", AsyncMock())
    statements = []

    def capture(conn, cursor, statement, parameters, context, executemany):
        if statement.lstrip().upper().startswith("SELECT"):
            statements.append(statement)

    event.listen(engine.sync_engine, "before_cursor_execute", capture)
    try:
        for _ in range(3):
            if admission == "provider":
                await recorder.on_llm_call_started(bound.child_run_id, 1)
            else:
                await recorder.on_tool_started(
                    bound.child_run_id, ToolCall(name="work", id="w1"), 1
                )
    finally:
        event.remove(engine.sync_engine, "before_cursor_execute", capture)
    assert len(statements) == 3, statements


@pytest.mark.parametrize("changed", ["epoch", "status"])
@pytest.mark.parametrize("admission", ["started", "provider", "tool"])
async def test_fix1_combined_control_keeps_claim_fencing(
    store: Any, engine: Any, changed: str, admission: str
) -> None:
    from dendrux.errors import RunFencedError

    root, call_id = await managed_parent(store)
    bound = await store.bind_managed_child(bind_request(root, call_id))
    recorder = PersistenceRecorder(
        claimed_store(store, bound.child_run_id, bound.child_claim), bound.child_run_id
    )
    async with engine.begin() as conn:
        await conn.execute(
            update(AgentRun)
            .where(AgentRun.id == bound.child_run_id)
            .values(**({"claim_epoch": 1} if changed == "epoch" else {"status": "paused"}))
        )
    with pytest.raises(RunFencedError):
        if admission == "started":
            await recorder.on_run_started(bound.child_run_id)
        elif admission == "provider":
            await recorder.on_llm_call_started(bound.child_run_id, 1)
        else:
            await recorder.on_tool_started(bound.child_run_id, ToolCall(name="work", id="w1"), 1)


@pytest.mark.parametrize("stop_at", ["after_bind", "after_provider"])
async def test_fix1_cancel_closes_only_a_started_notifier(
    store: Any, monkeypatch: Any, stop_at: str
) -> None:
    from collections import Counter

    from dendrux import tool
    from dendrux.loops.base import BaseNotifier

    starts, finishes = Counter(), Counter()

    class Observer(BaseNotifier):
        async def on_run_started(self, run_id: str, **kwargs: Any) -> None:
            starts[run_id] += 1

        async def on_run_finished(self, run_id: str, result: Any) -> None:
            finishes[run_id] += 1

    @tool()
    async def effect() -> str:
        """Perform an operation."""
        raise RuntimeError("effect must not run")

    async def cancel(root_id: str) -> None:
        await controller(store, budget=Budget(max_tokens=10000, max_subtree_nodes=1)).cancel_run(
            root_id
        )

    bound_ids = []
    original = store.bind_managed_child

    async def bind(request: Any) -> Any:
        result = await original(request)
        bound_ids.append(result.child_run_id)
        if stop_at == "after_bind":
            await cancel(request.root_run_id)
        return result

    async def provider_cancel(index: int, run_id: str) -> None:
        if stop_at == "after_provider":
            await cancel((await store.get_loop_state(run_id))["managed"]["root_run_id"])

    monkeypatch.setattr(store, "bind_managed_child", bind)
    child = child_agent(
        ContextLLM([call("effect", {}, "e1")], on_call=provider_cancel), tools=[effect]
    )
    root = Agent(
        name="lead",
        prompt="Lead.",
        state_store=store,
        subagents=[child],
        provider=ContextLLM([call("reviewer", {"task": "go"}, "c1")]),
    )
    result = await root.run("go", tenant_id=TENANT, notifier=Observer())
    assert result.status == RunStatus.CANCELLED
    assert len(bound_ids) == 1
    child_id = bound_ids[0]
    expected = 0 if stop_at == "after_bind" else 1
    assert starts[child_id] == expected
    assert finishes[child_id] == expected


@pytest.mark.parametrize("recorder_started", [False, True])
@pytest.mark.parametrize("notifier_started", [False, True])
async def test_fix1_resume_stop_closes_started_sinks(
    store: Any, recorder_started: bool, notifier_started: bool
) -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from dendrux.runtime._managed_cancel import ManagedRootStoppedError
    from dendrux.runtime.runner import _stopped_resume_result
    from dendrux.runtime.state import ClaimResult

    root, _ = await managed_parent(store)
    state = await store.get_loop_state(root)
    owned = claimed_store(store, root, ClaimResult(0, 2, state, None))
    recorder = SimpleNamespace(_loop_source=None, _loop_state=state, on_run_finished=AsyncMock())
    notifier = SimpleNamespace(on_run_finished=AsyncMock())
    ctx = SimpleNamespace(
        recorder=recorder,
        notifier=notifier,
        recorder_started=recorder_started,
        notifier_started=notifier_started,
    )
    result = await _stopped_resume_result(ManagedRootStoppedError(root, root), owned, root, ctx)
    assert result.status == RunStatus.CANCELLED
    assert recorder.on_run_finished.await_count == int(recorder_started)
    assert notifier.on_run_finished.await_count == int(notifier_started)


@pytest.mark.parametrize(
    "method",
    [
        "get_managed_cancel_children_page",
        "is_managed_root_stopped",
        "get_managed_run_control",
        "get_run_control",
        "mark_cancel_requested",
        "get_children_page",
    ],
)
async def test_fix2_missing_public_cancel_capability_refuses_before_writes(
    store: Any, engine: Any, monkeypatch: Any, method: str
) -> None:
    from dendrux.errors import StoreCapabilityError
    from dendrux.runtime._capabilities import _CACHE

    monkeypatch.setattr(store, method, None, raising=False)
    _CACHE.pop(id(store), None)
    with pytest.raises(StoreCapabilityError) as refused:
        await submission_root(store).run("go", tenant_id=TENANT)
    assert refused.value.capability == "managed_subagents"
    assert refused.value.method == method
    assert await rows(engine, AgentRun) == []


@pytest.mark.parametrize("cascade", [False, True])
async def test_fix2_corrupt_sibling_is_skipped_and_reported_on_repeat(
    store: Any, engine: Any, caplog: Any, cascade: bool
) -> None:
    import logging

    root, child, leaf = await chain(store)
    bad = generate_ulid()
    sentinel = "SENTINEL-corrupt-managed-header"
    await store.create_run(bad, "corrupt", parent_run_id=root, tenant_id=TENANT)
    await store.pause_run(bad, status="paused", pause_data={})
    async with engine.begin() as conn:
        await conn.execute(
            update(AgentRun)
            .where(AgentRun.id == bad)
            .values(loop_state={"managed": {"v": 99, "untrusted": sentinel}})
        )
    caplog.set_level(logging.WARNING)
    for _ in range(2):
        caplog.clear()
        result = await controller(store).cancel_run(root, cascade=cascade)
        assert [(await store.get_run(rid)).status for rid in (root, child, leaf)] == [
            "cancelled",
            "cancelled",
            "cancelled",
        ]
        assert (await store.get_run(bad)).status == "paused"
        assert not (await store.get_run(bad)).cancel_requested
        assert {"run_id": bad, "outcome": "skipped"} in result.meta["cascade"]
        assert result.meta["cascade_truncated"] is True
        skipped = [r for r in caplog.records if r.getMessage() == "cascade_child_skipped"]
        assert len(skipped) == 1 and skipped[0].run_id == bad
        assert skipped[0].code == "cascade_child_skipped"
        assert not hasattr(skipped[0], "managed_reason")
        assert sentinel not in caplog.text and sentinel not in str(result.meta)


@pytest.mark.parametrize("bad_count", [1, 10])
async def test_fix2_skipped_diagnostics_share_the_existing_traversal_bound(
    store: Any, engine: Any, bad_count: int
) -> None:
    root, _, _ = await chain(store)
    async with engine.begin() as conn:
        await conn.execute(
            AgentRun.__table__.insert(),
            [
                {
                    "id": f"{index:026d}",
                    "agent_name": "corrupt",
                    "tenant_id": TENANT,
                    "parent_run_id": root,
                    "status": "paused",
                    "loop_state": {"managed": {"v": 99}},
                }
                for index in range(1, bad_count + 1)
            ],
        )
    result = await controller(
        store, budget=Budget(max_tokens=10000, max_subtree_nodes=3)
    ).cancel_run(root)
    skipped = [item for item in result.meta["cascade"] if item["outcome"] == "skipped"]
    assert len(skipped) == min(bad_count, 2)
    assert result.meta["cascade_count"] + len(skipped) <= 3
    assert result.meta["cascade_truncated"]


async def test_fix2_skipped_outcomes_keep_existing_metadata_cap(store: Any, engine: Any) -> None:
    root, child, leaf = await chain(store)
    async with engine.begin() as conn:
        await conn.execute(
            AgentRun.__table__.insert(),
            [
                {
                    "id": f"{index:026d}",
                    "agent_name": "corrupt",
                    "tenant_id": TENANT,
                    "parent_run_id": root,
                    "status": "paused",
                    "loop_state": {"managed": {"v": 99}},
                }
                for index in range(1, 1001)
            ],
        )
    result = await controller(store).cancel_run(root)
    assert len(result.meta["cascade"]) <= 1000
    assert len([item for item in result.meta["cascade"] if item["outcome"] == "skipped"]) == 999
    assert result.meta["cascade_truncated"] is True
    assert [(await store.get_run(rid)).status for rid in (root, child, leaf)] == [
        "cancelled",
        "cancelled",
        "cancelled",
    ]
