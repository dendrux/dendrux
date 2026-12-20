"""Public cancellation uses the tenant-scoped adapter when declared."""

import asyncio
from contextlib import AsyncExitStack
from functools import wraps
from unittest.mock import AsyncMock

import pytest

from dendrux.errors import RunNotFoundError, StoreCapabilityError
from dendrux.runtime._bounds import MAX_SMALL_PAGE
from dendrux.runtime.cancel import cancel_run
from dendrux.runtime.state import StoreCapabilities
from dendrux.types import RunStatus, generate_ulid
from tests.integration.test_managed_cancel import controller, parallel_stores


class _LegacyStore:
    def __init__(self, store, *, copied=False):
        self._store = store
        self.capabilities = (
            StoreCapabilities(deployment="single_process", scoped_cancel=True) if copied else None
        )

    def __getattr__(self, method):
        if method == "get_cancel_run" or "scoped_cancel" in method:
            raise AttributeError(method)
        return getattr(self._store, method)


class _PartialStore(_LegacyStore):
    async def get_cancel_run(self, run_id, *, tenant_id):
        raise AssertionError("partial declaration called into store")


@pytest.mark.parametrize("tenant", [None, "tenant"])
async def test_scoped_cancel_route_uses_scoped_methods(store, monkeypatch, tenant):
    root, child, foreign = (generate_ulid() for _ in range(3))
    await store.create_run(root, "root", tenant_id=tenant)
    await store.create_run(child, "child", parent_run_id=root, tenant_id=tenant)
    await store.create_run(foreign, "foreign", parent_run_id=root, tenant_id="foreign")
    await store.finalize_run(root, status="paused")
    await store.finalize_run(child, status="paused")

    methods = {}
    for name in (
        "get_cancel_run",
        "get_scoped_cancel_children_page",
        "mark_scoped_cancel_requested",
        "settle_scoped_cancel_pause",
        "get_scoped_cancel_result",
    ):
        original = getattr(store, name)

        @wraps(original)
        async def trace(*args, _original=original, _name=name, tenant_id, **kwargs):
            assert tenant_id == tenant
            methods[_name].append(args)
            return await _original(*args, tenant_id=tenant_id, **kwargs)

        methods[name] = []
        monkeypatch.setattr(store, name, trace)
    forbidden = AsyncMock(side_effect=AssertionError("ID-only path used"))
    monkeypatch.setattr(store, "get_run", forbidden)
    monkeypatch.setattr(store, "request_cancel", forbidden)

    with pytest.raises(RunNotFoundError):
        await cancel_run(foreign, tenant_id=tenant, state_store=store)
    result = await cancel_run(root, tenant_id=tenant, state_store=store)
    assert result.status == RunStatus.CANCELLED
    assert result.meta["cascade"] == [
        {"run_id": child, "outcome": "cancelled"},
        {"run_id": root, "outcome": "cancelled"},
    ]
    assert all(methods.values())
    assert not await store.is_cancel_requested(foreign)
    assert sum(len(args[0]) for args in methods["mark_scoped_cancel_requested"]) == 2
    assert all(len(args[0]) <= MAX_SMALL_PAGE for args in methods["mark_scoped_cancel_requested"])


@pytest.mark.parametrize("copied", [False, True])
async def test_scoped_cancel_keeps_legacy_forwarding_shapes(store, monkeypatch, caplog, copied):
    run_id = generate_ulid()
    await store.create_run(run_id, "legacy", tenant_id="tenant")
    root_read = AsyncMock(wraps=store.get_run)
    request = AsyncMock(wraps=store.request_cancel)
    monkeypatch.setattr(store, "get_run", root_read)
    monkeypatch.setattr(store, "request_cancel", request)

    result = await cancel_run(
        run_id, tenant_id="tenant", state_store=_LegacyStore(store, copied=copied), cascade=False
    )
    assert result.meta["cancel_requested"] is True
    request.assert_awaited_once_with(run_id)
    assert all(call.args == (run_id,) and not call.kwargs for call in root_read.await_args_list)
    warnings = [r.run_id for r in caplog.records if r.message == "scoped_cancel_legacy"]
    assert warnings == ([run_id] if copied else [])


async def test_scoped_cancel_partial_declaration_refuses_before_writes(store, monkeypatch):
    run_id = generate_ulid()
    await store.create_run(run_id, "partial", tenant_id="tenant")
    forbidden = AsyncMock(side_effect=AssertionError("unexpected write"))
    monkeypatch.setattr(store, "request_cancel", forbidden)
    with pytest.raises(StoreCapabilityError):
        await cancel_run(run_id, tenant_id="tenant", state_store=_PartialStore(store, copied=True))
    forbidden.assert_not_awaited()


@pytest.mark.parametrize("cascade", [False, True])
@pytest.mark.parametrize("replace_registration", [False, True])
async def test_scoped_cancel_signals_only_current_owner_after_mark(
    store, monkeypatch, replace_registration, cascade
):
    from dendrux.runtime import _cancel
    from dendrux.runtime.state import claimed_store
    from dendrux.runtime.tasks import RunTaskManager

    run_id = generate_ulid()
    await store.create_run(run_id, "signal", tenant_id="tenant")
    record = await store.get_run(run_id)
    owned_store = claimed_store(store, run_id, record.claim_epoch)
    manager = RunTaskManager()
    interrupt = manager.register_interrupt(run_id)
    manager._bind_cancel_claim(run_id, owned_store, tenant_id="tenant", interrupt=interrupt)
    original = store.mark_scoped_cancel_requested
    replacement = None

    @wraps(original)
    async def mark(run_ids, *, tenant_id):
        nonlocal replacement
        assert not interrupt.is_set()
        marks = await original(run_ids, tenant_id=tenant_id)
        assert await store.is_cancel_requested(run_id)
        assert not interrupt.is_set()
        if replace_registration:
            manager.release_interrupt(run_id)
            replacement = manager.register_interrupt(run_id)
            manager._bind_cancel_claim(
                run_id, owned_store, tenant_id=tenant_id, interrupt=replacement
            )
        return marks

    original_page = store.get_scoped_cancel_children_page

    @wraps(original_page)
    async def scan(*args, **kwargs):
        assert interrupt.is_set() is not replace_registration
        return await original_page(*args, **kwargs)

    monkeypatch.setattr(store, "get_scoped_cancel_children_page", scan)
    monkeypatch.setattr(store, "mark_scoped_cancel_requested", mark)
    result = await _cancel.cancel_run(
        store,
        run_id,
        tenant_id="tenant",
        cascade=cascade,
        max_nodes=1,
        task_manager=manager,
    )
    assert result.meta["cancel_requested"]
    assert interrupt.is_set() is not replace_registration
    assert replacement is None or not replacement.is_set()


async def test_scoped_cancel_agent_administrative_resolution_pins_tenant(store, monkeypatch):
    run_id = generate_ulid()
    await store.create_run(run_id, "root", tenant_id="tenant")
    root_read = AsyncMock(wraps=store.get_run)
    monkeypatch.setattr(store, "get_run", root_read)
    agent = controller(store)
    result = await agent.cancel_run(run_id)
    assert result.meta["cancel_requested"]
    root_read.assert_awaited_once_with(run_id)


async def test_pg_scoped_cancel_two_owners_settle_same_tree_once(store, engine):
    if engine.dialect.name != "postgresql":
        pytest.skip("requires two independent PostgreSQL connections")
    root, child, foreign = (generate_ulid() for _ in range(3))
    await store.create_run(root, "root", tenant_id="tenant")
    await store.create_run(child, "child", tenant_id="tenant", parent_run_id=root)
    await store.create_run(foreign, "foreign", tenant_id="foreign", parent_run_id=root)
    for run_id in (root, child, foreign):
        await store.finalize_run(run_id, status="paused")
    start = asyncio.Event()

    async def cancel(other):
        await start.wait()
        return await cancel_run(root, tenant_id="tenant", state_store=other)

    async with AsyncExitStack() as stack:
        stores = await parallel_stores(engine, stack, count=2)
        tasks = [asyncio.create_task(cancel(other)) for other in stores]
        start.set()
        results = await asyncio.gather(*tasks)
    assert all(result.status == RunStatus.CANCELLED for result in results)
    assert all(item["run_id"] != foreign for result in results for item in result.meta["cascade"])
    for run_id in (root, child):
        assert (await store.get_run(run_id)).status == "cancelled"
        payload = {"run_id": run_id, "outcome": "cancelled"}
        assert sum(result.meta["cascade"].count(payload) for result in results) == 1
        events = await store.get_run_events(run_id)
        assert [event.event_type for event in events] == ["run.cancelled"]
    foreign_record = await store.get_run(foreign)
    assert foreign_record.status == "paused"
    assert not foreign_record.cancel_requested
    assert await store.get_run_events(foreign) == []


@pytest.mark.parametrize("engine", ["sqlite_file", "postgres"], indirect=True)
async def test_scoped_cancel_retry_interrupts_only_for_authorized_tenant(store):
    from dendrux import Agent
    from dendrux.types import LLMResponse
    from tests._helpers.gates import wait_for_gate
    from tests._helpers.scripted_provider import ScriptedLLM

    provider = ScriptedLLM([LLMResponse(text="original"), LLMResponse(text="retry")], gate_at=1)
    agent = Agent(prompt="test", provider=provider, state_store=store, strict_tenancy=False)
    original = await agent.run("original", tenant_id="owner")
    task = asyncio.create_task(agent.retry(original.run_id, tenant_id="owner"))
    try:
        await wait_for_gate(provider.entered, task=task)
        [retry] = [r for r in await store.list_runs() if r.retry_of_run_id == original.run_id]
        with pytest.raises(RunNotFoundError):
            await agent.cancel_run(retry.id, tenant_id="foreign")
        assert not provider.cancelled
        assert not await store.is_cancel_requested(retry.id)
        assert not task.done()

        requested = await agent.cancel_run(retry.id, tenant_id="owner")
        assert requested.meta["cancel_requested"]
        result = await asyncio.wait_for(task, 5)
        assert result.status == RunStatus.CANCELLED
        assert result.meta["interrupted"]
        assert provider.cancelled
    finally:
        provider.gate.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("entry", ["start", "resume"])
@pytest.mark.parametrize("phase", ["started", "text", "error"])
@pytest.mark.parametrize("replacement", ["batch", "stream"])
async def test_scoped_delayed_stream_close_preserves_replacement(store, entry, phase, replacement):
    from dendrux import Agent, tool
    from dendrux.runtime._scoped_cancel import CancelMark
    from dendrux.runtime.state import claimed_store
    from dendrux.runtime.tasks import _ScopedSignals
    from dendrux.types import LLMResponse, RunEventType, ToolCall, ToolResult
    from tests._helpers.gated_provider import GatedStreamLLM
    from tests._helpers.gates import wait_for_gate

    @tool(target="client")
    async def read_data() -> str:
        return ""

    class Provider(GatedStreamLLM):
        async def _events(self):
            if phase == "error":
                raise RuntimeError("synthetic stream failure")
            async for event in super()._events():
                yield event

    before = LLMResponse(tool_calls=[ToolCall(name="read_data", params={})])
    provider = Provider(before=[before] if entry == "resume" else None)
    agent = Agent(
        prompt="test", provider=provider, state_store=store, tools=[read_data], strict_tenancy=False
    )
    if entry == "resume":
        paused = await agent.run("read", tenant_id="owner")
        pending = await store.get_pause_state(paused.run_id)
        call_id = pending["pending_tool_calls"][0]["id"]
        stream = agent.resume_stream(
            paused.run_id,
            tool_results=[ToolResult(name="read_data", call_id=call_id, payload='"done"')],
            tenant_id="owner",
        )
    else:
        stream = agent.stream("read", tenant_id="owner")

    manager = agent._task_manager
    events = stream.__aiter__()
    target = {
        "started": RunEventType.RUN_RESUMED if entry == "resume" else RunEventType.RUN_STARTED,
        "text": RunEventType.TEXT_DELTA,
        "error": RunEventType.RUN_ERROR,
    }[phase]
    try:
        async with asyncio.timeout(5):
            async for event in events:
                if event.type == target:
                    break
            else:
                pytest.fail(f"stream did not reach {target}")
        run_id = stream.run_id
        old_event = manager._interrupts.get(run_id)
        assert (old_event is None) is (phase == "started")
        record = await store.get_run(run_id)
        epoch = record.claim_epoch + 1
        owned = claimed_store(store, run_id, epoch)
        ready, finish = asyncio.Event(), asyncio.Event()

        async def fake_replacement():
            interrupt = None
            if replacement == "stream":
                interrupt = manager._acquire_stream_interrupt(run_id)
            else:
                manager.register_current(run_id)
            manager._bind_cancel_claim(run_id, owned, tenant_id="owner", interrupt=interrupt)
            ready.set()
            try:
                await finish.wait()
            finally:
                if interrupt is not None:
                    manager._release_stream_interrupt(run_id, interrupt)
                else:
                    manager.release_current(run_id)

        task = asyncio.create_task(fake_replacement())
        try:
            await wait_for_gate(ready, task=task)
            await stream.aclose()
            scope = _ScopedSignals(manager, store)
            prove = scope.capture("owner", run_id)
            assert prove is not None
            if replacement == "stream":
                current = manager._interrupts[run_id]
                assert current is not old_event and not current.is_set()
                prove(CancelMark(run_id, epoch))
                assert current.is_set() and (old_event is None or not old_event.is_set())
        finally:
            finish.set()
            await task
    finally:
        await events.aclose()
        await stream.aclose()


async def test_scoped_resume_bind_failure_releases_task_ownership(store, monkeypatch):
    from dendrux import Agent, tool
    from dendrux.runtime.tasks import _LIVE_CANCEL_OWNERS
    from dendrux.types import LLMResponse, ToolCall, ToolResult
    from tests._helpers.gated_provider import GatedStreamLLM

    @tool(target="client")
    async def read_data() -> str:
        return ""

    before = LLMResponse(tool_calls=[ToolCall(name="read_data", params={})])
    agent = Agent(
        prompt="test",
        provider=GatedStreamLLM(before=[before]),
        state_store=store,
        tools=[read_data],
        strict_tenancy=False,
    )
    paused = await agent.run("read", tenant_id="owner")
    pending = await store.get_pause_state(paused.run_id)
    call_id = pending["pending_tool_calls"][0]["id"]
    manager = agent._task_manager

    def fail_bind(*args, **kwargs):
        raise RuntimeError("synthetic ownership bind failure")

    monkeypatch.setattr(manager, "_bind_scoped_cancel", fail_bind)
    with pytest.raises(RuntimeError, match="synthetic ownership bind failure"):
        await agent.resume(
            paused.run_id,
            tool_results=[ToolResult(name="read_data", call_id=call_id, payload='"done"')],
            tenant_id="owner",
        )

    assert paused.run_id not in manager._owned
    assert paused.run_id not in manager._cancel_registrations
    assert not any(
        key[1] == paused.run_id for key in _LIVE_CANCEL_OWNERS.get(asyncio.current_task(), {})
    )


@pytest.mark.parametrize("cascade", [False, True])
async def test_scoped_cancel_lost_mark_ack_waits_for_confirmed_retry(store, monkeypatch, cascade):
    from dendrux.errors import PersistenceError
    from dendrux.runtime import _cancel
    from dendrux.runtime._scoped_cancel import CancelMark
    from dendrux.runtime.state import claimed_store
    from dendrux.runtime.tasks import RunTaskManager

    run_id = generate_ulid()
    await store.create_run(run_id, "signal", tenant_id="owner")
    record = await store.get_run(run_id)
    manager = RunTaskManager()
    owned = claimed_store(store, run_id, record.claim_epoch)
    interrupt = manager._stream_interrupt(run_id, owned, "owner")
    original = store.mark_scoped_cancel_requested

    @wraps(original)
    async def lose_ack(run_ids, *, tenant_id):
        marks = await original(run_ids, tenant_id=tenant_id)
        assert marks == (CancelMark(run_id, record.claim_epoch),)
        assert await store.is_cancel_requested(run_id)
        assert not interrupt.is_set()
        raise PersistenceError()

    async def cancel():
        return await _cancel.cancel_run(
            store, run_id, tenant_id="owner", cascade=cascade, max_nodes=1, task_manager=manager
        )

    try:
        with monkeypatch.context() as fault:
            fault.setattr(store, "mark_scoped_cancel_requested", lose_ack)
            with pytest.raises(PersistenceError):
                await cancel()
        assert await store.is_cancel_requested(run_id)
        assert not interrupt.is_set()

        result = await cancel()
        assert result.status == RunStatus.RUNNING
        assert result.meta["cancel_requested"]
        assert interrupt.is_set()
    finally:
        manager._release_stream_interrupt(run_id, interrupt)
