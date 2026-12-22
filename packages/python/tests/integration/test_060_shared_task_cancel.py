"""Cancelling a nested child preserves its same-task parent."""

from __future__ import annotations

import asyncio

import pytest

from dendrux.agent import Agent
from dendrux.tool import tool
from dendrux.types import LLMResponse, RunStatus
from tests._helpers.gates import wait_for_gate
from tests._helpers.scripted_provider import ScriptedLLM, tool_call

pytestmark = pytest.mark.asyncio


async def _only(store, parent=None):
    runs = await store.list_runs(parent_run_id=parent) if parent else await store.list_runs()
    if parent is None:
        runs = [r for r in runs if r.parent_run_id is None]
    assert len(runs) == 1
    return str(runs[0].id)


@pytest.mark.parametrize("engine", ["sqlite_file", "postgres"], indirect=True)
@pytest.mark.parametrize("cascade", [False, True])
@pytest.mark.parametrize("scoped", [False, True], ids=["legacy", "scoped"])
async def test_cancel_child_leaves_same_task_parent_running(store, monkeypatch, cascade, scoped):
    from dataclasses import replace

    if not scoped:
        monkeypatch.setattr(store, "capabilities", replace(store.capabilities, scoped_cancel=False))
    holder = {}

    @tool()
    async def delegate() -> str:
        return (await holder["agent"].run("sub")).status.value

    llm = ScriptedLLM(
        [
            tool_call("delegate", pid="p1"),
            LLMResponse(text="child"),
            LLMResponse(text="parent done"),
        ],
        gate_at=1,
    )
    agent = Agent(
        strict_tenancy=False, provider=llm, prompt="T.", tools=[delegate], state_store=store
    )
    holder["agent"] = agent
    task = asyncio.create_task(agent.run("go"))
    await wait_for_gate(llm.entered, task=task)
    parent_id = await _only(store)
    child_id = await _only(store, parent=parent_id)
    try:
        await agent.cancel_run(child_id, cascade=cascade)
        result = await asyncio.wait_for(asyncio.shield(task), 1)
        assert llm.cancelled and not llm.gate.is_set()
    finally:
        llm.gate.set()
        await asyncio.gather(task, return_exceptions=True)
    print("parent status:", result.status, "child:", (await store.get_run(child_id)).status)
    assert (await store.get_run(child_id)).status == "cancelled"
    assert result.status == RunStatus.SUCCESS, f"parent ended {result.status}"
    assert (await store.get_run(parent_id)).status == "success"


@pytest.mark.parametrize("engine", ["sqlite_file", "postgres"], indirect=True)
async def test_scoped_cascade_interrupts_a_fully_marked_nested_suffix(store):
    holder = {}

    @tool()
    async def delegate() -> str:
        return (await holder["agent"].run("sub")).status.value

    provider = ScriptedLLM(
        [
            tool_call("delegate", pid="p1"),
            tool_call("delegate", pid="p2"),
            LLMResponse(text="leaf"),
            LLMResponse(text="outer done"),
        ],
        gate_at=2,
    )
    agent = Agent(
        strict_tenancy=False, provider=provider, prompt="test", tools=[delegate], state_store=store
    )
    holder["agent"] = agent
    task = asyncio.create_task(agent.run("go"))
    try:
        await wait_for_gate(provider.entered, task=task)
        outer = await _only(store)
        middle = await _only(store, parent=outer)
        inner = await _only(store, parent=middle)

        await agent.cancel_run(middle, cascade=True)
        result = await asyncio.wait_for(asyncio.shield(task), 1)
        assert result.status == RunStatus.SUCCESS
        assert provider.cancelled and not provider.gate.is_set()
        assert (await store.get_run(outer)).status == "success"
        for run_id in (middle, inner):
            assert (await store.get_run(run_id)).status == "cancelled"
    finally:
        provider.gate.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("engine", ["sqlite_file", "postgres"], indirect=True)
@pytest.mark.parametrize("cascade", [False, True], ids=["no-cascade", "truncated"])
async def test_scoped_parent_cancel_defers_for_unmarked_inline_child(store, cascade):
    from dendrux.types import Budget

    holder = {}

    @tool()
    async def delegate() -> str:
        return (await holder["agent"].run("sub")).status.value

    provider = ScriptedLLM([tool_call("delegate", pid="p1"), LLMResponse(text="child")], gate_at=1)
    agent = Agent(
        strict_tenancy=False,
        provider=provider,
        prompt="test",
        tools=[delegate],
        budget=Budget(max_tokens=10_000, max_subtree_nodes=1),
        state_store=store,
    )
    holder["agent"] = agent
    task = asyncio.create_task(agent.run("go"))
    try:
        await wait_for_gate(provider.entered, task=task)
        parent = await _only(store)
        child = await _only(store, parent=parent)

        requested = await agent.cancel_run(parent, cascade=cascade)
        assert requested.meta.get("cascade_truncated", False) is cascade
        assert await store.is_cancel_requested(parent)
        assert not await store.is_cancel_requested(child)
        assert not task.cancelling() and not provider.cancelled
        provider.gate.set()
        result = await asyncio.wait_for(asyncio.shield(task), 2)
        assert result.status == RunStatus.CANCELLED
        assert (await store.get_run(child)).status == "success"
        assert not provider.cancelled
    finally:
        provider.gate.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.parametrize("engine", ["sqlite_file", "postgres"], indirect=True)
@pytest.mark.parametrize("cascade", [False, True], ids=["unmarked-inner", "marked-suffix"])
async def test_scoped_mixed_manager_suffix_stops_at_requesting_frame(store, cascade):
    from dendrux.types import Budget

    leaf_provider = ScriptedLLM([LLMResponse(text="leaf done")], gate_at=0)
    leaf = Agent(strict_tenancy=False, provider=leaf_provider, prompt="leaf", state_store=store)

    @tool()
    async def delegate_leaf() -> str:
        return (await leaf.run("leaf")).status.value

    middle = Agent(
        strict_tenancy=False,
        provider=ScriptedLLM([tool_call("delegate_leaf", pid="leaf")]),
        prompt="middle",
        tools=[delegate_leaf],
        budget=Budget(max_tokens=10_000, max_subtree_nodes=2),
        state_store=store,
    )

    @tool()
    async def delegate_middle() -> str:
        return (await middle.run("middle")).status.value

    outer = Agent(
        strict_tenancy=False,
        provider=ScriptedLLM(
            [tool_call("delegate_middle", pid="middle"), LLMResponse(text="done")]
        ),
        prompt="outer",
        tools=[delegate_middle],
        state_store=store,
    )
    task = asyncio.create_task(outer.run("go"))
    try:
        await wait_for_gate(leaf_provider.entered, task=task)
        root_id = await _only(store)
        middle_id = await _only(store, parent=root_id)
        leaf_id = await _only(store, parent=middle_id)

        await middle.cancel_run(middle_id, cascade=cascade)
        if not cascade:
            assert not task.cancelling() and not leaf_provider.cancelled
            assert not await store.is_cancel_requested(leaf_id)
            leaf_provider.gate.set()
        result = await asyncio.wait_for(asyncio.shield(task), 2)
        assert result.status == RunStatus.SUCCESS
        assert leaf_provider.cancelled is cascade
        assert (await store.get_run(middle_id)).status == "cancelled"
        assert (await store.get_run(leaf_id)).status == ("cancelled" if cascade else "success")
        assert (await store.get_run(root_id)).status == "success"
    finally:
        leaf_provider.gate.set()
        await asyncio.gather(task, return_exceptions=True)
