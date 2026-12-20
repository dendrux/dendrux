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
            tool_call("delegate", pid="p2") if scoped else LLMResponse(text="child"),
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
        if scoped:
            assert await store.is_cancel_requested(child_id)
            assert not await store.is_cancel_requested(parent_id)
            assert not task.cancelling() and not llm.cancelled
            llm.gate.set()
        result = await asyncio.wait_for(task, 5)
    finally:
        llm.gate.set()
        await asyncio.gather(task, return_exceptions=True)
    print("parent status:", result.status, "child:", (await store.get_run(child_id)).status)
    assert (await store.get_run(child_id)).status == "cancelled"
    assert result.status == RunStatus.SUCCESS, f"parent ended {result.status}"
    assert (await store.get_run(parent_id)).status == "success"
