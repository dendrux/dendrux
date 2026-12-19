"""A managed child failing with an ordinary exception never leaks its text (0.8.1).

The sentinel is raised from the child's own provider. It must appear in no run row, event,
log record, span attribute or parent-visible result; the failure code and exception kind stay
visible. Runs on SQLite and on Postgres (``DENDRUX_TEST_PG_URL``, a private ``*_test`` database).
"""

from __future__ import annotations

import json
import logging
from typing import Any

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from dendrux.db.models import AgentRun, RunEvent, ToolCallRecord
from dendrux.store import RunStore
from dendrux.types import LLMResponse, RunStatus, ToolCall
from tests._helpers.log_records import record_text
from tests.integration.test_managed_oneshot import (
    BRIEF,
    TENANT,
    ContextLLM,
    call,
    drive,
    lead,
    observed,
    rows,
    scorer,
)

SECRET = "SENTINEL-child-ordinary-error-5d3e"


class SecretError(RuntimeError):
    pass


class RaisingLLM(ContextLLM):
    async def complete(self, messages: Any, tools: Any = None, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        raise SecretError(SECRET)


async def _dump_all_rows(engine: Any) -> str:
    """Every column of every run, event and tool-call row, as text."""
    out: list[str] = []
    async with AsyncSession(engine) as session:
        for model in (AgentRun, RunEvent, ToolCallRecord):
            for row in (await session.execute(select(model))).scalars().all():
                for c in model.__table__.columns:
                    out.append(f"{model.__tablename__}.{c.name}={getattr(row, c.name)!r}")
    return "\n".join(out)


@pytest.mark.parametrize("entry", ["run", "stream"])
async def test_ordinary_child_error_text_appears_nowhere(
    store: Any, engine: Any, entry: str, caplog: pytest.LogCaptureFixture
) -> None:
    child_llm = RaisingLLM([])
    root_llm = ContextLLM([call("scorer", {"task": BRIEF}, "r1"), LLMResponse(text="root done")])
    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        result = await drive(lead(store, root_llm, scorer(child_llm)), entry)

    assert result.status == RunStatus.SUCCESS and result.answer == "root done"
    [child] = await rows(engine, AgentRun, AgentRun.parent_run_id == result.run_id)
    assert child.status == "error"
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
    assert SECRET not in "\n".join(
        record_text(r) for r in caplog.records if r.name.startswith("dendrux")
    )
    assert SECRET not in repr(result) and SECRET not in repr(result.meta)
    [observation] = await observed(root_llm, 1)
    body = json.loads(observation.content)
    assert (body["code"], body["child_run_id"]) == ("managed_child_failed", child.id)
    assert SECRET not in observation.content

    async with RunStore.from_engine(engine) as reader:
        tree = await reader.get_subtree(result.run_id, tenant_id=TENANT, max_nodes=16)
        detail = await reader.get_run(child.id, tenant_id=TENANT)
    assert SECRET not in repr(tree) and SECRET not in repr(detail)
    # the kind stays visible: the child row's error is a stable code/kind, not empty
    assert child.error and "SecretError" in (child.error + repr(child.meta))


@pytest.mark.parametrize("entry", ["run", "stream"])
async def test_root_run_error_text_is_unchanged(store: Any, engine: Any, entry: str) -> None:
    """Helper runs only (owner 2026-12-19): a root run keeps its ordinary error text."""
    root = lead(store, RaisingLLM([]))
    if entry == "run":
        with pytest.raises(SecretError):
            await root.run("go", tenant_id=TENANT)
    else:
        stream = root.stream("go", tenant_id=TENANT)
        events = [event async for event in stream]
        assert events[-1].error == SECRET
    [run] = await rows(engine, AgentRun, AgentRun.parent_run_id.is_(None))
    assert run.status == "error" and run.error == SECRET


async def test_fanout_child_error_text_appears_nowhere(store: Any, engine: Any) -> None:
    two = LLMResponse(
        tool_calls=[
            ToolCall(name="scorer", params={"task": BRIEF}, provider_tool_call_id="r1"),
            ToolCall(name="scorer", params={"task": BRIEF}, provider_tool_call_id="r2"),
        ]
    )
    root_llm = ContextLLM([two, LLMResponse(text="root done")])
    result = await lead(store, root_llm, scorer(RaisingLLM([]))).run("go", tenant_id=TENANT)

    assert result.status == RunStatus.SUCCESS
    children = await rows(engine, AgentRun, AgentRun.parent_run_id == result.run_id)
    assert len(children) == 2 and {c.status for c in children} == {"error"}
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
