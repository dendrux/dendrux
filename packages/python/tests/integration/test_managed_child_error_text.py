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

from dendrux import Agent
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
from tests.integration.test_managed_recovery import ContextLLM as RecoveryLLM
from tests.integration.test_managed_recovery import call as rec_call
from tests.integration.test_managed_recovery import publish, reviewer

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


# ---------------------------------------------------------------------------
# Continuations: a resumed leaf and an adopting intermediate parent are children too
# ---------------------------------------------------------------------------


def _raise_on_second_call(index: int = 1) -> Any:
    async def hook(call_index: int, run_id: str | None) -> None:
        if call_index == index:
            raise SecretError(SECRET)

    return hook


def _paused_leaf_workflow(store: Any, *, intermediate: bool) -> tuple[Agent, Agent]:
    """lead -> reviewer (needs approval to publish); with ``intermediate`` lead -> mid -> reviewer.

    The failing provider is the resumed leaf's, or (intermediate) the mid agent's own second
    call, made when it adopts the leaf's report.
    """
    leaf_llm = RecoveryLLM(
        [rec_call("publish", {"text": "d"}, "c1"), LLMResponse(text="reviewed")],
        on_call=None if intermediate else _raise_on_second_call(),
    )
    leaf = reviewer(leaf_llm, tools=[publish], require_approval=["publish"])
    if not intermediate:
        return lead(store, RecoveryLLM([rec_call("reviewer", {"task": BRIEF}, "r1")]), leaf), leaf
    mid = Agent(
        name="mid",
        description="Delegates the review.",
        prompt="You delegate.",
        provider=RecoveryLLM(
            [rec_call("reviewer", {"task": BRIEF}, "m1")], on_call=_raise_on_second_call()
        ),
        subagents=[leaf],
    )
    return lead(store, RecoveryLLM([rec_call("mid", {"task": BRIEF}, "r1")]), mid), mid


@pytest.mark.parametrize("intermediate", [False, True], ids=["leaf", "intermediate"])
@pytest.mark.parametrize("entry", ["submit_approval", "resume_stream"])
async def test_continued_child_error_text_appears_nowhere(
    store: Any, engine: Any, entry: str, intermediate: bool, caplog: pytest.LogCaptureFixture
) -> None:
    root, _ = _paused_leaf_workflow(store, intermediate=intermediate)
    paused = await root.run("go", tenant_id=TENANT)
    assert paused.status == RunStatus.WAITING_APPROVAL
    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        if entry == "submit_approval":
            # The run-mode caller still receives the live exception (never persisted).
            with pytest.raises(SecretError):
                await root.submit_approval(
                    paused.run_id,
                    approved=True,
                    expected_pause_id=paused.pause_id,
                    tenant_id=TENANT,
                )
            result = None
        else:
            stream = root.resume_stream(
                paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT
            )
            events = [event async for event in stream]
            result = events[-1].run_result
    assert SECRET not in repr(result) and SECRET not in repr(getattr(result, "meta", None))
    failed = await rows(engine, AgentRun, AgentRun.status == "error")
    assert failed and all(SECRET not in (r.error or "") for r in failed)
    assert any("SecretError" in (r.error or "") for r in failed)
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
    assert SECRET not in "\n".join(
        record_text(r) for r in caplog.records if r.name.startswith("dendrux")
    )


@pytest.mark.parametrize("entry", ["submit_approval", "resume_stream"])
async def test_continued_root_error_text_is_unchanged(store: Any, engine: Any, entry: str) -> None:
    """Control: a root's own continuation failure keeps today's text."""
    agent = Agent(
        name="solo",
        prompt="p",
        provider=RecoveryLLM(
            [rec_call("publish", {"text": "d"}, "c1")], on_call=_raise_on_second_call()
        ),
        tools=[publish],
        require_approval=["publish"],
        state_store=store,
    )
    paused = await agent.run("go", tenant_id=TENANT)
    assert paused.status == RunStatus.WAITING_APPROVAL
    if entry == "submit_approval":
        with pytest.raises(SecretError):
            await agent.submit_approval(
                paused.run_id, approved=True, expected_pause_id=paused.pause_id, tenant_id=TENANT
            )
    else:
        stream = agent.resume_stream(
            paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT
        )
        events = [event async for event in stream]
        assert events[-1].error == SECRET
    [row] = await rows(engine, AgentRun, AgentRun.id == paused.run_id)
    assert row.status == "error" and row.error == SECRET


class _StrRaisesError(RuntimeError):
    def __str__(self) -> str:
        raise ValueError("str() must not be called for a child failure")


class StrRaisingLLM(ContextLLM):
    async def complete(self, messages: Any, tools: Any = None, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        raise _StrRaisesError()


@pytest.mark.parametrize("entry", ["run", "stream"])
async def test_child_failure_persists_when_the_exception_text_cannot_be_read(
    store: Any, engine: Any, entry: str
) -> None:
    root_llm = ContextLLM([call("scorer", {"task": BRIEF}, "r1"), LLMResponse(text="root done")])
    result = await drive(lead(store, root_llm, scorer(StrRaisingLLM([]))), entry)

    assert result.status == RunStatus.SUCCESS
    [child] = await rows(engine, AgentRun, AgentRun.parent_run_id == result.run_id)
    assert child.status == "error" and child.error == "_StrRaisesError: managed child failed"
    events = await rows(engine, RunEvent, RunEvent.agent_run_id == child.id)
    [failed] = [e for e in events if e.event_type == "run.error"]
    assert failed.data["error"] == child.error


async def test_child_error_text_appears_in_no_span(store: Any) -> None:
    """The OpenTelemetry notifier's spans (name, attributes, status, events) carry no sentinel."""
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    from dendrux.notifiers.otel import OpenTelemetryNotifier

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    root_llm = ContextLLM([call("scorer", {"task": BRIEF}, "r1"), LLMResponse(text="root done")])
    result = await lead(store, root_llm, scorer(RaisingLLM([]))).run(
        "go", tenant_id=TENANT, notifier=OpenTelemetryNotifier(provider.get_tracer("t314"))
    )

    assert result.status == RunStatus.SUCCESS
    spans = exporter.get_finished_spans()
    assert spans
    text = "\n".join(
        repr(
            (s.name, dict(s.attributes or {}), s.status, [(e.name, e.attributes) for e in s.events])
        )
        for s in spans
    )
    assert SECRET not in text


# ---------------------------------------------------------------------------
# Setup failures inside a continuation, before the stream's claim helper returns
# ---------------------------------------------------------------------------


def _fail_stop_check(monkeypatch: pytest.MonkeyPatch, *, on: str) -> list[str]:
    """Make the continuation stop check raise the sentinel once: ``leaf`` on the normal claim,
    ``adopted`` on an adopted (checkpoint-rebuilt) continuation, ``root`` on the normal claim."""
    from dendrux.runtime import _run_resume_loop

    original = _run_resume_loop._stop_marked_continuation
    hits: list[str] = []
    if on == "rebuild":
        from dendrux.runtime import _reclaim

        rebuild = _reclaim.rebuild_pause

        async def failing_rebuild(*args: Any, **kwargs: Any) -> Any:
            if hits:
                return await rebuild(*args, **kwargs)
            hits.append("raised")
            raise SecretError(SECRET)

        monkeypatch.setattr(_reclaim, "rebuild_pause", failing_rebuild)
        return hits

    async def stop_check(*args: Any, **kwargs: Any) -> Any:
        adopted = kwargs.get("iteration") is not None
        if (on == "adopted") == adopted and not hits:
            hits.append("raised")
            raise SecretError(SECRET)
        return await original(*args, **kwargs)

    monkeypatch.setattr(_run_resume_loop, "_stop_marked_continuation", stop_check)
    return hits


@pytest.mark.parametrize(
    ("intermediate", "where"),
    [(False, "leaf"), (True, "adopted"), (True, "rebuild")],
    ids=["leaf-stop-check", "intermediate-stop-check", "intermediate-rebuild"],
)
async def test_child_continuation_setup_failure_text_appears_nowhere(
    store: Any, engine: Any, monkeypatch: pytest.MonkeyPatch, intermediate: bool, where: str
) -> None:
    # The leaf (or the adopting intermediate parent) never reaches its provider: the setup raises.
    leaf_llm = RecoveryLLM([rec_call("publish", {"text": "d"}, "c1"), LLMResponse(text="ok")])
    child = reviewer(leaf_llm, tools=[publish], require_approval=["publish"])
    if intermediate:
        mid = Agent(
            name="mid",
            description="Delegates the review.",
            prompt="You delegate.",
            provider=RecoveryLLM(
                [rec_call("reviewer", {"task": BRIEF}, "m1"), LLMResponse(text="m")]
            ),
            subagents=[child],
        )
        root = lead(store, RecoveryLLM([rec_call("mid", {"task": BRIEF}, "r1")]), mid)
    else:
        root = lead(store, RecoveryLLM([rec_call("reviewer", {"task": BRIEF}, "r1")]), child)
    paused = await root.run("go", tenant_id=TENANT)
    assert paused.status == RunStatus.WAITING_APPROVAL
    hits = _fail_stop_check(monkeypatch, on=where)

    stream = root.resume_stream(paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT)
    events = [event async for event in stream]

    assert hits == ["raised"]
    assert SECRET not in repr(events)
    if not intermediate:  # an adopted parent's setup failure is recorded like a reclaim's
        assert any(getattr(e.type, "value", e.type) == "run_error" for e in events)
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []


async def test_root_continuation_setup_failure_text_is_unchanged(
    store: Any, engine: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    agent = Agent(
        name="solo",
        prompt="p",
        provider=RecoveryLLM([rec_call("publish", {"text": "d"}, "c1")]),
        tools=[publish],
        require_approval=["publish"],
        state_store=store,
    )
    paused = await agent.run("go", tenant_id=TENANT)
    hits = _fail_stop_check(monkeypatch, on="leaf")

    stream = agent.resume_stream(paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT)
    events = [event async for event in stream]

    assert hits == ["raised"]
    assert events[-1].error == SECRET


# ---------------------------------------------------------------------------
# Early continuation setup: fallible steps before the run's record is read (round 3)
# ---------------------------------------------------------------------------


class _PauseReadFails:
    """The store as the continuation sees it, with its pause-state read failing."""

    def __init__(self, store: Any) -> None:
        self._store = store

    def __getattr__(self, name: str) -> Any:
        return getattr(self._store, name)

    async def get_pause_state(self, run_id: str) -> Any:
        raise SecretError(SECRET)


def _fail_early(monkeypatch: pytest.MonkeyPatch, step: str, agent_name: str) -> list[str]:
    """Raise the sentinel once from one early continuation step of ``agent_name``'s run.

    ``limits`` (the limits check before any branch), ``skills`` (the skill session
    rebuild), ``pause_read`` (the pause-state read) or ``pause_load`` (pause reconstruction).
    """
    from dendrux.runtime import _run_resume_prep, _run_resume_stream
    from dendrux.skills import _session

    hits: list[str] = []

    def armed(agent: Any) -> bool:
        if getattr(agent, "name", None) != agent_name or hits:
            return False
        hits.append(step)
        return True

    target, attr = {
        "limits": (_run_resume_stream, "ensure_agent_limits_fit"),
        "skills": (_session, "continuation"),
        "pause_read": (_run_resume_prep, "_read_resume_state"),
        "pause_load": (_run_resume_prep, "_load_pause_state"),
    }[step]
    original = getattr(target, attr)

    async def failing(*args: Any, **kwargs: Any) -> Any:
        if step == "pause_read":
            if armed(args[1]):
                return await original(_PauseReadFails(args[0]), *args[1:], **kwargs)
            return await original(*args, **kwargs)
        agent = args[3] if step == "pause_load" else args[0]
        if armed(agent):
            raise SecretError(SECRET)
        return await original(*args, **kwargs)

    monkeypatch.setattr(target, attr, failing)
    return hits


def _llms_saw(*llms: Any) -> str:
    return "\n".join(repr(getattr(llm, "messages", [])) for llm in llms)


def _early_workflow(store: Any, shape: str) -> tuple[Agent, str, list[Any]]:
    """The workflow, the agent whose continuation fails early, and every provider.

    ``leaf``: lead -> reviewer, the reviewer paused for approval. ``intermediate-leaf``:
    lead -> mid, mid (which has its own subagent) paused for approval. ``intermediate-
    adopted``: lead -> mid -> reviewer; the reviewer finishes and mid's adoption
    continuation fails.
    """
    leaf_llm = RecoveryLLM([rec_call("publish", {"text": "d"}, "c1"), LLMResponse(text="ok")])
    child = reviewer(leaf_llm, tools=[publish], require_approval=["publish"])
    if shape == "leaf":
        root_llm = RecoveryLLM([rec_call("reviewer", {"task": BRIEF}, "r1")])
        return lead(store, root_llm, child), "reviewer", [root_llm, leaf_llm]
    own_approval = shape == "intermediate-leaf"
    mid_llm = RecoveryLLM(
        [
            rec_call("publish", {"text": "d"}, "m1")
            if own_approval
            else rec_call("reviewer", {"task": BRIEF}, "m1"),
            LLMResponse(text="m"),
        ]
    )
    below = reviewer(RecoveryLLM([LLMResponse(text="unused")])) if own_approval else child
    mid = Agent(
        name="mid",
        description="Delegates the review.",
        prompt="You delegate.",
        provider=mid_llm,
        subagents=[below],
        **({"tools": [publish], "require_approval": ["publish"]} if own_approval else {}),
    )
    root_llm = RecoveryLLM([rec_call("mid", {"task": BRIEF}, "r1")])
    return lead(store, root_llm, mid), "mid", [root_llm, mid_llm, leaf_llm]


@pytest.mark.parametrize(
    ("shape", "step"),
    [
        ("leaf", "limits"),
        ("leaf", "skills"),
        ("leaf", "pause_read"),
        ("leaf", "pause_load"),
        ("intermediate-leaf", "pause_read"),
        ("intermediate-leaf", "pause_load"),
        ("intermediate-adopted", "limits"),
    ],
)
async def test_child_early_continuation_failure_text_appears_nowhere(
    store: Any,
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    shape: str,
    step: str,
) -> None:
    root, failing, llms = _early_workflow(store, shape)
    paused = await root.run("go", tenant_id=TENANT)
    assert paused.status == RunStatus.WAITING_APPROVAL
    hits = _fail_early(monkeypatch, step, failing)

    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        stream = root.resume_stream(
            paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT
        )
        events = [event async for event in stream]

    assert hits == [step]
    assert SECRET not in repr(events) and SECRET not in repr(stream.result)
    errors = [e.error for e in events if e.error]
    assert all(e == "SecretError: managed child failed" for e in errors)
    # A leaf's failed attempt reaches the root-facing stream as its kind. An adopting
    # parent's is not projected there at all (guard: never its text either).
    assert bool(errors) == (shape != "intermediate-adopted")
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
    assert SECRET not in "\n".join(
        record_text(r) for r in caplog.records if r.name.startswith("dendrux")
    )
    assert SECRET not in _llms_saw(*llms)


@pytest.mark.parametrize("managed", [False, True], ids=["plain-root", "managed-root"])
@pytest.mark.parametrize("step", ["limits", "skills", "pause_read", "pause_load"])
async def test_root_early_continuation_failure_text_is_unchanged(
    store: Any, engine: Any, monkeypatch: pytest.MonkeyPatch, step: str, managed: bool
) -> None:
    """Control: a root's own continuation (a managed root's too) keeps today's text."""
    below = [reviewer(RecoveryLLM([LLMResponse(text="unused")]))] if managed else []
    agent = Agent(
        name="solo",
        prompt="p",
        provider=RecoveryLLM([rec_call("publish", {"text": "d"}, "c1")]),
        tools=[publish],
        require_approval=["publish"],
        state_store=store,
        subagents=below,
    )
    paused = await agent.run("go", tenant_id=TENANT)
    assert paused.status == RunStatus.WAITING_APPROVAL
    hits = _fail_early(monkeypatch, step, "solo")

    stream = agent.resume_stream(paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT)
    events = [event async for event in stream]

    assert hits == [step]
    assert events[-1].error == SECRET


async def test_root_failure_selection_reads_nothing() -> None:
    """A parentless run's fallback selection never touches the store (no extra root query)."""
    from types import SimpleNamespace

    from dendrux.runtime import _run_start

    record = SimpleNamespace(id="r", parent_run_id=None)
    assert await _run_start.failures_for(object(), record) is _run_start.ROOT_FAILURES
