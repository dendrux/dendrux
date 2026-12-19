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


# ---------------------------------------------------------------------------
# A parent finalized by its child's pre-bind failure (round 4): the projection is the parent's
# ---------------------------------------------------------------------------


def _refuse_bind(monkeypatch: pytest.MonkeyPatch, fanout: bool) -> list[str]:
    """The bind of ``reviewer`` children (single, or a fan-out batch) raises the sentinel."""
    from dendrux.runtime import _managed, _managed_fanout

    hits: list[str] = []
    if fanout:
        prepare = _managed_fanout._prepare_batch

        async def failing_batch(store: Any, branches: Any) -> Any:
            if branches[0].child.name == "reviewer":
                hits.append("bind")
                raise SecretError(SECRET)
            return await prepare(store, branches)

        monkeypatch.setattr(_managed_fanout, "_prepare_batch", failing_batch)
        return hits
    bind = _managed.bind_child

    async def failing_bind(invocation: Any, *args: Any, **kwargs: Any) -> Any:
        if invocation.child.name == "reviewer":
            hits.append("bind")
            raise SecretError(SECRET)
        return await bind(invocation, *args, **kwargs)

    monkeypatch.setattr(_managed, "bind_child", failing_bind)
    return hits


def _reviewer_calls(fanout: bool, prefix: str) -> LLMResponse:
    if not fanout:
        return rec_call("reviewer", {"task": BRIEF}, f"{prefix}1")
    return LLMResponse(
        tool_calls=[
            ToolCall(name="reviewer", params={"task": BRIEF}, provider_tool_call_id=f"{prefix}1"),
            ToolCall(name="reviewer", params={"task": BRIEF}, provider_tool_call_id=f"{prefix}2"),
        ]
    )


async def _drive_events(root: Agent, entry: str) -> tuple[list[Any], Exception | None]:
    if entry == "run":
        try:
            await root.run("go", tenant_id=TENANT)
        except SecretError as raised:  # the in-process caller keeps the live exception
            return [], raised
        return [], None
    stream = root.stream("go", tenant_id=TENANT)
    return [event async for event in stream], None


@pytest.mark.parametrize("fanout", [False, True], ids=["single", "fanout"])
@pytest.mark.parametrize("entry", ["run", "stream"])
async def test_nested_parent_failed_by_child_bind_keeps_its_kind(
    store: Any,
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    entry: str,
    fanout: bool,
) -> None:
    """lead -> mid (bound) -> reviewer whose bind fails: mid is finalized as a child."""
    mid_llm = RecoveryLLM([_reviewer_calls(fanout, "m")])
    mid = Agent(
        name="mid",
        description="Delegates the review.",
        prompt="You delegate.",
        provider=mid_llm,
        subagents=[reviewer(RecoveryLLM([LLMResponse(text="unused")]))],
    )
    root_llm = RecoveryLLM([rec_call("mid", {"task": BRIEF}, "r1"), LLMResponse(text="done")])
    hits = _refuse_bind(monkeypatch, fanout)

    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        events, _ = await _drive_events(lead(store, root_llm, mid), entry)

    assert hits == ["bind"]
    [mid_row] = await rows(engine, AgentRun, AgentRun.agent_name == "mid")
    assert mid_row.status == "error" and mid_row.error == "SecretError: managed child failed"
    mid_events = await rows(engine, RunEvent, RunEvent.agent_run_id == mid_row.id)
    [failed] = [e for e in mid_events if e.event_type == "run.error"]
    assert failed.data["error"] == mid_row.error
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
    assert SECRET not in "\n".join(
        record_text(r) for r in caplog.records if r.name.startswith("dendrux")
    )
    assert SECRET not in repr(events) and SECRET not in _llms_saw(root_llm, mid_llm)
    if entry == "stream":
        assert events[-1].error == "SecretError: managed child failed"


@pytest.mark.parametrize("fanout", [False, True], ids=["single", "fanout"])
@pytest.mark.parametrize("entry", ["run", "stream"])
async def test_root_failed_by_child_bind_keeps_its_text(
    store: Any, engine: Any, monkeypatch: pytest.MonkeyPatch, entry: str, fanout: bool
) -> None:
    """Control: a root failed by its own child's pre-bind failure keeps today's text."""
    root_llm = RecoveryLLM([_reviewer_calls(fanout, "r"), LLMResponse(text="done")])
    root = lead(store, root_llm, reviewer(RecoveryLLM([LLMResponse(text="unused")])))
    hits = _refuse_bind(monkeypatch, fanout)

    events, raised = await _drive_events(root, entry)

    assert hits == ["bind"]
    [row] = await rows(engine, AgentRun, AgentRun.parent_run_id.is_(None))
    assert row.status == "error" and row.error == SECRET
    root_events = await rows(engine, RunEvent, RunEvent.agent_run_id == row.id)
    [failed] = [e for e in root_events if e.event_type == "run.error"]
    assert failed.data["error"] == SECRET
    if entry == "stream":
        assert events[-1].error == SECRET
    else:
        assert raised is not None


async def test_fanout_child_error_text_appears_nowhere_when_streamed(
    store: Any, engine: Any, caplog: pytest.LogCaptureFixture
) -> None:
    """A fan-out branch's own ordinary failure, driven by the root's stream."""
    root_llm = ContextLLM([_reviewer_calls(True, "r"), LLMResponse(text="root done")])
    child = reviewer(RaisingLLM([]))
    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        stream = lead(store, root_llm, child).stream("go", tenant_id=TENANT)
        events = [event async for event in stream]

    children = await rows(engine, AgentRun, AgentRun.agent_name == "reviewer")
    assert len(children) == 2 and {c.status for c in children} == {"error"}
    assert {c.error for c in children} == {"SecretError: managed child failed"}
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
    assert SECRET not in repr(events) and SECRET not in repr(stream.result)
    assert SECRET not in "\n".join(
        record_text(r) for r in caplog.records if r.name.startswith("dendrux")
    )


# ---------------------------------------------------------------------------
# A store without release_run_claim (round 5): the claim-failure fallback finalizes
# ---------------------------------------------------------------------------


class NoReleaseStore:
    """A conforming custom store that cannot release a claim (``release_run_claim`` absent)."""

    def __init__(self, store: Any) -> None:
        for name in dir(store):
            if not name.startswith("_") and name != "release_run_claim":
                setattr(self, name, getattr(store, name))


def _fail_governance_report(monkeypatch: pytest.MonkeyPatch, agent_name: str) -> list[str]:
    """The governance report right after the continuation's claim raises the sentinel once."""
    from dendrux.runtime import submit

    original = submit.report_governance_change
    hits: list[str] = []

    async def failing(agent: Any, *args: Any, **kwargs: Any) -> Any:
        if agent.name == agent_name and not hits:
            hits.append("report")
            raise SecretError(SECRET)
        return await original(agent, *args, **kwargs)

    monkeypatch.setattr(submit, "report_governance_change", failing)
    return hits


async def _continue(root: Agent, paused: Any, entry: str) -> list[Any]:
    if entry == "submit_approval":
        with pytest.raises(SecretError):  # the in-process caller keeps the live exception
            await root.submit_approval(
                paused.run_id, approved=True, expected_pause_id=paused.pause_id, tenant_id=TENANT
            )
        return []
    stream = root.resume_stream(paused.run_id, expected_pause_id=paused.pause_id, tenant_id=TENANT)
    return [event async for event in stream]


@pytest.mark.parametrize("entry", ["submit_approval", "resume_stream"])
async def test_claim_failure_fallback_finalizes_a_child_with_its_kind(
    store: Any,
    engine: Any,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    entry: str,
) -> None:
    custom = NoReleaseStore(store)
    leaf_llm = RecoveryLLM([rec_call("publish", {"text": "d"}, "c1"), LLMResponse(text="ok")])
    child = reviewer(leaf_llm, tools=[publish], require_approval=["publish"])
    root_llm = RecoveryLLM([rec_call("reviewer", {"task": BRIEF}, "r1")])
    root = lead(custom, root_llm, child)
    paused = await root.run("go", tenant_id=TENANT)
    assert paused.status == RunStatus.WAITING_APPROVAL
    hits = _fail_governance_report(monkeypatch, "reviewer")

    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        events = await _continue(root, paused, entry)

    assert hits == ["report"]
    [leaf] = await rows(engine, AgentRun, AgentRun.agent_name == "reviewer")
    assert leaf.status == "error" and leaf.error == "SecretError: managed child failed"
    leaf_events = await rows(engine, RunEvent, RunEvent.agent_run_id == leaf.id)
    [failed] = [e for e in leaf_events if e.event_type == "run.error"]
    assert failed.data["error"] == leaf.error
    dump = await _dump_all_rows(engine)
    assert [line[:160] for line in dump.splitlines() if SECRET in line] == []
    assert SECRET not in "\n".join(
        record_text(r) for r in caplog.records if r.name.startswith("dendrux")
    )
    assert SECRET not in repr(events) and SECRET not in _llms_saw(root_llm, leaf_llm)


@pytest.mark.parametrize("entry", ["submit_approval", "resume_stream"])
async def test_claim_failure_fallback_keeps_a_roots_text(
    store: Any, engine: Any, monkeypatch: pytest.MonkeyPatch, entry: str
) -> None:
    """Control: a root on the same store keeps today's ordinary text."""
    agent = Agent(
        name="solo",
        prompt="p",
        provider=RecoveryLLM([rec_call("publish", {"text": "d"}, "c1")]),
        tools=[publish],
        require_approval=["publish"],
        state_store=NoReleaseStore(store),
    )
    paused = await agent.run("go", tenant_id=TENANT)
    hits = _fail_governance_report(monkeypatch, "solo")

    events = await _continue(agent, paused, entry)

    assert hits == ["report"]
    [row] = await rows(engine, AgentRun, AgentRun.id == paused.run_id)
    assert row.status == "error" and row.error == SECRET
    root_events = await rows(engine, RunEvent, RunEvent.agent_run_id == row.id)
    [failed] = [e for e in root_events if e.event_type == "run.error"]
    assert failed.data["error"] == SECRET
    if entry == "resume_stream":
        assert events[-1].error == SECRET


async def test_claimed_failures_reads_nothing_with_a_checkpoint_and_fails_closed() -> None:
    from types import SimpleNamespace

    from dendrux.runtime import _run_start
    from dendrux.runtime.state import MANAGED_HEADER_KEY, ClaimResult

    run_id = "01JC0000000000000000000000"
    child = ClaimResult(1, 2, {MANAGED_HEADER_KEY: {"invocation": {}}}, None)
    root = ClaimResult(1, 2, {"v": 1}, None)
    # A claim carrying its checkpoint decides from the header; the store is never touched.
    assert await _run_start.claimed_failures(object(), run_id, child) is _run_start.CHILD_FAILURES
    assert await _run_start.claimed_failures(object(), run_id, root) is _run_start.ROOT_FAILURES

    async def unreadable(run_id: str) -> Any:
        raise RuntimeError("down")

    store = SimpleNamespace(get_run=unreadable)
    assert await _run_start.claimed_failures(store, run_id, 1) is _run_start.CHILD_FAILURES


async def test_claimed_failures_fails_closed_when_the_run_is_missing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A missing run row is unclassified: it gets a child's handling, like an unreadable one."""
    from types import SimpleNamespace

    from dendrux.runtime import _run_start

    run_id = "01JC0000000000000000000000"

    async def missing(run_id: str) -> Any:
        return None

    store = SimpleNamespace(get_run=missing)
    with caplog.at_level(logging.DEBUG, logger="dendrux"):
        handling = await _run_start.claimed_failures(store, run_id, 1)

    assert handling is _run_start.CHILD_FAILURES
    assert any("managed_state_invalid" in record_text(r) for r in caplog.records)
