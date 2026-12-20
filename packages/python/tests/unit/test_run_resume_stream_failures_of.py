"""``_failures_of`` picks injected failure handling or falls back to the root one."""

from __future__ import annotations

from dendrux.runtime import _run_resume_stream, _run_start


def test_missing_key_falls_back_to_root_failures() -> None:
    assert _run_resume_stream._failures_of({}) is _run_start.ROOT_FAILURES


def test_none_value_falls_back_to_root_failures() -> None:
    assert _run_resume_stream._failures_of({"failures": None}) is _run_start.ROOT_FAILURES


def test_injected_failures_are_used() -> None:
    assert _run_resume_stream._failures_of({"failures": _run_start.CHILD_FAILURES}) is (
        _run_start.CHILD_FAILURES
    )


class _Recorder:
    def __init__(self) -> None:
        self.calls = 0

    async def failures_for(self, store: object, record: object) -> object:
        self.calls += 1
        return _run_start.CHILD_FAILURES


async def test_bind_fallback_without_shared_does_nothing(monkeypatch) -> None:
    rec = _Recorder()
    monkeypatch.setattr(_run_start, "failures_for", rec.failures_for)
    await _run_resume_stream._bind_fallback_failures(None, object(), object())
    assert rec.calls == 0


async def test_bind_fallback_keeps_injected_failures(monkeypatch) -> None:
    rec = _Recorder()
    monkeypatch.setattr(_run_start, "failures_for", rec.failures_for)
    shared: dict = {"failures": _run_start.ROOT_FAILURES}
    await _run_resume_stream._bind_fallback_failures(shared, object(), object())
    assert shared["failures"] is _run_start.ROOT_FAILURES
    assert rec.calls == 0


async def test_bind_fallback_sets_missing_or_none(monkeypatch) -> None:
    rec = _Recorder()
    monkeypatch.setattr(_run_start, "failures_for", rec.failures_for)
    missing: dict = {}
    await _run_resume_stream._bind_fallback_failures(missing, object(), object())
    none_val: dict = {"failures": None}
    await _run_resume_stream._bind_fallback_failures(none_val, object(), object())
    assert missing["failures"] is _run_start.CHILD_FAILURES
    assert none_val["failures"] is _run_start.CHILD_FAILURES
    assert rec.calls == 2
