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
