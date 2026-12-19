"""Scoped cancellation capability discovery on built-in store wrappers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dendrux.errors import StoreCapabilityError
from dendrux.runtime._capabilities import scoped_cancel_store, validate_capabilities
from dendrux.runtime.state import StoreCapabilities, claimed_store
from dendrux.runtime.stores.sql.base import SQLStateStore
from dendrux.store import _InitOnFirstUse


def test_scoped_cancel_default_preserves_positional_construction() -> None:
    caps = StoreCapabilities(1, True, True, True, True, True, "single_process", True, True, True)
    assert caps.waiting_filter
    assert caps.scoped_cancel is False


def test_scoped_cancel_discovery_refuses_an_incomplete_declaration() -> None:
    async def get_cancel_run(run_id, *, tenant_id):
        raise AssertionError("scope validation should not call the method")

    store = SimpleNamespace(
        capabilities=StoreCapabilities(deployment="single_process", scoped_cancel=True),
        get_cancel_run=get_cancel_run,
    )
    with pytest.raises(StoreCapabilityError, match="get_scoped_cancel_children_page"):
        scoped_cancel_store(store)


def test_scoped_cancel_discovery_preserves_undeclared_forwarding_store() -> None:
    store = SimpleNamespace(get_cancel_run=AsyncMock())
    assert scoped_cancel_store(store) is None
    store.get_cancel_run.assert_not_called()


async def test_scoped_cancel_discovery_unclaims_but_preserves_lazy_init(
    dendrux_store_factory,
) -> None:
    store = await dendrux_store_factory()
    initializer = AsyncMock()
    lazy = _InitOnFirstUse(store, initializer, AsyncMock())
    bound = claimed_store(lazy, "run", 7)
    assert scoped_cancel_store(bound) is lazy
    initializer.assert_not_awaited()
    assert await lazy.get_cancel_run("run", tenant_id=None) is None
    initializer.assert_awaited_once()


def test_scoped_cancel_copy_without_operations_keeps_legacy(caplog) -> None:
    store = SimpleNamespace(
        capabilities=StoreCapabilities(deployment="single_process", scoped_cancel=True)
    )
    assert validate_capabilities(store).scoped_cancel
    assert scoped_cancel_store(store) is None
    assert "scoped_cancel_legacy" in caplog.text


def test_scoped_cancel_sql_base_does_not_opt_in() -> None:
    assert SQLStateStore.capabilities.scoped_cancel is False


async def test_scoped_cancel_preserves_all_notes_across_pages(dendrux_store_factory) -> None:
    from dendrux.runtime._bounds import MAX_SMALL_PAGE
    from dendrux.testing.store_kit.contracts._support import ulid

    store = await dendrux_store_factory()
    adapter = scoped_cancel_store(store)
    assert adapter is not None
    run_id = ulid()
    await store.create_run(run_id, "notes", tenant_id="tenant")
    for _ in range(MAX_SMALL_PAGE + 1):
        await store.add_note(run_id, note_id=ulid(), text="note", tenant_id="tenant")
    expected = [note.id for note in await store.get_notes(run_id, undelivered_only=True)]
    await store.finalize_run(run_id, status="cancelled")
    result = await adapter.get_scoped_cancel_result(run_id, tenant_id="tenant")
    assert result is not None
    assert list(result.undelivered_note_ids) == expected


async def test_scoped_cancel_rejects_default_tenant(dendrux_store_factory, monkeypatch) -> None:
    store = await dendrux_store_factory()

    async def defaulted(run_id, *, tenant_id=None):
        raise AssertionError("scope validation should not call the method")

    monkeypatch.setattr(store, "get_cancel_run", defaulted)
    assert validate_capabilities(store).scoped_cancel
    with pytest.raises(StoreCapabilityError, match="get_cancel_run"):
        scoped_cancel_store(store)


async def test_scoped_cancel_loop_read_locks_owner_before_eligibility(
    dendrux_store_factory, monkeypatch
) -> None:
    store = await dendrux_store_factory()
    run_id = "running-owner"
    await store.create_run(run_id, "running", tenant_id="owner")
    original = store._finalizing_loop_state

    async def inspect_lock(session, predicate):
        sql = str(predicate)
        assert "agent_runs.id" in sql and "agent_runs.tenant_id" in sql
        assert "agent_runs.status" not in sql and "agent_runs.cancel_requested" not in sql
        return await original(session, predicate)

    monkeypatch.setattr(store, "json_patch_expr", lambda *_args: None)
    monkeypatch.setattr(store, "_finalizing_loop_state", inspect_lock)
    assert not await store.settle_scoped_cancel_pause(run_id, tenant_id="owner")
