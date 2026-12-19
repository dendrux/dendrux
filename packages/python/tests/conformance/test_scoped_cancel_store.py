"""Scoped cancellation capability discovery on built-in store wrappers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from dendrux.errors import StoreCapabilityError
from dendrux.runtime._capabilities import scoped_cancel_store
from dendrux.runtime.state import StoreCapabilities, claimed_store
from dendrux.store import _InitOnFirstUse


def test_scoped_cancel_discovery_refuses_an_incomplete_declaration() -> None:
    store = SimpleNamespace(
        capabilities=StoreCapabilities(deployment="single_process", scoped_cancel=True)
    )
    with pytest.raises(StoreCapabilityError, match="get_cancel_run"):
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
