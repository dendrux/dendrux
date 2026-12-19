"""Contracts for stores opting in to scoped cancellation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from dendrux._lifecycle import CancelReason, StoredEventType
from dendrux.runtime._bounds import MAX_SMALL_PAGE
from dendrux.runtime._capabilities import scoped_cancel_store
from dendrux.runtime.state import MANAGED_HEADER_KEY, UNSCOPED, ManagedHeader, StoreCapabilities
from dendrux.testing.store_kit.contracts._marks import contract
from dendrux.testing.store_kit.contracts._support import (
    RECLAIM,
    complete_call_kwargs,
    lease_cutoff,
    mark,
    start_call_kwargs,
    started_run,
    ulid,
)

if TYPE_CHECKING:
    from dendrux.testing.store_kit._kit import Kit

scoped = contract("scoped_cancel", needs=("scoped_cancel",))


def test_scoped_cancel_default_preserves_positional_construction() -> None:
    caps = StoreCapabilities(1, True, True, True, True, True, "single_process", True, True, True)
    assert caps.waiting_filter
    assert caps.scoped_cancel is False


@scoped
@pytest.mark.parametrize("tenant", ["tenant", None])
async def test_scoped_cancel_contract(dendrux_kit: Kit, tenant: str | None) -> None:
    store = dendrux_kit.store
    scoped_store = scoped_cancel_store(store)
    assert scoped_store is not None
    root, child, foreign, terminal, missing = [ulid() for _ in range(5)]
    await store.create_run(root, "root", tenant_id=tenant)
    await store.create_run(child, "child", parent_run_id=root, tenant_id=tenant)
    await store.create_run(foreign, "foreign", parent_run_id=root, tenant_id="foreign")
    await store.create_run(terminal, "terminal", tenant_id=tenant)
    await store.finalize_run(terminal, status="success")
    note_id = ulid()
    await store.add_note(root, note_id=note_id, text="root note", tenant_id=tenant)
    await store.add_note(foreign, note_id=ulid(), text="foreign note", tenant_id="foreign")
    await store.finalize_run(root, status="paused", answer="stored answer")

    view = await scoped_store.get_cancel_run(root, tenant_id=tenant)
    assert view is not None and view.record.id == root and view.header is None
    assert await scoped_store.get_cancel_run(foreign, tenant_id=tenant) is None
    assert await scoped_store.get_cancel_run(missing, tenant_id=tenant) is None
    page = await scoped_store.get_scoped_cancel_children_page(
        [root, root], after=None, limit=1, tenant_id=tenant
    )
    assert [(row.child_id, row.parent_id, row.header) for row in page] == [(child, root, None)]
    assert (
        await scoped_store.get_scoped_cancel_children_page(
            [root], after=child, limit=1, tenant_id=tenant
        )
        == []
    )

    assert not await scoped_store.settle_scoped_cancel_pause(root, tenant_id=tenant)
    marked = await scoped_store.mark_scoped_cancel_requested(
        [child, foreign, root, terminal, missing, child], tenant_id=tenant
    )
    assert [mark.run_id for mark in marked] == [child, root]
    assert marked[1].claim_epoch == view.record.claim_epoch
    assert not await scoped_store.settle_scoped_cancel_pause(child, tenant_id=tenant)
    assert await store.is_cancel_requested(child)
    assert not await store.is_cancel_requested(foreign)
    assert not await scoped_store.settle_scoped_cancel_pause(root, tenant_id="foreign")
    assert await scoped_store.settle_scoped_cancel_pause(root, tenant_id=tenant)
    assert not await scoped_store.settle_scoped_cancel_pause(root, tenant_id=tenant)

    assert await scoped_store.get_scoped_cancel_result(root, tenant_id="foreign") is None
    assert await scoped_store.get_scoped_cancel_result(missing, tenant_id=tenant) is None
    result = await scoped_store.get_scoped_cancel_result(root, tenant_id=tenant)
    assert result is not None
    assert result.record.status == "cancelled"
    assert result.record.answer == "stored answer"
    assert result.undelivered_note_ids == (note_id,)
    assert result.recovery is None
    events = await store.get_run_events(root)
    assert [(event.event_type, event.data) for event in events] == [
        (StoredEventType.RUN_CANCELLED.value, {"reason": CancelReason.CANCEL_REQUESTED.value})
    ]


@contract(
    "scoped_cancel",
    needs=("scoped_cancel", "recovery", "atomic_completion"),
    uses=("clock",),
    format2=True,
)
async def test_scoped_cancel_result_preserves_recovery(dendrux_kit: Kit) -> None:
    store = dendrux_kit.store
    scoped_store = scoped_cancel_store(store)
    assert scoped_store is not None
    run_id = await started_run(dendrux_kit)
    await store.checkpoint_step(
        run_id,
        claim_epoch=0,
        loop_state={
            "v": 1,
            "loop": "react",
            "phase": "dispatch",
            "pending": [{"call_id": "replayed"}],
        },
        pii_mapping=None,
        trace=None,
    )
    await store.start_tool_call(run_id, claim_epoch=0, **start_call_kwargs("replayed"))
    await store.complete_tool_call(
        run_id, claim_epoch=0, **complete_call_kwargs("replayed", 1, replayed=True)
    )
    [stale] = (await mark(dendrux_kit, await lease_cutoff(dendrux_kit))).reclaimable
    claim = await store.reclaim_run(
        run_id,
        tenant_id="t",
        agent_name="KitAgent",
        expected_claim_epoch=stale.claim_epoch,
        **RECLAIM,
    )
    assert claim is not False
    result = await scoped_store.get_scoped_cancel_result(run_id, tenant_id="t")
    assert result is not None and result.recovery is not None
    assert result.recovery.replayed_tool_calls == ["replayed"]
    assert result.recovery.reclaim_attempts == 1
    assert await scoped_store.get_scoped_cancel_result(run_id, tenant_id=None) is None


@contract("scoped_cancel", needs=("scoped_cancel", "checkpointing"), format2=True)
async def test_scoped_cancel_children_preserve_unvalidated_headers(dendrux_kit: Kit) -> None:
    store = dendrux_kit.store
    adapter = scoped_cancel_store(store)
    assert adapter is not None
    parent = await dendrux_kit.new_run(tenant_id="t")
    sibling = await dendrux_kit.new_run(tenant_id="t")
    children = [await dendrux_kit.new_run(parent_run_id=parent, tenant_id="t") for _ in range(2)]
    headers = ["malformed", ManagedHeader(sibling, ("child",), sibling, ulid()).to_dict()]
    for child, header in zip(children, headers, strict=True):
        await store.checkpoint_step(
            child,
            claim_epoch=0,
            loop_state={"v": 1, "loop": "react", "phase": "dispatch", MANAGED_HEADER_KEY: header},
            pii_mapping=None,
            trace=None,
        )
    page = await adapter.get_scoped_cancel_children_page(
        [parent], after=None, limit=10, tenant_id="t"
    )
    assert {row.child_id: row.header for row in page} == dict(zip(children, headers, strict=True))
    assert all(row.parent_id == parent for row in page)


@scoped
@pytest.mark.parametrize("invalid", [UNSCOPED, "", 1])
async def test_scoped_cancel_refuses_invalid_tenants(dendrux_kit: Kit, invalid: Any) -> None:
    adapter = scoped_cancel_store(dendrux_kit.store)
    assert adapter is not None
    run_id = ulid()
    with pytest.raises(ValueError):
        await adapter.get_cancel_run(run_id, tenant_id=invalid)
    with pytest.raises(ValueError):
        await adapter.get_scoped_cancel_children_page([], after=None, limit=1, tenant_id=invalid)
    with pytest.raises(ValueError):
        await adapter.mark_scoped_cancel_requested([], tenant_id=invalid)
    with pytest.raises(ValueError):
        await adapter.settle_scoped_cancel_pause(run_id, tenant_id=invalid)
    with pytest.raises(ValueError):
        await adapter.get_scoped_cancel_result(run_id, tenant_id=invalid)


@scoped
async def test_scoped_cancel_mark_refuses_an_oversized_frontier(dendrux_kit: Kit) -> None:
    store = dendrux_kit.store
    adapter = scoped_cancel_store(store)
    assert adapter is not None
    run_id = await dendrux_kit.new_run(tenant_id="t")
    with pytest.raises(ValueError):
        await adapter.mark_scoped_cancel_requested(
            [run_id, *(ulid() for _ in range(MAX_SMALL_PAGE))], tenant_id="t"
        )
    assert not await store.is_cancel_requested(run_id)


@scoped
async def test_scoped_cancel_string_tenant_excludes_null_tenant(dendrux_kit: Kit) -> None:
    store = dendrux_kit.store
    adapter = scoped_cancel_store(store)
    assert adapter is not None
    run_id = await dendrux_kit.paused_run(tenant_id=None)
    assert await adapter.get_cancel_run(run_id, tenant_id="t") is None
    assert await adapter.mark_scoped_cancel_requested([run_id], tenant_id="t") == ()
    assert await adapter.mark_scoped_cancel_requested([run_id], tenant_id=None)
    assert not await adapter.settle_scoped_cancel_pause(run_id, tenant_id="t")
    assert await adapter.get_scoped_cancel_result(run_id, tenant_id="t") is None


@contract("scoped_cancel", needs=("scoped_cancel", "checkpointing"), format2=True)
async def test_scoped_cancel_mark_reports_a_real_claim_epoch(dendrux_kit: Kit) -> None:
    adapter = scoped_cancel_store(dendrux_kit.store)
    assert adapter is not None
    run_id, claim = await dendrux_kit.claimed_run(tenant_id="t")
    [mark] = await adapter.mark_scoped_cancel_requested([run_id], tenant_id="t")
    assert mark.claim_epoch == claim.claim_epoch
    assert mark.claim_epoch is not None and mark.claim_epoch > 0
