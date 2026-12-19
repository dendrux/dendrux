"""Contracts for stores opting in to scoped cancellation."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from dendrux.runtime._capabilities import scoped_cancel_store
from dendrux.runtime.state import StoreCapabilities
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
        ("run.cancelled", {"reason": "cancel_requested"})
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
