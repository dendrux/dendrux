"""Local cancellation uses the exact claim and captured registration."""

import asyncio
import gc
import logging
import weakref

import pytest

from dendrux.runtime._scoped_cancel import CancelMark
from dendrux.runtime.tasks import RunTaskManager, _ScopedSignals

ROOT = "00000000000000000000000001"
CHILD = "00000000000000000000000002"
FOREIGN = "00000000000000000000000003"


def capture(manager, tenant_id, run_id):
    signals = _ScopedSignals(manager, None)
    prove = signals.capture(tenant_id, run_id)
    if prove is None:
        return None

    def deliver(mark):
        prove(mark)
        signals.flush()

    return deliver


@pytest.mark.asyncio
async def test_scoped_signal_requires_exact_registration() -> None:
    manager = RunTaskManager()
    event = manager.register_interrupt(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id="owner", claim_epoch=1, interrupt=event)
    assert capture(manager, None, ROOT) is None
    deliver = capture(manager, "owner", ROOT)
    assert deliver is not None
    deliver(CancelMark(ROOT, 2))
    deliver(CancelMark(FOREIGN, 1))
    assert not event.is_set()
    manager.release_interrupt(ROOT)
    replacement = manager.register_interrupt(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id="owner", claim_epoch=1, interrupt=replacement)
    deliver(CancelMark(ROOT, 1))
    assert not replacement.is_set()
    current = capture(manager, "owner", ROOT)
    assert current is not None
    current(CancelMark(ROOT, 1))
    assert replacement.is_set()


@pytest.mark.asyncio
async def test_scoped_signal_leaves_shared_batch_task_alive() -> None:
    manager = RunTaskManager()
    registered = asyncio.Event()
    finish = asyncio.Event()

    async def owner() -> None:
        registered.set()
        manager.register_current(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
        manager.register_current(CHILD)
        await finish.wait()
        manager.release_current(CHILD)
        manager.release_current(ROOT)

    task = asyncio.create_task(owner())
    try:
        await registered.wait()
        deliver = capture(manager, None, ROOT)
        assert deliver is not None
        deliver(CancelMark(ROOT, 1))
        assert not task.cancelling()
    finally:
        finish.set()
        await task


@pytest.mark.asyncio
async def test_scoped_signal_cancels_exact_batch_registration_once() -> None:
    manager = RunTaskManager()
    ready = asyncio.Event()
    finish = asyncio.Event()

    async def owner() -> tuple[bool, bool]:
        manager.register_current(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id="tenant", claim_epoch=2)
        ready.set()
        try:
            await finish.wait()
        except asyncio.CancelledError:
            return manager.take_interrupt(ROOT)
        finally:
            manager.release_current(ROOT)
        return False, False

    task = asyncio.create_task(owner())
    try:
        await ready.wait()
        deliver = capture(manager, "tenant", ROOT)
        assert deliver is not None
        deliver(CancelMark(ROOT, 2))
        deliver(CancelMark(ROOT, 2))
        assert task.cancelling() == 1
        assert await task == (True, False)
        assert capture(manager, "tenant", ROOT) is None
    finally:
        finish.set()
        await task


@pytest.mark.asyncio
async def test_scoped_signal_leaves_another_managers_nested_run_alive(caplog) -> None:
    root, child = RunTaskManager(), RunTaskManager()
    ready, finish = asyncio.Event(), asyncio.Event()

    async def owner() -> None:
        root.register_current(ROOT)
        root._bind_scoped_cancel(ROOT, tenant_id="tenant", claim_epoch=1)
        child.register_current(CHILD)
        ready.set()
        try:
            await finish.wait()
        finally:
            child.release_current(CHILD)
            root.release_current(ROOT)

    task = asyncio.create_task(owner())
    try:
        await ready.wait()
        deliver = capture(root, "tenant", ROOT)
        assert deliver is not None
        with caplog.at_level(logging.DEBUG):
            deliver(CancelMark(ROOT, 1))
        assert not task.cancelling()
        assert [r.run_id for r in caplog.records if r.message == "cancel_signal_deferred"] == [ROOT]
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_scoped_registry_does_not_retain_finished_stream_task() -> None:
    manager = RunTaskManager()
    ready, finish = asyncio.Event(), asyncio.Event()

    async def owner() -> asyncio.Event:
        interrupt = manager.register_interrupt(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1, interrupt=interrupt)
        ready.set()
        await finish.wait()
        return interrupt

    task = asyncio.create_task(owner())
    await ready.wait()
    deliver = capture(manager, None, ROOT)
    assert deliver is not None
    finish.set()
    event = await task
    deliver(CancelMark(ROOT, 1))
    assert not event.is_set()
    ref = weakref.ref(task)
    del task
    await asyncio.sleep(0)
    gc.collect()
    assert ref() is None


@pytest.mark.asyncio
async def test_scoped_signal_does_not_consume_unrelated_caller_cancel() -> None:
    manager = RunTaskManager()
    ready = asyncio.Event()

    async def owner() -> None:
        manager.register_current(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
        ready.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            assert manager.take_interrupt(ROOT) == (False, False)
            raise
        finally:
            manager.release_current(ROOT)

    task = asyncio.create_task(owner())
    await ready.wait()
    deliver = capture(manager, None, ROOT)
    assert deliver is not None
    task.cancel("caller")
    deliver(CancelMark(ROOT, 1))
    assert task.cancelling() == 1
    with pytest.raises(asyncio.CancelledError, match="caller"):
        await task


@pytest.mark.asyncio
async def test_scoped_signal_store_identity_must_match_every_shared_owner() -> None:
    class Store:
        pass

    manager = RunTaskManager()
    store, other_store = Store(), Store()
    ready, finish = asyncio.Event(), asyncio.Event()

    async def owner() -> None:
        manager.register_current(ROOT)
        manager._bind_scoped_cancel(
            ROOT, tenant_id=None, claim_epoch=1, store_ref=weakref.ref(store)
        )
        manager.register_current(CHILD)
        manager._bind_scoped_cancel(
            CHILD, tenant_id=None, claim_epoch=1, store_ref=weakref.ref(other_store)
        )
        ready.set()
        try:
            await finish.wait()
        finally:
            manager.release_current(CHILD)
            manager.release_current(ROOT)

    task = asyncio.create_task(owner())
    try:
        await ready.wait()
        signals = _ScopedSignals(manager, store)
        root = signals.capture(None, ROOT)
        assert root is not None
        root(CancelMark(ROOT, 1))
        assert signals.capture(None, CHILD) is None
        signals.flush()
        assert not task.cancelling()
    finally:
        finish.set()
        await task


@pytest.mark.asyncio
async def test_scoped_signal_does_not_cross_owner_loop(monkeypatch) -> None:
    manager = RunTaskManager()
    interrupt = manager.register_interrupt(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1, interrupt=interrupt)
    deliver = capture(manager, None, ROOT)
    assert deliver is not None
    loop = asyncio.new_event_loop()
    try:
        with monkeypatch.context() as patch:
            patch.setattr(asyncio, "get_running_loop", lambda: loop)
            assert capture(manager, None, ROOT) is None
            deliver(CancelMark(ROOT, 1))
        assert not interrupt.is_set()
    finally:
        manager.release_interrupt(ROOT)
        loop.close()


@pytest.mark.parametrize("replace_before_root_ack", [True, False])
@pytest.mark.asyncio
async def test_scoped_group_refuses_replaced_registration_still_live_on_old_task(
    replace_before_root_ack,
) -> None:
    manager = RunTaskManager()
    old_ready, new_ready, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def old_owner() -> None:
        manager.register_current(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
        manager.register_current(CHILD)
        manager._bind_scoped_cancel(CHILD, tenant_id=None, claim_epoch=1)
        old_ready.set()
        try:
            await finish.wait()
        finally:
            manager.release_current(CHILD)
            manager.release_current(ROOT)

    async def new_owner() -> None:
        manager.register_current(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=2)
        new_ready.set()
        try:
            await finish.wait()
        finally:
            manager.release_current(ROOT)

    old = asyncio.create_task(old_owner())
    await old_ready.wait()
    signals = _ScopedSignals(manager, None, max_nodes=2)
    root_proof, child_proof = signals.capture(None, ROOT), signals.capture(None, CHILD)
    assert root_proof is not None and child_proof is not None
    if not replace_before_root_ack:
        root_proof(CancelMark(ROOT, 1))
    new = asyncio.create_task(new_owner())
    try:
        await new_ready.wait()
        if replace_before_root_ack:
            root_proof(CancelMark(ROOT, 1))
        child_proof(CancelMark(CHILD, 1))
        signals.flush()
        assert not old.cancelling()
        assert not new.cancelling()
    finally:
        finish.set()
        await asyncio.gather(old, new, return_exceptions=True)


@pytest.mark.asyncio
async def test_stale_stream_cleanup_preserves_new_batch_claim() -> None:
    manager = RunTaskManager()
    ready, release = asyncio.Event(), asyncio.Event()

    async def old_stream() -> None:
        old = manager._acquire_stream_interrupt(ROOT)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1, interrupt=old)
        ready.set()
        await release.wait()
        manager._release_stream_interrupt(ROOT, old)

    old_task = asyncio.create_task(old_stream())
    await ready.wait()
    manager.register_current(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=2)
    try:
        release.set()
        await old_task
        signals = _ScopedSignals(manager, None)
        assert signals.capture(None, ROOT) is not None
    finally:
        manager.release_current(ROOT)


@pytest.mark.asyncio
async def test_stale_stream_cleanup_preserves_only_new_stream_event() -> None:
    manager = RunTaskManager()
    ready, release = asyncio.Event(), asyncio.Event()
    older = []

    async def old_stream() -> None:
        interrupt = manager._acquire_stream_interrupt(ROOT)
        older.append(interrupt)
        manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1, interrupt=interrupt)
        ready.set()
        await release.wait()
        manager._release_stream_interrupt(ROOT, interrupt)

    old_task = asyncio.create_task(old_stream())
    await ready.wait()
    newer = manager._acquire_stream_interrupt(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=2, interrupt=newer)
    try:
        release.set()
        await old_task
        assert newer is not older[0]
        deliver = capture(manager, None, ROOT)
        assert deliver is not None
        deliver(CancelMark(ROOT, 1))
        assert not newer.is_set() and not older[0].is_set()
        deliver(CancelMark(ROOT, 2))
        assert newer.is_set() and not older[0].is_set()
    finally:
        manager._release_stream_interrupt(ROOT, newer)


@pytest.mark.asyncio
async def test_stream_cleanup_without_acquisition_leaves_current_event_alone() -> None:
    manager = RunTaskManager()
    interrupt = manager._acquire_stream_interrupt(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=2, interrupt=interrupt)

    async def failed_before_acquisition() -> None:
        manager._release_stream_interrupt(ROOT, None)

    try:
        await asyncio.create_task(failed_before_acquisition())
        assert manager.has_interrupt(ROOT)
        deliver = capture(manager, None, ROOT)
        assert deliver is not None
        deliver(CancelMark(ROOT, 2))
        assert interrupt.is_set()
    finally:
        manager._release_stream_interrupt(ROOT, interrupt)


@pytest.mark.asyncio
async def test_old_batch_cleanup_preserves_new_stream_on_same_task() -> None:
    manager = RunTaskManager()
    manager.register_current(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
    newer = manager._acquire_stream_interrupt(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=2, interrupt=newer)

    try:
        manager.release_current(ROOT)
        deliver = capture(manager, None, ROOT)
        assert deliver is not None
        deliver(CancelMark(ROOT, 2))
        assert newer.is_set()
    finally:
        manager._release_stream_interrupt(ROOT, newer)


@pytest.mark.asyncio
async def test_scoped_stream_bind_failure_releases_acquired_event(monkeypatch) -> None:
    from dendrux.runtime.tasks import _LIVE_CANCEL_OWNERS

    manager = RunTaskManager()

    def fail_bind(*args, **kwargs):
        raise RuntimeError("synthetic stream bind failure")

    monkeypatch.setattr(manager, "_bind_cancel_claim", fail_bind)
    with pytest.raises(RuntimeError, match="synthetic stream bind failure"):
        manager._stream_interrupt(ROOT, None, None)

    assert not manager.has_interrupt(ROOT)
    assert not any(key[1] == ROOT for key in _LIVE_CANCEL_OWNERS.get(asyncio.current_task(), {}))


@pytest.mark.asyncio
async def test_scoped_partial_suffix_defers_for_unmarked_inner_manager() -> None:
    outer, inner = RunTaskManager(), RunTaskManager()
    ready, finish = asyncio.Event(), asyncio.Event()

    async def owner() -> None:
        outer.register_current(ROOT)
        outer._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
        inner.register_current(CHILD)
        inner._bind_scoped_cancel(CHILD, tenant_id=None, claim_epoch=1)
        inner.register_current(FOREIGN)
        inner._bind_scoped_cancel(FOREIGN, tenant_id=None, claim_epoch=1)
        ready.set()
        try:
            await finish.wait()
        finally:
            inner.release_current(FOREIGN)
            inner.release_current(CHILD)
            outer.release_current(ROOT)

    task = asyncio.create_task(owner())
    try:
        await ready.wait()
        deliver = capture(inner, None, CHILD)
        assert deliver is not None
        deliver(CancelMark(CHILD, 1))
        assert not task.cancelling()
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_scoped_suffix_requires_requesting_manager_to_own_outermost_mark() -> None:
    from dendrux.runtime.tasks import _LIVE_CANCEL_OWNERS

    outer, inner = RunTaskManager(), RunTaskManager()
    ready, finish = asyncio.Event(), asyncio.Event()

    async def owner() -> None:
        outer.register_current(ROOT)
        outer._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
        inner.register_current(CHILD)
        inner._bind_scoped_cancel(CHILD, tenant_id=None, claim_epoch=1)
        ready.set()
        try:
            await finish.wait()
        finally:
            inner.release_current(CHILD)
            outer.release_current(ROOT)

    task = asyncio.create_task(owner())
    try:
        await ready.wait()
        # Dispatch a confirmed inner registration through the wrong manager.
        key = (inner._registry_identity, CHILD, None)
        registration = inner._cancel_registrations[CHILD]
        signals = _ScopedSignals(outer, None)
        assert not signals._cancel_batch(task, _LIVE_CANCEL_OWNERS[task], {key: registration})
        assert not task.cancelling()
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)


@pytest.mark.asyncio
async def test_scoped_suffix_refuses_ambiguous_reentrant_run() -> None:
    manager = RunTaskManager()
    manager.register_current(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=1)
    initial = capture(manager, None, ROOT)
    assert initial is not None
    manager.register_current(ROOT)
    manager._bind_scoped_cancel(ROOT, tenant_id=None, claim_epoch=2)
    try:
        assert capture(manager, None, ROOT) is None
        initial(CancelMark(ROOT, 1))
        task = asyncio.current_task()
        assert task is not None and not task.cancelling()
        manager.release_current(ROOT)
        manager.register_current(CHILD)
        manager._bind_scoped_cancel(CHILD, tenant_id=None, claim_epoch=1)
        child = capture(manager, None, CHILD)
        assert child is not None
        child(CancelMark(CHILD, 1))
        assert not task.cancelling()
    finally:
        manager.release_current(CHILD)
        manager.release_current(ROOT)


@pytest.mark.asyncio
async def test_scoped_suffix_key_copying_stops_at_confirmed_marks(monkeypatch) -> None:
    """Key copying stops at the marked suffix. Verification can inspect the whole stack."""
    from dendrux.runtime.tasks import _LIVE_CANCEL_OWNERS

    class BoundedStack(dict):
        def __iter__(self):
            pytest.fail("suffix extraction copied the live stack")

        def __reversed__(self):
            yield next(super().__reversed__())
            pytest.fail("suffix extraction copied the unmarked prefix")

    manager = RunTaskManager()
    ready, finish = asyncio.Event(), asyncio.Event()

    async def owner():
        for run_id in (ROOT, CHILD):
            manager.register_current(run_id)
            manager._bind_scoped_cancel(run_id, tenant_id=None, claim_epoch=1)
        ready.set()
        try:
            await finish.wait()
        finally:
            manager.release_current(CHILD)
            manager.release_current(ROOT)

    task = asyncio.create_task(owner())
    try:
        await ready.wait()
        monkeypatch.setitem(_LIVE_CANCEL_OWNERS, task, BoundedStack(_LIVE_CANCEL_OWNERS[task]))
        deliver = capture(manager, None, CHILD)
        assert deliver is not None
        deliver(CancelMark(CHILD, 1))
        assert task.cancelling() == 1
    finally:
        finish.set()
        await asyncio.gather(task, return_exceptions=True)
