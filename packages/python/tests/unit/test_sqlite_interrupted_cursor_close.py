"""A cancelled caller never waits on a busy aiosqlite worker to close its interrupted cursor."""

from __future__ import annotations

import asyncio
import contextlib
import gc
import logging
import sqlite3
import threading
import warnings
from contextlib import asynccontextmanager

import aiosqlite
import pytest
from sqlalchemy.exc import SAWarning
from sqlalchemy.ext.asyncio import create_async_engine

from dendrux.db._pool_guard import _SQLiteStatements
from dendrux.db.models import Base
from dendrux.runtime.stores._factory import store_for_engine

SENTINEL = "SENTINEL-cursor-close-7f3a"


class _FailingClose(sqlite3.Cursor):
    def close(self) -> None:
        raise sqlite3.OperationalError(SENTINEL)


@asynccontextmanager
async def _guarded(tmp_path):
    """A file aiosqlite connection wrapped as the close guard wraps pool connections."""
    driver = await aiosqlite.connect(tmp_path / "cursor-close.db")
    _SQLiteStatements(driver)
    try:
        yield driver
    finally:
        if driver._running:
            await driver.close()


@asynccontextmanager
async def _busy_worker(driver):
    """Hold the connection's worker thread until the block exits."""
    loop = asyncio.get_running_loop()
    busy, release = asyncio.Event(), threading.Event()

    def hold() -> None:
        loop.call_soon_threadsafe(busy.set)
        release.wait(timeout=5)

    holder = asyncio.create_task(type(driver)._execute(driver, hold))
    await asyncio.wait_for(busy.wait(), timeout=2)
    try:
        yield release
    finally:
        release.set()
        await asyncio.wait_for(holder, timeout=2)


async def _open_cursor(driver) -> aiosqlite.Cursor:
    cursor = await driver.execute("SELECT 1 UNION ALL SELECT 2")
    await cursor.fetchone()  # the statement is stepped and not finalized
    return cursor


async def _failing_cursor(driver) -> aiosqlite.Cursor:
    return aiosqlite.Cursor(driver, await driver._execute(driver._conn.cursor, _FailingClose))


def _is_closed(raw: sqlite3.Cursor) -> bool:
    try:
        raw.execute("SELECT 1")
    except sqlite3.ProgrammingError:
        return True
    return False


async def _interrupted_close(opened, go, cursors: list, open_cursor) -> None:
    """Open a cursor; when a cancel interrupts a driver call on it, close it as SQLAlchemy does."""
    cursors.append(await open_cursor())
    opened.set()
    await go.wait()
    try:
        await cursors[0].execute("SELECT 3")  # queued behind the held worker
    except asyncio.CancelledError:
        await cursors[0].close()
        raise


async def _until_queued(driver) -> None:
    for _ in range(200):
        if driver._tx.qsize():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the driver call was never queued")


@asynccontextmanager
async def _interrupted_on_busy_worker(driver, open_cursor):
    """Yield (task, cursor, release) with the task's driver call queued on a held worker."""
    opened, go, cursors = asyncio.Event(), asyncio.Event(), []
    task = asyncio.create_task(_interrupted_close(opened, go, cursors, open_cursor))
    try:
        await asyncio.wait_for(opened.wait(), timeout=2)
        async with _busy_worker(driver) as release:
            go.set()
            await _until_queued(driver)
            yield task, cursors[0], release
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_cancelled_caller_does_not_wait_for_a_busy_worker(tmp_path) -> None:
    async with (
        _guarded(tmp_path) as driver,
        _interrupted_on_busy_worker(driver, lambda: _open_cursor(driver)) as (
            task,
            cursor,
            release,
        ),
    ):
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1)
        assert not release.is_set(), "the cancelled close must return before the worker"
        release.set()
        # FIFO: the queued close ran before this later item.
        assert await driver._execute(_is_closed, cursor._cursor)


async def test_interrupted_close_error_is_logged_as_a_code_without_its_text(
    tmp_path, caplog
) -> None:
    caplog.set_level(logging.DEBUG)
    async with _guarded(tmp_path) as driver:
        async with _interrupted_on_busy_worker(driver, lambda: _failing_cursor(driver)) as (
            task,
            _cursor,
            release,
        ):
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=1)
            release.set()
        await driver._execute(lambda: None)  # drain the queued close
    assert "sqlite_interrupted_cursor_close_failed" in caplog.messages
    assert SENTINEL not in caplog.text


async def test_cancelled_close_on_a_stopped_connection_still_raises(tmp_path) -> None:
    async with (
        _guarded(tmp_path) as driver,
        _interrupted_on_busy_worker(driver, lambda: _open_cursor(driver)) as (task, _c, _r),
    ):
        driver.stop()  # queued behind the held worker; the driver stops accepting work now
        task.cancel()
        with pytest.raises(ValueError, match="Connection closed"):
            await asyncio.wait_for(task, timeout=1)


async def test_unrelated_cancel_after_driver_work_keeps_an_ordinary_close(tmp_path) -> None:
    ready = asyncio.Event()

    async def fetch_then_unrelated_work(driver) -> None:
        cursor = await _failing_cursor(driver)
        await cursor.execute("SELECT 1")
        await cursor.fetchall()  # the driver work finished
        ready.set()
        try:
            await asyncio.Event().wait()  # unrelated work, cancelled
        except asyncio.CancelledError:
            await cursor.close()  # an ordinary close: it waits and keeps its error
            raise

    async with _guarded(tmp_path) as driver:
        task = asyncio.create_task(fetch_then_unrelated_work(driver))
        await asyncio.wait_for(ready.wait(), timeout=2)
        async with _busy_worker(driver) as release:
            task.cancel()
            await asyncio.sleep(0.2)
            assert not task.done(), "an ordinary close must wait for the worker"
            release.set()
            with pytest.raises(sqlite3.OperationalError, match=SENTINEL):
                await asyncio.wait_for(task, timeout=2)


async def test_uncancelled_close_still_waits_for_the_worker(tmp_path) -> None:
    async with _guarded(tmp_path) as driver:
        cursor = await _open_cursor(driver)
        async with _busy_worker(driver) as release:
            closing = asyncio.create_task(cursor.close())
            await asyncio.sleep(0.2)
            assert not closing.done()
            release.set()
            await asyncio.wait_for(closing, timeout=2)
        assert await driver._execute(_is_closed, cursor._cursor)


async def test_uncancelled_close_still_raises_driver_errors(tmp_path) -> None:
    async with _guarded(tmp_path) as driver:
        with pytest.raises(sqlite3.OperationalError, match=SENTINEL):
            await (await _failing_cursor(driver)).close()


async def _worker_exits(driver) -> bool:
    await asyncio.to_thread(driver._thread.join, 2)
    return not driver._thread.is_alive()


async def test_close_cancelled_after_a_force_stop_still_finishes(tmp_path) -> None:
    # SQLAlchemy's terminate: a shielded graceful close, then stop() on a second cancel.
    async with _guarded(tmp_path) as driver:
        async with _busy_worker(driver) as release:
            closer = asyncio.create_task(driver.close())
            await _until_queued(driver)
            driver.stop()
            closer.cancel()
            release.set()
        done, _ = await asyncio.wait({closer}, timeout=1)
        assert closer in done, "close() after stop() waited for a worker that had exited"
        assert closer.cancelled()
        assert await _worker_exits(driver)


async def test_plain_close_still_waits_for_the_worker_to_stop(tmp_path) -> None:
    async with _guarded(tmp_path) as driver:
        await asyncio.wait_for(driver.close(), timeout=2)
        assert driver._connection is None
        assert await _worker_exits(driver)


async def test_first_stop_still_stops_the_worker_and_later_stops_queue_nothing(
    tmp_path,
) -> None:
    async with _guarded(tmp_path) as driver:
        stopped = driver.stop()
        assert stopped is not None
        await asyncio.wait_for(stopped, timeout=2)
        assert await _worker_exits(driver)
        assert driver._connection is None
        assert driver.stop() is None
        assert driver._tx.qsize() == 0


def _recording_stop(monkeypatch, *, delegate: bool) -> list[object]:
    """Patch aiosqlite's own stop(); record what each call that reaches it returns."""
    original = aiosqlite.Connection.stop
    returned: list[object] = []

    def stop(connection):  # noqa: ANN001, ANN202
        if delegate:
            future = original(connection)
        else:  # a driver whose stop() leaves its other state alone
            future = asyncio.get_running_loop().create_future()
            future.set_result(None)
        returned.append(future)
        return future

    monkeypatch.setattr(aiosqlite.Connection, "stop", stop)
    return returned


async def test_first_stop_returns_the_drivers_future_and_later_stops_return_none(
    tmp_path, monkeypatch
) -> None:
    async with _guarded(tmp_path) as driver:
        reached = _recording_stop(monkeypatch, delegate=True)
        first = driver.stop()
        assert reached == [first]
        assert first is not None
        assert driver.stop() is None
        assert driver.stop() is None
        assert reached == [first], "a repeated stop reached aiosqlite"
        await asyncio.wait_for(first, timeout=2)
        assert await _worker_exits(driver)


async def test_repeat_stops_are_recognised_without_the_drivers_own_state(
    tmp_path, monkeypatch
) -> None:
    driver = await aiosqlite.connect(tmp_path / "own-state.db")
    _SQLiteStatements(driver)
    stop = aiosqlite.Connection.stop
    try:
        reached = _recording_stop(monkeypatch, delegate=False)
        first = driver.stop()
        assert driver.stop() is None
        assert reached == [first], "the guard relied on aiosqlite's internal stop state"
    finally:
        await asyncio.wait_for(stop(driver), timeout=2)  # the real stop ends the worker
        assert await _worker_exits(driver)


async def test_unclosed_connection_freed_by_the_cycle_collector_stops_its_worker(
    tmp_path,
) -> None:
    # aiosqlite's __del__ calls stop() after the collector has cleared weak references.
    driver = await aiosqlite.connect(tmp_path / "leaked.db")
    _SQLiteStatements(driver)
    worker = driver._thread
    driver.cycle = driver
    del driver
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ResourceWarning)
        gc.collect()
    await asyncio.to_thread(worker.join, 2)
    assert not worker.is_alive(), "a leaked connection's worker would block process exit"


async def test_custom_connection_subclass_keeps_its_class(tmp_path) -> None:
    class _Custom(aiosqlite.Connection):
        pass

    driver = _Custom(lambda: sqlite3.connect(tmp_path / "custom.db"), 64)
    await driver
    try:
        _SQLiteStatements(driver)
        assert type(driver) is _Custom
    finally:
        await driver.close()


async def _after_a_swallowed_cancel(body) -> object:
    # Handled without uncancel(): cancelling() stays 1.
    with contextlib.suppress(asyncio.CancelledError):
        await asyncio.Event().wait()
    assert asyncio.current_task().cancelling() == 1
    return await body()


async def _run_after_a_swallowed_cancel(body) -> object:
    task = asyncio.create_task(_after_a_swallowed_cancel(body))
    await asyncio.sleep(0)
    task.cancel()
    return await asyncio.wait_for(task, timeout=3)


async def test_stale_cancelling_count_does_not_skip_an_ordinary_close(tmp_path) -> None:
    async with _guarded(tmp_path) as driver:

        async def close_on_busy_worker() -> bool:
            cursor = await _open_cursor(driver)
            async with _busy_worker(driver) as release:
                closing = asyncio.create_task(cursor.close())
                await asyncio.sleep(0.2)
                waited = not closing.done()
                release.set()
                await closing
            with pytest.raises(sqlite3.OperationalError, match=SENTINEL):
                await (await _failing_cursor(driver)).close()
            return waited

        assert await _run_after_a_swallowed_cancel(close_on_busy_worker)


async def test_stale_cancelling_count_keeps_later_writes_working(tmp_path) -> None:
    async with _guarded(tmp_path) as driver:

        async def close_then_write() -> bool:
            cursor = await _open_cursor(driver)
            await cursor.close()
            closed = await driver._execute(_is_closed, cursor._cursor)
            await driver.execute("CREATE TABLE t (x INTEGER)")
            await driver.execute("INSERT INTO t VALUES (1)")
            await driver.commit()
            return closed

        assert await _run_after_a_swallowed_cancel(close_then_write)
        rows = await driver.execute_fetchall("SELECT x FROM t")
        assert [tuple(row) for row in rows] == [(1,)]


_ORDER: list[tuple[str, int]] = []
_ARMED = threading.Event()


class _RecordingCursor(sqlite3.Cursor):
    def close(self) -> None:
        if _ARMED.is_set():
            _ORDER.append(("cursor_close", id(self)))
        super().close()


class _RecordingConnection(sqlite3.Connection):
    def cursor(self, factory=_RecordingCursor):  # noqa: ANN001, ANN201
        return super().cursor(factory)

    def rollback(self) -> None:
        if _ARMED.is_set():
            _ORDER.append(("rollback", 0))
        super().rollback()

    def close(self) -> None:
        if _ARMED.is_set():
            _ORDER.append(("close", 0))
        super().close()


async def _settle(tasks: list[asyncio.Task]) -> list[asyncio.Task]:
    """Wait for ``tasks`` with a bound, cancel any still running, return those that never end.

    Waits without cancelling first, so a close that is only slow still finishes cleanly.
    """
    if not tasks:
        return []
    _, pending = await asyncio.wait(tasks, timeout=2)
    for task in pending:
        task.cancel()
    if pending:
        _, pending = await asyncio.wait(pending, timeout=2)
    return list(pending)


async def test_interrupted_close_runs_before_finalize_and_physical_close(
    tmp_path, monkeypatch
) -> None:
    _ORDER.clear()
    _ARMED.clear()
    engine = create_async_engine(
        f"sqlite+aiosqlite:///{tmp_path / 'order.db'}",
        connect_args={"factory": _RecordingConnection},
    )
    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
    store = store_for_engine(engine)
    await store.create_run("parent", "agent")
    stepped, busy, release = asyncio.Event(), asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    fetchall = aiosqlite.Cursor.fetchall
    close, stop = aiosqlite.Connection.close, aiosqlite.Connection.stop
    close_entered, force_stopped = asyncio.Event(), asyncio.Event()
    paused: list[int] = []
    drivers: list[aiosqlite.Connection] = []  # the interrupted cursor's own driver
    workers: list[threading.Thread] = []
    closes: list[asyncio.Task] = []
    unfinished: list[asyncio.Task] = []
    failure: BaseException | None = None
    holder = None

    def hold() -> None:
        workers.append(threading.current_thread())
        loop.call_soon_threadsafe(busy.set)
        release.wait(timeout=5)

    def interrupted_driver(connection) -> bool:  # noqa: ANN001
        return _ARMED.is_set() and bool(drivers) and connection is drivers[0]

    async def recording_close(connection) -> None:
        if interrupted_driver(connection):  # SQLAlchemy's shielded graceful close
            closes.append(asyncio.current_task())
            close_entered.set()
        await close(connection)

    def recording_stop(connection):  # noqa: ANN001, ANN202
        if interrupted_driver(connection):  # SQLAlchemy's force stop after the 2nd cancel
            force_stopped.set()
        return stop(connection)

    async def pause_stepped_read(cursor):
        nonlocal holder
        if cursor.connection.in_transaction and holder is None:
            paused.append(id(cursor._cursor))
            drivers.append(cursor._conn)
            holder = asyncio.create_task(cursor._conn._execute(hold))
            await busy.wait()
            stepped.set()
        # Queued behind the held worker, so the cancel interrupts this driver call.
        return await fetchall(cursor)

    monkeypatch.setattr(aiosqlite.Cursor, "fetchall", pause_stepped_read)
    monkeypatch.setattr(aiosqlite.Connection, "close", recording_close)
    monkeypatch.setattr(aiosqlite.Connection, "stop", recording_stop)
    writer = asyncio.create_task(
        store.finalize_with_event(
            "parent",
            status="cancelled",
            allowed_current_statuses=["running"],
            event_type="run_cancelled",
        )
    )
    try:
        await asyncio.wait_for(stepped.wait(), timeout=2)
        _ARMED.set()
        writer.cancel()  # interrupts the read; the pool then starts the shielded close
        await asyncio.wait_for(close_entered.wait(), timeout=2)
        writer.cancel()  # lands on the shield, so SQLAlchemy force-stops the driver
        await asyncio.wait_for(force_stopped.wait(), timeout=2)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(writer, timeout=3)
        await asyncio.wait_for(holder, timeout=2)
        # The close task ends only after the worker's close result reached the loop, so
        # teardown never cancels it mid-close. It must end even though SQLAlchemy's force
        # stop came first: aiosqlite's own stop() in its finally is then a no-op.
        assert len(closes) == 1, closes
        assert closes[0] is not writer, "captured the writer, not the shielded close"
        done, _ = await asyncio.wait(closes, timeout=2)  # never cancels the close
        assert done == set(closes), "the graceful close did not finish after a force stop"
        assert not closes[0].cancelled(), "the graceful close was cancelled"
        closes[0].result()  # a close that failed fails the test
        await asyncio.to_thread(workers[0].join, 2)
        assert not workers[0].is_alive()
        kinds = [kind for kind, _ in _ORDER]
        assert _ORDER[0] == ("cursor_close", paused[0]), _ORDER
        assert kinds.index("rollback") < kinds.index("close"), _ORDER
    except BaseException as exc:
        failure = exc
        raise
    finally:
        release.set()
        _ARMED.clear()
        writer.cancel()
        await asyncio.gather(writer, return_exceptions=True)
        if holder is not None:
            await asyncio.gather(holder, return_exceptions=True)
        unfinished = await _settle(closes)  # only this test's close tasks
        if unfinished and failure is not None:
            failure.add_note(f"graceful close tasks still pending after cleanup: {unfinished}")
        await engine.dispose()
        # The cancelled terminate leaves SQLAlchemy's record to the garbage collector.
        writer = None
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The garbage collector", SAWarning)
            gc.collect()
    assert not unfinished, f"graceful close tasks still pending after cleanup: {unfinished}"
