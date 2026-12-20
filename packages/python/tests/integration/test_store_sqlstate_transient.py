"""A Postgres SQLSTATE raised by the server decides retry, whatever SQLAlchemy wraps it in."""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from dendrux.runtime import durability
from tests.unit.test_store_raw_retries import SQLSTATE_AUDIT, expected_transient


@pytest.mark.parametrize("code", list(SQLSTATE_AUDIT))
async def test_server_sqlstate_matches_retry_audit(pg_test_url, code):
    # Codes come from the fixed SQLSTATE_AUDIT table, never from input.
    statement = (
        f"DO $$ BEGIN RAISE EXCEPTION 'PRIVATE_SQLSTATE_SENTINEL' USING ERRCODE = '{code}'; END $$"
    )
    engine = create_async_engine(pg_test_url)
    try:
        async with engine.connect() as conn:
            with pytest.raises(DBAPIError) as caught:
                await conn.execute(text(statement))
        assert getattr(caught.value.orig, "sqlstate", None) == code
        expected = expected_transient(code, caught.value)
        assert durability.is_transient_db_error(caught.value) is expected
    finally:
        await engine.dispose()
