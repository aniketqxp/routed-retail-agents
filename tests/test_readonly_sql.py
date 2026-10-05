from typing import Any, cast

import pytest
from psycopg_pool import AsyncConnectionPool

from retail_ops_agents.mcp_server.readonly_sql import (
    WriteAttemptError,
    assert_single_select,
    run_readonly_query,
)
from retail_ops_agents.mcp_server.retail_queries import (
    INVENTORY_STATEMENT,
    SALES_STATEMENTS,
    STORE_STATEMENT,
)


class UnreachablePool:
    """Fails the test if the executor touches the database."""

    def connection(self) -> Any:
        raise AssertionError("statement reached the connection pool")


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO retail.sales VALUES ('2026-09-01', 'S01', 'ELEC-1001', 1, 79.99)",
        "UPDATE retail.inventory SET on_hand = 0",
        "DELETE FROM retail.sales",
        "DROP TABLE retail.sales",
        "TRUNCATE retail.sales",
        "SELECT 1; DELETE FROM retail.sales",
        "WITH gone AS (DELETE FROM retail.sales RETURNING *) SELECT * FROM gone",
        "SELECT * INTO retail.copy FROM retail.sales",
        "/* SELECT */ DELETE FROM retail.sales",
    ],
)
def test_validator_rejects_statements_that_write(statement: str) -> None:
    """REQ-16: anything but a single SELECT is rejected."""
    with pytest.raises(WriteAttemptError):
        assert_single_select(statement)


@pytest.mark.parametrize(
    "statement", [*SALES_STATEMENTS.values(), INVENTORY_STATEMENT, STORE_STATEMENT]
)
def test_validator_accepts_every_shipped_query(statement: str) -> None:
    """REQ-16: the tool queries themselves are single SELECT statements."""
    assert_single_select(statement)


async def test_executor_rejects_a_write_before_opening_a_connection() -> None:
    """REQ-16: a rejected statement never reaches the database."""
    pool = cast(AsyncConnectionPool, UnreachablePool())

    with pytest.raises(WriteAttemptError):
        await run_readonly_query(pool, "DELETE FROM retail.sales", {})
