from collections.abc import AsyncIterator
from datetime import date

import psycopg
import pytest
from psycopg_pool import AsyncConnectionPool

from retail_ops_agents.config import get_settings
from retail_ops_agents.mcp_server.retail_queries import fetch_inventory, fetch_sales, fetch_stores

pytestmark = pytest.mark.integration


@pytest.fixture
async def pool() -> AsyncIterator[AsyncConnectionPool]:
    async with AsyncConnectionPool(
        get_settings().postgres_readonly_dsn, min_size=1, max_size=2, open=False
    ) as connection_pool:
        yield connection_pool


async def test_inventory_filter_returns_only_rows_below_safety_stock(
    pool: AsyncConnectionPool,
) -> None:
    """REQ-05: get_inventory supports the below-safety-stock filter."""
    rows = await fetch_inventory(pool, store_id="S03", sku=None, below_safety_stock=True)

    assert [row.sku for row in rows] == ["APP-2003", "ELEC-1001", "HOME-3001", "OUT-4003"]
    assert all(row.on_hand < row.safety_stock for row in rows)


async def test_sales_grouped_by_store_covers_every_store_in_range(
    pool: AsyncConnectionPool,
) -> None:
    """REQ-05: query_sales aggregates by the requested grouping."""
    rows = await fetch_sales(
        pool,
        group_by="store",
        store_id=None,
        sku="ELEC-1001",
        category=None,
        start_date=date(2026, 9, 1),
        end_date=date(2026, 9, 7),
        limit=20,
    )

    assert {row.group_key for row in rows} == {"S01", "S02", "S03", "S04", "S05", "S06"}
    assert rows == sorted(rows, key=lambda row: -row.revenue)


async def test_store_lookup_by_region_is_case_insensitive(pool: AsyncConnectionPool) -> None:
    """REQ-05: get_store_info filters by region."""
    rows = await fetch_stores(pool, store_id=None, region="ontario")

    assert [row.store_id for row in rows] == ["S01", "S02", "S06"]


async def test_readonly_role_cannot_write_even_without_the_validator() -> None:
    """REQ-16: the database role itself refuses writes."""
    connection = await psycopg.AsyncConnection.connect(get_settings().postgres_readonly_dsn)
    async with connection:
        with pytest.raises(
            (psycopg.errors.ReadOnlySqlTransaction, psycopg.errors.InsufficientPrivilege)
        ):
            await connection.execute("DELETE FROM retail.sales")
