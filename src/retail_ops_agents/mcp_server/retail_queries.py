from datetime import date
from typing import Literal, get_args

from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel

from retail_ops_agents.mcp_server.readonly_sql import run_readonly_query

SalesGrouping = Literal["total", "store", "sku", "category", "date"]

_GROUP_EXPRESSIONS: dict[SalesGrouping, str] = {
    "total": "'all'",
    "store": "s.store_id",
    "sku": "s.sku",
    "category": "p.category",
    "date": "s.sale_date::text",
}


def _sales_statement(group_by: SalesGrouping) -> str:
    expression = _GROUP_EXPRESSIONS[group_by]
    # Only the whitelisted grouping expression is interpolated; every value is bound.
    return f"""
        SELECT {expression} AS group_key,
               SUM(s.units)::int AS units,
               SUM(s.revenue)::float8 AS revenue
        FROM retail.sales s
        JOIN retail.products p ON p.sku = s.sku
        WHERE (%(store_id)s::text IS NULL OR s.store_id = %(store_id)s)
          AND (%(sku)s::text IS NULL OR s.sku = %(sku)s)
          AND (%(category)s::text IS NULL OR lower(p.category) = lower(%(category)s))
          AND (%(start_date)s::date IS NULL OR s.sale_date >= %(start_date)s)
          AND (%(end_date)s::date IS NULL OR s.sale_date <= %(end_date)s)
        GROUP BY group_key
        ORDER BY revenue DESC, group_key
        LIMIT %(limit)s
    """  # noqa: S608


SALES_STATEMENTS: dict[SalesGrouping, str] = {
    grouping: _sales_statement(grouping) for grouping in get_args(SalesGrouping)
}

INVENTORY_STATEMENT = """
    SELECT i.store_id, i.sku, p.name AS product_name, i.on_hand, p.safety_stock,
           i.on_hand < p.safety_stock AS below_safety_stock
    FROM retail.inventory i
    JOIN retail.products p ON p.sku = i.sku
    WHERE (%(store_id)s::text IS NULL OR i.store_id = %(store_id)s)
      AND (%(sku)s::text IS NULL OR i.sku = %(sku)s)
      AND (NOT %(below_safety_stock)s OR i.on_hand < p.safety_stock)
    ORDER BY i.store_id, i.sku
"""

STORE_STATEMENT = """
    SELECT store_id, name, city, region, opened_on, floor_area_sqm
    FROM retail.stores
    WHERE (%(store_id)s::text IS NULL OR store_id = %(store_id)s)
      AND (%(region)s::text IS NULL OR lower(region) = lower(%(region)s))
    ORDER BY store_id
"""


class SalesRow(BaseModel):
    group_key: str
    units: int
    revenue: float


class InventoryRow(BaseModel):
    store_id: str
    sku: str
    product_name: str
    on_hand: int
    safety_stock: int
    below_safety_stock: bool


class StoreRow(BaseModel):
    store_id: str
    name: str
    city: str
    region: str
    opened_on: date
    floor_area_sqm: int


async def fetch_sales(
    pool: AsyncConnectionPool,
    *,
    group_by: SalesGrouping,
    store_id: str | None,
    sku: str | None,
    category: str | None,
    start_date: date | None,
    end_date: date | None,
    limit: int,
) -> list[SalesRow]:
    """Return units and revenue aggregated by the requested grouping."""
    rows = await run_readonly_query(
        pool,
        SALES_STATEMENTS[group_by],
        {
            "store_id": store_id,
            "sku": sku,
            "category": category,
            "start_date": start_date,
            "end_date": end_date,
            "limit": limit,
        },
    )
    return [SalesRow.model_validate(row) for row in rows]


async def fetch_inventory(
    pool: AsyncConnectionPool,
    *,
    store_id: str | None,
    sku: str | None,
    below_safety_stock: bool,
) -> list[InventoryRow]:
    """Return on-hand stock against safety stock for matching store/product pairs."""
    rows = await run_readonly_query(
        pool,
        INVENTORY_STATEMENT,
        {"store_id": store_id, "sku": sku, "below_safety_stock": below_safety_stock},
    )
    return [InventoryRow.model_validate(row) for row in rows]


async def fetch_stores(
    pool: AsyncConnectionPool, *, store_id: str | None, region: str | None
) -> list[StoreRow]:
    """Return store master data filtered by id or region."""
    rows = await run_readonly_query(pool, STORE_STATEMENT, {"store_id": store_id, "region": region})
    return [StoreRow.model_validate(row) for row in rows]
