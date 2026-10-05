import asyncio
import logging
from datetime import date
from typing import Annotated, Any

from fastmcp import FastMCP
from fastmcp.exceptions import ToolError
from fastmcp.server.dependencies import get_http_headers
from neo4j import AsyncDriver, AsyncGraphDatabase
from psycopg_pool import AsyncConnectionPool
from pydantic import Field

from retail_ops_agents.config import get_settings
from retail_ops_agents.guardrails.access import (
    CallerIdentity,
    ToolAccessDeniedError,
    authorize_tool_call,
    store_scope,
)
from retail_ops_agents.mcp_server.retail_queries import (
    InventoryRow,
    SalesGrouping,
    SalesRow,
    StoreRow,
    fetch_inventory,
    fetch_sales,
    fetch_stores,
)
from retail_ops_agents.retrieval.supply_graph import (
    ImpactedProduct,
    SupplierRecord,
    lookup_suppliers,
    trace_impact,
)

logger = logging.getLogger(__name__)

ROLE_HEADER = "x-caller-role"
STORE_HEADER = "x-caller-store"

StoreId = Annotated[str | None, Field(description="Store id such as S01. Omit for all stores.")]
Sku = Annotated[str | None, Field(description="Product SKU such as ELEC-1001.")]


def _authorized_caller(tool: str, arguments: dict[str, Any]) -> CallerIdentity:
    # Identity comes from headers set by the API process. Tool arguments are
    # written by a model and cannot be trusted to state who is asking.
    headers = get_http_headers(include={ROLE_HEADER, STORE_HEADER})
    identity = CallerIdentity(
        role=headers.get(ROLE_HEADER) or None, store_id=headers.get(STORE_HEADER) or None
    )
    try:
        authorize_tool_call(identity, tool, arguments)
    except ToolAccessDeniedError as denied:
        logger.warning(
            "tool call denied: tool=%s role=%s store=%s reason=%s",
            tool,
            identity.role,
            identity.store_id,
            denied,
        )
        raise ToolError(f"access denied: {denied}") from denied
    return identity


def build_server(pool: AsyncConnectionPool, driver: AsyncDriver) -> FastMCP:
    """Create the MCP server with the five retail tools bound to the given data sources."""
    server: FastMCP = FastMCP(
        "retail-ops",
        instructions="Read-only retail sales, inventory, store, and supply chain data.",
        mask_error_details=True,
    )

    @server.tool
    async def query_sales(
        group_by: Annotated[
            SalesGrouping, Field(description="Dimension to aggregate units and revenue by.")
        ] = "total",
        store_id: StoreId = None,
        sku: Sku = None,
        category: Annotated[
            str | None, Field(description="One of electronics, apparel, home, outdoor.")
        ] = None,
        start_date: Annotated[
            date | None, Field(description="First sale date, inclusive, YYYY-MM-DD.")
        ] = None,
        end_date: Annotated[
            date | None, Field(description="Last sale date, inclusive, YYYY-MM-DD.")
        ] = None,
        limit: Annotated[int, Field(ge=1, le=100, description="Maximum groups returned.")] = 20,
    ) -> list[SalesRow]:
        """Aggregate daily sales into units and revenue, ordered by revenue descending."""
        _authorized_caller("query_sales", {"store_id": store_id})
        return await fetch_sales(
            pool,
            group_by=group_by,
            store_id=store_id,
            sku=sku,
            category=category,
            start_date=start_date,
            end_date=end_date,
            limit=limit,
        )

    @server.tool
    async def get_inventory(
        store_id: StoreId = None,
        sku: Sku = None,
        below_safety_stock: Annotated[
            bool, Field(description="Return only items whose on-hand count is below safety stock.")
        ] = False,
    ) -> list[InventoryRow]:
        """List on-hand stock and safety stock per store and product."""
        _authorized_caller("get_inventory", {"store_id": store_id})
        return await fetch_inventory(
            pool, store_id=store_id, sku=sku, below_safety_stock=below_safety_stock
        )

    @server.tool
    async def get_store_info(
        store_id: StoreId = None,
        region: Annotated[
            str | None, Field(description="Province name such as Ontario or Quebec.")
        ] = None,
    ) -> list[StoreRow]:
        """Return store name, city, region, opening date, and floor area."""
        _authorized_caller("get_store_info", {"store_id": store_id})
        return await fetch_stores(pool, store_id=store_id, region=region)

    @server.tool
    async def supplier_lookup(
        sku: Sku = None,
        supplier: Annotated[
            str | None, Field(description="Supplier id such as SUP-01, or part of its name.")
        ] = None,
        region: Annotated[
            str | None, Field(description="Region the supplier is located in.")
        ] = None,
    ) -> list[SupplierRecord]:
        """Find suppliers with their region and the products they supply."""
        _authorized_caller("supplier_lookup", {})
        return await lookup_suppliers(driver, sku=sku, supplier=supplier, region=region)

    @server.tool
    async def impact_trace(
        region: Annotated[
            str | None, Field(description="Region whose suppliers are disrupted.")
        ] = None,
        supplier: Annotated[
            str | None, Field(description="Disrupted supplier id or part of its name.")
        ] = None,
        store_id: Annotated[
            str | None, Field(description="Limit affected stores to this store id.")
        ] = None,
    ) -> list[ImpactedProduct]:
        """Trace a supplier or region disruption to affected products and the stores stocking them.

        Each product lists alternate suppliers; an empty list means it is sole-sourced.
        """
        if region is None and supplier is None:
            raise ToolError("impact_trace needs a region or a supplier")
        identity = _authorized_caller("impact_trace", {"store_id": store_id})
        return await trace_impact(
            driver, region=region, supplier=supplier, store_id=store_scope(identity) or store_id
        )

    return server


async def serve() -> None:
    """Open the read-only pool and graph driver, then serve MCP over streamable HTTP."""
    settings = get_settings()
    async with (
        AsyncConnectionPool(
            settings.postgres_readonly_dsn, min_size=1, max_size=4, open=False
        ) as pool,
        AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        ) as driver,
    ):
        await build_server(pool, driver).run_http_async(
            transport="http",
            host=settings.mcp_bind_host,
            port=settings.mcp_port,
            path="/mcp",
            show_banner=False,
            stateless_http=True,
        )


if __name__ == "__main__":
    logging.basicConfig(level=get_settings().log_level)
    asyncio.run(serve())
