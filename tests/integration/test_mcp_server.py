from collections.abc import AsyncIterator

import pytest
from fastmcp import Client, FastMCP
from neo4j import AsyncGraphDatabase
from psycopg_pool import AsyncConnectionPool

from retail_ops_agents.config import get_settings
from retail_ops_agents.mcp_server import server as server_module

pytestmark = pytest.mark.integration


@pytest.fixture
async def server() -> AsyncIterator[FastMCP]:
    settings = get_settings()
    async with (
        AsyncConnectionPool(
            settings.postgres_readonly_dsn, min_size=1, max_size=2, open=False
        ) as pool,
        AsyncGraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password.get_secret_value()),
        ) as driver,
    ):
        yield server_module.build_server(pool, driver)


async def test_analyst_gets_typed_sales_rows(
    server: FastMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-05: query_sales returns structured rows for an authorized caller."""
    monkeypatch.setattr(server_module, "get_http_headers", lambda **_: {"x-caller-role": "analyst"})

    async with Client(server) as client:
        result = await client.call_tool("query_sales", {"group_by": "category"})

    rows = result.structured_content["result"]
    assert {row["group_key"] for row in rows} == {"electronics", "apparel", "home", "outdoor"}
    assert all(row["units"] > 0 and row["revenue"] > 0 for row in rows)


async def test_impact_trace_is_narrowed_to_the_managers_store(
    server: FastMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-15: a store manager sees only their own store in graph results."""
    monkeypatch.setattr(
        server_module,
        "get_http_headers",
        lambda **_: {"x-caller-role": "store_manager", "x-caller-store": "S03"},
    )

    async with Client(server) as client:
        result = await client.call_tool("impact_trace", {"region": "Ontario", "store_id": "S01"})

    products = result.structured_content["result"]
    assert products
    stores = {store["store_id"] for product in products for store in product["stores"]}
    assert stores == {"S03"}
