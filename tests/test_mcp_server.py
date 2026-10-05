from typing import Any, cast

import pytest
from fastmcp import Client, FastMCP
from fastmcp.exceptions import ToolError
from neo4j import AsyncDriver
from psycopg_pool import AsyncConnectionPool

from retail_ops_agents.guardrails.access import TOOLS
from retail_ops_agents.mcp_server import server as server_module


class UnreachableSource:
    """Stands in for the pool and driver; any attribute access fails the test."""

    def __getattr__(self, name: str) -> Any:
        raise AssertionError(f"data source reached through '{name}'")


@pytest.fixture
def server() -> FastMCP:
    source = UnreachableSource()
    return server_module.build_server(cast(AsyncConnectionPool, source), cast(AsyncDriver, source))


def send_headers(monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]) -> None:
    monkeypatch.setattr(server_module, "get_http_headers", lambda **_: headers)


async def test_server_exposes_exactly_the_five_retail_tools(server: FastMCP) -> None:
    """REQ-05: the tool surface matches the access policy's allow list."""
    async with Client(server) as client:
        tools = await client.list_tools()

    assert {tool.name for tool in tools} == TOOLS
    assert all(tool.outputSchema for tool in tools)


async def test_tool_schemas_do_not_expose_caller_identity(server: FastMCP) -> None:
    """REQ-15: role is not a model-controlled argument."""
    async with Client(server) as client:
        tools = await client.list_tools()

    for tool in tools:
        assert "role" not in tool.inputSchema["properties"]


async def test_call_without_identity_headers_is_denied(
    server: FastMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-15: a missing role rejects the call before any query runs."""
    send_headers(monkeypatch, {})

    async with Client(server) as client:
        with pytest.raises(ToolError, match="access denied"):
            await client.call_tool("get_store_info", {})


async def test_store_manager_is_denied_another_stores_inventory(
    server: FastMCP, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-15: the server enforces store scope from headers, not from arguments."""
    send_headers(monkeypatch, {"x-caller-role": "store_manager", "x-caller-store": "S03"})

    async with Client(server) as client:
        with pytest.raises(ToolError, match="access denied"):
            await client.call_tool("get_inventory", {"store_id": "S01"})


async def test_denied_call_is_logged(
    server: FastMCP, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """REQ-15: refusals leave a log record naming the tool and role."""
    send_headers(monkeypatch, {"x-caller-role": "intern"})

    async with Client(server) as client:
        with pytest.raises(ToolError):
            await client.call_tool("query_sales", {})

    assert any(
        "tool=query_sales" in record.getMessage() and "role=intern" in record.getMessage()
        for record in caplog.records
    )
