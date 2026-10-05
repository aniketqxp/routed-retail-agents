import pytest
from langchain_core.tools import ToolException

from retail_ops_agents.agents.mcp_tools import load_mcp_tools
from retail_ops_agents.config import get_settings
from retail_ops_agents.guardrails.access import TOOLS, CallerIdentity

pytestmark = pytest.mark.integration


async def test_tools_load_over_http_and_carry_the_callers_identity() -> None:
    """REQ-05, REQ-15: identity headers reach the running MCP server with each call."""
    url = get_settings().mcp_server_url
    manager = CallerIdentity(role="store_manager", store_id="S03")

    tools = {tool.name: tool for tool in await load_mcp_tools(url, manager)}

    assert set(tools) == TOOLS
    own_store = await tools["get_inventory"].ainvoke({"store_id": "S03"})
    assert "S03" in str(own_store)
    with pytest.raises(ToolException, match="access denied"):
        await tools["get_inventory"].ainvoke({"store_id": "S01"})
