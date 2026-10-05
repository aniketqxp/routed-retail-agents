from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.sessions import StreamableHttpConnection

from retail_ops_agents.guardrails.access import ROLE_HEADER, STORE_HEADER, CallerIdentity


async def load_mcp_tools(server_url: str, identity: CallerIdentity) -> list[BaseTool]:
    """Load the MCP server's tools, bound to connections that carry the caller's identity."""
    headers = {
        name: value
        for name, value in ((ROLE_HEADER, identity.role), (STORE_HEADER, identity.store_id))
        if value
    }
    connection = StreamableHttpConnection(
        transport="streamable_http", url=server_url, headers=headers
    )
    # Tool errors are raised, not folded into the result, so the loop can record ok=False.
    client = MultiServerMCPClient({"retail": connection}, handle_tool_errors=False)
    return await client.get_tools()
