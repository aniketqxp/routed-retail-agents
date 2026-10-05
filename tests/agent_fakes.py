from pathlib import Path

from langchain_core.tools import BaseTool, StructuredTool, ToolException

from retail_ops_agents.agents.specialist import AgentDeps
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.observability.tracing import JsonlTracer
from retail_ops_agents.retrieval.policy_chunks import PolicyChunk
from retail_ops_agents.routing.complexity import ComplexityClassifier
from tests.scripted_router import ScriptedRouter

EMERGENCY_CHUNK = PolicyChunk(
    source="inventory-and-replenishment.md",
    section="Emergency replenishment",
    text="Emergency replenishment applies below 50% of safety stock; delivery within 48 hours.",
)


def search_policies(query: str, k: int) -> list[PolicyChunk]:
    return [EMERGENCY_CHUNK][:k]


def fake_tools(identity: CallerIdentity) -> list[BaseTool]:
    """In-process stand-ins for the MCP tools that apply the same store scoping."""

    async def get_inventory(store_id: str | None = None, below_safety_stock: bool = False) -> str:
        if identity.role == "store_manager" and store_id != identity.store_id:
            raise ToolException("access denied: store_manager cannot read another store")
        return '[{"store_id": "S03", "sku": "ELEC-1001", "on_hand": 23, "safety_stock": 40}]'

    async def query_sales(group_by: str = "total", store_id: str | None = None) -> str:
        return '[{"group_key": "all", "units": 120, "revenue": 9600.0}]'

    async def supplier_lookup(sku: str | None = None) -> str:
        return '[{"supplier_id": "SUP-01", "name": "Maple Circuit Electronics"}]'

    async def impact_trace(region: str | None = None, supplier: str | None = None) -> str:
        return '[{"sku": "ELEC-1001", "alternate_suppliers": [], "stores": ["S01"]}]'

    return [
        StructuredTool.from_function(coroutine=function, name=name, description=name)
        for name, function in (
            ("get_inventory", get_inventory),
            ("query_sales", query_sales),
            ("supplier_lookup", supplier_lookup),
            ("impact_trace", impact_trace),
        )
    ]


def agent_deps(router: ScriptedRouter, traces_dir: Path, max_tool_iterations: int = 3) -> AgentDeps:
    async def load_tools(identity: CallerIdentity) -> list[BaseTool]:
        return fake_tools(identity)

    return AgentDeps(
        router=router,
        classifier=ComplexityClassifier(router),
        tracer=JsonlTracer(traces_dir),
        search_policies=search_policies,
        load_tools=load_tools,
        max_tool_iterations=max_tool_iterations,
        retrieval_top_k=4,
        history_window=6,
    )
