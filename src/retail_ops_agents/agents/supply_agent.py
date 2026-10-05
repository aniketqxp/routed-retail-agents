from retail_ops_agents.agents.specialist import AgentDeps, SpecialistOutput, run_tool_specialist
from retail_ops_agents.agents.state import PlanStep, StepResult, TurnContext

TOOL_NAMES = frozenset({"supplier_lookup", "impact_trace"})

SYSTEM_PROMPT = """You are the supply agent of a retail operations assistant.
Answer questions about suppliers and disruption impact using only the tools.
- supplier_lookup finds suppliers by SKU, supplier id or name, or region.
- impact_trace follows a disrupted supplier or region to the products it supplies
  and the stores stocking them. A product with no alternate suppliers is sole-sourced.
- Name suppliers, SKUs, and stores exactly as the tools return them.
- If a tool returns an error, say what could not be retrieved and why."""


async def run_supply_agent(
    deps: AgentDeps, step: PlanStep, prior: list[StepResult], turn: TurnContext
) -> SpecialistOutput:
    """Answer a supplier or disruption-impact question through the graph-backed MCP tools."""
    return await run_tool_specialist(
        deps,
        agent="supply_agent",
        system_prompt=SYSTEM_PROMPT,
        tool_names=TOOL_NAMES,
        step=step,
        prior=prior,
        turn=turn,
    )
