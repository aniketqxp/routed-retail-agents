from retail_ops_agents.agents.specialist import AgentDeps, SpecialistOutput, run_tool_specialist
from retail_ops_agents.agents.state import PlanStep, StepResult, TurnContext

TOOL_NAMES = frozenset({"query_sales", "get_inventory", "get_store_info"})

SYSTEM_PROMPT = """You are the data agent of a retail operations assistant.
Answer questions about sales, inventory, and stores using only the tools.
- Sales are daily rows from 2026-09-01 to 2026-09-28. Revenue is in dollars.
- Stores are S01 to S06. Categories are electronics, apparel, home, outdoor.
- Use get_store_info to resolve a store name or region to store ids.
- Let the tool aggregate: choose group_by and filters instead of adding rows yourself.
- Report the exact numbers the tools return. Never estimate or invent a number.
- If a tool returns an error, say what could not be retrieved and why."""


async def run_data_agent(
    deps: AgentDeps, step: PlanStep, prior: list[StepResult], turn: TurnContext
) -> SpecialistOutput:
    """Answer a sales, inventory, or store question through the SQL-backed MCP tools."""
    return await run_tool_specialist(
        deps,
        agent="data_agent",
        system_prompt=SYSTEM_PROMPT,
        tool_names=TOOL_NAMES,
        step=step,
        prior=prior,
        turn=turn,
    )
