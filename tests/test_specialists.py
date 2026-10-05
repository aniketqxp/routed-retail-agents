from pathlib import Path

from retail_ops_agents.agents.data_agent import run_data_agent
from retail_ops_agents.agents.policy_agent import run_policy_agent
from retail_ops_agents.agents.state import PlanStep, StepResult, TurnContext
from retail_ops_agents.agents.supply_agent import run_supply_agent
from retail_ops_agents.guardrails.access import CallerIdentity
from tests.agent_fakes import EMERGENCY_CHUNK, agent_deps
from tests.scripted_router import ScriptedRouter, tool_call

ANALYST = TurnContext(identity=CallerIdentity(role="analyst"), mode="routed")
MANAGER_S03 = TurnContext(
    identity=CallerIdentity(role="store_manager", store_id="S03"), mode="routed"
)


async def test_policy_agent_answers_from_retrieved_sections_and_returns_sources(
    tmp_path: Path,
) -> None:
    """REQ-02: the policy answer is built from retrieved chunks and names its sources."""
    router = ScriptedRouter({"policy_agent": ["Below 50% of safety stock [inventory...]."]})
    step = PlanStep(agent="policy_agent", task="When does emergency replenishment apply?")

    output = await run_policy_agent(agent_deps(router, tmp_path), step, [], ANALYST)

    assert output.result.completed is True
    assert [(source.source, source.section) for source in output.sources] == [
        ("inventory-and-replenishment.md", "Emergency replenishment")
    ]
    assert EMERGENCY_CHUNK.text in output.tool_calls[0].output
    assert EMERGENCY_CHUNK.text in router.requests[0]["messages"][1]["content"]
    assert [call.tool for call in output.tool_calls] == ["search_policies"]


async def test_data_agent_is_offered_only_sql_backed_tools(tmp_path: Path) -> None:
    """REQ-03: the data agent cannot reach graph tools."""
    router = ScriptedRouter(
        {"data_agent": [[tool_call("query_sales", group_by="total")], "Revenue was 9600."]}
    )
    step = PlanStep(agent="data_agent", task="Total revenue?")

    output = await run_data_agent(agent_deps(router, tmp_path), step, [], ANALYST)

    offered = {tool["function"]["name"] for tool in router.requests[0]["tools"]}
    assert offered == {"query_sales", "get_inventory"}
    assert output.result.answer == "Revenue was 9600."
    assert output.tool_calls[0].output == '[{"group_key": "all", "units": 120, "revenue": 9600.0}]'


async def test_supply_agent_is_offered_only_graph_tools(tmp_path: Path) -> None:
    """REQ-04, REQ-07: supply tools only; the tier classifier's call is counted in the step."""
    router = ScriptedRouter(
        {
            "supply_agent.classify": ["simple"],
            "supply_agent": [[tool_call("impact_trace", region="Ontario")], "ELEC-1001 at S01."],
        }
    )
    step = PlanStep(agent="supply_agent", task="Impact of Ontario delay?")

    output = await run_supply_agent(agent_deps(router, tmp_path), step, [], ANALYST)

    first_agent_request = next(r for r in router.requests if r["step"] == "supply_agent")
    offered = {tool["function"]["name"] for tool in first_agent_request["tools"]}
    assert offered == {"supplier_lookup", "impact_trace"}
    assert first_agent_request["tier"] == "small"
    assert [(call.tool, call.ok) for call in output.tool_calls] == [("impact_trace", True)]
    assert output.model_calls[0].step == "supply_agent.classify"


async def test_store_manager_prompt_names_the_callers_store(tmp_path: Path) -> None:
    """REQ-15: the agent is told which store it may query, and denial is recorded."""
    router = ScriptedRouter(
        {"data_agent": [[tool_call("get_inventory", store_id="S01")], "S01 is not accessible."]}
    )
    step = PlanStep(agent="data_agent", task="Stock at S01?")

    output = await run_data_agent(agent_deps(router, tmp_path), step, [], MANAGER_S03)

    assert "store_id='S03'" in router.requests[0]["messages"][0]["content"]
    assert output.tool_calls[0].ok is False
    assert "access denied" in output.tool_calls[0].output


async def test_later_step_receives_findings_of_earlier_steps(tmp_path: Path) -> None:
    """REQ-01: results flow from one specialist to the next in a compound plan."""
    router = ScriptedRouter({"policy_agent": ["ELEC-1001 qualifies."]})
    prior = [
        StepResult(
            agent="data_agent", task="below safety", answer="ELEC-1001 has 23/40.", completed=True
        )
    ]
    step = PlanStep(agent="policy_agent", task="Does any item qualify for emergency stock?")

    await run_policy_agent(agent_deps(router, tmp_path), step, prior, ANALYST)

    assert "ELEC-1001 has 23/40." in router.requests[0]["messages"][1]["content"]


async def test_baseline_mode_runs_specialists_on_the_large_tier(tmp_path: Path) -> None:
    """REQ-19: baseline sends specialist steps to the large model."""
    router = ScriptedRouter({"data_agent": ["Revenue was 9600."]})
    step = PlanStep(agent="data_agent", task="Total revenue?")
    baseline = TurnContext(identity=CallerIdentity(role="analyst"), mode="baseline")

    output = await run_data_agent(agent_deps(router, tmp_path), step, [], baseline)

    assert router.requests[0]["tier"] == "large"
    assert [record.group for record in output.model_calls] == ["large"]
