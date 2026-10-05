import json
from pathlib import Path
from typing import Any

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from retail_ops_agents.agents.graph import build_graph, turn_input
from retail_ops_agents.agents.state import TurnContext, checkpoint_serializer
from retail_ops_agents.config import RoutingMode
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.routing.model_router import ModelCallError
from tests.agent_fakes import agent_deps
from tests.scripted_router import ScriptedRouter, tool_call

COMPOUND_QUESTION = (
    "Which of my products are below safety stock, and what is the policy for "
    "emergency replenishment?"
)
COMPOUND_PLAN = json.dumps(
    {
        "steps": [
            {"agent": "data_agent", "task": "List products below safety stock at S03."},
            {"agent": "policy_agent", "task": "What is the emergency replenishment policy?"},
        ]
    }
)


def run_config(thread_id: str, *, mode: RoutingMode = "routed") -> RunnableConfig:
    turn = TurnContext(
        identity=CallerIdentity(role="store_manager", store_id="S03"),
        mode=mode,
    )
    return {"configurable": {"thread_id": thread_id, "turn": turn.model_dump()}}


async def run_turn(router: ScriptedRouter, tmp_path: Path, message: str) -> dict[str, Any]:
    graph = build_graph(agent_deps(router, tmp_path))
    return await graph.ainvoke(turn_input(message), run_config("t1"))


async def test_compound_question_runs_both_specialists_in_order_and_synthesizes(
    tmp_path: Path,
) -> None:
    """REQ-01: a compound question runs every planned step in order, then one synthesis."""
    router = ScriptedRouter(
        {
            "supervisor.classify": ["complex"],
            "supervisor": [COMPOUND_PLAN],
            "data_agent": [
                [tool_call("get_inventory", store_id="S03", below_safety_stock=True)],
                "ELEC-1001 has 23 on hand against a safety stock of 40.",
            ],
            "policy_agent": ["Emergency replenishment applies below 50% of safety stock."],
            "synthesize": ["ELEC-1001 is below safety stock (23/40); emergency rules apply."],
        }
    )

    state = await run_turn(router, tmp_path, COMPOUND_QUESTION)

    assert [result.agent for result in state["step_results"]] == ["data_agent", "policy_agent"]
    assert [call.tool for call in state["tool_calls"]] == ["get_inventory", "search_policies"]
    assert state["answer"] == "ELEC-1001 is below safety stock (23/40); emergency rules apply."
    assert state["messages"][-1].text == state["answer"]
    assert state["sources"][0].source == "inventory-and-replenishment.md"
    assert router.steps_called() == [
        "supervisor.classify",
        "supervisor",
        "data_agent",
        "data_agent",
        "policy_agent",
        "synthesize",
    ]
    synthesis_request = router.requests[-1]
    assert synthesis_request["tier"] == "large"
    assert "23 on hand" in synthesis_request["messages"][1]["content"]
    assert len(state["model_calls"]) == 6
    assert router.requests[1]["tier"] == "large"


async def test_single_step_plan_returns_the_specialist_answer_without_synthesis(
    tmp_path: Path,
) -> None:
    """REQ-01: one specialist's answer is returned as is."""
    router = ScriptedRouter(
        {
            "supervisor": ['{"steps": [{"agent": "policy_agent", "task": "Return window?"}]}'],
            "policy_agent": ["30 days [returns-and-refunds.md]."],
        }
    )

    state = await run_turn(router, tmp_path, "What is the return window?")

    assert state["answer"] == "30 days [returns-and-refunds.md]."
    assert "synthesize" not in router.steps_called()


async def test_out_of_scope_question_gets_scope_reply_without_a_specialist(
    tmp_path: Path,
) -> None:
    """REQ-01: outside the three domains, no specialist runs."""
    router = ScriptedRouter(
        {"supervisor": ['{"steps": [], "reply": "I cover policies, sales, and suppliers."}']}
    )

    state = await run_turn(router, tmp_path, "Write me a poem about autumn.")

    assert state["answer"] == "I cover policies, sales, and suppliers."
    assert state["step_results"] == []
    assert router.steps_called() == ["supervisor"]


async def test_invalid_plan_is_repaired_once(tmp_path: Path) -> None:
    """REQ-01: a malformed plan gets one repair attempt that carries the parse error."""
    router = ScriptedRouter(
        {
            "supervisor": [
                '{"steps": [{"agent": "weather_agent", "task": "x"}]}',
                '```json\n{"steps": [{"agent": "policy_agent", "task": "Return window?"}]}\n```',
            ],
            "policy_agent": ["30 days."],
        }
    )

    state = await run_turn(router, tmp_path, "What is the return window?")

    assert state["answer"] == "30 days."
    assert "not a valid plan" in router.requests[1]["messages"][-1]["content"]


async def test_plan_that_stays_invalid_raises_model_call_error(tmp_path: Path) -> None:
    """REQ-01: the turn fails loudly instead of running an unparseable plan."""
    router = ScriptedRouter({"supervisor": ["not json", "still not json"]})

    with pytest.raises(ModelCallError, match="valid plan"):
        await run_turn(router, tmp_path, "What is the return window?")


async def test_second_turn_resets_turn_lists_and_keeps_thread_messages(tmp_path: Path) -> None:
    """REQ-11: messages persist across turns; per-turn records do not leak into the next."""
    router = ScriptedRouter(
        {
            "supervisor": [
                '{"steps": [{"agent": "policy_agent", "task": "Return window?"}]}',
                '{"steps": [{"agent": "policy_agent", "task": "Return window for electronics?"}]}',
            ],
            "supervisor.classify": ["simple"],
            "policy_agent": ["30 days.", "15 days for electronics."],
        }
    )
    graph = build_graph(agent_deps(router, tmp_path), InMemorySaver(serde=checkpoint_serializer()))

    await graph.ainvoke(turn_input("What is the return window?"), run_config("t1"))
    state = await graph.ainvoke(turn_input("And for electronics?"), run_config("t1"))

    assert [message.text for message in state["messages"]] == [
        "What is the return window?",
        "30 days.",
        "And for electronics?",
        "15 days for electronics.",
    ]
    assert len(state["step_results"]) == 1
    assert len(state["tool_calls"]) == 1
    second_plan_request = router.requests[3]["messages"]
    assert [message["role"] for message in second_plan_request] == [
        "system",
        "user",
        "assistant",
        "user",
    ]


async def test_baseline_mode_plans_on_the_large_tier(tmp_path: Path) -> None:
    """REQ-19: in baseline mode every model call uses the large tier."""
    router = ScriptedRouter(
        {
            "supervisor": ['{"steps": [{"agent": "policy_agent", "task": "Return window?"}]}'],
            "policy_agent": ["30 days."],
        }
    )
    graph = build_graph(agent_deps(router, tmp_path))

    await graph.ainvoke(turn_input("Return window?"), run_config("t1", mode="baseline"))

    assert {request["tier"] for request in router.requests} == {"large"}
