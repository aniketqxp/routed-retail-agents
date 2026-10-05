from pathlib import Path

import pytest
from langchain_core.tools import BaseTool, StructuredTool, ToolException

from retail_ops_agents.agents.state import accumulate
from retail_ops_agents.agents.tool_loop import (
    MAX_TOOL_OUTPUT_CHARS,
    ToolLoopResult,
    run_tool_loop,
)
from retail_ops_agents.observability.tracing import JsonlTracer
from tests.scripted_router import ScriptedRouter, tool_call


async def _get_inventory(store_id: str) -> str:
    if store_id != "S03":
        raise ToolException("access denied: store_manager of S03 cannot read S01")
    return '[{"sku": "ELEC-1001", "on_hand": 23, "safety_stock": 40}]'


async def _dump_rows(count: int) -> str:
    return "x" * count


TOOLS: list[BaseTool] = [
    StructuredTool.from_function(
        coroutine=_get_inventory, name="get_inventory", description="Stock per store."
    ),
    StructuredTool.from_function(coroutine=_dump_rows, name="dump_rows", description="Rows."),
]


@pytest.fixture
def tracer(tmp_path: Path) -> JsonlTracer:
    return JsonlTracer(tmp_path)


async def run(
    router: ScriptedRouter, tracer: JsonlTracer, max_iterations: int = 3
) -> ToolLoopResult:
    return await run_tool_loop(
        router=router,
        tracer=tracer,
        agent="data_agent",
        tier="small",
        system_prompt="You answer with tools.",
        task="What is below safety stock at S03?",
        tools=TOOLS,
        max_iterations=max_iterations,
    )


async def test_tool_result_is_fed_back_and_the_final_answer_returned(
    tracer: JsonlTracer,
) -> None:
    """REQ-03: the agent calls a tool, reads its result, then answers."""
    router = ScriptedRouter(
        {"data_agent": [[tool_call("get_inventory", store_id="S03")], "ELEC-1001 is below."]}
    )

    result = await run(router, tracer)

    assert (result.answer, result.completed) == ("ELEC-1001 is below.", True)
    assert [(call.tool, call.ok) for call in result.tool_calls] == [("get_inventory", True)]
    assert len(result.model_calls) == 2
    second_request = router.requests[1]["messages"]
    assert second_request[-1]["role"] == "tool"
    assert "ELEC-1001" in second_request[-1]["content"]


async def test_tool_error_is_returned_to_the_model_and_recorded_as_failed(
    tracer: JsonlTracer,
) -> None:
    """REQ-15: an access error becomes a failed tool record the model can react to."""
    router = ScriptedRouter(
        {"data_agent": [[tool_call("get_inventory", store_id="S01")], "I cannot access S01."]}
    )

    result = await run(router, tracer)

    assert result.tool_calls[0].ok is False
    assert "access denied" in result.tool_calls[0].output
    assert "access denied" in router.requests[1]["messages"][-1]["content"]


async def test_unknown_tool_request_is_answered_with_an_error(tracer: JsonlTracer) -> None:
    """REQ-03: a hallucinated tool name does not crash the step."""
    router = ScriptedRouter({"data_agent": [[tool_call("run_sql", sql="DROP TABLE x")], "ok"]})

    result = await run(router, tracer)

    assert (result.tool_calls[0].ok, result.tool_calls[0].output) == (
        False,
        "error: unknown tool 'run_sql'",
    )


async def test_iteration_limit_ends_the_step_as_incomplete(tracer: JsonlTracer) -> None:
    """REQ-03: a step that keeps calling tools stops at the limit and says what is missing."""
    looping = [tool_call("get_inventory", store_id="S03")]
    router = ScriptedRouter({"data_agent": [looping, looping, "Could not finish."]})

    result = await run(router, tracer, max_iterations=2)

    assert (result.answer, result.completed) == ("Could not finish.", False)
    assert len(result.tool_calls) == 2
    assert router.requests[-1]["tools"] is None


async def test_oversized_tool_output_is_truncated(tracer: JsonlTracer) -> None:
    """NFR-02: one tool result cannot exhaust the per-minute token budget."""
    router = ScriptedRouter(
        {"data_agent": [[tool_call("dump_rows", count=MAX_TOOL_OUTPUT_CHARS * 2)], "done"]}
    )

    result = await run(router, tracer)

    assert result.tool_calls[0].output.endswith("[truncated]")
    assert len(result.tool_calls[0].output) < MAX_TOOL_OUTPUT_CHARS + 20


def test_accumulator_appends_within_a_turn_and_clears_on_none() -> None:
    """REQ-11: per-turn records do not leak into the next turn of a thread."""
    assert accumulate([1], [2, 3]) == [1, 2, 3]
    assert accumulate([1, 2], None) == []
