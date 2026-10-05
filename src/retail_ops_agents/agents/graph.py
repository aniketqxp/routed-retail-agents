from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from retail_ops_agents.agents.data_agent import run_data_agent
from retail_ops_agents.agents.policy_agent import run_policy_agent
from retail_ops_agents.agents.specialist import AgentDeps, SpecialistOutput
from retail_ops_agents.agents.state import (
    AgentName,
    PlanStep,
    RetailState,
    StepResult,
    TurnContext,
    turn_context,
)
from retail_ops_agents.agents.supervisor import plan_turn, synthesize
from retail_ops_agents.agents.supply_agent import run_supply_agent

Specialist = Callable[
    [AgentDeps, PlanStep, list[StepResult], TurnContext], Awaitable[SpecialistOutput]
]

SPECIALISTS: dict[AgentName, Specialist] = {
    "policy_agent": run_policy_agent,
    "data_agent": run_data_agent,
    "supply_agent": run_supply_agent,
}


def turn_input(message: str) -> dict[str, Any]:
    """Graph input for a new turn: the user message plus a reset of every per-turn list."""
    return {
        "messages": [HumanMessage(message)],
        "step_results": None,
        "tool_calls": None,
        "sources": None,
        "contexts": None,
        "model_calls": None,
    }


def _next_node(state: RetailState) -> Literal["specialist", "finalize"]:
    return "specialist" if len(state["step_results"]) < len(state["plan"]) else "finalize"


def build_graph(
    deps: AgentDeps, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[RetailState, Any, Any, Any]:
    """Compile supervisor -> specialist (once per plan step) -> finalize."""

    async def supervisor(state: RetailState, config: RunnableConfig) -> dict[str, Any]:
        outcome = await plan_turn(deps, state["messages"], turn_context(config))
        return {
            "plan": outcome.plan.steps,
            "answer": outcome.plan.reply,
            "model_calls": outcome.model_calls,
        }

    async def specialist(state: RetailState, config: RunnableConfig) -> dict[str, Any]:
        step = state["plan"][len(state["step_results"])]
        with deps.tracer.observation(step.agent, "agent", step.task) as observation:
            output = await SPECIALISTS[step.agent](
                deps, step, state["step_results"], turn_context(config)
            )
            observation.record(output=output.result.answer)
        return {
            "step_results": [output.result],
            "tool_calls": output.tool_calls,
            "sources": output.sources,
            "contexts": output.contexts,
            "model_calls": output.model_calls,
        }

    async def finalize(state: RetailState, config: RunnableConfig) -> dict[str, Any]:
        results = state["step_results"]
        if len(results) > 1:
            question = state["messages"][-1].text
            answer, record = await synthesize(deps, question, results, turn_context(config))
            return {"answer": answer, "messages": [AIMessage(answer)], "model_calls": [record]}
        answer = results[0].answer if results else state["answer"]
        return {"answer": answer, "messages": [AIMessage(answer)]}

    builder = StateGraph(RetailState)
    builder.add_node("supervisor", supervisor)
    builder.add_node("specialist", specialist)
    builder.add_node("finalize", finalize)
    builder.add_edge(START, "supervisor")
    builder.add_conditional_edges("supervisor", _next_node)
    builder.add_conditional_edges("specialist", _next_node)
    builder.add_edge("finalize", END)
    return builder.compile(checkpointer=checkpointer)
