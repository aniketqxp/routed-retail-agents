from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from langchain_core.tools import BaseTool
from pydantic import BaseModel

from retail_ops_agents.agents.state import (
    AgentName,
    PlanStep,
    ResponseStyle,
    Source,
    StepResult,
    ToolCallRecord,
    TurnContext,
)
from retail_ops_agents.agents.tool_loop import run_tool_loop
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.observability.tracing import Tracer
from retail_ops_agents.retrieval.policy_chunks import PolicyChunk
from retail_ops_agents.routing.complexity import ComplexityClassifier
from retail_ops_agents.routing.model_router import ModelCallRecord, ModelRouter


@dataclass(frozen=True)
class AgentDeps:
    """Collaborators shared by the supervisor and the specialists."""

    router: ModelRouter
    classifier: ComplexityClassifier
    tracer: Tracer
    search_policies: Callable[[str, int], list[PolicyChunk]]
    load_tools: Callable[[CallerIdentity], Awaitable[list[BaseTool]]]
    max_tool_iterations: int
    retrieval_top_k: int
    history_window: int


STYLE_INSTRUCTIONS: dict[ResponseStyle, str] = {
    "concise": "Answer in a few sentences.",
    "detailed": "Answer thoroughly and include the supporting figures.",
}


class SpecialistOutput(BaseModel):
    result: StepResult
    tool_calls: list[ToolCallRecord] = []
    model_calls: list[ModelCallRecord] = []
    sources: list[Source] = []
    contexts: list[str] = []


def task_with_prior_results(step: PlanStep, prior: list[StepResult]) -> str:
    """Step task followed by what earlier steps of the same plan found."""
    if not prior:
        return step.task
    findings = "\n".join(f"- {result.agent}: {result.answer}" for result in prior)
    return f"{step.task}\n\nFindings from earlier steps:\n{findings}"


def caller_note(turn: TurnContext) -> str:
    """Prompt lines stating whose data the model may request and how long to answer."""
    identity = turn.identity
    style = STYLE_INSTRUCTIONS[turn.response_style]
    if identity.role == "store_manager" and identity.store_id:
        return (
            f"The caller is the store manager of {identity.store_id}. Pass "
            f"store_id='{identity.store_id}' on every sales and inventory call; other stores "
            f"are not accessible to this caller. If asked about another store, say so.\n{style}"
        )
    return f"The caller's role is {identity.role}.\n{style}"


async def run_tool_specialist(
    deps: AgentDeps,
    *,
    agent: AgentName,
    system_prompt: str,
    tool_names: frozenset[str],
    step: PlanStep,
    prior: list[StepResult],
    turn: TurnContext,
) -> SpecialistOutput:
    """Run a specialist that answers by calling a subset of the MCP tools."""
    task = task_with_prior_results(step, prior)
    # Tier follows the step's own task; pasted findings would inflate every later step.
    decision = await deps.classifier.assign_tier(step.task, step=agent, mode=turn.mode)
    tools = [tool for tool in await deps.load_tools(turn.identity) if tool.name in tool_names]
    loop = await run_tool_loop(
        router=deps.router,
        tracer=deps.tracer,
        agent=agent,
        tier=decision.tier,
        system_prompt=f"{system_prompt}\n{caller_note(turn)}",
        task=task,
        tools=tools,
        max_iterations=deps.max_tool_iterations,
    )
    classifier_calls = [decision.record] if decision.record else []
    return SpecialistOutput(
        result=StepResult(
            agent=agent, task=step.task, answer=loop.answer, completed=loop.completed
        ),
        tool_calls=loop.tool_calls,
        model_calls=[*classifier_calls, *loop.model_calls],
        contexts=[call.output for call in loop.tool_calls if call.ok],
    )
