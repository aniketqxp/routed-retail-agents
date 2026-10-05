import asyncio
import time

from retail_ops_agents.agents.specialist import (
    STYLE_INSTRUCTIONS,
    AgentDeps,
    SpecialistOutput,
    task_with_prior_results,
)
from retail_ops_agents.agents.state import PlanStep, Source, StepResult, ToolCallRecord, TurnContext

RETRIEVAL_TOOL = "search_policies"

SYSTEM_PROMPT = """You are the policy agent of a retail operations assistant.
Answer the question using only the policy excerpts provided.
- Quote the concrete numbers, limits, and time windows the excerpts state.
- Cite the source file of each fact in square brackets, for example [returns-and-refunds.md].
- If the excerpts do not cover the question, say that the policies do not cover it."""


async def run_policy_agent(
    deps: AgentDeps, step: PlanStep, prior: list[StepResult], turn: TurnContext
) -> SpecialistOutput:
    """Answer a policy question from retrieved policy sections and return their sources."""
    started = time.perf_counter()
    with deps.tracer.observation(RETRIEVAL_TOOL, "tool", step.task) as observation:
        # Embedding the query is CPU-bound; keep it off the event loop.
        chunks = await asyncio.to_thread(deps.search_policies, step.task, deps.retrieval_top_k)
        observation.record(output=[f"{chunk.source}#{chunk.section}" for chunk in chunks])
    retrieval = ToolCallRecord(
        agent="policy_agent",
        tool=RETRIEVAL_TOOL,
        arguments={"query": step.task, "k": deps.retrieval_top_k},
        ok=True,
        output="\n".join(f"{chunk.source}#{chunk.section}" for chunk in chunks),
        duration_ms=(time.perf_counter() - started) * 1000,
    )

    task = task_with_prior_results(step, prior)
    decision = await deps.classifier.assign_tier(step.task, step="policy_agent", mode=turn.mode)
    excerpts = "\n\n".join(f"[{chunk.source}] {chunk.text}" for chunk in chunks)
    messages = [
        {
            "role": "system",
            "content": f"{SYSTEM_PROMPT}\n{STYLE_INSTRUCTIONS[turn.response_style]}",
        },
        {"role": "user", "content": f"Policy excerpts:\n{excerpts}\n\nQuestion: {task}"},
    ]
    with deps.tracer.observation("policy_agent.model", "generation", task) as observation:
        reply = await deps.router.complete(messages, tier=decision.tier, step="policy_agent")
        observation.record(output=reply.content, usage=reply.record)

    classifier_calls = [decision.record] if decision.record else []
    return SpecialistOutput(
        result=StepResult(
            agent="policy_agent",
            task=step.task,
            answer=reply.content,
            completed=bool(reply.content.strip()),
        ),
        tool_calls=[retrieval],
        model_calls=[*classifier_calls, reply.record],
        sources=[Source(source=chunk.source, section=chunk.section) for chunk in chunks],
        contexts=[chunk.text for chunk in chunks],
    )
