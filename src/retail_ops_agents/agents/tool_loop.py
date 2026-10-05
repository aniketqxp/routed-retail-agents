import time
from collections.abc import Sequence

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, ToolException
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel

from retail_ops_agents.agents.state import AgentName, ToolCallRecord
from retail_ops_agents.observability.tracing import Tracer
from retail_ops_agents.routing.model_config import Tier
from retail_ops_agents.routing.model_router import (
    Message,
    ModelCallRecord,
    ModelRouter,
    ToolRequest,
)

# Bounds what one tool result can add to the next prompt under free-tier token limits.
MAX_TOOL_OUTPUT_CHARS = 6000

_BUDGET_EXHAUSTED = (
    "The tool budget for this task is used up. Answer from the tool results above "
    "and state plainly which part of the task could not be resolved."
)


class ToolLoopResult(BaseModel):
    answer: str
    completed: bool
    tool_calls: list[ToolCallRecord]
    model_calls: list[ModelCallRecord]


def _tool_message_text(message: ToolMessage) -> str:
    if isinstance(message.content, str):
        return message.content
    return "\n".join(
        block if isinstance(block, str) else str(block.get("text", "")) for block in message.content
    )


async def _execute(
    call: ToolRequest, tools: dict[str, BaseTool], agent: AgentName, tracer: Tracer
) -> ToolCallRecord:
    started = time.perf_counter()
    with tracer.observation(call.name, "tool", call.arguments) as observation:
        tool = tools.get(call.name)
        if tool is None:
            ok, output = False, f"error: unknown tool '{call.name}'"
        elif call.parse_error is not None:
            ok, output = False, f"error: {call.parse_error}"
        else:
            try:
                message = await tool.ainvoke(
                    {"type": "tool_call", "id": call.id, "name": call.name, "args": call.arguments}
                )
            except ToolException as error:
                ok, output = False, f"error: {error}"
            else:
                ok, output = True, _tool_message_text(message)
        if len(output) > MAX_TOOL_OUTPUT_CHARS:
            output = output[:MAX_TOOL_OUTPUT_CHARS] + "\n[truncated]"
        observation.record(output=output, error=None if ok else output)
    return ToolCallRecord(
        agent=agent,
        tool=call.name,
        arguments=call.arguments,
        ok=ok,
        output=output,
        duration_ms=(time.perf_counter() - started) * 1000,
    )


async def run_tool_loop(
    *,
    router: ModelRouter,
    tracer: Tracer,
    agent: AgentName,
    tier: Tier,
    system_prompt: str,
    task: str,
    tools: Sequence[BaseTool],
    max_iterations: int,
) -> ToolLoopResult:
    """Let the model call tools until it answers or the iteration budget runs out."""
    by_name = {tool.name: tool for tool in tools}
    schemas = [convert_to_openai_tool(tool) for tool in tools]
    messages: list[Message] = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": task},
    ]
    tool_calls: list[ToolCallRecord] = []
    model_calls: list[ModelCallRecord] = []

    async def ask(*, with_tools: bool) -> tuple[str, list[ToolRequest], Message]:
        with tracer.observation(f"{agent}.model", "generation", messages[-1]) as observation:
            reply = await router.complete(
                messages, tier=tier, step=agent, tools=schemas if with_tools else None
            )
            observation.record(
                output=reply.content or [call.name for call in reply.tool_calls],
                usage=reply.record,
            )
        model_calls.append(reply.record)
        return reply.content, reply.tool_calls, reply.message

    for _ in range(max_iterations):
        content, requested, assistant_message = await ask(with_tools=True)
        if not requested:
            return ToolLoopResult(
                answer=content,
                completed=bool(content.strip()),
                tool_calls=tool_calls,
                model_calls=model_calls,
            )
        messages.append(assistant_message)
        for call in requested:
            record = await _execute(call, by_name, agent, tracer)
            tool_calls.append(record)
            messages.append({"role": "tool", "tool_call_id": call.id, "content": record.output})

    messages.append({"role": "user", "content": _BUDGET_EXHAUSTED})
    content, _, _ = await ask(with_tools=False)
    return ToolLoopResult(
        answer=content, completed=False, tool_calls=tool_calls, model_calls=model_calls
    )
