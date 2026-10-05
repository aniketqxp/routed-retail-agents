import json
from typing import Any

from retail_ops_agents.routing.model_config import ModelGroup
from retail_ops_agents.routing.model_router import (
    Message,
    ModelCallError,
    ModelCallRecord,
    ModelReply,
    ModelRouter,
    ToolRequest,
)


def tool_call(name: str, **arguments: Any) -> ToolRequest:
    return ToolRequest(id=f"call_{name}", name=name, arguments=arguments)


class ScriptedRouter(ModelRouter):
    """Replays queued replies per step name and records every request it receives."""

    def __init__(self, script: dict[str, list[str | list[ToolRequest] | ModelCallError]]) -> None:
        # The parent constructor builds a LiteLLM Router; this double never calls a model.
        self._script = {step: list(replies) for step, replies in script.items()}
        self.requests: list[dict[str, Any]] = []

    def steps_called(self) -> list[str]:
        return [request["step"] for request in self.requests]

    async def complete(
        self,
        messages: list[Message],
        *,
        tier: ModelGroup,
        step: str,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> ModelReply:
        self.requests.append(
            {"step": step, "tier": tier, "messages": messages, "tools": tools, "json": json_mode}
        )
        queue = self._script.get(step)
        if not queue:
            raise AssertionError(f"no scripted reply left for step '{step}'")
        scripted = queue.pop(0)
        if isinstance(scripted, ModelCallError):
            raise scripted
        content = scripted if isinstance(scripted, str) else ""
        calls = scripted if isinstance(scripted, list) else []
        message: Message = {"role": "assistant", "content": content}
        if calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in calls
            ]
        return ModelReply(
            content=content,
            tool_calls=calls,
            message=message,
            record=ModelCallRecord(
                step=step,
                group=tier,
                model=f"scripted-{tier}",
                prompt_tokens=100,
                completion_tokens=20,
                cost_usd=0.001 if tier == "small" else 0.01,
                latency_ms=1.0,
                used_fallback=False,
            ),
        )
