import json
import logging
import time
from typing import Any

import openai
from litellm.router import Router
from pydantic import BaseModel

from retail_ops_agents.config import Settings
from retail_ops_agents.routing.model_config import ModelGroup, ModelsConfig, ModelSpec

logger = logging.getLogger(__name__)

Message = dict[str, Any]


class ModelCallRecord(BaseModel):
    """Usage of one model call, attributed to the model that actually answered."""

    step: str
    group: ModelGroup
    model: str
    prompt_tokens: int
    completion_tokens: int
    cost_usd: float
    latency_ms: float
    used_fallback: bool


class ToolRequest(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any]
    parse_error: str | None = None


class ModelReply(BaseModel):
    content: str
    tool_calls: list[ToolRequest]
    # Assistant message as the provider returned it, for appending to the next request.
    message: Message
    record: ModelCallRecord

    def json_content(self) -> Any:
        """Decode the content as JSON. Raises json.JSONDecodeError."""
        # Some providers wrap JSON in a code fence even in JSON mode.
        body = self.content.strip().removeprefix("```json").removeprefix("```")
        return json.loads(body.removesuffix("```"))


class ModelCallError(Exception):
    """Every model configured for the group failed or none is configured."""


def _credentials(spec: ModelSpec, settings: Settings) -> dict[str, str] | None:
    """Connection parameters for the spec's provider, or None if it is not configured."""
    if spec.provider == "groq":
        key = settings.groq_api_key
        return {"api_key": key.get_secret_value()} if key and key.get_secret_value() else None
    if spec.provider == "gemini":
        key = settings.gemini_api_key
        return {"api_key": key.get_secret_value()} if key and key.get_secret_value() else None
    if spec.provider == "ollama_chat":
        return {"api_base": settings.ollama_api_base} if settings.ollama_api_base else None
    raise ValueError(f"no credential mapping for provider '{spec.provider}' ({spec.model})")


def _parse_tool_calls(raw_calls: list[Any] | None) -> list[ToolRequest]:
    requests = []
    for call in raw_calls or []:
        try:
            arguments = json.loads(call.function.arguments or "{}")
            parse_error = None if isinstance(arguments, dict) else "arguments are not an object"
        except json.JSONDecodeError as error:
            arguments, parse_error = {}, f"arguments are not valid JSON: {error}"
        requests.append(
            ToolRequest(
                id=call.id,
                name=call.function.name,
                arguments=arguments if parse_error is None else {},
                parse_error=parse_error,
            )
        )
    return requests


class ModelRouter:
    """Sends completions to the model chain of a group, with retries and ordered fallback."""

    def __init__(self, config: ModelsConfig, settings: Settings) -> None:
        self._max_output_tokens = config.max_output_tokens
        self._specs: dict[str, ModelSpec] = {}
        self._heads: dict[ModelGroup, str] = {}
        deployments: list[dict[str, Any]] = []
        fallbacks: list[dict[str, list[str]]] = []

        groups: tuple[ModelGroup, ...] = ("small", "large", "judge")
        for group in groups:
            names: list[str] = []
            for spec in config.chain(group):
                credentials = _credentials(spec, settings)
                if credentials is None:
                    logger.info("skipping %s for %s: provider not configured", spec.model, group)
                    continue
                name = f"{group}-{len(names)}"
                names.append(name)
                self._specs[name] = spec
                deployments.append(
                    {
                        "model_name": name,
                        "litellm_params": {"model": spec.model, **credentials, **spec.params},
                        "model_info": {"id": name},
                    }
                )
            if names:
                self._heads[group] = names[0]
                logger.info("%s chain: %s", group, " -> ".join(self._specs[n].model for n in names))
            if len(names) > 1:
                fallbacks.append({names[0]: names[1:]})

        # Each deployment has its own name because the Router load-balances
        # same-named deployments instead of trying them in order.
        self._router = Router(
            model_list=deployments,
            fallbacks=fallbacks,
            num_retries=config.retry.num_retries,
            timeout=config.retry.timeout_seconds,
            cooldown_time=config.retry.cooldown_seconds,
        )

    def available_groups(self) -> set[ModelGroup]:
        """Groups with at least one configured model."""
        return set(self._heads)

    async def complete(
        self,
        messages: list[Message],
        *,
        tier: ModelGroup,
        step: str,
        tools: list[dict[str, Any]] | None = None,
        json_mode: bool = False,
    ) -> ModelReply:
        """Run one completion on the group's chain and return content, tool calls, and usage."""
        head = self._heads.get(tier)
        if head is None:
            raise ModelCallError(f"no model is configured for '{tier}'; set a provider key")

        request: dict[str, Any] = {"messages": messages, "max_tokens": self._max_output_tokens}
        if tools:
            request["tools"] = tools
        if json_mode:
            request["response_format"] = {"type": "json_object"}

        started = time.perf_counter()
        try:
            # Annotated Any: the declared return type includes streaming wrappers
            # that cannot occur for a non-streaming request.
            response: Any = await self._router.acompletion(model=head, **request)
        except openai.OpenAIError as error:
            raise ModelCallError(f"all '{tier}' models failed at step '{step}': {error}") from error
        latency_ms = (time.perf_counter() - started) * 1000

        answered_by = response._hidden_params["model_id"]
        spec = self._specs[answered_by]
        message = response.choices[0].message
        record = ModelCallRecord(
            step=step,
            group=tier,
            model=spec.model,
            prompt_tokens=response.usage.prompt_tokens,
            completion_tokens=response.usage.completion_tokens,
            cost_usd=spec.cost_usd(response.usage.prompt_tokens, response.usage.completion_tokens),
            latency_ms=latency_ms,
            used_fallback=answered_by != head,
        )
        return ModelReply(
            content=message.content or "",
            tool_calls=_parse_tool_calls(message.tool_calls),
            message=message.model_dump(exclude_none=True),
            record=record,
        )
