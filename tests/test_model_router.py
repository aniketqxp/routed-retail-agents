from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr, ValidationError

from retail_ops_agents.config import Settings
from retail_ops_agents.routing.model_config import ModelsConfig, ModelSpec, load_models_config
from retail_ops_agents.routing.model_router import ModelCallError, ModelRouter

SMALL = "groq/openai/gpt-oss-20b"
LARGE = "gemini/gemini-3.8-flash"
RATE_LIMITED = "litellm.RateLimitError"
USER = [{"role": "user", "content": "hi"}]


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "groq_api_key": SecretStr("test-groq"),
        "gemini_api_key": SecretStr("test-gemini"),
    }
    return Settings(_env_file=None, **{**values, **overrides})


def config(small: list[ModelSpec], large: list[ModelSpec]) -> ModelsConfig:
    return ModelsConfig.model_validate(
        {
            "tiers": {"small": small, "large": large},
            "judge": [],
            "retry": {"num_retries": 0, "timeout_seconds": 5, "cooldown_seconds": 0},
        }
    )


def mocked(model: str, response: str) -> ModelSpec:
    return ModelSpec(model=model, params={"mock_response": response})


async def test_call_is_served_by_the_primary_model_of_the_tier() -> None:
    """REQ-08: a tier resolves to its first configured model."""
    router = ModelRouter(config([mocked(SMALL, "from small")], [mocked(LARGE, "x")]), settings())

    reply = await router.complete(USER, tier="small", step="data_agent")

    assert reply.content == "from small"
    assert reply.record.model == SMALL
    assert reply.record.used_fallback is False


async def test_rate_limited_primary_falls_back_to_the_next_model() -> None:
    """REQ-08: a rate limit on the primary is served by the fallback."""
    router = ModelRouter(
        config([mocked(SMALL, RATE_LIMITED), mocked(LARGE, "from fallback")], [mocked(LARGE, "x")]),
        settings(),
    )

    reply = await router.complete(USER, tier="small", step="data_agent")

    assert reply.content == "from fallback"
    assert reply.record.model == LARGE
    assert reply.record.used_fallback is True


async def test_exhausted_tier_raises_model_call_error() -> None:
    """REQ-08: when every model of the tier fails the caller gets one error type."""
    router = ModelRouter(
        config([mocked(SMALL, RATE_LIMITED)], [mocked(LARGE, RATE_LIMITED)]), settings()
    )

    with pytest.raises(ModelCallError, match="small"):
        await router.complete(USER, tier="small", step="supervisor")


async def test_usage_record_prices_tokens_with_the_answering_models_rates() -> None:
    """REQ-09: cost is tokens times the per-million prices of the model that answered."""
    spec = ModelSpec(
        model=SMALL,
        input_cost_per_million=2.0,
        output_cost_per_million=8.0,
        params={"mock_response": "priced"},
    )
    router = ModelRouter(config([spec], [mocked(LARGE, "x")]), settings())

    record = (await router.complete(USER, tier="small", step="policy_agent")).record

    expected = (record.prompt_tokens * 2.0 + record.completion_tokens * 8.0) / 1_000_000
    assert record.prompt_tokens > 0
    assert record.completion_tokens > 0
    assert record.cost_usd == pytest.approx(expected)
    assert record.latency_ms >= 0
    assert record.step == "policy_agent"


async def test_tool_calls_are_returned_with_parsed_arguments() -> None:
    """REQ-03: tool requests reach the agent loop as structured calls."""
    tool_call = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_inventory", "arguments": '{"store_id": "S03"}'},
    }
    spec = ModelSpec(model=SMALL, params={"mock_tool_calls": [tool_call]})
    router = ModelRouter(config([spec], [mocked(LARGE, "x")]), settings())

    reply = await router.complete(USER, tier="small", step="data_agent")

    assert [(call.name, call.arguments) for call in reply.tool_calls] == [
        ("get_inventory", {"store_id": "S03"})
    ]
    assert reply.message["role"] == "assistant"


async def test_models_of_unconfigured_providers_are_skipped() -> None:
    """REQ-08: one provider key is enough; its models take over the chain."""
    router = ModelRouter(
        config([mocked(SMALL, "x"), mocked(LARGE, "gemini answers")], [mocked(LARGE, "x")]),
        settings(groq_api_key=None),
    )

    reply = await router.complete(USER, tier="small", step="data_agent")

    assert reply.record.model == LARGE
    assert reply.record.used_fallback is False


async def test_group_without_any_configured_model_raises() -> None:
    """REQ-08: a missing judge chain fails at call time with a clear message."""
    router = ModelRouter(config([mocked(SMALL, "x")], [mocked(LARGE, "x")]), settings())

    assert router.available_groups() == {"small", "large"}
    with pytest.raises(ModelCallError, match="judge"):
        await router.complete(USER, tier="judge", step="judge")


def test_model_missing_from_the_pricing_map_needs_explicit_prices() -> None:
    """REQ-09: an unpriced model is a configuration error, not a zero-cost call."""
    with pytest.raises(ValidationError, match="pricing map"):
        ModelSpec(model="ollama_chat/some-local-model")


def test_shipped_models_yaml_is_valid_and_spans_two_model_families() -> None:
    """REQ-08: the shipped config defines both tiers across at least two providers."""
    shipped = load_models_config(Path("models.yaml"))

    providers = {spec.provider for chain in shipped.tiers.values() for spec in chain}
    assert {"groq", "gemini"} <= providers
    assert shipped.tiers["small"][0].model != shipped.tiers["large"][0].model
    small, large = shipped.tiers["small"][0], shipped.tiers["large"][0]
    assert small.cost_usd(1000, 1000) < large.cost_usd(1000, 1000)
