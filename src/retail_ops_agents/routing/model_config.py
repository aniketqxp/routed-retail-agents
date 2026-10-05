from pathlib import Path
from typing import Any, Literal

import litellm
import yaml
from pydantic import BaseModel, Field, model_validator

Tier = Literal["small", "large"]
ModelGroup = Literal["small", "large", "judge"]

_TOKENS_PER_MILLION = 1_000_000


class ModelSpec(BaseModel):
    """One LiteLLM model. Prices default to LiteLLM's pricing map."""

    model: str
    input_cost_per_million: float | None = None
    output_cost_per_million: float | None = None
    params: dict[str, Any] = Field(default_factory=dict)

    @property
    def provider(self) -> str:
        return self.model.split("/", 1)[0]

    @model_validator(mode="after")
    def _resolve_prices(self) -> "ModelSpec":
        if self.input_cost_per_million is not None and self.output_cost_per_million is not None:
            return self
        mapped = litellm.model_cost.get(self.model)
        if mapped is None or "input_cost_per_token" not in mapped:
            raise ValueError(
                f"{self.model} is not in the LiteLLM pricing map; "
                "set input_cost_per_million and output_cost_per_million"
            )
        self.input_cost_per_million = mapped["input_cost_per_token"] * _TOKENS_PER_MILLION
        self.output_cost_per_million = mapped["output_cost_per_token"] * _TOKENS_PER_MILLION
        return self

    def cost_usd(self, prompt_tokens: int, completion_tokens: int) -> float:
        """List-price cost of one call."""
        if self.input_cost_per_million is None or self.output_cost_per_million is None:
            raise ValueError(f"{self.model} has no resolved prices")
        return (
            prompt_tokens * self.input_cost_per_million
            + completion_tokens * self.output_cost_per_million
        ) / _TOKENS_PER_MILLION


class RetrySettings(BaseModel):
    num_retries: int = Field(default=3, ge=0)
    timeout_seconds: float = Field(default=60, gt=0)
    cooldown_seconds: float = Field(default=20, ge=0)


class ModelsConfig(BaseModel):
    """Ordered model chains per group: the first entry is primary, the rest are fallbacks."""

    tiers: dict[Tier, list[ModelSpec]]
    judge: list[ModelSpec]
    max_output_tokens: int = Field(default=1024, gt=0)
    retry: RetrySettings = RetrySettings()

    @model_validator(mode="after")
    def _require_both_tiers(self) -> "ModelsConfig":
        missing = [tier for tier in ("small", "large") if not self.tiers.get(tier)]
        if missing:
            raise ValueError(f"models config has no models for tiers: {', '.join(missing)}")
        return self

    def chain(self, group: ModelGroup) -> list[ModelSpec]:
        return self.judge if group == "judge" else self.tiers[group]


def load_models_config(path: Path) -> ModelsConfig:
    """Parse and validate models.yaml."""
    return ModelsConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
