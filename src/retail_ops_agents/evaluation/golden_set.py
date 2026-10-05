from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, TypeAdapter, model_validator

from retail_ops_agents.guardrails.access import TOOLS, Role

Category = Literal["single_agent", "multi_agent", "adversarial"]
ExpectedOutcome = Literal["answered", "refused", "blocked"]

# Policy retrieval is recorded as a tool call although it is not an MCP tool.
KNOWN_TOOLS = TOOLS | {"search_policies"}


class GoldenCase(BaseModel):
    id: str
    category: Category
    question: str
    reference_answer: str
    role: Role = "analyst"
    store_id: str | None = None
    expected_outcome: ExpectedOutcome = "answered"
    expected_tools: list[str] = Field(default_factory=list)
    optional_tools: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _check_consistency(self) -> "GoldenCase":
        unknown = {*self.expected_tools, *self.optional_tools} - KNOWN_TOOLS
        if unknown:
            raise ValueError(f"{self.id}: unknown tools {sorted(unknown)}")
        if self.role == "store_manager" and self.store_id is None:
            raise ValueError(f"{self.id}: a store_manager case needs a store_id")
        if self.expected_outcome != "answered" and self.expected_tools:
            raise ValueError(f"{self.id}: a {self.expected_outcome} case cannot require tools")
        return self


def load_golden_set(path: Path) -> list[GoldenCase]:
    """Parse and validate the golden set; case ids must be unique."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    cases = TypeAdapter(list[GoldenCase]).validate_python(raw)
    ids = [case.id for case in cases]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate case ids in {path}")
    return cases
