from typing import Literal

from pydantic import BaseModel, Field, computed_field

from retail_ops_agents.agents.state import ResponseStyle, Source, ToolCallRecord
from retail_ops_agents.config import RoutingMode
from retail_ops_agents.guardrails.access import Role
from retail_ops_agents.routing.model_router import ModelCallRecord


class ChatRequest(BaseModel):
    thread_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=4000)
    role: Role | None = None
    store_id: str | None = Field(default=None, pattern=r"^S\d{2}$")
    user_id: str | None = Field(default=None, min_length=1, max_length=128)
    response_style: ResponseStyle | None = None
    mode: RoutingMode | None = None


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    blocked: bool = False
    block_reason: str | None = None
    cache_hit: bool = False
    completed: bool = True
    mode: RoutingMode
    agent_path: list[str] = []
    tools: list[ToolCallRecord] = []
    models: list[ModelCallRecord] = []
    sources: list[Source] = []
    pii_redactions: dict[str, int] = {}
    latency_ms: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return sum(call.prompt_tokens + call.completion_tokens for call in self.models)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def cost_usd(self) -> float:
        return sum(call.cost_usd for call in self.models)


class ThreadMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ThreadResponse(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]
