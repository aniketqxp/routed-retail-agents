from typing import Annotated, Any, Literal, TypedDict, TypeVar

from langchain_core.messages import AnyMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import add_messages
from pydantic import BaseModel

from retail_ops_agents.config import RoutingMode
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.routing.model_router import ModelCallRecord

AgentName = Literal["policy_agent", "data_agent", "supply_agent"]
ResponseStyle = Literal["concise", "detailed"]

T = TypeVar("T")


class PlanStep(BaseModel):
    agent: AgentName
    task: str


class ToolCallRecord(BaseModel):
    agent: AgentName
    tool: str
    arguments: dict[str, Any]
    ok: bool
    output: str
    duration_ms: float


class Source(BaseModel):
    source: str
    section: str


class StepResult(BaseModel):
    agent: AgentName
    task: str
    answer: str
    completed: bool


def accumulate(existing: list[T], update: list[T] | None) -> list[T]:
    """Append within a turn; None clears what the previous turn left in the checkpoint."""
    return [] if update is None else [*existing, *update]


class RetailState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    plan: list[PlanStep]
    step_results: Annotated[list[StepResult], accumulate]
    tool_calls: Annotated[list[ToolCallRecord], accumulate]
    sources: Annotated[list[Source], accumulate]
    contexts: Annotated[list[str], accumulate]
    model_calls: Annotated[list[ModelCallRecord], accumulate]
    answer: str


def checkpoint_serializer() -> JsonPlusSerializer:
    """Serializer allowed to rebuild the state models stored in thread checkpoints."""
    # LangGraph refuses to revive types it was not told about; without this list
    # a resumed thread would come back with its records unreadable.
    models = (PlanStep, StepResult, ToolCallRecord, Source, ModelCallRecord)
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(model.__module__, model.__name__) for model in models]
    )


class TurnContext(BaseModel):
    """Per-request values that must not be checkpointed with the thread."""

    identity: CallerIdentity
    mode: RoutingMode
    response_style: ResponseStyle = "concise"


def turn_context(config: RunnableConfig) -> TurnContext:
    """Read the turn context the chat service placed in the run config."""
    return TurnContext.model_validate(config["configurable"]["turn"])
