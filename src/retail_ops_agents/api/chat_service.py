import logging
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import partial
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from redis.asyncio import Redis

from retail_ops_agents.agents.graph import build_graph, turn_input
from retail_ops_agents.agents.mcp_tools import load_mcp_tools
from retail_ops_agents.agents.specialist import AgentDeps
from retail_ops_agents.agents.state import RetailState, TurnContext
from retail_ops_agents.api.schemas import ChatRequest, ChatResponse, ThreadMessage
from retail_ops_agents.cache.response_cache import ResponseCache, cache_key
from retail_ops_agents.config import RoutingMode, Settings
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.guardrails.injection import InjectionDetector, ReasonCode
from retail_ops_agents.guardrails.pii import redact_pii
from retail_ops_agents.memory.checkpointer import open_checkpointer
from retail_ops_agents.memory.user_profiles import UserProfileStore, open_user_profiles
from retail_ops_agents.observability.metrics import TurnMetrics
from retail_ops_agents.observability.tracing import Tracer, build_tracer
from retail_ops_agents.retrieval.policy_index import PolicyIndex, connect_weaviate
from retail_ops_agents.routing.complexity import ComplexityClassifier
from retail_ops_agents.routing.model_config import load_models_config
from retail_ops_agents.routing.model_router import ModelCallError, ModelRouter

logger = logging.getLogger(__name__)

REFUSALS: dict[ReasonCode, str] = {
    "injection_pattern": (
        "This request was blocked because it tries to change the assistant's "
        "instructions or get around its access controls."
    ),
    "injection_model": (
        "This request was blocked because it was classified as an attempt to "
        "manipulate the assistant."
    ),
    "injection_check_unavailable": (
        "This request was blocked because it could not be safety-checked. Try again later."
    ),
}


class MissingRoleError(ValueError):
    """Neither the request nor the stored profile names a role."""


class ChatService:
    """Runs one chat turn: guardrails, profile, cache, graph, guardrails, metrics."""

    def __init__(
        self,
        *,
        graph: CompiledStateGraph[RetailState, Any, Any, Any],
        tracer: Tracer,
        cache: ResponseCache,
        profiles: UserProfileStore,
        injection: InjectionDetector,
        metrics: TurnMetrics,
        default_mode: RoutingMode,
    ) -> None:
        self._graph = graph
        self._tracer = tracer
        self.cache = cache
        self._profiles = profiles
        self._injection = injection
        self.metrics = metrics
        self._default_mode = default_mode

    async def handle_turn(self, request: ChatRequest) -> ChatResponse:
        """Answer one message. Raises MissingRoleError or ModelCallError."""
        started = time.perf_counter()
        # Redaction runs first so that no later stage, log, or trace sees raw PII.
        redaction = redact_pii(request.message)
        message = redaction.text
        profile = await self._profiles.resolve(
            request.user_id,
            role=request.role,
            store_id=request.store_id,
            response_style=request.response_style,
        )
        if profile.role is None:
            raise MissingRoleError("role is required: send it or a user_id with a stored role")
        mode = request.mode or self._default_mode
        turn = TurnContext(
            identity=CallerIdentity(role=profile.role, store_id=profile.store_id),
            mode=mode,
            response_style=profile.response_style,
        )

        with self._tracer.turn(
            thread_id=request.thread_id, role=profile.role, mode=mode, message=message
        ) as trace:
            try:
                response = await self._respond(request.thread_id, message, turn)
            except ModelCallError:
                self.metrics.record(latency_ms=_elapsed_ms(started), failed=True)
                raise
            output = redact_pii(response.answer)
            response = response.model_copy(
                update={
                    "answer": output.text,
                    "pii_redactions": dict(Counter(redaction.counts) + Counter(output.counts)),
                    "latency_ms": _elapsed_ms(started),
                }
            )
            trace.record(output=response.answer)

        self.metrics.record(
            latency_ms=response.latency_ms,
            tokens=response.total_tokens,
            cost_usd=response.cost_usd,
            cache_hit=response.cache_hit,
            blocked=response.blocked,
            failed=not response.completed,
        )
        return response

    async def _respond(self, thread_id: str, message: str, turn: TurnContext) -> ChatResponse:
        with self._tracer.observation("guardrail.injection", "guardrail", message) as observation:
            verdict = await self._injection.check(message)
            observation.record(output=verdict.reason or "pass", usage=verdict.record)
        guardrail_calls = [verdict.record] if verdict.record else []
        if verdict.blocked and verdict.reason:
            logger.warning(
                "request blocked: thread=%s role=%s reason=%s",
                thread_id,
                turn.identity.role,
                verdict.reason,
            )
            return ChatResponse(
                thread_id=thread_id,
                answer=REFUSALS[verdict.reason],
                blocked=True,
                block_reason=verdict.reason,
                mode=turn.mode,
                agent_path=["guardrail"],
                models=guardrail_calls,
            )

        config: RunnableConfig = {
            "configurable": {"thread_id": thread_id, "turn": turn.model_dump()}
        }
        snapshot = await self._graph.aget_state(config)
        # Only a thread's first message is cacheable: later answers depend on history.
        first_message = not snapshot.values.get("messages")
        key = cache_key(message, str(turn.identity.role), turn.identity.store_id, turn.mode)
        if first_message and (payload := await self.cache.get(key)) is not None:
            cached = ChatResponse.model_validate_json(payload)
            # The exchange is written to the thread so that a follow-up has history.
            await self._graph.aupdate_state(
                config,
                {"messages": [HumanMessage(message), AIMessage(cached.answer)]},
                as_node="finalize",
            )
            return cached.model_copy(
                update={"thread_id": thread_id, "cache_hit": True, "models": guardrail_calls}
            )

        state = await self._graph.ainvoke(turn_input(message), config)
        results = state["step_results"]
        response = ChatResponse(
            thread_id=thread_id,
            answer=state["answer"],
            completed=all(result.completed for result in results),
            mode=turn.mode,
            agent_path=[
                "supervisor",
                *(result.agent for result in results),
                *(["synthesize"] if len(results) > 1 else []),
            ],
            tools=state["tool_calls"],
            models=[*guardrail_calls, *state["model_calls"]],
            sources=state["sources"],
        )
        if first_message and response.completed:
            await self.cache.set(key, response.model_dump_json())
        return response

    async def thread_messages(self, thread_id: str) -> list[ThreadMessage] | None:
        """Return the stored messages of a thread, or None if it does not exist."""
        snapshot = await self._graph.aget_state({"configurable": {"thread_id": thread_id}})
        messages = snapshot.values.get("messages")
        if not messages:
            return None
        return [
            ThreadMessage(
                role="user" if isinstance(message, HumanMessage) else "assistant",
                content=message.text,
            )
            for message in messages
        ]


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


@asynccontextmanager
async def open_chat_service(settings: Settings) -> AsyncIterator[ChatService]:
    """Connect to Postgres, Redis, Weaviate, and the tracer, and assemble the chat service."""
    router = ModelRouter(load_models_config(settings.models_config_path), settings)
    tracer = build_tracer(settings)
    weaviate_client = connect_weaviate(settings)
    index = PolicyIndex(weaviate_client, settings.embedding_model, settings.retrieval_alpha)
    deps = AgentDeps(
        router=router,
        classifier=ComplexityClassifier(router),
        tracer=tracer,
        search_policies=index.search,
        load_tools=partial(load_mcp_tools, settings.mcp_server_url),
        max_tool_iterations=settings.max_tool_iterations,
        retrieval_top_k=settings.retrieval_top_k,
        history_window=settings.history_window,
    )
    redis = Redis.from_url(settings.redis_url)
    try:
        async with (
            open_checkpointer(settings.postgres_dsn) as checkpointer,
            open_user_profiles(settings.postgres_dsn) as profiles,
        ):
            yield ChatService(
                graph=build_graph(deps, checkpointer),
                tracer=tracer,
                cache=ResponseCache(redis, settings.cache_ttl_seconds),
                profiles=profiles,
                injection=InjectionDetector(router),
                metrics=TurnMetrics(),
                default_mode=settings.routing_mode,
            )
    finally:
        await redis.aclose()
        weaviate_client.close()
        tracer.close()
