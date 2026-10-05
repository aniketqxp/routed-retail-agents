from pathlib import Path

from fakeredis import FakeAsyncRedis
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from retail_ops_agents.agents.graph import build_graph
from retail_ops_agents.agents.state import checkpoint_serializer
from retail_ops_agents.api.chat_service import ChatService
from retail_ops_agents.cache.response_cache import ResponseCache
from retail_ops_agents.guardrails.injection import InjectionDetector
from retail_ops_agents.memory.user_profiles import UserProfileStore
from retail_ops_agents.observability.metrics import TurnMetrics
from retail_ops_agents.observability.tracing import JsonlTracer
from tests.agent_fakes import agent_deps
from tests.scripted_router import ScriptedRouter

POLICY_PLAN = '{"steps": [{"agent": "policy_agent", "task": "What is the return window?"}]}'


def chat_service(router: ScriptedRouter, tmp_path: Path) -> ChatService:
    deps = agent_deps(router, tmp_path)
    return ChatService(
        graph=build_graph(deps, InMemorySaver(serde=checkpoint_serializer())),
        tracer=JsonlTracer(tmp_path),
        cache=ResponseCache(FakeAsyncRedis(), ttl_seconds=60),
        profiles=UserProfileStore(InMemoryStore()),
        injection=InjectionDetector(router),
        metrics=TurnMetrics(),
        default_mode="routed",
    )


def policy_router(turns: int = 1) -> ScriptedRouter:
    return ScriptedRouter(
        {"supervisor": [POLICY_PLAN] * turns, "policy_agent": ["30 days."] * turns}
    )
