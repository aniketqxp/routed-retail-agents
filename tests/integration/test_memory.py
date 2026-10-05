import uuid
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig

from retail_ops_agents.agents.graph import build_graph, turn_input
from retail_ops_agents.agents.state import TurnContext
from retail_ops_agents.config import get_settings
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.memory.checkpointer import open_checkpointer
from retail_ops_agents.memory.user_profiles import open_user_profiles
from tests.agent_fakes import agent_deps
from tests.scripted_router import ScriptedRouter

pytestmark = pytest.mark.integration


async def test_thread_messages_survive_reopening_the_checkpointer(tmp_path: Path) -> None:
    """REQ-11: a thread's messages are restored from Postgres by a new process."""
    thread_id = f"test-{uuid.uuid4()}"
    turn = TurnContext(identity=CallerIdentity(role="analyst"), mode="routed")
    config: RunnableConfig = {"configurable": {"thread_id": thread_id, "turn": turn.model_dump()}}
    router = ScriptedRouter(
        {
            "supervisor": ['{"steps": [{"agent": "policy_agent", "task": "Return window?"}]}'],
            "policy_agent": ["30 days."],
        }
    )
    dsn = get_settings().postgres_dsn

    async with open_checkpointer(dsn) as saver:
        graph = build_graph(agent_deps(router, tmp_path), saver)
        await graph.ainvoke(turn_input("What is the return window?"), config)

    async with open_checkpointer(dsn) as saver:
        graph = build_graph(agent_deps(router, tmp_path), saver)
        snapshot = await graph.aget_state(config)
        await saver.adelete_thread(thread_id)

    assert [message.text for message in snapshot.values["messages"]] == [
        "What is the return window?",
        "30 days.",
    ]
    assert snapshot.values["step_results"][0].agent == "policy_agent"


async def test_profile_survives_reopening_the_store() -> None:
    """REQ-12: a user's profile is read back from Postgres."""
    user_id = f"test-{uuid.uuid4()}"
    dsn = get_settings().postgres_dsn

    async with open_user_profiles(dsn) as profiles:
        await profiles.resolve(
            user_id, role="store_manager", store_id="S03", response_style="detailed"
        )
    async with open_user_profiles(dsn) as profiles:
        resolved = await profiles.resolve(user_id, role=None, store_id=None, response_style=None)

    assert (resolved.role, resolved.store_id, resolved.response_style) == (
        "store_manager",
        "S03",
        "detailed",
    )
