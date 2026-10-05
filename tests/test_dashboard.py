from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from retail_ops_agents.config import get_settings

DASHBOARD = Path(__file__).parent.parent / "dashboard" / "app.py"
CHAT_BODY = {
    "thread_id": "t1",
    "answer": "Store S03 sold 412 units.",
    "blocked": False,
    "block_reason": None,
    "cache_hit": False,
    "completed": True,
    "mode": "routed",
    "agent_path": ["supervisor", "data_agent"],
    "tools": [
        {
            "agent": "data_agent",
            "tool": "query_sales",
            "arguments": {"store_id": "S03"},
            "ok": True,
            "output": "[]",
            "duration_ms": 12.0,
        }
    ],
    "models": [
        {
            "step": "data_agent",
            "group": "small",
            "model": "groq/openai/gpt-oss-20b",
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "cost_usd": 0.00001,
            "latency_ms": 300.0,
            "used_fallback": False,
        }
    ],
    "sources": [],
    "pii_redactions": {},
    "latency_ms": 350.0,
    "total_tokens": 120,
    "cost_usd": 0.00001,
}


@pytest.fixture
def dashboard(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[AppTest]:
    monkeypatch.setenv("RESULTS_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield AppTest.from_file(str(DASHBOARD), default_timeout=30)
    get_settings.cache_clear()


def test_chat_turn_shows_answer_with_path_latency_and_cost(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-20: each turn shows the agent path, tools, models, latency, and cost."""

    def fake_post(url: str, **kwargs: Any) -> httpx.Response:
        return httpx.Response(200, json=CHAT_BODY, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    dashboard.run()

    dashboard.chat_input[0].set_value("How many units did S03 sell?").run()

    assert not dashboard.exception
    assert [message.markdown[0].value for message in dashboard.chat_message] == [
        "How many units did S03 sell?",
        "Store S03 sold 412 units.",
    ]
    captions = " ".join(caption.value for caption in dashboard.caption)
    assert "supervisor > data_agent" in captions
    assert "350 ms" in captions
    assert "$0.000010" in captions
    tables = [frame.value.to_dict("records") for frame in dashboard.dataframe]
    assert any(rows[0].get("tool") == "query_sales" for rows in tables)
    assert any(rows[0].get("model") == "groq/openai/gpt-oss-20b" for rows in tables)


def test_unreachable_api_is_reported_in_the_transcript(
    dashboard: AppTest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """REQ-20: a failed request is shown to the user instead of raising."""

    def refuse(url: str, **kwargs: Any) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", refuse)
    dashboard.run()

    dashboard.chat_input[0].set_value("Hello").run()

    assert not dashboard.exception
    assert "could not be reached" in dashboard.chat_message[1].markdown[0].value


def test_evaluation_tab_says_how_to_produce_missing_results(dashboard: AppTest) -> None:
    """REQ-20: without results the evaluation tab points at make eval."""
    dashboard.run()

    assert not dashboard.exception
    assert any("make eval" in info.value for info in dashboard.info)
