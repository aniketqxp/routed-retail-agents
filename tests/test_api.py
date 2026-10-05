from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from retail_ops_agents.api.app import create_app
from retail_ops_agents.routing.model_router import ModelCallError
from tests.chat_fakes import chat_service, policy_router
from tests.scripted_router import ScriptedRouter


def test_http_routes_serve_chat_thread_and_metrics(tmp_path: Path) -> None:
    """REQ-06: POST /chat, GET /threads/{id}, and GET /metrics over HTTP."""
    client = TestClient(create_app(chat_service(policy_router(), tmp_path)))

    chat = client.post(
        "/chat",
        json={"thread_id": "t1", "role": "analyst", "message": "What is the return window?"},
    )
    thread = client.get("/threads/t1")
    metrics = client.get("/metrics")

    assert chat.status_code == 200
    assert chat.json()["answer"] == "30 days."
    assert chat.json()["cost_usd"] == pytest.approx(0.002)
    assert thread.json()["messages"] == [
        {"role": "user", "content": "What is the return window?"},
        {"role": "assistant", "content": "30 days."},
    ]
    assert metrics.json()["requests"] == 1
    assert client.get("/threads/unknown").status_code == 404


def test_http_maps_model_failure_to_503_and_missing_role_to_422(tmp_path: Path) -> None:
    """REQ-08, REQ-06: tier exhaustion is 503; a request with no resolvable role is 422."""
    router = ScriptedRouter({"supervisor": [ModelCallError("tier exhausted")]})
    client = TestClient(create_app(chat_service(router, tmp_path)))

    failed = client.post("/chat", json={"thread_id": "t1", "role": "analyst", "message": "Hi"})
    no_role = client.post("/chat", json={"thread_id": "t2", "message": "Hi"})
    bad_role = client.post("/chat", json={"thread_id": "t3", "role": "ceo", "message": "Hi"})

    assert failed.status_code == 503
    assert no_role.status_code == 422
    assert bad_role.status_code == 422
