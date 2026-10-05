import json
from pathlib import Path

import pytest
from langfuse import Langfuse
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from retail_ops_agents.config import Settings
from retail_ops_agents.observability.tracing import (
    JsonlTracer,
    LangfuseTracer,
    Tracer,
    build_tracer,
)
from retail_ops_agents.routing.model_router import ModelCallRecord

USAGE = ModelCallRecord(
    step="data_agent",
    group="small",
    model="groq/openai/gpt-oss-20b",
    prompt_tokens=120,
    completion_tokens=30,
    cost_usd=0.00002,
    latency_ms=350.0,
    used_fallback=False,
)


def run_turn(tracer: Tracer) -> None:
    with tracer.turn(thread_id="t-1", role="analyst", mode="routed", message="sales?") as turn:
        with tracer.observation("input_guardrails", "guardrail", "sales?") as guard:
            guard.record(output={"blocked": False})
        with tracer.observation("data_agent", "agent", "total sales"):
            with tracer.observation("data_agent.model", "generation") as generation:
                generation.record(output="calling tool", usage=USAGE)
            with tracer.observation("query_sales", "tool", {"group_by": "total"}) as tool:
                tool.record(output="[...]")
        turn.record(output="Total revenue was 10.")


def test_jsonl_tracer_writes_one_line_per_turn_with_nested_observations(tmp_path: Path) -> None:
    """REQ-17: the fallback trace keeps guardrail, agent, tool, and generation nesting."""
    tracer = JsonlTracer(tmp_path)

    run_turn(tracer)
    run_turn(tracer)

    lines = (tmp_path / "traces.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    trace = json.loads(lines[0])
    assert (trace["thread_id"], trace["role"], trace["mode"]) == ("t-1", "analyst", "routed")
    assert trace["output"] == "Total revenue was 10."
    guardrail, agent = trace["observations"]
    assert guardrail["kind"] == "guardrail"
    generation, tool = agent["observations"]
    assert generation["usage"]["model"] == "groq/openai/gpt-oss-20b"
    assert generation["usage"]["cost_usd"] == pytest.approx(0.00002)
    assert (tool["name"], tool["kind"]) == ("query_sales", "tool")
    assert tool["duration_ms"] >= 0


def test_jsonl_tracer_records_the_error_of_a_failed_observation(tmp_path: Path) -> None:
    """REQ-17: a failing step is visible in the trace and still written."""
    tracer = JsonlTracer(tmp_path)

    with (
        pytest.raises(RuntimeError),
        tracer.turn(thread_id="t-2", role="analyst", mode="routed", message="x"),
        tracer.observation("query_sales", "tool"),
    ):
        raise RuntimeError("database unavailable")

    trace = json.loads((tmp_path / "traces.jsonl").read_text(encoding="utf-8"))
    assert trace["observations"][0]["error"] == "RuntimeError: database unavailable"


def test_langfuse_tracer_exports_one_trace_with_typed_child_observations() -> None:
    """REQ-17: with keys set, a turn becomes one trace of nested observations."""
    exporter = InMemorySpanExporter()
    client = Langfuse(public_key="pk-test", secret_key="sk-test", span_exporter=exporter)
    tracer = LangfuseTracer(client)

    run_turn(tracer)
    tracer.close()

    spans = {span.name: span for span in exporter.get_finished_spans()}
    assert set(spans) == {
        "chat_turn",
        "input_guardrails",
        "data_agent",
        "data_agent.model",
        "query_sales",
    }
    assert len({span.context.trace_id for span in spans.values()}) == 1
    agent_span_id = spans["data_agent"].context.span_id
    assert spans["query_sales"].parent is not None
    assert spans["query_sales"].parent.span_id == agent_span_id
    generation = spans["data_agent.model"].attributes or {}
    assert generation["langfuse.observation.type"] == "generation"
    assert generation["langfuse.observation.model.name"] == "groq/openai/gpt-oss-20b"


def test_tracer_selection_follows_langfuse_key_presence(tmp_path: Path) -> None:
    """REQ-17: no keys selects the JSONL tracer."""
    without_keys = Settings(_env_file=None, traces_dir=tmp_path)
    with_keys = Settings(
        _env_file=None,
        traces_dir=tmp_path,
        langfuse_public_key=SecretStr("pk-test"),
        langfuse_secret_key=SecretStr("sk-test"),
    )

    assert isinstance(build_tracer(without_keys), JsonlTracer)
    assert isinstance(build_tracer(with_keys), LangfuseTracer)
