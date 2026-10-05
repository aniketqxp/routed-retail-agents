import json
import uuid
from typing import Any

import httpx
import streamlit as st

from retail_ops_agents.config import get_settings

SETTINGS = get_settings()
STORES = ["S01", "S02", "S03", "S04", "S05", "S06"]
# A compound question runs several model calls in sequence on free-tier endpoints.
REQUEST_TIMEOUT_SECONDS = 180.0
METRIC_ROWS = [
    ("Correctness", "correctness", "{:.2f}"),
    ("Groundedness", "groundedness", "{:.2f}"),
    ("Tool-call accuracy", "tool_call_accuracy", "{:.2f}"),
    ("Completion rate", "completion_rate", "{:.2f}"),
    ("p50 latency (ms)", "latency_p50_ms", "{:.0f}"),
    ("p95 latency (ms)", "latency_p95_ms", "{:.0f}"),
    ("Avg tokens per query", "avg_tokens", "{:.0f}"),
    ("Cost per query (USD)", "cost_per_query_usd", "{:.6f}"),
    ("Cache hit rate (replay)", "cache_hit_rate", "{:.2f}"),
]


def send_message(message: str, role: str, store_id: str | None, mode: str) -> dict[str, Any]:
    """POST one chat turn and return the response body, or an error entry for the transcript."""
    payload = {
        "thread_id": st.session_state.thread_id,
        "message": message,
        "role": role,
        "store_id": store_id,
        "mode": mode,
    }
    try:
        response = httpx.post(
            f"{SETTINGS.api_url}/chat", json=payload, timeout=REQUEST_TIMEOUT_SECONDS
        )
    except httpx.HTTPError as error:
        return {"answer": f"The API at {SETTINGS.api_url} could not be reached: {error}"}
    if response.is_error:
        return {"answer": f"The API returned {response.status_code}: {response.text}"}
    body: dict[str, Any] = response.json()
    return body


def render_turn_details(turn: dict[str, Any]) -> None:
    """Show what ran for one answer: path, tools, models, latency, cost."""
    if "agent_path" not in turn:
        return
    flags = [
        label
        for label, active in (
            ("cache hit", turn["cache_hit"]),
            (f"blocked: {turn['block_reason']}", turn["blocked"]),
            ("incomplete", not turn["completed"]),
        )
        if active
    ]
    st.caption(
        " | ".join(
            [
                " > ".join(turn["agent_path"]),
                f"{turn['latency_ms']:.0f} ms",
                f"${turn['cost_usd']:.6f}",
                f"{turn['total_tokens']} tokens",
                *flags,
            ]
        )
    )
    with st.expander("Tools, models, and sources"):
        if turn["tools"]:
            st.dataframe(
                [
                    {
                        "agent": call["agent"],
                        "tool": call["tool"],
                        "arguments": json.dumps(call["arguments"]),
                        "ok": call["ok"],
                        "ms": round(call["duration_ms"]),
                    }
                    for call in turn["tools"]
                ],
                hide_index=True,
            )
        if turn["models"]:
            st.dataframe(
                [
                    {
                        "step": call["step"],
                        "tier": call["group"],
                        "model": call["model"],
                        "tokens": call["prompt_tokens"] + call["completion_tokens"],
                        "cost_usd": call["cost_usd"],
                        "ms": round(call["latency_ms"]),
                        "fallback": call["used_fallback"],
                    }
                    for call in turn["models"]
                ],
                hide_index=True,
            )
        if turn["sources"]:
            st.write(
                "Sources: "
                + "; ".join(f"{src['source']} ({src['section']})" for src in turn["sources"])
            )
        if turn["pii_redactions"]:
            st.write(f"PII redacted: {turn['pii_redactions']}")


def render_chat() -> None:
    with st.sidebar:
        role = st.selectbox("Role", ["analyst", "store_manager"])
        store_id = st.selectbox("Store", STORES) if role == "store_manager" else None
        mode = st.radio("Routing", ["routed", "baseline"], horizontal=True)
        if st.button("New thread"):
            st.session_state.thread_id = uuid.uuid4().hex
            st.session_state.turns = []
        st.caption(f"Thread {st.session_state.thread_id}")

    for turn in st.session_state.turns:
        with st.chat_message(turn["speaker"]):
            st.markdown(turn["answer"])
            render_turn_details(turn)

    if message := st.chat_input("Ask about sales, inventory, suppliers, or policy"):
        st.session_state.turns.append({"speaker": "user", "answer": message})
        with st.spinner("Working"):
            reply = send_message(message, role, store_id, mode)
        st.session_state.turns.append({"speaker": "assistant", **reply})
        st.rerun()


def render_eval() -> None:
    results_path = SETTINGS.results_dir / "eval_results.json"
    if not results_path.exists():
        st.info(f"No evaluation results at {results_path}. Run `make eval` to produce them.")
        return
    results = json.loads(results_path.read_text(encoding="utf-8"))
    runs = results["runs"]

    st.caption(f"Generated {results['generated_at']} over {results['case_count']} cases")
    left, right = st.columns(2)
    left.metric("Cost reduction vs baseline", f"{results['cost_reduction_pct']:.1f}%")
    right.metric("Correctness delta (routed - baseline)", f"{results['correctness_delta']:+.2f}")
    st.dataframe(
        [
            {
                "metric": label,
                **{mode: fmt.format(run["metrics"][key]) for mode, run in runs.items()},
            }
            for label, key, fmt in METRIC_ROWS
        ],
        hide_index=True,
    )

    mode = st.selectbox("Cases for run", list(runs))
    st.dataframe(
        [
            {
                "id": case["id"],
                "category": case["category"],
                "correct": case["correctness"],
                "grounded": case["groundedness"],
                "tools ok": case["tool_call_correct"],
                "completed": case["completed"],
                "ms": round(case["latency_ms"]),
                "cost_usd": case["cost_usd"],
                "question": case["question"],
                "answer": case["answer"],
            }
            for case in runs[mode]["cases"]
        ],
        hide_index=True,
    )


st.set_page_config(page_title="Retail ops agents", layout="wide")
st.session_state.setdefault("thread_id", uuid.uuid4().hex)
st.session_state.setdefault("turns", [])

chat_tab, eval_tab = st.tabs(["Chat", "Evaluation"])
with chat_tab:
    render_chat()
with eval_tab:
    render_eval()
