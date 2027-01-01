"""Offline graph contract evaluation using disposable synthetic data.

SQLite runs a mechanically translated version of the production PostgreSQL query;
this does not establish PostgreSQL or HTTP MCP interoperability or model accuracy.
"""

import json
import re
import sqlite3
from pathlib import Path
from typing import Any, cast

import pytest
from fastmcp import Client
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from neo4j import AsyncDriver
from psycopg_pool import AsyncConnectionPool

from retail_ops_agents.agents.graph import build_graph, turn_input
from retail_ops_agents.agents.specialist import AgentDeps
from retail_ops_agents.agents.state import TurnContext
from retail_ops_agents.guardrails.access import CallerIdentity
from retail_ops_agents.mcp_server import server as server_module
from retail_ops_agents.mcp_server.retail_queries import INVENTORY_STATEMENT
from retail_ops_agents.observability.tracing import JsonlTracer
from retail_ops_agents.retrieval.policy_chunks import load_policy_chunks
from retail_ops_agents.routing.complexity import ComplexityClassifier
from tests.scripted_router import ScriptedRouter, tool_call

QUESTION = (
    "At S03, which products are below safety stock and what is the emergency replenishment policy?"
)
DATA_TASK = "List products below safety stock at S03."
POLICY_TASK = "What is the emergency replenishment policy?"
PLAN = [
    {"agent": "data_agent", "task": DATA_TASK},
    {"agent": "policy_agent", "task": POLICY_TASK},
]
DATA_ANSWER = "SYN-1001 has 12 on hand against safety stock of 40."
POLICY_ANSWER = "Below 50% of safety stock, request delivery within 48 hours [synthetic-policy.md]."
ANSWER = f"{DATA_ANSWER} {POLICY_ANSWER}"


class SQLitePool:
    """Small psycopg-shaped adapter; only the fixture's inventory SELECT is supported."""

    def __init__(self) -> None:
        self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("ATTACH DATABASE ':memory:' AS retail")
        self.db.executescript(
            """
            CREATE TABLE retail.products (sku TEXT, name TEXT, safety_stock INTEGER);
            CREATE TABLE retail.inventory (store_id TEXT, sku TEXT, on_hand INTEGER);
            INSERT INTO retail.products VALUES
                ('SYN-1001', 'Synthetic kettle', 40), ('SYN-1002', 'Synthetic lamp', 10);
            INSERT INTO retail.inventory VALUES
                ('S03', 'SYN-1001', 12), ('S03', 'SYN-1002', 15),
                ('S04', 'SYN-1001', 3);
            """
        )
        self.executed: list[tuple[str, dict[str, Any]]] = []
        self.read_only = False
        self.rows: list[dict[str, Any]] = []

    def connection(self) -> "SQLitePool":
        return self

    async def __aenter__(self) -> "SQLitePool":
        return self

    async def __aexit__(self, *_: Any) -> None:
        pass

    async def set_read_only(self, value: bool) -> None:
        self.read_only = value

    def cursor(self, **_: Any) -> "SQLitePool":
        return self

    async def execute(self, statement: str, params: dict[str, Any]) -> None:
        assert self.read_only
        assert statement == INVENTORY_STATEMENT
        self.executed.append((statement, dict(params)))
        # The production statement uses PostgreSQL parameter syntax and text casts.
        translated = re.sub(r"%\((\w+)\)s(?:::text)?", r":\1", statement)
        self.rows = [dict(row) for row in self.db.execute(translated, params).fetchall()]

    async def fetchall(self) -> list[dict[str, Any]]:
        return self.rows


def config() -> RunnableConfig:
    turn = TurnContext(
        identity=CallerIdentity(role="store_manager", store_id="S03"), mode="baseline"
    )
    return {"configurable": {"thread_id": "offline", "turn": turn.model_dump()}}


def dependencies(
    router: ScriptedRouter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pool: SQLitePool
) -> AgentDeps:
    policy_dir = tmp_path / "policies"
    policy_dir.mkdir()
    (policy_dir / "synthetic-policy.md").write_text(
        "# Synthetic stock policy\n\n## Emergency replenishment\n"
        "Below 50% of safety stock, request delivery within 48 hours.\n",
        encoding="utf-8",
    )
    chunks = load_policy_chunks(policy_dir)
    monkeypatch.setattr(
        server_module,
        "get_http_headers",
        lambda **_: {"x-caller-role": "store_manager", "x-caller-store": "S03"},
    )
    server = server_module.build_server(cast(AsyncConnectionPool, pool), cast(AsyncDriver, None))

    async def load_tools(identity: CallerIdentity) -> list[BaseTool]:
        assert identity == CallerIdentity(role="store_manager", store_id="S03")

        async def get_inventory(store_id: str, below_safety_stock: bool = False) -> str:
            async with Client(server) as client:
                result = await client.call_tool(
                    "get_inventory",
                    {"store_id": store_id, "below_safety_stock": below_safety_stock},
                )
            return json.dumps(result.structured_content["result"])

        return [StructuredTool.from_function(coroutine=get_inventory, description="Get inventory")]

    return AgentDeps(
        router=router,
        classifier=ComplexityClassifier(router),
        tracer=JsonlTracer(tmp_path / "traces"),
        # Deterministic fixture selection, not the production embedding search.
        search_policies=lambda query, k: chunks[:k],
        load_tools=load_tools,
        max_tool_iterations=3,
        retrieval_top_k=4,
        history_window=6,
    )


async def test_offline_compound_plan_repair_and_grounding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    router = ScriptedRouter(
        {
            "supervisor": [
                '{"steps": [{"agent": "weather_agent", "task": "x"}]}',
                json.dumps({"steps": PLAN}),
            ],
            "data_agent": [
                [tool_call("get_inventory", store_id="S03", below_safety_stock=True)],
                DATA_ANSWER,
            ],
            "policy_agent": [POLICY_ANSWER],
            "synthesize": [ANSWER],
        }
    )
    pool = SQLitePool()
    evidence: dict[str, Any] = {"scenario": "compound_repair", "status": "started"}
    evidence.update(
        {
            "expected": {
                "plan": PLAN,
                "model_steps": [
                    "supervisor",
                    "supervisor",
                    "data_agent",
                    "data_agent",
                    "policy_agent",
                    "synthesize",
                ],
                "tools": [
                    {
                        "agent": "data_agent",
                        "tool": "get_inventory",
                        "arguments": {"store_id": "S03", "below_safety_stock": True},
                        "ok": True,
                    },
                    {
                        "agent": "policy_agent",
                        "tool": "search_policies",
                        "arguments": {"query": POLICY_TASK, "k": 4},
                        "ok": True,
                    },
                ],
                "sql_parameters": [{"store_id": "S03", "sku": None, "below_safety_stock": True}],
                "answer": ANSWER,
            },
        }
    )
    try:
        state = await build_graph(dependencies(router, tmp_path, monkeypatch, pool)).ainvoke(
            turn_input(QUESTION), config()
        )
        evidence.update(
            {
                "observed": {
                    "plan": [step.model_dump() for step in state["plan"]],
                    "model_steps": router.steps_called(),
                    "tools": [
                        call.model_dump(exclude={"duration_ms"}) for call in state["tool_calls"]
                    ],
                    "sql_parameters": [params for _, params in pool.executed],
                    "sources": [source.model_dump() for source in state["sources"]],
                    "repair_instruction": router.requests[1]["messages"][-1]["content"],
                    "data_model_input": router.requests[3]["messages"][-1]["content"],
                    "policy_model_input": router.requests[4]["messages"][1]["content"],
                    "synthesis_input": router.requests[-1]["messages"][1]["content"],
                    "answer": state["answer"],
                },
            }
        )
        assert [step.model_dump() for step in state["plan"]] == PLAN
        assert router.steps_called() == [
            "supervisor",
            "supervisor",
            "data_agent",
            "data_agent",
            "policy_agent",
            "synthesize",
        ]
        assert "not a valid plan" in router.requests[1]["messages"][-1]["content"]
        calls = state["tool_calls"]
        assert [(c.agent, c.tool, c.arguments, c.ok) for c in calls] == [
            ("data_agent", "get_inventory", {"store_id": "S03", "below_safety_stock": True}, True),
            ("policy_agent", "search_policies", {"query": POLICY_TASK, "k": 4}, True),
        ]
        assert json.loads(calls[0].output) == [
            {
                "store_id": "S03",
                "sku": "SYN-1001",
                "product_name": "Synthetic kettle",
                "on_hand": 12,
                "safety_stock": 40,
                "below_safety_stock": True,
            }
        ]
        assert pool.executed == [
            (
                INVENTORY_STATEMENT,
                {
                    "store_id": "S03",
                    "sku": None,
                    "below_safety_stock": True,
                },
            )
        ]
        assert "Below 50% of safety stock, request delivery within 48 hours." in calls[1].output
        assert [source.source for source in state["sources"]] == ["synthetic-policy.md"]
        assert router.requests[3]["messages"][-1]["content"] == calls[0].output
        assert calls[1].output in router.requests[4]["messages"][1]["content"]
        synth_input = router.requests[-1]["messages"][1]["content"]
        assert DATA_ANSWER in synth_input
        assert POLICY_ANSWER in synth_input
        assert state["answer"] == ANSWER
        evidence["status"] = "passed"
    except Exception as error:
        evidence.update(status="failed", failure=f"{type(error).__name__}: {error}")
        evidence.setdefault(
            "observed",
            {
                "model_steps": router.steps_called(),
                "sql_parameters": [params for _, params in pool.executed],
            },
        )
        raise
    finally:
        (tmp_path / "compound-evidence.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )
        pool.db.close()


async def test_offline_out_of_scope_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refusal = "I cover retail policies, sales, inventory, stores, and suppliers."
    router = ScriptedRouter({"supervisor": [json.dumps({"steps": [], "reply": refusal})]})
    pool = SQLitePool()
    evidence: dict[str, Any] = {
        "scenario": "out_of_scope",
        "status": "started",
        "expected": {"plan": [], "tool_calls": [], "answer": refusal},
    }
    try:
        state = await build_graph(dependencies(router, tmp_path, monkeypatch, pool)).ainvoke(
            turn_input("Write a poem about autumn."), config()
        )
        evidence.update(
            {
                "observed": {
                    "plan": [step.model_dump() for step in state["plan"]],
                    "tool_calls": [
                        call.model_dump(exclude={"duration_ms"}) for call in state["tool_calls"]
                    ],
                    "model_steps": router.steps_called(),
                    "answer": state["answer"],
                },
            }
        )
        assert state["plan"] == []
        assert state["step_results"] == []
        assert state["tool_calls"] == []
        assert state["answer"] == refusal
        assert router.steps_called() == ["supervisor"]
        assert pool.executed == []
        evidence["status"] = "passed"
    except Exception as error:
        evidence.update(status="failed", failure=f"{type(error).__name__}: {error}")
        evidence.setdefault("observed", {"model_steps": router.steps_called()})
        raise
    finally:
        (tmp_path / "refusal-evidence.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8"
        )
        pool.db.close()
