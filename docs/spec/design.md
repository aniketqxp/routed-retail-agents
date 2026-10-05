# Design

## Architecture

```
client (Streamlit / curl / eval runner)
   |
FastAPI  POST /chat ----------------------------------------------+
   |                                                              |
ChatService.handle_turn                                           |
   1. input guardrails: PII redaction, injection detection        |
   2. user profile merge (Postgres store)                         |
   3. response cache lookup (Redis)                               |
   4. LangGraph run (Postgres checkpointer, thread_id)            |
        supervisor -> [policy_agent | data_agent | supply_agent]* |
                   -> synthesize                                  |
   5. output guardrail: PII redaction                             |
   6. cache store, metrics, trace flush                           |
                                                                  |
agents -- ModelRouter (LiteLLM Router, models.yaml) --> Groq / Gemini / Ollama
agents -- langchain-mcp-adapters --> MCP server (FastMCP, HTTP)
                                         |-- Postgres (read-only role)
                                         |-- Neo4j
policy_agent -- PolicyIndex --> Chroma (sentence-transformers)
every step  -- Tracer --> Langfuse | traces/*.jsonl
```

Processes (docker compose): `postgres`, `neo4j`, `redis`, `seed` (one-shot),
`mcp`, `api`, `dashboard`. One application image serves the last four.

## Components

| Module | Responsibility | REQ |
|---|---|---|
| `config.py` | `Settings` (pydantic-settings) for all endpoints, keys, limits | all |
| `agents/state.py` | Graph state schema and step records | 01 |
| `agents/supervisor.py` | Plan steps (structured JSON), synthesize final answer | 01 |
| `agents/tool_loop.py` | Bounded model/tool loop shared by data and supply agents | 03, 04 |
| `agents/policy_agent.py` | Retrieve chunks, answer with sources | 02 |
| `agents/data_agent.py` | SQL specialist prompt and tool subset | 03 |
| `agents/supply_agent.py` | Graph specialist prompt and tool subset | 04 |
| `agents/mcp_tools.py` | Load MCP tools with caller identity headers | 05, 15 |
| `agents/graph.py` | Build and compile the LangGraph graph | 01 |
| `routing/model_config.py` | Parse and validate `models.yaml` | 08 |
| `routing/complexity.py` | Heuristic score plus small-model tie-break | 07 |
| `routing/model_router.py` | LiteLLM Router wrapper, fallback, usage records | 08, 09 |
| `mcp_server/readonly_sql.py` | Statement validation, read-only execution | 16 |
| `mcp_server/retail_queries.py` | Three parameterized SQL queries and result models | 05 |
| `mcp_server/server.py` | FastMCP tool definitions, identity, authorization | 05, 15 |
| `retrieval/policy_index.py` | Chunk, embed, and search policy docs in Chroma | 02 |
| `retrieval/supply_graph.py` | Cypher queries for supplier lookup and impact trace | 04 |
| `memory/checkpointer.py` | Open the Postgres checkpointer | 11 |
| `memory/user_profiles.py` | Read, merge, and write user profiles | 12 |
| `cache/response_cache.py` | Key derivation, get, set | 10 |
| `guardrails/pii.py` | Regex and cue-based redaction | 13 |
| `guardrails/injection.py` | Pattern list and small-model check | 14 |
| `guardrails/access.py` | Role policy for tool calls | 15 |
| `observability/tracing.py` | `Tracer` protocol, Langfuse and JSONL implementations | 17 |
| `observability/metrics.py` | In-process aggregates for `/metrics` | 06 |
| `evaluation/golden_set.py` | Golden case model and loader | 18 |
| `evaluation/judge.py` | Correctness and groundedness judges | 18 |
| `evaluation/metrics.py` | Tool-call accuracy, completion, percentiles, aggregation | 18 |
| `evaluation/runner.py` | Run both modes, replay pass, write results | 18, 19 |
| `evaluation/report.py` | Render `summary.md` | 19 |
| `api/schemas.py` | Request and response models | 06 |
| `api/chat_service.py` | Turn pipeline (steps 1 to 6 above) | 06, 10, 13, 14 |
| `api/app.py` | FastAPI routes and lifespan wiring | 06 |
| `dashboard/app.py` | Streamlit chat and eval tabs | 20 |
| `scripts/` | Data generation, Postgres/Neo4j seeding, policy ingestion | 21 |

## Data models

Relational (Postgres, schema `retail`):

- `stores(store_id PK, name, city, region, opened_on, floor_area_sqm)`
- `products(sku PK, name, category, unit_price, safety_stock)`
- `inventory(store_id FK, sku FK, on_hand, PRIMARY KEY (store_id, sku))`
- `sales(sale_date, store_id FK, sku FK, units, revenue, PRIMARY KEY (sale_date, store_id, sku))`

Role `retail_ro` holds `SELECT` on these four tables and nothing else. The
checkpointer and profile store use the owner role in the `public` schema.

Graph (Neo4j):

- `(Supplier {supplier_id, name})-[:SUPPLIES]->(Product {sku, name, category})`
- `(Product)-[:STOCKED_AT {on_hand}]->(Store {store_id, name, city})`
- `(Supplier)-[:LOCATED_IN]->(Region {name})`

Vector (Chroma collection `policies`): one record per chunk with metadata
`{source, section}`; chunks are split on level-2 headings.

Graph state (`agents/state.py`):

```python
class PlanStep(BaseModel):   agent: AgentName; task: str
class ToolCallRecord(BaseModel): agent, tool, arguments, ok, output, duration_ms
class StepResult(BaseModel): agent, task, answer, completed: bool
class RetailState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    plan: list[PlanStep]
    step_results: Annotated[list[StepResult], operator.add]
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    sources: Annotated[list[Source], operator.add]
    contexts: Annotated[list[str], operator.add]
    model_calls: Annotated[list[ModelCallRecord], operator.add]
    answer: str
```

Per-turn accumulators are reset by the supervisor at the start of each turn;
`messages` persists across turns in the checkpointer. Caller identity and
response style travel in `config["configurable"]`, not in state, so they are
not checkpointed.

`models.yaml`:

```yaml
tiers:
  small: [{model: <litellm id>, ...}, ...]   # first is primary, rest are fallbacks
  large: [...]
judge: [...]
retry: {num_retries, timeout_seconds, cooldown_seconds}
```

## Interfaces

- `ModelRouter.complete(messages, *, tier, step, tools=None, json_mode=False)
  -> ModelReply` where `ModelReply` has `content`, `tool_calls`, and a
  `ModelCallRecord`. Raises `ModelCallError` when the tier is exhausted.
- `ComplexityClassifier.assign_tier(text, *, step) -> Tier`.
- `load_mcp_tools(identity) -> list[BaseTool]`; identity is sent as
  `X-Caller-Role` and `X-Caller-Store` headers.
- `authorize_tool_call(identity, tool, arguments) -> None`; raises
  `ToolAccessDenied`.
- `run_readonly_query(pool, sql, params) -> list[dict]`; raises
  `WriteAttemptError` on anything but a single `SELECT`.
- `PolicyIndex.search(query, k) -> list[PolicyChunk]`.
- `ResponseCache.get(key) / set(key, response)`; `cache_key(message, role,
  store_id, mode) -> str`.
- `redact_pii(text) -> RedactionResult(text, counts)`.
- `InjectionDetector.check(text) -> InjectionVerdict(blocked, reason)`.
- `Tracer.turn(...)` and `Tracer.observation(name, kind, input)` context
  managers; the observation handle accepts `output`, `usage`, `cost`.
- `ChatService.handle_turn(ChatRequest) -> ChatResponse`.

## Request flow (representative)

`store_manager` of `S03` asks: "Which of my products are below safety stock,
and what is the policy for emergency replenishment?"

1. PII redaction finds nothing; the injection pattern list finds nothing and
   no weak signal triggers the model check.
2. Profile store returns `{role: store_manager, store_id: S03}`.
3. Cache miss on `sha256(normalized text | role | S03 | routed)`.
4. Supervisor (tier from classifier: compound question, `large`) returns
   `[data_agent: below-safety-stock items at S03, policy_agent: emergency
   replenishment policy]`.
5. `data_agent` (tier `small`) calls `get_inventory(store_id="S03",
   below_safety_stock=true)` through MCP. The server reads the identity
   headers, `authorize_tool_call` passes, the query runs read-only.
6. `policy_agent` retrieves 4 chunks from Chroma and answers with sources.
7. `synthesize` (tier `large`, two step results) merges both answers.
8. Output PII redaction; response cached; metrics updated; trace flushed.

## Routing

Heuristic score from step text: token count, number of clauses and
conjunctions, comparison/aggregation/causal keywords, count of distinct
entity mentions (stores, SKUs, suppliers), and step kind. Score at or below
the low threshold maps to `small`, at or above the high threshold to
`large`, between them the small model is asked for `simple` or `complex`.
Synthesis is always `large` in both modes; it only runs for multi-step plans.

## Error handling

| Failure | Handling |
|---|---|
| Provider rate limit / 5xx | LiteLLM Router retry with backoff, then tier fallback (REQ-08) |
| Tier exhausted | `ModelCallError` -> turn marked failed -> HTTP 503 |
| Tool raises (`ToolAccessDenied`, validation, DB error) | Returned to the model as an error tool message; recorded with `ok=false` |
| Tool-iteration limit reached | Step ends with `completed=false`; answer states what was not resolved |
| Supervisor returns invalid JSON | One repair attempt with the parse error, then `ModelCallError` |
| Redis unreachable | Warning log, request served uncached |
| Postgres/Neo4j unreachable at API start | Startup fails; compose healthchecks gate start order |
| Langfuse keys absent | JSONL tracer selected at startup |
| Input blocked by guardrail | HTTP 200 with `blocked=true`, refusal text, reason code |

## Testing strategy

Unit tests run without services: models are replaced by a scripted router,
MCP tools by in-process fakes, Redis by `fakeredis`, the checkpointer by
`InMemorySaver`. Tests that need Postgres, Neo4j, or the MCP server over
HTTP are marked `integration`.
