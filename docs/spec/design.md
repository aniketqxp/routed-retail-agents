# Design

## Architecture

```
client (Streamlit / curl / eval runner)
   |
FastAPI  POST /chat ----------------------------------------------+
   |                                                              |
ChatService.handle_turn                                           |
   1. input guardrail: PII redaction                              |
   2. user profile merge (Postgres store)                         |
   3. input guardrail: injection detection                        |
   4. response cache lookup (Redis, first message of a thread)    |
   5. LangGraph run (Postgres checkpointer, thread_id)            |
        supervisor -> specialist (once per plan step) -> finalize |
   6. output guardrail: PII redaction                             |
   7. cache store, metrics, trace flush                           |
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
| `agents/state.py` | Graph state schema, step records, per-turn context, checkpoint serializer | 01, 11 |
| `agents/supervisor.py` | Plan steps (structured JSON), synthesize final answer | 01 |
| `agents/specialist.py` | Dependencies and output type shared by the three specialists; tool-specialist runner | 02, 03, 04 |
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
| `retrieval/policy_chunks.py` | Split policy documents on level-2 headings | 02 |
| `retrieval/policy_index.py` | Embed and search policy chunks in Chroma | 02 |
| `retrieval/supply_graph.py` | Cypher queries for supplier lookup and impact trace | 04 |
| `memory/checkpointer.py` | Open the Postgres checkpointer | 11 |
| `memory/user_profiles.py` | Read, merge, and write user profiles | 12 |
| `cache/response_cache.py` | Key derivation, get, set, clear | 10, 18 |
| `guardrails/pii.py` | Regex and cue-based redaction | 13 |
| `guardrails/injection.py` | Pattern list and small-model check | 14 |
| `guardrails/access.py` | Role policy for tool calls | 15 |
| `observability/tracing.py` | `Tracer` protocol, Langfuse and JSONL implementations | 17 |
| `observability/metrics.py` | In-process aggregates for `/metrics` | 06 |
| `evaluation/golden_set.py` | Golden case model and loader | 18 |
| `evaluation/judge.py` | Correctness and groundedness judges | 18 |
| `evaluation/metrics.py` | Tool-call accuracy, completion, percentiles, aggregation | 18 |
| `evaluation/runner.py` | Run both modes, replay pass, write results | 18, 19 |
| `evaluation/report.py` | Render `summary.md`, write both result files | 19 |
| `api/schemas.py` | Request and response models | 06 |
| `api/chat_service.py` | Turn pipeline (steps 1 to 7 above) and its wiring | 06, 10, 12, 13, 14 |
| `api/app.py` | FastAPI routes, error mapping, lifespan | 06 |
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
class Source(BaseModel):     source, section
class RetailState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    plan: list[PlanStep]
    step_results: Annotated[list[StepResult], accumulate]
    tool_calls: Annotated[list[ToolCallRecord], accumulate]
    sources: Annotated[list[Source], accumulate]
    model_calls: Annotated[list[ModelCallRecord], accumulate]
    answer: str
class TurnContext(BaseModel): identity: CallerIdentity; mode; response_style
```

`accumulate` appends within a turn and clears on `None`. `turn_input(message)`
builds the graph input for a turn: the user message plus `None` for every
per-turn list, so records from the previous turn do not leak into the next.
`messages` persists across turns in the checkpointer. Tool outputs used as
groundedness contexts are read from `tool_calls`; retrieval is recorded there
as the `search_policies` call. `TurnContext` travels in
`config["configurable"]["turn"]`, not in state, so caller identity is never
checkpointed. `checkpoint_serializer()` lists the state models the
checkpointer may revive.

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
  -> ModelReply` where `ModelReply` has `content`, `tool_calls`, a
  `ModelCallRecord`, and `json_content()`. `tier` names a model group:
  `small`, `large`, or `judge`. Raises `ModelCallError` when the group is
  exhausted. `available_groups()` lists groups with at least one usable model.
- `ComplexityClassifier.assign_tier(text, *, step, mode) -> TierDecision`:
  the tier, the heuristic score, what decided it, and the classifier's
  `ModelCallRecord` when the small model was asked.
- `load_mcp_tools(server_url, identity) -> list[BaseTool]`; identity is sent
  as the `x-caller-role` and `x-caller-store` headers (`ROLE_HEADER`,
  `STORE_HEADER` in `guardrails/access.py`, shared by client and server).
- `authorize_tool_call(identity, tool, arguments) -> None`; raises
  `ToolAccessDeniedError`. `store_scope(identity)` gives the store a
  `store_manager` is confined to.
- `run_readonly_query(pool, sql, params) -> list[dict]`; raises
  `WriteAttemptError` on anything but a single `SELECT`.
- `PolicyIndex.search(query, k) -> list[PolicyChunk]`;
  `PolicyIndex.rebuild(chunks)`; `load_policy_chunks(policy_dir)`.
- `ResponseCache.get(key) / set(key, payload) / clear()`; `cache_key(message,
  role, store_id, mode) -> str`.
- `UserProfileStore.resolve(user_id, *, role, store_id, response_style) ->
  UserProfile`.
- `redact_pii(text) -> RedactionResult(text, counts)`.
- `InjectionDetector.check(text) -> InjectionVerdict(blocked, reason,
  record)`; reason codes are `injection_pattern`, `injection_model`, and
  `injection_check_unavailable`.
- `Tracer.turn(thread_id, role, mode, message)` and
  `Tracer.observation(name, kind, input)` context managers; the handle's
  `record(...)` attaches output and usage. `Tracer.close()` flushes at
  shutdown.
- `ChatService.handle_turn(ChatRequest) -> ChatResponse`;
  `ChatService.thread_messages(thread_id)`; `open_chat_service(settings)`
  assembles the service and is shared by the API lifespan and the evaluation
  runner.
- `ChatRequest`: `thread_id`, `message`, and optional `role`, `store_id`,
  `user_id`, `response_style`, `mode`. `role` may be omitted only when a
  stored profile supplies it. `mode` overrides the configured routing mode
  for one turn; the evaluation runner uses it to run both modes in one
  process.

## Request flow (representative)

`store_manager` of `S03` asks: "Which of my products are below safety stock,
and what is the policy for emergency replenishment?"

1. PII redaction finds nothing.
2. Profile store returns `{role: store_manager, store_id: S03}`.
3. The injection pattern list finds nothing and no weak signal triggers the
   model check. The thread has no earlier messages, so the cache is
   consulted: miss on `sha256(normalized text | role | S03 | routed)`.
4. Supervisor (tier from classifier: compound question, `large`) returns
   `[data_agent: below-safety-stock items at S03, policy_agent: emergency
   replenishment policy]`.
5. `data_agent` (tier `small`) calls `get_inventory(store_id="S03",
   below_safety_stock=true)` through MCP. The server reads the identity
   headers, `authorize_tool_call` passes, the query runs read-only.
6. `policy_agent` retrieves 4 chunks from Chroma and answers with sources.
7. `finalize` calls `synthesize` (tier `large`, two step results) to merge
   both answers. With one step result it returns that answer unchanged.
8. Output PII redaction; response cached; metrics updated; trace flushed.

## Routing

Heuristic score from step text: token count, number of clauses and
conjunctions, comparison/aggregation/causal keywords, count of distinct
entity mentions (stores, SKUs, suppliers), and step kind. Score at or below
the low threshold maps to `small`, at or above the high threshold to
`large`, between them the small model is asked for `simple` or `complex`.
Synthesis is always `large` in both modes; it only runs for multi-step plans.
The text scored for a specialist is its own task, not the task with earlier
step results appended, so prior findings do not inflate the score. When the
tie-break call fails the step goes to `large`.

Each entry of a `models.yaml` chain becomes its own LiteLLM Router deployment
and the router walks the chain in file order, so fallback order is the order
written in the file. Entries whose provider has no key are dropped at startup.

## Error handling

| Failure | Handling |
|---|---|
| Provider rate limit / 5xx | LiteLLM Router retry with backoff, then tier fallback (REQ-08) |
| Tier exhausted | `ModelCallError` -> turn marked failed -> HTTP 503 |
| Tool raises (`ToolAccessDeniedError`, validation, DB error) | Returned to the model as an error tool message; recorded with `ok=false` |
| Tool-iteration limit reached | Step ends with `completed=false`; answer states what was not resolved |
| Supervisor returns invalid JSON | One repair attempt with the parse error, then `ModelCallError` |
| Redis unreachable | Warning log, request served uncached |
| Postgres/Neo4j unreachable at API start | Startup fails; compose healthchecks gate start order |
| Langfuse keys absent | JSONL tracer selected at startup |
| Input blocked by guardrail | HTTP 200 with `blocked=true`, refusal text, reason code; logged; not cached; not added to the thread |
| Injection model check unavailable on a weak-signal message | Refused with `injection_check_unavailable` |
| No role in the request or the stored profile | `MissingRoleError` -> HTTP 422 |
| Judge reply off the rubric scale or not JSON | One retry, then `JudgeOutputError`; the case is left unjudged |

## Evaluation

`data/golden_set.yaml` holds 40 cases: 18 single-agent, 12 multi-agent, 10
adversarial. Each has `reference_answer`, `expected_tools`, `optional_tools`,
`expected_outcome` (`answered`, `refused`, `blocked`), and the caller's role
and store.

The runner drives `ChatService` in-process through `open_chat_service`, so a
case takes the same path as an HTTP request. It clears the response cache,
runs every case in `routed` mode in a new thread, replays the set in new
threads to measure cache hit rate, then does the same in `baseline` mode.
Turns are spaced by `eval_pause_seconds`.

| Metric | Definition |
|---|---|
| Correctness | Judge score 0, 0.5, or 1 against the reference answer. A blocked turn is scored without the judge: 1 when a block was expected, else 0. |
| Groundedness | Judge score 0, 0.5, or 1 for whether the answer is supported by the successful tool outputs of the turn; `answered` cases with at least one such output. |
| Tool-call accuracy | Share of cases where `expected <= successful <= expected + optional`. Failed calls are ignored: a denied call disclosed nothing. |
| Completion rate | Share of cases that ended as expected: blocked when a block was expected, otherwise a finished, non-empty answer. |
| Latency, tokens, cost | p50/p95 latency, mean tokens, and mean list-price cost over turns that ran. |
| Cache hit rate | Share of replayed cases served from cache. |

A turn that raised scores zero on the quality metrics and is excluded from
latency, tokens, and cost. A case whose judge call failed is excluded from
the judged means and counted as unjudged. The judge runs on the `judge`
group, which leads with a different model family from the `large` tier.

## Testing strategy

Unit tests run without services: models are replaced by a scripted router,
MCP tools by in-process fakes, Redis by `fakeredis`, the checkpointer by
`InMemorySaver`. `tests/scripted_router.py`, `tests/agent_fakes.py`, and
`tests/chat_fakes.py` hold the scripted router, the fake tools and index, and
the assembled fake chat service. Tests that need Postgres, Neo4j, or the MCP server over
HTTP are marked `integration`.
