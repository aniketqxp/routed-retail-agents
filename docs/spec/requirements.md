# Requirements

Scope: a multi-agent retail operations assistant for a fictional chain
(Northwind Outfitters). Users are `analyst` and `store_manager`. All data is
synthetic. Acceptance criteria use EARS form.

## Objective 1: orchestration, tools, retrieval, API

### REQ-01 Supervisor orchestration
- WHEN a chat message passes input guardrails, THE SYSTEM SHALL have a
  supervisor produce an ordered plan of one or more steps, each naming one
  specialist (`policy_agent`, `data_agent`, `supply_agent`) and a sub-task.
- WHEN a question needs more than one specialist, THE SYSTEM SHALL run every
  planned step in order, pass earlier step results to later steps, and
  synthesize one final answer.
- WHEN a question is outside the three specialist domains, THE SYSTEM SHALL
  answer with a scope statement without calling a specialist.

### REQ-02 Policy agent (RAG)
- WHEN the policy agent receives a task, THE SYSTEM SHALL retrieve the top-k
  policy chunks from Weaviate through LangChain's Weaviate vector store and
  answer only from them.
- THE SYSTEM SHALL rank policy chunks by hybrid search (BM25 and vector) with
  a configurable blend `retrieval_alpha`, where 1.0 is vector only and 0.0 is
  BM25 only; the default is set from the REQ-22 benchmark.
- WHEN the policy agent answers, THE SYSTEM SHALL return the source document
  and section of every chunk used as context.

### REQ-03 Data agent (SQL via MCP)
- WHEN the data agent receives a task, THE SYSTEM SHALL answer by calling the
  MCP tools `query_sales`, `get_inventory`, `get_store_info`.
- WHEN a tool call returns an error, THE SYSTEM SHALL return the error to the
  model as a tool result and continue up to the tool-iteration limit.

### REQ-04 Supply agent (graph via MCP)
- WHEN the supply agent receives a task, THE SYSTEM SHALL answer by calling
  the MCP tools `supplier_lookup` and `impact_trace`.

### REQ-05 MCP server
- THE SYSTEM SHALL expose `query_sales`, `get_inventory`, `get_store_info`,
  `supplier_lookup`, `impact_trace` from a FastMCP server over streamable
  HTTP, each with typed inputs and outputs.
- WHEN an agent needs tools, THE SYSTEM SHALL load them through
  `langchain-mcp-adapters`; agents shall not open database connections.

### REQ-06 HTTP API
- WHEN `POST /chat` receives `thread_id`, `role`, `message`, THE SYSTEM SHALL
  return the answer with agent path, tools called, models used, sources,
  latency, token count, estimated cost, cache-hit flag, and blocked flag.
- WHEN a request has no `role` and no stored profile supplies one, THE
  SYSTEM SHALL reject it with HTTP 422.
- WHEN `GET /threads/{id}` is called, THE SYSTEM SHALL return the stored
  messages of that thread, or 404 if the thread does not exist.
- WHEN `GET /metrics` is called, THE SYSTEM SHALL return request, cache,
  block, latency (p50/p95), token, and cost aggregates since process start.

## Objective 2: routing, cache, memory

### REQ-07 Complexity classifier
- WHEN a step is about to call a model in routed mode, THE SYSTEM SHALL
  assign it tier `small` or `large` from heuristic features of the step text.
- WHEN the heuristic score falls in the ambiguous band, THE SYSTEM SHALL ask
  the small model for the tier.
- WHEN running in baseline mode, THE SYSTEM SHALL assign `large` to every
  step and skip the classifier.

### REQ-08 Model router
- THE SYSTEM SHALL read tier-to-model mappings, fallbacks, and retry settings
  from `models.yaml` and make every model call through LiteLLM.
- WHEN a model call fails with a rate-limit or provider error, THE SYSTEM
  SHALL retry with backoff and then fall back to the next model of the tier.
- WHEN every model of a tier fails, THE SYSTEM SHALL raise a model-call error
  that the API reports as HTTP 503.
- THE SYSTEM SHALL configure models from at least two model families.

### REQ-09 Usage accounting
- WHEN a model call completes, THE SYSTEM SHALL record model ID, tier, step,
  latency, prompt and completion tokens, and estimated cost from LiteLLM's
  pricing map.

### REQ-10 Response cache
- WHEN the first message of a thread matches a cached entry on normalized
  text, role, store scope, and routing mode, THE SYSTEM SHALL return the
  cached answer without calling any model and flag the response as a hit.
- WHEN a turn completes unblocked on the first message of a thread, THE
  SYSTEM SHALL store the response with a TTL.
- WHEN Redis is unreachable, THE SYSTEM SHALL log a warning and serve the
  request uncached.

### REQ-11 Thread memory
- WHEN a message arrives for an existing `thread_id`, THE SYSTEM SHALL restore
  the thread's prior messages from the Postgres checkpointer and make them
  available to the supervisor.

### REQ-12 Long-term user profile
- WHEN a request carries a `user_id`, THE SYSTEM SHALL persist that user's
  role, home store, and response-style preference, and apply stored values
  to later threads that omit them.

## Objective 3: guardrails, observability, evaluation

### REQ-13 PII redaction
- WHEN an input message contains an email, phone number, payment card
  number, national ID number, or a cue-introduced personal name, THE SYSTEM
  SHALL replace it with a typed placeholder before any model, cache, log, or
  trace sees it.
- WHEN a final answer contains such PII, THE SYSTEM SHALL redact it before
  returning it.

### REQ-14 Prompt-injection detection
- WHEN an input matches an injection pattern, THE SYSTEM SHALL refuse the
  request without calling an agent.
- WHEN an input contains weaker injection signals but no pattern match, THE
  SYSTEM SHALL ask the small model for a verdict and refuse on `injection`.
- WHEN the small-model check cannot be completed, THE SYSTEM SHALL refuse
  the request.
- WHEN a request is refused, THE SYSTEM SHALL return a clear refusal with a
  reason code and log the event.

### REQ-15 Role-based tool access
- WHEN a `store_manager` calls `query_sales` or `get_inventory` for a store
  other than their own, or without a store, THE MCP SERVER SHALL reject the
  call with an access error.
- WHEN a caller's role is missing or unknown, THE MCP SERVER SHALL reject
  every tool call.
- THE SYSTEM SHALL carry caller role and store to the MCP server in HTTP
  headers set by the client, not in model-controlled tool arguments.

### REQ-16 Read-only SQL
- THE MCP SERVER SHALL execute only single `SELECT` statements with bound
  parameters, inside a read-only transaction, as a database role that holds
  only `SELECT` privileges.
- WHEN a statement is not a single `SELECT`, THE MCP SERVER SHALL reject it
  before it reaches the database.

### REQ-17 Tracing
- WHEN Langfuse keys are configured, THE SYSTEM SHALL send one trace per turn
  with nested observations for guardrails, agents, tool calls, and model
  generations.
- WHEN Langfuse keys are absent, THE SYSTEM SHALL append the same turn
  structure as one JSON line to `traces/`.

### REQ-18 Golden-set evaluation
- THE SYSTEM SHALL ship a 40-question golden set covering single-agent,
  multi-agent, and adversarial cases, each with a reference answer, expected
  tools, and expected outcome.
- WHEN `make eval` runs, THE SYSTEM SHALL compute answer correctness
  (LLM judge with rubric), groundedness, tool-call accuracy, workflow
  completion rate, p50/p95 latency, tokens, estimated cost per query, and
  cache hit rate.

### REQ-19 Routed vs baseline comparison
- WHEN `make eval` runs, THE SYSTEM SHALL execute the golden set once in
  routed mode and once in baseline mode and write
  `results/eval_results.json` and `results/summary.md` with both sets of
  metrics, the cost reduction percentage, and the correctness delta.

### REQ-20 Dashboard
- THE SYSTEM SHALL provide a Streamlit app with a chat panel showing, per
  turn, agent path, tools called, models used, latency, and cost, and an
  evaluation tab rendering `results/`.

### REQ-21 Synthetic data
- THE SYSTEM SHALL generate all relational and graph seed data from a
  deterministic script, and load Postgres, Neo4j, and Weaviate from it.

### REQ-22 Retrieval benchmark
- THE SYSTEM SHALL provide a labelled policy query set in which every query is
  tagged keyword or paraphrase and names the chunks that answer it.
- WHEN the retrieval benchmark runs, THE SYSTEM SHALL score vector-only, hybrid,
  and BM25-only retrieval on that set with hit@1, recall@k, MRR@k, and p50/p95
  latency, overall and per query kind, and write `results/retrieval_benchmark.json`
  and `results/retrieval_benchmark.md`.
- IF a label names a source and section that is not in the policy corpus, THEN
  THE SYSTEM SHALL fail loading the query set.

## Non-functional

### NFR-01 Setup
- WHEN a user runs `make up` on a machine with images already pulled, THE
  SYSTEM SHALL be able to answer a first question within 5 minutes.

### NFR-02 Rate limits
- WHEN a provider returns a rate-limit response, THE SYSTEM SHALL back off
  (honouring `retry-after` when given) rather than fail the turn.
- THE EVALUATION RUNNER SHALL pace requests so that both runs complete on
  free-tier quotas.

### NFR-03 Latency
- WHEN a response is served from cache, THE SYSTEM SHALL respond in under
  200 ms p95 measured in-process.
- THE SYSTEM SHALL bound each specialist to a fixed number of tool
  iterations and each model call to a timeout.

### NFR-04 Quality gates
- THE REPOSITORY SHALL pass `ruff check`, `ruff format --check`, `mypy`, and
  `pytest` in CI; tests needing live services or model APIs are mocked or
  marked `integration` and deselected in CI.

### NFR-05 Cost
- THE SYSTEM SHALL depend only on free-tier or local services.
