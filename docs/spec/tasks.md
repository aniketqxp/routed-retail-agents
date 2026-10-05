# Tasks

One task per commit. Each task lists the requirements it satisfies.

## Scaffold and tooling
- [ ] T-01 Project scaffold: `pyproject.toml`, lockfile, package, `Settings` (all)
- [ ] T-02 Quality tooling: pre-commit config and CI workflow (NFR-04)
- [ ] T-03 Runtime: Dockerfile, `docker-compose.yml`, Makefile, `.env.example` (NFR-01, NFR-05)

## Synthetic data and ingestion
- [ ] T-04 Deterministic data generator and seed CSVs (REQ-21)
- [ ] T-05 Postgres schema, read-only role, and seed script (REQ-21, REQ-16)
- [ ] T-06 Neo4j seed script and supply-graph queries (REQ-21, REQ-04)
- [ ] T-07 Policy documents, Chroma ingestion, and policy search (REQ-21, REQ-02)

## MCP server and tools
- [ ] T-08 Read-only SQL executor and retail queries (REQ-16, REQ-05)
- [ ] T-09 Role policy for tool calls (REQ-15)
- [ ] T-10 FastMCP server with five tools and header identity (REQ-05, REQ-15)

## Routing
- [ ] T-11 `models.yaml` schema and LiteLLM router with usage records (REQ-08, REQ-09, NFR-02)
- [ ] T-12 Complexity classifier (REQ-07)

## Agents and graph
- [ ] T-13 Graph state, MCP tool loader, and bounded tool loop (REQ-03, REQ-04, REQ-05)
- [ ] T-14 Specialist agents: policy, data, supply (REQ-02, REQ-03, REQ-04)
- [ ] T-15 Supervisor, synthesis, and compiled graph with end-to-end test (REQ-01)
- [ ] T-16 Postgres checkpointer and user profile store (REQ-11, REQ-12)

## Cache and guardrails
- [ ] T-17 Redis response cache (REQ-10)
- [ ] T-18 PII redaction (REQ-13)
- [ ] T-19 Prompt-injection detector (REQ-14)

## Observability, API, dashboard
- [ ] T-20 Tracer with Langfuse and JSONL implementations (REQ-17)
- [ ] T-21 In-process metrics aggregates (REQ-06)
- [ ] T-22 Chat service turn pipeline (REQ-06, REQ-10, REQ-12, REQ-13, REQ-14)
- [ ] T-23 FastAPI app: `/chat`, `/threads/{id}`, `/metrics` (REQ-06, REQ-11)
- [ ] T-24 Streamlit dashboard (REQ-20)

## Evaluation
- [ ] T-25 Golden set and loader (REQ-18)
- [ ] T-26 Deterministic metrics and LLM judges (REQ-18)
- [ ] T-27 Evaluation runner, baseline comparison, and report (REQ-18, REQ-19, NFR-02)

## Wrap-up
- [ ] T-28 Verify model IDs against provider APIs and record results (REQ-08)
- [ ] T-29 Run evaluation and commit results (REQ-19)
- [ ] T-30 README and DECISIONS (all)
