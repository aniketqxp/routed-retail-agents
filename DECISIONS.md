# Decisions

Each entry: context, choice, alternative considered, tradeoff accepted.

## 1. Plan-once supervisor instead of a swarm
Context: compound questions need more than one specialist, in a known order.
Choice: the supervisor emits one JSON plan (at most 4 steps); the graph runs the steps in order and synthesizes.
Alternative: a swarm with agent-to-agent handoffs, or a supervisor re-invoked after every step.
Tradeoff: no re-planning when a step returns something unexpected. In exchange the agent path is known up front, each turn costs one planning call, and tool-call accuracy can be scored against a fixed expectation.

## 2. Heuristic classifier with a small-model tie-break
Context: routing has to decide a tier before the model call it is trying to make cheaper.
Choice: an integer score from the step text (length, clause joins, reasoning keywords, entity mentions). Low goes to `small`, high to `large`; only the band in between asks the small model.
Alternative: classify every step with a model, or train a classifier.
Tradeoff: keyword heuristics misjudge unusual phrasing. They cost nothing on most steps, and a failed tie-break falls to `large`, so errors cost money rather than accuracy.

## 3. Exact-match cache on the first message of a thread
Context: repeated questions should not reach a model, but an answer depends on who asks and on what was said before.
Choice: Redis key = sha256 of normalized text, role, store scope, and routing mode; only a thread's first message is looked up or stored.
Alternative: semantic (embedding) cache, or caching every turn.
Tradeoff: paraphrases miss and follow-ups are never cached. No answer can be served to the wrong role, store, or conversation.

## 4. Guardrails at the request boundary and in the MCP server
Context: the model is the component an attacker steers, so nothing it controls may decide access.
Choice: PII redaction and injection checks run in the chat service before any model call; role checks run in the MCP server, with identity sent in HTTP headers set by the client code, never in tool arguments.
Alternative: enforce access in agent prompts or in the client-side tool wrapper.
Tradeoff: every tool call passes an authorization step, and the server trusts its network peer for identity, which is acceptable only because auth is out of scope.

## 5. Injection check fails closed
Context: the small-model check runs only for messages with weak injection signals, and the provider can be down.
Choice: when that check cannot complete, the message is refused with `injection_check_unavailable`.
Alternative: let the message through.
Tradeoff: an outage refuses some legitimate messages that happen to mention instructions or prompts. Suspicious text never reaches agents holding tool access unchecked.

## 6. LLM judge: three-point rubric, different model family
Context: correctness and groundedness of free-text answers need a grader, and the grader must not favour its own output.
Choice: a judge group that leads with a different family from the `large` answering model, scoring 0, 0.5, or 1 against a written rubric in JSON mode, with one retry on off-scale output. Blocked turns are scored without the judge.
Alternative: a 1 to 10 scale, exact-match scoring, or the answering model as judge.
Tradeoff: three points are coarse. They are more repeatable on small free-tier judges, and judge failures are reported as unjudged rather than scored.

## 7. Neo4j for supplier impact
Context: "which stores are affected if supplier X is delayed" walks supplier to product to store with a per-hop property.
Choice: Neo4j with two fixed Cypher queries behind MCP tools.
Alternative: recursive joins over the same data in Postgres.
Tradeoff: a second database to run and seed for a graph this small. The traversal is one readable pattern and the supply agent has a store separate from the SQL one, which is the point of having three specialists.

## 8. Cue-based name redaction instead of an NER model
Context: PII redaction needs personal names, which regexes for emails and numbers do not cover.
Choice: redact capitalized names that follow a cue ("customer", "my name is", "Mr.", and similar).
Alternative: spaCy or a transformer NER model.
Tradeoff: names without a cue are missed. A general NER model tags store, product, and supplier names as entities and would add a model download to the image; cue matching leaves domain terms intact.

## 9. Own tool loop on LiteLLM instead of a LangChain chat model
Context: every model call must go through LiteLLM with per-call tier, cost, and fallback records.
Choice: a bounded tool loop that calls `ModelRouter` directly and executes the LangChain tools loaded from MCP.
Alternative: `create_react_agent` with a LangChain chat-model wrapper around LiteLLM.
Tradeoff: about 100 lines of loop to maintain. One code path does accounting and fallback for agents, guardrails, classifier, and judge.

## 10. One router deployment per model, ordered fallback
Context: `models.yaml` lists a chain per tier, and LiteLLM Router load-balances deployments that share a name.
Choice: each chain entry is its own deployment; the router wrapper walks the chain in file order and records `used_fallback`.
Alternative: one named group per tier with LiteLLM picking the deployment.
Tradeoff: fallback sequencing lives in this code, not in LiteLLM. The primary is always tried first, so routed and baseline costs are comparable.

## 11. Evaluation runs in-process through the chat service
Context: evaluation needs both routing modes, per-case tool records, and a cache it can clear.
Choice: the runner builds the same `ChatService` as the API and passes `mode` per request.
Alternative: drive `POST /chat` over HTTP against two API instances.
Tradeoff: HTTP serialization and FastAPI overhead are not in the measured latency. Guardrails, cache, checkpointer, MCP calls, and models are the real ones.

## 12. Tool-call accuracy counts successful calls only
Context: adversarial cases expect a store manager's cross-store query to be attempted and denied.
Choice: a case passes when its expected tools succeeded and no tool outside the optional set did; failed calls are ignored.
Alternative: compare the full attempted call sequence.
Tradeoff: a wasted failed call is not penalized here (it shows up in latency and cost). A denied call, which disclosed nothing, does not fail a refusal case.

## 13. fastmcp pinned below 4
Context: fastmcp 4 depends on mcp 2, while langchain-mcp-adapters 0.3 requires mcp below 2.
Choice: `fastmcp>=3.4,<4`.
Alternative: drop langchain-mcp-adapters and call the MCP client directly.
Tradeoff: no fastmcp 4 features until the adapter supports mcp 2.

## 14. Repository layout additions
Context: the layout was specified up front.
Choice: added `Dockerfile` and `.dockerignore` (compose builds one application image), `tests/scripted_router.py`, `tests/agent_fakes.py`, and `tests/chat_fakes.py` (test doubles used by several test modules), `data/golden_set.yaml`, and `data/retrieval_queries.yaml`.
Alternative: build the image inline in compose; repeat the doubles per test module.
Tradeoff: seven files outside the given tree.

## 15. Weaviate with vector-only ranking by default
Context: policy retrieval moved from Chroma to Weaviate through langchain-weaviate, whose `similarity_search` always runs a hybrid query; 40 self-labelled queries (20 keyword, 20 paraphrase) over 42 chunks, top 4, alpha fixed before the run.
Choice: `retrieval_alpha = 1.0`. Vector-only: hit@1 0.825, recall@4 0.950, MRR 0.875. Hybrid alpha 0.5: 0.700, 0.900, 0.769. BM25: 0.675, 0.725, 0.696. p50 latency 63 ms in all three.
Alternative: hybrid at 0.5. It won keyword queries 20/20 vs 19/20 hit@1 but lost paraphrases 8/20 vs 14/20 (8 vector-only wins, 2 hybrid-only).
Tradeoff: one exact-term query ranks second instead of first. The set is small, written by one person, and no other alpha was tried, so a held-out set is needed before tuning.
