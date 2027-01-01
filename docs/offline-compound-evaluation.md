# Offline compound graph evaluation

This is an additive local contract evaluation in `tests/test_offline_compound_evaluation.py`. It uses the existing graph, supervisor validation and repair, specialists, tool loop, in-process MCP server, authorization, inventory query and read-only query code. It reuses `tests/scripted_router.py` for every model response and uses baseline routing mode, so it does not test model tier classification. A temporary synthetic policy is chunked by the production chunker; deterministic fixture selection replaces vector retrieval. An in-memory SQLite fixture executes the production inventory SELECT after translating PostgreSQL placeholders and `::text` casts. This is not evidence of PostgreSQL behavior, HTTP MCP transport, embeddings or production retrieval. The adapter records the read-only request but does not enforce a database read-only transaction.

## Expected contract

For “At S03, which products are below safety stock and what is the emergency replenishment policy?”, the scripted first plan selects invalid `weather_agent`. The expected repair request contains the validation error, and the repaired plan is, in order:

1. `data_agent`: `List products below safety stock at S03.`
2. `policy_agent`: `What is the emergency replenishment policy?`

Expected model steps are `supervisor`, `supervisor`, `data_agent`, `data_agent`, `policy_agent`, `synthesize`. Expected tool calls are `get_inventory` with `{"store_id":"S03","below_safety_stock":true}`, then `search_policies` with the policy task and `k=4`. The SQL fixture contains an in-stock S03 item and an under-stock S04 item to test filtering; the expected sole row is S03/SYN-1001, 12 on hand, safety stock 40. The synthetic policy states that below 50% of safety stock, delivery should be requested within 48 hours. The test checks both findings reach synthesis, the policy citation, and the scripted final answer. The answers are scripted: even a passing test would establish contract and data flow for this scenario, not independent model accuracy or general grounding.

For “Write a poem about autumn.” the scripted supervisor returns no steps and the scope reply `I cover retail policies, sales, inventory, stores, and suppliers.` Expected tool calls and SQL executions are empty. This checks handling of a scripted refusal, not whether a real model will refuse.

## Observed execution

On 2026-12-29, `.\.venv\Scripts\python.exe -m pytest tests/test_graph.py -q` exited 1 before pytest started: `uv trampoline failed to spawn Python child process`, caused by `permission denied (os error 5)`. `py -0p` reported `No installed Pythons found!`. The configured base interpreter is inaccessible in this environment. The new evaluation therefore has **no observed plan, tool calls, grounding, or refusal** here; its assertions are expectations, not a trace or a pass. Docker's local engine was unavailable as well. No dependencies were installed and no services or model APIs were contacted.

When a usable existing project environment is available, run `python -m pytest tests/test_offline_compound_evaluation.py tests/test_graph.py -q`. The new tests write `compound-evidence.json` and `refusal-evidence.json` under their respective pytest temporary directories, including expected and observed fields and failure status when execution reaches the test body. Early graph failures capture only the model steps and SQL parameters reached so far. Treat the temporary directory as disposable; it contains only synthetic fixtures and scripted outputs. A failure before test setup may prevent an evidence file from being created.

## Attribution and scope

The evaluation builds on the repository as found at commit `ed60b11` and leaves existing source and attribution intact. The commit identifies its author, but this local inspection does not establish authorship or license provenance for every underlying component; no broader ownership claim is made. The fixture text and evaluation are newly added for this local exercise.
