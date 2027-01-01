# Routed retail agents

A retail operations assistant with specialist agents for stock, sales, and suppliers. Each step is routed to the cheapest model that can handle it.

See [PROJECT.md](PROJECT.md) for the documented purpose, run instructions, and checks. Design choices and tradeoffs are in [DECISIONS.md](DECISIONS.md).

Offline check (tests that need no live services):

```sh
python scripts/check.py
```
