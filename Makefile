.PHONY: up down logs eval data test lint typecheck

up:
	docker compose up -d --build --wait

down:
	docker compose down

logs:
	docker compose logs -f api mcp

eval:
	docker compose run --rm api python -m retail_ops_agents.evaluation.runner

data:
	uv run python scripts/generate_data.py

test:
	uv run pytest

lint:
	uv run ruff check .
	uv run ruff format --check .

typecheck:
	uv run mypy
