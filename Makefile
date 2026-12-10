.PHONY: check lint types layers limits test up down demo

check: lint types layers limits test

lint:
	uv run ruff check .
	uv run ruff format --check .

types:
	uv run mypy

layers:
	uv run lint-imports

limits:
	uv run python scripts/check_limits.py --max-lines 400 --min-test-ratio 0.70

test:
	uv run pytest

up:
	docker compose up -d --build

down:
	docker compose down -v

demo:
	scripts/demo/run_all.sh
