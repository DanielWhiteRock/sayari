.PHONY: check lint types layers limits test up down demo logs logs-check logs-pull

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

logs:
	uv run python scripts/analyse_logs.py --log-dir logs --out logs/analysis

logs-check:
	uv run python scripts/analyse_logs.py --log-dir logs --check

logs-pull:
	mkdir -p logs && docker compose cp api:/app/logs/. logs/
