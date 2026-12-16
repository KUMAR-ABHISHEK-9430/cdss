.PHONY: help install install-dev infra-up infra-down bootstrap ingest backup restore models api test lint format clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

install: ## Install dependencies
	uv sync

install-dev: ## Install with dev tools
	uv sync --group dev

infra-up: ## Start PostgreSQL + pgvector
	docker compose up -d postgres

infra-down: ## Stop services
	docker compose down

bootstrap: ## Apply migrations and load the KG seed
	uv run python scripts/bootstrap_infra.py --seed-kg

ingest: ## Ingest STW + PubMed corpora
	uv run python scripts/run_ingestion.py --source all

backup: ## Dump the database to data/backups/cdss_db.dump
	uv run python scripts/db_backup.py backup

restore: ## Restore the database from data/backups/cdss_db.dump
	uv run python scripts/db_backup.py restore

models: ## Pre-download all models
	uv run python scripts/download_models.py

api: ## Run the API locally
	uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

test: ## Run tests with coverage
	uv run pytest --cov=src --cov-report=term-missing

lint: ## Lint and check formatting
	uv run ruff check src tests scripts
	uv run ruff format --check src tests scripts

format: ## Auto-format
	uv run ruff format src tests scripts
	uv run ruff check --fix src tests scripts

clean: ## Remove caches
	uv run python -c "import pathlib, shutil; [shutil.rmtree(p) for n in ('__pycache__', '.pytest_cache', '.ruff_cache', '.mypy_cache') for p in pathlib.Path('.').rglob(n)]"
