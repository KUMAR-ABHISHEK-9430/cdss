.PHONY: help setup infra models test lint clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $$1, $$2}'

# ============================================================
# Setup
# ============================================================

setup: ## Full local setup: install deps + start services + bootstrap DB
	uv sync
	copy .env.example .env 2>NUL || true
	docker compose up -d
	timeout /t 15
	uv run python scripts/bootstrap_infra.py

install: ## Install Python dependencies via uv
	uv sync

install-dev: ## Install with dev dependencies
	uv sync --group dev

# ============================================================
# Infrastructure
# ============================================================

infra-up: ## Start all Docker services
	docker compose up -d

infra-down: ## Stop all Docker services
	docker compose down

infra-reset: ## Reset all data volumes (DESTRUCTIVE)
	docker compose down -v
	docker compose up -d
	timeout /t 15
	uv run python scripts/bootstrap_infra.py

bootstrap: ## Run database migrations and schema setup
	uv run python scripts/bootstrap_infra.py

# ============================================================
# Models
# ============================================================

models: ## Download all ML models (excluding LLM)
	uv run python scripts/download_models.py --skip-llm

models-all: ## Download ALL models including LLM (~20GB)
	uv run python scripts/download_models.py

models-embedding: ## Download only embedding model
	uv run python scripts/download_models.py --only embedding

models-reranker: ## Download only reranker model
	uv run python scripts/download_models.py --only reranker

# ============================================================
# Testing & Quality
# ============================================================

test: ## Run all tests
	uv run pytest tests/ -v --cov=src --cov-report=term-missing

lint: ## Run linting
	uv run ruff check src/ tests/
	uv run ruff format --check src/ tests/

format: ## Auto-format code
	uv run ruff format src/ tests/
	uv run ruff check --fix src/ tests/

typecheck: ## Run type checking
	uv run mypy src/

# ============================================================
# Cleanup
# ============================================================

clean: ## Remove cached files
	del /s /q *.pyc 2>NUL
	for /d /r . %%d in (__pycache__) do @if exist "%%d" rd /s /q "%%d"
	for /d /r . %%d in (.pytest_cache) do @if exist "%%d" rd /s /q "%%d"
	for /d /r . %%d in (.mypy_cache) do @if exist "%%d" rd /s /q "%%d"
