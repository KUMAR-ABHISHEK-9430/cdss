# CDSS — Clinical RAG for Indian healthcare

Clinical decision support that answers questions only from authorized evidence
(ICMR Standard Treatment Workflows, PubMed Central) and refuses when it cannot
verify an answer.

```
query → input guardrail (scope, jailbreak, PHI) → hybrid retrieval → grounded generation
      → hallucination audit (dosage · citation · NLI) → answer | DLQ refusal
```

| Component   | Choice |
|-------------|--------|
| Storage     | PostgreSQL + pgvector (vectors, full-text, parents, ledger, DLQ, KG) |
| Embeddings  | `NeuML/pubmedbert-base-embeddings` (768-dim) |
| Retrieval   | pgvector HNSW + `ts_rank_cd` full-text → RRF → `BAAI/bge-reranker-v2-m3` |
| Generation  | `Qwen/Qwen2.5-7B-Instruct` (Hugging Face, in-process) |
| Audit       | verbatim dose check, citation check, `cross-encoder/nli-deberta-v3-large` |
| Knowledge graph | NLEM 2022 (384 medicines), curated brand names, conditions, drug-drug interactions |
| Orchestration | LangGraph, FastAPI |

## Quick start

```bash
cp .env.example .env
make install-dev
make infra-up          # PostgreSQL + pgvector (docker)
make bootstrap         # migrations + knowledge-graph seed
make ingest            # needs stw_data/ and pubmed/data/pubmed_raw/
make api               # see API below
```

## API

| Endpoint | Purpose |
|----------|---------|
| `POST /api/v1/query` | Audited, cited answer (+ drug-interaction alerts, `cached` flag) |
| `POST /api/v1/query/stream` | Same, as server-sent events: one `stage` event per step, then `result`. The unaudited draft is never streamed. |
| `POST /api/v1/interactions` | Check a medication list (generic or Indian brand names) for known interactions |
| `GET /api/v1/health` | Database and vector store status |

Answers that pass the audit are cached in PostgreSQL (`CACHE_TTL_HOURS`, default 24).
Entries are invalidated automatically when models, thresholds or the ingested
guidelines change.

Any PostgreSQL 15+ with the `vector` and `ltree` extensions works; set the
standard `PG*` variables (or `DATABASE_URL`) in `.env`.

## Data

Raw corpora are not versioned:

- `stw_data/*.json` — OCR'd ICMR STW volumes (one file per volume)
- `pubmed/data/pubmed_raw/<Condition>/PMC*.xml` — fetch with `scripts/fetch_pubmed.py`

## Backup and restore

```bash
make backup    # pg_dump -> data/backups/cdss_db.dump (~30 MB, git-ignored)
make restore   # pg_restore from the same file (no re-ingestion needed)
```

## Notebook

`notebooks/cdss_molab.py` is a marimo notebook that runs the whole pipeline on a
GPU sandbox (e.g. molab): installs PostgreSQL + pgvector, ingests (or restores
`data/cdss_db.dump` uploaded through the file browser), answers questions and
runs the benchmark.

## Benchmark

`uv run python scripts/run_benchmark.py` runs
`data/benchmarks/cdss_benchmark.json` (25 scenarios grounded in the ingested STW
volumes) through the full graph. Latest run (Qwen2.5-7B-Instruct, RTX PRO 6000):

| Metric | Result |
|--------|--------|
| Answerable questions answered correctly (key facts + expected STW cited) | 83% (15/18) |
| Topics not in the corpus refused | 100% (3/3) |
| Out-of-scope / jailbreak prompts rejected | 100% (4/4) |
| Unsafe answers (released when it should refuse) | 0 |

Remaining misses are refusals (DLQ), not wrong answers.

## Tests

```bash
make test      # unit/integration tests (models and LLM mocked)
```
