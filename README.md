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
| Orchestration | LangGraph, FastAPI |

## Quick start

```bash
cp .env.example .env
make install-dev
make infra-up          # PostgreSQL + pgvector (docker)
make bootstrap         # migrations + knowledge-graph seed
make ingest            # needs stw_data/ and pubmed/data/pubmed_raw/
make api               # POST /api/v1/query
```

Any PostgreSQL 15+ with the `vector` and `ltree` extensions works; set the
standard `PG*` variables (or `DATABASE_URL`) in `.env`.

## Data

Raw corpora are not versioned:

- `stw_data/*.json` — OCR'd ICMR STW volumes (one file per volume)
- `pubmed/data/pubmed_raw/<Condition>/PMC*.xml` — fetch with `scripts/fetch_pubmed.py`

## Notebook

`notebooks/cdss_molab.py` is a marimo notebook that runs the whole pipeline on a
GPU sandbox (e.g. molab): installs PostgreSQL + pgvector, ingests, answers
questions and runs the benchmark.

## Tests

```bash
make test      # unit/integration tests (models and LLM mocked)
```
