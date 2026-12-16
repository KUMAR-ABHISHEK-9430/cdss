import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        """
        # CDSS — Clinical RAG for Indian healthcare

        Runs the whole pipeline on this machine: **PostgreSQL + pgvector** → **PubMedBERT** embeddings →
        hybrid search + **bge-reranker-v2-m3** → **Qwen2.5-7B-Instruct** grounded answers →
        audit (dosage · citation · NLI) → answer or DLQ refusal.
        """
    )
    return (mo,)


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path

    REPO_URL = "https://github.com/KUMAR-ABHISHEK-9430/cdss.git"
    PROJECT = Path(os.environ.get("CDSS_DIR", "/marimo/cdss"))
    # Upload stw_data/, pubmed_raw/ and/or cdss_db.dump here via the molab file browser
    DATA_DIR = Path(os.environ.get("CDSS_DATA_DIR", "/marimo/data"))

    def sh(cmd: str) -> str:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, executable="/bin/bash")
        return (r.stdout + r.stderr).strip()

    def ensure_postgres() -> str:
        """Install (first run) and start PostgreSQL + pgvector inside the sandbox."""
        if not shutil.which("pg_ctlcluster"):
            sh("apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
               "postgresql postgresql-contrib postgresql-17-pgvector")
        sh("pg_ctlcluster 17 main start")
        sh("""su postgres -c "psql -tc \\"SELECT 1 FROM pg_roles WHERE rolname='medical_rag'\\" | grep -q 1 || """
           """psql -c \\"CREATE ROLE medical_rag LOGIN SUPERUSER PASSWORD 'medical_rag_dev'\\"" """)
        sh("""su postgres -c "psql -tc \\"SELECT 1 FROM pg_database WHERE datname='medical_rag'\\" | grep -q 1 """
           """|| createdb -O medical_rag medical_rag" """)
        return sh("pg_lsclusters")

    if not (PROJECT / "src").exists():
        sh(f"git clone --depth 1 {REPO_URL} {PROJECT}")

    env_file = PROJECT / ".env"
    if not env_file.exists():
        env_file.write_text(
            "PGHOST=localhost\nPGPORT=5432\nPGDATABASE=medical_rag\nPGUSER=medical_rag\nPGPASSWORD=medical_rag_dev\n"
            "LLM_BACKEND=hf\nLLM_MODEL=Qwen/Qwen2.5-7B-Instruct\n"
            "INGESTION_SEQUENTIAL_MODEL_LOADING=false\nINGESTION_EMBEDDING_BATCH_SIZE=128\n"
        )

    # Raw corpora are not in git: link them from DATA_DIR when present
    for src, dst in [(DATA_DIR / "stw_data", PROJECT / "stw_data"),
                     (DATA_DIR / "pubmed_raw", PROJECT / "pubmed" / "data" / "pubmed_raw")]:
        if src.exists() and not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.symlink_to(src)

    pg_status = ensure_postgres()
    if str(PROJECT) not in sys.path:
        sys.path.insert(0, str(PROJECT))
    os.chdir(PROJECT)
    print(pg_status)
    return DATA_DIR, PROJECT


@app.cell
def _(DATA_DIR, PROJECT, mo):
    import subprocess as _sp
    import sys as _sys

    from sqlalchemy import text as _text

    from src.infra.database import engine, run_migrations, verify_tables
    from src.infra.vector_store import verify_vector_store
    from src.ingestion.kg_loader import load_all

    # Fresh sandbox + saved dump: restore instead of re-ingesting
    _dump = next((p for p in (DATA_DIR / "cdss_db.dump", PROJECT / "data" / "backups" / "cdss_db.dump")
                  if p.exists()), None)
    with engine.connect() as _conn:
        _populated = bool(_conn.execute(_text("SELECT to_regclass('child_chunks') IS NOT NULL")).scalar())
        if _populated:
            _populated = bool(_conn.execute(_text("SELECT EXISTS (SELECT 1 FROM child_chunks)")).scalar())
    restored_from = None
    if _dump and not _populated:
        _sp.run([_sys.executable, "scripts/db_backup.py", "restore", "--file", str(_dump)], check=True)
        restored_from = _dump

    run_migrations()
    kg_counts = load_all()
    tables = verify_tables()
    store_info = verify_vector_store()
    mo.md(
        (f"**Restored from** `{restored_from.name}` · " if restored_from else "")
        + f"**Schema:** {sum(tables.values())}/{len(tables)} tables · "
        f"**pgvector** {store_info['pgvector_version']} · "
        f"**indexed:** {store_info['active_chunks']} chunks from {store_info['documents']} documents · "
        f"**KG:** {kg_counts['drug_registry'] + kg_counts['nlem_added']} drugs "
        f"({kg_counts['nlem_matched_seed'] + kg_counts['nlem_added']} NLEM 2022), {kg_counts['conditions']} conditions"
    )
    return


@app.cell
def _(mo):
    ingest_button = mo.ui.run_button(label="Ingest STW + PubMed corpus")
    mo.vstack([mo.md("### Ingestion\nNot needed after a restore. Re-runnable: every write is an upsert."), ingest_button])
    return (ingest_button,)


@app.cell
def _(PROJECT, ingest_button, mo):
    mo.stop(not ingest_button.value, mo.md("_Press the button to (re)ingest._"))

    from src.config import settings
    from src.ingestion.pipeline import ingest_document
    from src.ingestion.sources import find_pubmed_requests, find_stw_requests

    _requests = find_stw_requests(settings.stw_data_dir) + find_pubmed_requests(settings.pubmed_data_dir)
    _results = []
    for _req in mo.status.progress_bar(_requests, title="Ingesting"):
        _results.append(ingest_document(_req))
    mo.md(
        f"**{sum(r.success for r in _results)}/{len(_results)}** documents · "
        f"{sum(r.parent_chunks for r in _results)} parents · {sum(r.vectors_stored for r in _results)} vectors"
    )
    return


@app.cell
def _(mo):
    question = mo.ui.text_area(
        value="What is the first-line treatment for Kawasaki disease?",
        label="Clinical question",
        full_width=True,
    )
    ask_button = mo.ui.run_button(label="Ask")
    mo.vstack([mo.md("### Ask"), question, ask_button])
    return ask_button, question


@app.cell
async def _(ask_button, mo, question):
    mo.stop(not ask_button.value)

    from src.graph.clinical_graph import run_clinical_query

    state = await run_clinical_query(question.value)
    _details = state.get("audit_details") or {}
    _verdict = "✅ Released" if state.get("audit_passed") else f"⛔ Refused — `{state.get('dlq_reason')}`"
    if state.get("cache_hit"):
        _verdict += " · ⚡ from cache"
    _sources = [p.citation_tag for p in state.get("retrieved_parents", [])]
    _alerts = state.get("interaction_alerts") or []
    mo.vstack([
        mo.md(f"**{_verdict}** · rerank {state.get('max_rerank_score', 0):.2f} · NLI {state.get('grounding_score', 0):.2f}"),
        mo.md(state.get("final_answer") or ""),
        mo.callout(mo.md("\n".join(
            f"- **{a['severity'].upper()}** {a['drug_a']} + {a['drug_b']}: {a['clinical_significance']}" for a in _alerts
        )), kind="warn") if _alerts else mo.md(""),
        mo.accordion({
            "Model draft": mo.md(state.get("generated_answer") or "_none_"),
            "Audit details": mo.json(_details),
            "Evidence": mo.md("\n".join(f"- {s}" for s in _sources) or "_none_"),
        }),
    ])
    return


@app.cell
def _(mo):
    meds = mo.ui.text(value="Ecosprin, Warfarin, Pan, Clopilet", label="Medications (generic or brand)", full_width=True)
    mo.vstack([mo.md("### Drug interaction check"), meds])
    return (meds,)


@app.cell
def _(meds, mo):
    from src.safety.interactions import check_interactions, resolve_drug_names

    _resolved = resolve_drug_names([m for m in meds.value.split(",") if m.strip()])
    _alerts = check_interactions(_resolved)
    mo.vstack([
        mo.md(f"Resolved: {', '.join(_resolved) or '_none_'}"),
        mo.ui.table(_alerts, selection=None) if _alerts else mo.md("_No known interactions in the knowledge graph._"),
    ])
    return


@app.cell
def _(mo):
    bench_button = mo.ui.run_button(label="Run benchmark")
    mo.vstack([mo.md("### Benchmark\n`data/benchmarks/cdss_benchmark.json` through the full graph."), bench_button])
    return (bench_button,)


@app.cell
async def _(bench_button, mo):
    mo.stop(not bench_button.value)

    from src.evaluation.benchmark import run_benchmark

    report = await run_benchmark()
    _rows = [{k: r.get(k) for k in ("id", "expect", "outcome", "correct", "dlq_reason", "missing_facts", "seconds")}
             for r in report["results"]]
    mo.vstack([mo.json(report["summary"]), mo.ui.table(_rows, selection=None)])
    return


@app.cell
def _(mo):
    from sqlalchemy import text as _text

    from src.infra.database import engine as _engine

    with _engine.connect() as _conn:
        _dlq = _conn.execute(_text(
            "SELECT created_at, failure_reason, round(max_rerank_score::numeric, 3) AS rerank, "
            "left(query_text, 120) AS query FROM clinical_rag_dlq ORDER BY created_at DESC LIMIT 50"
        )).mappings().all()
    mo.vstack([mo.md("### DLQ (latest 50)"), mo.ui.table([dict(r) for r in _dlq], selection=None)])
    return


if __name__ == "__main__":
    app.run()
