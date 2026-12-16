"""
Infrastructure Bootstrap — One-shot setup for all databases and collections.

Runs:
  1. PostgreSQL migrations (all tables, pgvector child_chunks, knowledge graph)
  2. pgvector verification (extension + HNSW/GIN indexed child_chunks table)
  3. Optional knowledge-graph seed (--seed-kg)

Usage:
    python scripts/bootstrap_infra.py            # migrations + checks
    python scripts/bootstrap_infra.py --seed-kg  # also load the drug/condition KG seed
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# Force UTF-8 output on Windows (cp1252 can't encode emoji)
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import structlog

structlog.configure(
    processors=[
        structlog.stdlib.add_log_level,
        structlog.dev.ConsoleRenderer(),
    ],
)
logger = structlog.get_logger(__name__)


def _wait_for_postgres(max_retries: int = 10, delay: float = 2.0) -> bool:
    """Wait until PostgreSQL accepts connections (docker may still be initialising)."""
    import psycopg
    from src.config import settings as cfg

    for attempt in range(1, max_retries + 1):
        try:
            conn = psycopg.connect(cfg.db.url.replace("postgresql+psycopg://", "postgresql://"), connect_timeout=3)
            conn.close()
            return True
        except Exception:
            print(f"     ...Waiting for PostgreSQL (attempt {attempt}/{max_retries})")
            time.sleep(delay)
    return False


def bootstrap_postgres() -> bool:
    """Run PostgreSQL migrations (includes knowledge graph tables)."""
    print("\n" + "=" * 60)
    print("  1/3  PostgreSQL — Applying Migrations")
    print("=" * 60)

    if not _wait_for_postgres():
        print("  ✗  Could not connect to PostgreSQL after retries.")
        print("     Is PostgreSQL running? Try: docker compose up -d postgres")
        return False

    try:
        from src.infra.database import run_migrations, verify_tables

        run_migrations()
        tables = verify_tables()

        all_ok = all(tables.values())
        for table, exists in tables.items():
            status = "✓" if exists else "✗"
            print(f"  {status}  {table}")

        return all_ok
    except Exception as e:
        print(f"  ✗  PostgreSQL setup failed: {e}")
        print(f"     Is PostgreSQL running? Try: docker compose up -d postgres")
        return False


def bootstrap_vector_store() -> bool:
    """Check pgvector and the child_chunks table."""
    print("\n" + "=" * 60)
    print("  2/3  pgvector — Verifying Vector Store")
    print("=" * 60)
    try:
        from src.infra.vector_store import verify_vector_store

        info = verify_vector_store()
        print(f"  ✓  pgvector {info['pgvector_version']} | chunks={info['chunks']} | documents={info['documents']}")
        return info["pgvector_version"] is not None
    except Exception as e:
        print(f"  ✗  Vector store check failed: {e}")
        return False


def bootstrap_knowledge_graph() -> bool:
    """Load the knowledge-graph seed."""
    print("\n" + "=" * 60)
    print("  3/3  Knowledge Graph — Loading Seed")
    print("=" * 60)
    try:
        from src.ingestion.kg_loader import load_kg_seed

        counts = load_kg_seed()
        for key, value in counts.items():
            print(f"  ✓  {key}: {value}")
        return True
    except Exception as e:
        print(f"  ✗  Knowledge graph seed failed: {e}")
        return False


def main():
    print("=" * 60)
    print("  Medical RAG — Infrastructure Bootstrap")
    print("=" * 60)

    results = {
        "PostgreSQL": bootstrap_postgres(),
        "pgvector": bootstrap_vector_store(),
    }
    if "--seed-kg" in sys.argv:
        results["Knowledge graph"] = bootstrap_knowledge_graph()

    print("\n" + "=" * 60)
    print("  Summary")
    print("=" * 60)
    for service, ok in results.items():
        status = "✓ READY" if ok else "✗ FAILED"
        print(f"  {status}  {service}")

    if all(results.values()):
        print("\n  🎉 All infrastructure is ready!")
        return 0
    else:
        print("\n  ⚠  Some services failed. Check logs above.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
