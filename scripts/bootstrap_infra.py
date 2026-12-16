"""
Infrastructure Bootstrap — One-shot setup for all databases and collections.

Runs:
  1. PostgreSQL migrations (DDL for all tables — including knowledge graph tables)
  2. Qdrant collection creation (dense + sparse vectors)

Usage:
    python scripts/bootstrap_infra.py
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

    dsn = f"host={cfg.db.host} port={cfg.db.port} dbname={cfg.db.db} user={cfg.db.user} password={cfg.db.password}"
    for attempt in range(1, max_retries + 1):
        try:
            conn = psycopg.connect(dsn, connect_timeout=3)
            conn.close()
            return True
        except Exception:
            print(f"     ...Waiting for PostgreSQL (attempt {attempt}/{max_retries})")
            time.sleep(delay)
    return False


def _wait_for_qdrant(max_retries: int = 10, delay: float = 2.0) -> bool:
    """Wait until Qdrant health endpoint responds."""
    import urllib.request
    from src.config import settings as cfg

    url = f"http://{cfg.qdrant.host}:{cfg.qdrant.port}/healthz"
    for attempt in range(1, max_retries + 1):
        try:
            urllib.request.urlopen(url, timeout=3)
            return True
        except Exception:
            print(f"     ...Waiting for Qdrant (attempt {attempt}/{max_retries})")
            time.sleep(delay)
    return False


def bootstrap_postgres() -> bool:
    """Run PostgreSQL migrations (includes knowledge graph tables)."""
    print("\n" + "=" * 60)
    print("  1/2  PostgreSQL — Applying Migrations")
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


def bootstrap_qdrant() -> bool:
    """Create Qdrant collection with hybrid vectors."""
    print("\n" + "=" * 60)
    print("  2/2  Qdrant — Creating Collection")
    print("=" * 60)

    if not _wait_for_qdrant():
        print("  ✗  Could not connect to Qdrant after retries.")
        print("     Is Qdrant running? Try: docker compose up -d qdrant")
        return False

    try:
        from src.infra.qdrant_setup import create_clinical_collection, verify_collection, get_qdrant_client

        client = get_qdrant_client()
        create_clinical_collection(client)
        info = verify_collection(client)

        print(f"  ✓  Collection: {info['name']}")
        print(f"     Status: {info['status']}")
        print(f"     Dense dim: {info['dense_dim']}")
        print(f"     Points: {info['points_count']}")
        return True
    except Exception as e:
        print(f"  ✗  Qdrant setup failed: {e}")
        print(f"     Is Qdrant running? Try: docker compose up -d qdrant")
        return False


def main():
    print("=" * 60)
    print("  Medical RAG — Infrastructure Bootstrap")
    print("=" * 60)

    results = {
        "PostgreSQL": bootstrap_postgres(),
        "Qdrant": bootstrap_qdrant(),
    }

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
