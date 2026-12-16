"""
PostgreSQL Database Connection & Session Management

Provides SQLAlchemy engine, session factories, and a helper to run
the raw SQL migrations from infra/migrations/.
"""

from __future__ import annotations

import os
from pathlib import Path
from contextlib import contextmanager
from typing import Generator

import structlog
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker

from src.config import settings, PROJECT_ROOT

logger = structlog.get_logger(__name__)

# SQLAlchemy engine (sync — sufficient for ingestion and DLQ writes)
engine = create_engine(
    settings.db.url,
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
    pool_recycle=3600,
    echo=False,
)

# Session factory
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


@contextmanager
def get_db_session() -> Generator[Session, None, None]:
    """Context manager for database sessions with automatic cleanup."""
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def _split_sql_statements(sql: str) -> list[str]:
    """
    Split a SQL script on semicolons while respecting dollar-quoted blocks ($$...$$).

    The naive ``sql.split(';')`` breaks PL/pgSQL function bodies that use
    ``$$ ... $$`` delimiters.  This splitter tracks dollar-quoting state so
    that semicolons *inside* a function body are ignored.
    """
    statements: list[str] = []
    current: list[str] = []
    in_dollar_quote = False

    for line in sql.split("\n"):
        # Count $$ toggles to track if we're inside a dollar-quoted block
        dollar_count = line.count("$$")
        if dollar_count % 2 == 1:
            in_dollar_quote = not in_dollar_quote

        current.append(line)

        # Only split on a trailing `;` when we're NOT inside $$..$$
        if not in_dollar_quote and line.rstrip().endswith(";"):
            stmt = "\n".join(current).strip()
            if stmt and stmt != ";":
                statements.append(stmt)
            current = []

    # Catch any trailing statement without a final `;`
    leftover = "\n".join(current).strip()
    if leftover and leftover != ";":
        statements.append(leftover)

    return statements


def run_migrations() -> None:
    """
    Run all SQL migration files from infra/migrations/ in order.

    Files are sorted alphabetically, so use numeric prefixes (001_, 002_, ...).
    Each migration is idempotent (uses IF NOT EXISTS / IF EXISTS).
    """
    migrations_dir = PROJECT_ROOT / "infra" / "migrations"

    if not migrations_dir.exists():
        logger.warning("migrations_dir_not_found", path=str(migrations_dir))
        return

    sql_files = sorted(migrations_dir.glob("*.sql"))

    if not sql_files:
        logger.warning("no_migrations_found", path=str(migrations_dir))
        return

    logger.info("running_migrations", count=len(sql_files))

    with engine.connect() as conn:
        for sql_file in sql_files:
            logger.info("applying_migration", file=sql_file.name)
            sql_content = sql_file.read_text(encoding="utf-8")

            statements = _split_sql_statements(sql_content)

            for statement in statements:
                # Skip pure comments
                if all(line.strip().startswith("--") or not line.strip() for line in statement.split("\n")):
                    continue
                try:
                    conn.execute(text(statement))
                except Exception as e:
                    logger.error("migration_statement_failed", file=sql_file.name, error=str(e))
                    raise

            conn.commit()
            logger.info("migration_applied", file=sql_file.name)

    logger.info("all_migrations_complete")


def verify_tables() -> dict[str, bool]:
    """Verify that all expected tables exist."""
    expected_tables = [
        "ingestion_ledger",
        "clinical_rag_dlq",
        "parent_chunks",
        "child_chunks",
        "drug_registry",
        # Knowledge graph tables (replacing Neo4j)
        "conditions",
        "symptoms",
        "molecules",
        "drug_condition_relations",
        "drug_drug_interactions",
        "snomed_hierarchy",
        "guidelines",
    ]

    results = {}
    with engine.connect() as conn:
        for table in expected_tables:
            result = conn.execute(
                text(
                    "SELECT EXISTS ("
                    "  SELECT FROM information_schema.tables "
                    "  WHERE table_schema = 'public' AND table_name = :name"
                    ")"
                ),
                {"name": table},
            )
            results[table] = result.scalar()

    return results


def test_connection() -> bool:
    """Test database connectivity with a lightweight query."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as e:
        logger.warning("database_connection_test_failed", error=str(e))
        return False


if __name__ == "__main__":
    print("Running database migrations...")
    run_migrations()
    print("\nVerifying tables:")
    for table, exists in verify_tables().items():
        status = "✓" if exists else "✗"
        print(f"  {status} {table}")
