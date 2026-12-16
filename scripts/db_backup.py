"""Back up or restore the CDSS PostgreSQL database with pg_dump / pg_restore.

Usage:
    python scripts/db_backup.py backup  [--file data/backups/cdss_db.dump]
    python scripts/db_backup.py restore [--file data/backups/cdss_db.dump]
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings  # noqa: E402

DEFAULT_FILE = PROJECT_ROOT / "data" / "backups" / "cdss_db.dump"


def _pg_env() -> dict[str, str]:
    db = settings.db
    env = dict(os.environ, PGHOST=db.host, PGPORT=str(db.port), PGDATABASE=db.db,
               PGUSER=db.user, PGPASSWORD=db.password)
    if db.sslmode:
        env["PGSSLMODE"] = db.sslmode
    return env


def backup(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pg_dump", "-Fc", "-Z", "6", "-f", str(path)], env=_pg_env(), check=True)
    print(f"Wrote {path} ({path.stat().st_size / 1e6:.1f} MB)")


def restore(path: Path) -> None:
    if not path.exists():
        sys.exit(f"Dump not found: {path}")
    env = _pg_env()
    subprocess.run(
        ["psql", "-q", "-c", "CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS ltree;"],
        env=env, check=True,
    )
    # --clean drops existing objects first, so restoring twice is safe
    subprocess.run(["pg_restore", "--clean", "--if-exists", "--no-owner", "-d", env["PGDATABASE"], str(path)],
                   env=env, check=True)
    print(f"Restored {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["backup", "restore"])
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()
    if not shutil.which("pg_dump"):
        sys.exit("pg_dump/pg_restore not found: install the PostgreSQL client tools")
    (backup if args.action == "backup" else restore)(args.file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
