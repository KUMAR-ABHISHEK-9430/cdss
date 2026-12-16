"""Drug-drug interaction alerts from the knowledge graph (drug_drug_interactions)."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path
from typing import Any

import structlog
from sqlalchemy import text

from src.config import PROJECT_ROOT
from src.infra.database import get_db_session

logger = structlog.get_logger(__name__)

INTERACTIONS_PATH = PROJECT_ROOT / "data" / "kg" / "interactions.json"
_SEVERITY_ORDER = {"contraindicated": 0, "major": 1, "moderate": 2, "minor": 3}


def _run(db_session, fn):
    if db_session is not None:
        return fn(db_session)
    with get_db_session() as session:
        return fn(session)


def _drug_id(session, name: str):
    return session.execute(
        text("SELECT id FROM drug_registry WHERE lower(generic_name) = lower(:n) ORDER BY created_at LIMIT 1"),
        {"n": name},
    ).scalar()


def load_interactions(path: Path | None = None, db_session=None) -> dict[str, int]:
    """Load the curated interaction pairs (idempotent). Needs drugs loaded first."""
    data = json.loads(Path(path or INTERACTIONS_PATH).read_text(encoding="utf-8"))

    def _load(session) -> dict[str, int]:
        session.execute(text("DELETE FROM drug_drug_interactions WHERE source = :s"), {"s": data["version"]})
        loaded = skipped = 0
        for item in data["interactions"]:
            ids = [_drug_id(session, n) for n in item["drugs"]]
            if None in ids:
                logger.warning("interaction_drug_missing", drugs=item["drugs"])
                skipped += 1
                continue
            a, b = sorted(ids, key=str)
            session.execute(
                text("""
                    INSERT INTO drug_drug_interactions
                        (drug_a_id, drug_b_id, severity, mechanism, clinical_significance, source)
                    VALUES (:a, :b, :severity, :mechanism, :sig, :source)
                    ON CONFLICT (drug_a_id, drug_b_id) DO UPDATE SET
                        severity = EXCLUDED.severity, mechanism = EXCLUDED.mechanism,
                        clinical_significance = EXCLUDED.clinical_significance, source = EXCLUDED.source
                """),
                {"a": a, "b": b, "severity": item["severity"], "mechanism": item.get("mechanism"),
                 "sig": item.get("clinical_significance"), "source": data["version"]},
            )
            loaded += 1
        return {"interactions": loaded, "interactions_skipped": skipped}

    return _run(db_session, _load)


def resolve_drug_names(names: list[str], db_session=None) -> list[str]:
    """Map generic or brand names to registry generic names (unknown names are dropped)."""
    def _resolve(session) -> list[str]:
        out: list[str] = []
        for n in names:
            row = session.execute(
                text("""
                    SELECT generic_name FROM drug_registry
                    WHERE lower(generic_name) = lower(:n)
                       OR EXISTS (SELECT 1 FROM unnest(brand_names) b WHERE lower(b) = lower(:n))
                    ORDER BY created_at LIMIT 1
                """),
                {"n": n.strip()},
            ).scalar()
            if row and row not in out:
                out.append(row)
        return out

    return _run(db_session, _resolve)


def check_interactions(generic_names: list[str], db_session=None) -> list[dict[str, Any]]:
    """Return known interactions among the given generic drugs, most severe first."""
    names = list(dict.fromkeys(n for n in generic_names if n))
    if len(names) < 2:
        return []

    def _check(session) -> list[dict[str, Any]]:
        rows = session.execute(
            text("""
                SELECT a.generic_name AS drug_a, b.generic_name AS drug_b, i.severity,
                       i.mechanism, i.clinical_significance, i.source
                FROM drug_drug_interactions i
                JOIN drug_registry a ON a.id = i.drug_a_id
                JOIN drug_registry b ON b.id = i.drug_b_id
                WHERE lower(a.generic_name) = ANY(:names) AND lower(b.generic_name) = ANY(:names)
            """),
            {"names": [n.lower() for n in names]},
        ).mappings().all()
        return [dict(r) for r in rows]

    try:
        alerts = _run(db_session, _check)
    except Exception as e:
        logger.warning("interaction_check_failed", error=str(e))
        return []
    alerts.sort(key=lambda r: _SEVERITY_ORDER.get(r["severity"], 9))
    logger.info("interaction_check", drugs=len(names), pairs=len(list(combinations(names, 2))), alerts=len(alerts))
    return alerts
