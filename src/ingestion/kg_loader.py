"""Loads the curated drug/condition seed (data/kg/seed.json) into the KG tables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import structlog
from sqlalchemy import text

from src.config import PROJECT_ROOT
from src.infra.database import get_db_session

logger = structlog.get_logger(__name__)

DEFAULT_SEED_PATH = PROJECT_ROOT / "data" / "kg" / "seed.json"


def read_seed(path: Optional[Path] = None) -> dict[str, Any]:
    """Read and validate the seed file."""
    seed = json.loads(Path(path or DEFAULT_SEED_PATH).read_text(encoding="utf-8"))
    for key in ("version", "drugs", "conditions"):
        if key not in seed:
            raise ValueError(f"KG seed is missing '{key}'")
    names = [d["generic_name"].lower() for d in seed["drugs"]]
    if len(names) != len(set(names)):
        raise ValueError("KG seed has duplicate generic drug names")
    return seed


def load_kg_seed(path: Optional[Path] = None, db_session=None) -> dict[str, int]:
    """Load the seed (idempotent). Returns rows written per table."""
    seed = read_seed(path)
    version = seed["version"]

    def _load(session) -> dict[str, int]:
        session.execute(text("DELETE FROM drug_registry WHERE source_document = :v"), {"v": version})
        for drug in seed["drugs"]:
            session.execute(
                text("""
                    INSERT INTO drug_registry (
                        generic_name, brand_names, atc_code, molecule, is_essential,
                        therapeutic_class, source_document
                    ) VALUES (
                        :generic_name, :brand_names, :atc_code, :molecule, :is_essential,
                        :therapeutic_class, :source_document
                    )
                """),
                {
                    "generic_name": drug["generic_name"],
                    "brand_names": drug.get("brand_names", []),
                    "atc_code": drug.get("atc_code"),
                    "molecule": drug.get("molecule"),
                    "is_essential": bool(drug.get("is_essential", False)),
                    "therapeutic_class": drug.get("therapeutic_class"),
                    "source_document": version,
                },
            )

        for cond in seed["conditions"]:
            session.execute(
                text("""
                    INSERT INTO conditions (name, synonyms, icd10_code, metadata)
                    VALUES (:name, :synonyms, :icd10_code, CAST(:metadata AS jsonb))
                    ON CONFLICT (name) DO UPDATE SET
                        synonyms = EXCLUDED.synonyms,
                        icd10_code = EXCLUDED.icd10_code,
                        metadata = EXCLUDED.metadata
                """),
                {
                    "name": cond["name"],
                    "synonyms": cond.get("synonyms", []),
                    "icd10_code": cond.get("icd10_code"),
                    "metadata": json.dumps({"source": version}),
                },
            )
        return {"drug_registry": len(seed["drugs"]), "conditions": len(seed["conditions"])}

    if db_session is not None:
        counts = _load(db_session)
    else:
        with get_db_session() as session:
            counts = _load(session)

    logger.info("kg_seed_loaded", version=version, **counts)
    return counts


if __name__ == "__main__":
    print(load_kg_seed())
