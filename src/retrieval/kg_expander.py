"""
Knowledge Graph Query Expander — Phase 3 Task 3.1

Queries PostgreSQL Knowledge Graph tables (drug_registry, conditions, molecules)
to resolve clinical entities, map commercial Indian brand names to generic INN names,
and augment queries with clinical synonyms for improved hybrid recall.
"""

from __future__ import annotations

import re
from typing import Any, Optional

import structlog
from sqlalchemy import text

from src.infra.database import get_db_session

logger = structlog.get_logger(__name__)

# Common clinical stopwords to filter out before entity matching
_STOPWORDS = {
    "a", "an", "the", "in", "on", "at", "to", "for", "of", "with", "by", "from",
    "is", "are", "was", "were", "what", "which", "how", "when", "why", "where",
    "can", "could", "should", "would", "dose", "dosage", "adult", "child",
    "pediatric", "treatment", "therapy", "management", "guideline", "protocol",
    "recommendation", "recommended", "patient", "clinical", "use", "first", "line",
}

_WORD_PATTERN = re.compile(r"[a-zA-Z0-9\-]{2,}")


def _extract_candidate_terms(text_str: str) -> list[str]:
    """
    Extract 1-gram, 2-gram, and 3-gram candidate terms from the query,
    skipping purely stopword phrases.
    """
    words = _WORD_PATTERN.findall(text_str.lower())
    if not words:
        return []

    candidates: list[str] = []

    # 1-grams (filtered)
    for w in words:
        if w not in _STOPWORDS and len(w) >= 2:
            candidates.append(w)

    # 2-grams
    for i in range(len(words) - 1):
        w1, w2 = words[i], words[i + 1]
        if w1 not in _STOPWORDS or w2 not in _STOPWORDS:
            candidates.append(f"{w1} {w2}")

    # 3-grams
    for i in range(len(words) - 2):
        w1, w2, w3 = words[i], words[i + 1], words[i + 2]
        if any(w not in _STOPWORDS for w in (w1, w2, w3)):
            candidates.append(f"{w1} {w2} {w3}")

    return list(dict.fromkeys(candidates))  # Deduplicate preserving order


def expand_query(
    query: str,
    db_session=None,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Expand a clinical query with generic drug names, brand synonyms,
    and condition terminology from the Knowledge Graph.

    Args:
        query: User's original clinical query.
        db_session: Optional SQLAlchemy session (defaults to get_db_session()).

    Returns:
        (augmented_query, expanded_entities)
    """
    if not query.strip():
        return query, []

    candidates = _extract_candidate_terms(query)
    if not candidates:
        return query, []

    expanded_entities: list[dict[str, Any]] = []
    synonyms_to_append: list[str] = []
    seen_synonyms: set[str] = {c.lower() for c in candidates}

    def _query_kg(session) -> None:
        for term in candidates:
            # 1. Lookup in drug_registry (generic name or brand names array)
            # Exact generic/brand match; prefix match only for long single words
            drug_rows = session.execute(
                text("""
                    SELECT id, generic_name, brand_names, molecule, therapeutic_class
                    FROM drug_registry
                    WHERE lower(generic_name) = :term
                       OR EXISTS (SELECT 1 FROM unnest(brand_names) b WHERE lower(b) = :term)
                       OR (:allow_prefix AND lower(generic_name) LIKE :term_prefix)
                    LIMIT 3
                """),
                {
                    "term": term,
                    "allow_prefix": " " not in term and len(term) >= 6,
                    "term_prefix": f"{term}%",
                },
            ).mappings().fetchall()

            for d in drug_rows:
                generic = d["generic_name"]
                molecule = d.get("molecule")
                brands = d.get("brand_names") or []

                entity_info = {
                    "entity_type": "drug",
                    "matched_term": term,
                    "generic_name": generic,
                    "brand_names": brands,
                    "molecule": molecule,
                }
                expanded_entities.append(entity_info)

                # Add generic name if not in original query
                if generic.lower() not in seen_synonyms:
                    synonyms_to_append.append(generic)
                    seen_synonyms.add(generic.lower())

                # Add molecule if distinct
                if molecule and molecule.lower() not in seen_synonyms:
                    synonyms_to_append.append(molecule)
                    seen_synonyms.add(molecule.lower())

                # Add top brands if searching by generic
                for b in brands[:2]:
                    if b.lower() not in seen_synonyms:
                        synonyms_to_append.append(b)
                        seen_synonyms.add(b.lower())

            # 2. Lookup in conditions (name or synonyms array)
            # Exact name/synonym match (substring matching added noise)
            cond_rows = session.execute(
                text("""
                    SELECT id, name, synonyms, icd10_code
                    FROM conditions
                    WHERE lower(name) = :term
                       OR EXISTS (SELECT 1 FROM unnest(synonyms) s WHERE lower(s) = :term)
                    LIMIT 3
                """),
                {"term": term},
            ).mappings().fetchall()

            for c in cond_rows:
                cname = c["name"]
                synonyms = c.get("synonyms") or []

                entity_info = {
                    "entity_type": "condition",
                    "matched_term": term,
                    "name": cname,
                    "synonyms": synonyms,
                    "icd10_code": c.get("icd10_code"),
                }
                expanded_entities.append(entity_info)

                if cname.lower() not in seen_synonyms:
                    synonyms_to_append.append(cname)
                    seen_synonyms.add(cname.lower())

                for s in synonyms[:2]:
                    if s.lower() not in seen_synonyms:
                        synonyms_to_append.append(s)
                        seen_synonyms.add(s.lower())

    try:
        if db_session is not None:
            _query_kg(db_session)
        else:
            with get_db_session() as session:
                _query_kg(session)
    except Exception as e:
        logger.warning("kg_expansion_query_failed", error=str(e), query=query)
        return query, []

    if synonyms_to_append:
        augmented_query = f"{query.strip()} {' '.join(synonyms_to_append)}"
    else:
        augmented_query = query.strip()

    logger.info(
        "kg_expansion_completed",
        original_query=query[:60],
        augmented=augmented_query != query.strip(),
        entity_count=len(expanded_entities),
        synonyms_added=len(synonyms_to_append),
    )

    return augmented_query, expanded_entities
