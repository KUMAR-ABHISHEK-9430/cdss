"""PostgreSQL cache for audited answers, invalidated by TTL and knowledge-base changes."""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import structlog
from sqlalchemy import text

from src.config import settings
from src.infra.database import get_db_session

logger = structlog.get_logger(__name__)

# State fields stored for a released answer
CACHED_FIELDS = (
    "final_answer", "audit_passed", "max_rerank_score", "grounding_score", "numeric_verified",
    "citation_verified", "audit_details", "interaction_alerts", "retrieved_parents", "query_sanitized",
)


def config_fingerprint() -> str:
    """Settings that change answers; any change makes old entries unreachable."""
    parts = [
        settings.llm.model, settings.models.embedding_model, settings.models.reranker_model,
        settings.models.nli_model, str(settings.thresholds.rerank_score_threshold),
        str(settings.thresholds.nli_entailment_threshold), str(settings.retrieval.final_top_k),
    ]
    return "|".join(parts)


def cache_key(sanitized_query: str) -> str:
    normalized = re.sub(r"\s+", " ", sanitized_query.strip().lower()).rstrip("?.! ")
    return hashlib.sha256(f"{config_fingerprint()}::{normalized}".encode()).hexdigest()


def kb_version(session) -> str:
    """Hash of the active document set; changes on every (re)ingestion or invalidation."""
    row = session.execute(text("""
        SELECT md5(coalesce(string_agg(document_id || ':' || sha256_hash || ':' || is_active::text, ','
                                       ORDER BY document_id), ''))
        FROM ingestion_ledger
    """)).scalar()
    return row or "empty"


def _serialize(state: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key in CACHED_FIELDS:
        value = state.get(key)
        if key == "retrieved_parents":
            value = [p.model_dump(mode="json") if hasattr(p, "model_dump") else p for p in value or []]
        out[key] = value
    return out


def _deserialize(payload: dict[str, Any]) -> dict[str, Any]:
    from src.models.retrieval import RetrievedParent

    state = dict(payload)
    state["retrieved_parents"] = [RetrievedParent.model_validate(p) for p in payload.get("retrieved_parents") or []]
    return state


def get_cached(sanitized_query: str) -> dict[str, Any] | None:
    """Return a cached final state, or None on miss/expiry/KB change/error."""
    if not settings.cache.enabled:
        return None
    key = cache_key(sanitized_query)
    try:
        with get_db_session() as session:
            row = session.execute(
                text("""
                    UPDATE query_cache SET hit_count = hit_count + 1
                    WHERE cache_key = :k AND expires_at > NOW() AND kb_version = :v
                    RETURNING response
                """),
                {"k": key, "v": kb_version(session)},
            ).scalar()
    except Exception as e:
        logger.warning("query_cache_read_failed", error=str(e))
        return None
    if row is None:
        return None
    logger.info("query_cache_hit", key=key[:12])
    return _deserialize(row if isinstance(row, dict) else json.loads(row))


def put_cached(sanitized_query: str, state: dict[str, Any]) -> bool:
    """Store a released (audit-passed) answer. Returns True if written."""
    if not settings.cache.enabled or not state.get("audit_passed"):
        return False
    try:
        with get_db_session() as session:
            session.execute(
                text("""
                    INSERT INTO query_cache (cache_key, kb_version, response, expires_at)
                    VALUES (:k, :v, CAST(:r AS jsonb), NOW() + make_interval(hours => :ttl))
                    ON CONFLICT (cache_key) DO UPDATE SET
                        kb_version = EXCLUDED.kb_version, response = EXCLUDED.response,
                        hit_count = 0, created_at = NOW(), expires_at = EXCLUDED.expires_at
                """),
                {"k": cache_key(sanitized_query), "v": kb_version(session),
                 "r": json.dumps(_serialize(state), default=str), "ttl": settings.cache.ttl_hours},
            )
        return True
    except Exception as e:
        logger.warning("query_cache_write_failed", error=str(e))
        return False


def purge_expired() -> int:
    """Delete expired entries. Returns rows removed."""
    with get_db_session() as session:
        return session.execute(text("DELETE FROM query_cache WHERE expires_at <= NOW()")).rowcount or 0
