"""PostgreSQL vector store: pgvector (dense) + tsvector full-text (sparse) over child_chunks."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

import structlog
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.config import settings

logger = structlog.get_logger(__name__)

TABLE_NAME = "child_chunks"

_FILTERABLE_COLUMNS = {"document_id", "source_type", "disease", "evidence_tier", "page_number"}

_LEXICAL_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from",
    "how", "in", "is", "it", "of", "on", "or", "should", "the", "to", "what", "when",
    "which", "who", "why", "with", "patient", "patients",
}
_LEXICAL_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-]{1,}")


@dataclass
class ChunkRow:
    """Child chunk returned by a search, with its raw score."""

    chunk_id: str
    parent_id: str
    document_id: str
    content: str
    evidence_tier: int
    source_type: str
    page_number: Optional[int]
    section: Optional[str]
    disease: Optional[str]
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


def to_pgvector_literal(vector: Iterable[float]) -> str:
    """Serialize floats into pgvector text format."""
    return "[" + ",".join(f"{float(x):.7f}" for x in vector) + "]"


def build_lexical_query(query: str) -> str:
    """Build an OR-ed tsquery from informative terms (plainto_tsquery ANDs everything)."""
    tokens = [t.strip("-") for t in _LEXICAL_TOKEN_RE.findall(query.lower())]
    terms = [t for t in dict.fromkeys(tokens) if t and t not in _LEXICAL_STOPWORDS]
    rendered = [" <-> ".join(part for part in t.split("-") if part) for t in terms]
    return " | ".join(f"({r})" if "<->" in r else r for r in rendered if r)


def _where_clause(filters: Optional[dict[str, Any]], params: dict[str, Any]) -> str:
    clauses = ["c.is_active = TRUE"]
    for key, value in (filters or {}).items():
        if key not in _FILTERABLE_COLUMNS:
            raise ValueError(f"Unsupported filter column: {key}")
        if value is None:
            continue
        param = f"f_{key}"
        if isinstance(value, (list, tuple, set)):
            clauses.append(f"c.{key} = ANY(:{param})")
            params[param] = list(value)
        else:
            clauses.append(f"c.{key} = :{param}")
            params[param] = value
    return " AND ".join(clauses)


def _row_to_chunk(row: Any) -> ChunkRow:
    meta = row["metadata"] or {}
    if isinstance(meta, str):
        meta = json.loads(meta)
    return ChunkRow(
        chunk_id=row["chunk_id"],
        parent_id=row["parent_id"],
        document_id=row["document_id"],
        content=row["content"],
        evidence_tier=int(row["evidence_tier"]),
        source_type=row["source_type"],
        page_number=row["page_number"],
        section=row["section"],
        disease=row["disease"],
        score=float(row["score"]),
        metadata=meta,
    )


_SELECT_COLUMNS = (
    "c.chunk_id, c.parent_id, c.document_id, c.content, c.evidence_tier, c.source_type, "
    "c.page_number, c.section, c.disease, c.metadata"
)


class PgVectorStore:
    """Data access for the child_chunks table."""

    def __init__(self, engine: Optional[Engine] = None) -> None:
        if engine is None:
            from src.infra.database import engine as default_engine

            engine = default_engine
        self.engine = engine

    def upsert_chunks(self, embedded_chunks: list[dict[str, Any]], batch_size: int = 200) -> int:
        """Upsert embedded chunks (output of EmbeddingService.embed_chunks)."""
        if not embedded_chunks:
            return 0

        sql = text(f"""
            INSERT INTO {TABLE_NAME} (
                chunk_id, parent_id, document_id, chunk_index, content, token_count,
                evidence_tier, source_type, page_number, section, disease, is_active,
                embedding, metadata
            ) VALUES (
                :chunk_id, :parent_id, :document_id, :chunk_index, :content, :token_count,
                :evidence_tier, :source_type, :page_number, :section, :disease, TRUE,
                CAST(:embedding AS vector), CAST(:metadata AS jsonb)
            )
            ON CONFLICT (chunk_id) DO UPDATE SET
                content = EXCLUDED.content,
                token_count = EXCLUDED.token_count,
                evidence_tier = EXCLUDED.evidence_tier,
                section = EXCLUDED.section,
                disease = EXCLUDED.disease,
                page_number = EXCLUDED.page_number,
                embedding = EXCLUDED.embedding,
                metadata = EXCLUDED.metadata,
                is_active = TRUE
        """)

        total = 0
        with self.engine.begin() as conn:
            for start in range(0, len(embedded_chunks), batch_size):
                batch = embedded_chunks[start:start + batch_size]
                rows = []
                for item in batch:
                    meta = dict(item.get("metadata") or {})
                    tier = meta.get("evidence_tier", 3)
                    rows.append({
                        "chunk_id": item["chunk_id"],
                        "parent_id": meta["parent_id"],
                        "document_id": meta["document_id"],
                        "chunk_index": meta.get("chunk_index", 0),
                        "content": item["content"],
                        "token_count": meta.get("token_count") or len(item["content"].split()),
                        "evidence_tier": int(getattr(tier, "value", tier)),
                        "source_type": meta.get("source_type", "guideline"),
                        "page_number": meta.get("page_number"),
                        "section": meta.get("section"),
                        "disease": meta.get("disease"),
                        "embedding": to_pgvector_literal(item["dense_vector"]),
                        "metadata": json.dumps(meta.get("extra") or {}),
                    })
                conn.execute(sql, rows)
                total += len(rows)

        logger.info("pgvector_upsert_complete", total_chunks=total)
        return total

    def set_document_active(self, document_id: str, active: bool) -> int:
        """Set is_active for all chunks of a document."""
        with self.engine.begin() as conn:
            result = conn.execute(
                text(f"UPDATE {TABLE_NAME} SET is_active = :active WHERE document_id = :doc_id"),
                {"active": active, "doc_id": document_id},
            )
        return int(result.rowcount or 0)

    def delete_document(self, document_id: str) -> int:
        """Delete all chunks of a document."""
        with self.engine.begin() as conn:
            result = conn.execute(
                text(f"DELETE FROM {TABLE_NAME} WHERE document_id = :doc_id"),
                {"doc_id": document_id},
            )
        return int(result.rowcount or 0)

    def dense_search(
        self,
        query_vector: list[float],
        top_k: int = 50,
        filters: Optional[dict[str, Any]] = None,
        ef_search: Optional[int] = None,
    ) -> list[ChunkRow]:
        """Cosine similarity search (score = 1 - cosine distance)."""
        params: dict[str, Any] = {"qvec": to_pgvector_literal(query_vector), "k": top_k}
        where = _where_clause(filters, params)
        ef = ef_search or settings.vectors.hnsw_ef_search
        sql = text(f"""
            SELECT {_SELECT_COLUMNS},
                   1 - (c.embedding <=> CAST(:qvec AS vector)) AS score
            FROM {TABLE_NAME} c
            WHERE {where}
            ORDER BY c.embedding <=> CAST(:qvec AS vector)
            LIMIT :k
        """)
        with self.engine.begin() as conn:
            conn.execute(text(f"SET LOCAL hnsw.ef_search = {int(ef)}"))
            rows = conn.execute(sql, params).mappings().fetchall()
        return [_row_to_chunk(r) for r in rows]

    def sparse_search(
        self,
        query: str,
        top_k: int = 50,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[ChunkRow]:
        """Full-text search ranked by ts_rank_cd."""
        tsquery = build_lexical_query(query)
        if not tsquery:
            return []
        params: dict[str, Any] = {"tsq": tsquery, "k": top_k}
        where = _where_clause(filters, params)
        sql = text(f"""
            SELECT {_SELECT_COLUMNS},
                   ts_rank_cd(c.content_tsv, q, 32) AS score
            FROM {TABLE_NAME} c, to_tsquery('english', :tsq) q
            WHERE {where} AND c.content_tsv @@ q
            ORDER BY score DESC
            LIMIT :k
        """)
        with self.engine.connect() as conn:
            rows = conn.execute(sql, params).mappings().fetchall()
        return [_row_to_chunk(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        """Chunk and document counts."""
        with self.engine.connect() as conn:
            row = conn.execute(text(f"""
                SELECT count(*) AS chunks,
                       count(*) FILTER (WHERE is_active) AS active_chunks,
                       count(DISTINCT document_id) AS documents
                FROM {TABLE_NAME}
            """)).mappings().one()
        return dict(row)


def verify_vector_store(store: Optional[PgVectorStore] = None) -> dict[str, Any]:
    """Return pgvector version and store counts."""
    store = store or get_vector_store()
    with store.engine.connect() as conn:
        version = conn.execute(
            text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")
        ).scalar()
    info = store.stats()
    info["pgvector_version"] = version
    return info


_default_store: Optional[PgVectorStore] = None


def get_vector_store() -> PgVectorStore:
    """Process-wide vector store."""
    global _default_store
    if _default_store is None:
        _default_store = PgVectorStore()
    return _default_store
