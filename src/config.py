"""
Medical RAG — Centralized Configuration
Loads all settings from environment variables / .env file.
Uses Pydantic Settings for type-safe, validated configuration.
"""

from __future__ import annotations

from pathlib import Path
from urllib.parse import quote_plus

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Project root is the directory containing this file's parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = str(PROJECT_ROOT / ".env")


class DatabaseSettings(BaseSettings):
    """PostgreSQL connection. Reads PG* (libpq) or POSTGRES_* variables; DATABASE_URL overrides."""

    model_config = SettingsConfigDict(env_file=_ENV_FILE, extra="ignore")

    host: str = Field(default="localhost", validation_alias=AliasChoices("PGHOST", "POSTGRES_HOST"))
    port: int = Field(default=5434, validation_alias=AliasChoices("PGPORT", "POSTGRES_PORT"))
    db: str = Field(default="medical_rag", validation_alias=AliasChoices("PGDATABASE", "POSTGRES_DB"))
    user: str = Field(default="medical_rag", validation_alias=AliasChoices("PGUSER", "POSTGRES_USER"))
    password: str = Field(
        default="changeme_in_production", validation_alias=AliasChoices("PGPASSWORD", "POSTGRES_PASSWORD")
    )
    sslmode: str | None = Field(default=None, validation_alias=AliasChoices("PGSSLMODE", "POSTGRES_SSLMODE"))
    database_url: str | None = Field(default=None, validation_alias=AliasChoices("DATABASE_URL"))

    @property
    def url(self) -> str:
        if self.database_url:
            return self.database_url
        base = f"postgresql+psycopg://{quote_plus(self.user)}:{quote_plus(self.password)}@{self.host}:{self.port}/{self.db}"
        return f"{base}?sslmode={self.sslmode}" if self.sslmode else base


class RedisSettings(BaseSettings):
    """Redis — OPTIONAL, only for query caching when needed."""

    model_config = SettingsConfigDict(env_prefix="REDIS_", env_file=_ENV_FILE, extra="ignore")

    url: str = "redis://localhost:6379/0"
    enabled: bool = False  # Disabled by default; PostgreSQL handles parent chunks


class LLMSettings(BaseSettings):
    """Generation LLM. backend: hf (transformers), openai (compatible endpoint) or mock."""

    model_config = SettingsConfigDict(env_prefix="LLM_", env_file=_ENV_FILE, extra="ignore")

    backend: str = "hf"
    model: str = "Qwen/Qwen2.5-7B-Instruct"
    device: str = "auto"  # auto | cuda | cpu
    dtype: str = "bfloat16"
    load_in_4bit: bool = False
    max_new_tokens: int = 768
    # openai backend only
    base_url: str | None = None
    api_key: str | None = None
    timeout: int = 120
    max_retries: int = 2

    @field_validator("backend")
    @classmethod
    def validate_backend(cls, v: str) -> str:
        v = v.lower()
        if v not in {"hf", "openai", "mock"}:
            raise ValueError(f"LLM_BACKEND must be one of hf, openai, mock (got {v!r})")
        return v


class ModelSettings(BaseSettings):
    """Encoder model identifiers (embeddings, reranker, NLI)."""

    model_config = SettingsConfigDict(env_prefix="", env_file=_ENV_FILE, extra="ignore")

    embedding_model: str = "NeuML/pubmedbert-base-embeddings"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    nli_model: str = "cross-encoder/nli-deberta-v3-large"
    model_device: str = "auto"


class ThresholdSettings(BaseSettings):
    """Clinical safety thresholds — these are non-negotiable cutoffs."""

    model_config = SettingsConfigDict(env_prefix="", env_file=_ENV_FILE, extra="ignore")

    rerank_score_threshold: float = Field(default=0.65, description="Minimum reranker score to proceed with generation")
    nli_entailment_threshold: float = Field(
        default=0.95, description="Minimum NLI entailment score for claim verification"
    )

    @field_validator("rerank_score_threshold", "nli_entailment_threshold")
    @classmethod
    def validate_threshold_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {v}")
        return v


class VectorSettings(BaseSettings):
    """pgvector index configuration (must match migration 006)."""

    model_config = SettingsConfigDict(env_prefix="", env_file=_ENV_FILE, extra="ignore")

    dense_vector_dim: int = 768  # PubMedBERT base output dimension
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128
    hnsw_ef_search: int = 100


class IngestionSettings(BaseSettings):
    """Document ingestion pipeline configuration."""

    model_config = SettingsConfigDict(env_prefix="INGESTION_", env_file=_ENV_FILE, extra="ignore")

    # OCR settings
    ocr_enabled: bool = True
    ocr_languages: list[str] = Field(default_factory=lambda: ["en"])
    ocr_use_gpu: bool = False  # Set True if CUDA available (Docling/EasyOCR only)
    ocr_confidence_threshold: float = 0.5

    # Table extraction
    table_extraction_enabled: bool = True

    # Embedding batch size (lower = less memory)
    embedding_batch_size: int = 32

    # Unload models between stages (low RAM); set false on GPU machines
    sequential_model_loading: bool = True


class RetrievalSettings(BaseSettings):
    """Hybrid retrieval configuration."""

    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_", env_file=_ENV_FILE, extra="ignore")

    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    rerank_top_n: int = 30
    final_top_k: int = 5
    min_context_score: float = 0.3  # drop weakly relevant chunks from the LLM context
    enable_kg_expansion: bool = True


class CacheSettings(BaseSettings):
    """Answer cache in PostgreSQL (query_cache table)."""

    model_config = SettingsConfigDict(env_prefix="CACHE_", env_file=_ENV_FILE, extra="ignore")

    enabled: bool = True
    ttl_hours: int = 24


class Settings(BaseSettings):
    """Root settings — aggregates all subsettings."""

    model_config = SettingsConfigDict(
        env_file=_ENV_FILE,
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sub-configurations
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    thresholds: ThresholdSettings = Field(default_factory=ThresholdSettings)
    vectors: VectorSettings = Field(default_factory=VectorSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)

    # Ask the NLI model "is this a medical question?" when no clinical keyword matches
    guardrail_semantic_scope: bool = True

    # Security
    hmac_secret_key: str = "change_this_to_a_secure_random_key"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Data paths
    pubmed_data_dir: Path = PROJECT_ROOT / "pubmed" / "data"
    stw_data_dir: Path = PROJECT_ROOT / "stw_data"

    # PubMed / NCBI
    ncbi_api_key: str | None = None


# Singleton instance
settings = Settings()
