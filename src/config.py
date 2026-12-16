"""
Medical RAG — Centralized Configuration
Loads all settings from environment variables / .env file.
Uses Pydantic Settings for type-safe, validated configuration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


# Project root is the directory containing this file's parent
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class DatabaseSettings(BaseSettings):
    """PostgreSQL — primary data store for DLQ, ingestion ledger, parent chunks."""

    model_config = SettingsConfigDict(env_prefix="POSTGRES_")

    host: str = "localhost"
    port: int = 5434
    db: str = "medical_rag"
    user: str = "medical_rag"
    password: str = "changeme_in_production"

    @property
    def url(self) -> str:
        return f"postgresql+psycopg://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"

    @property
    def async_url(self) -> str:
        return f"postgresql+psycopg_async://{self.user}:{self.password}@{self.host}:{self.port}/{self.db}"


class QdrantSettings(BaseSettings):
    """Qdrant — vector database for hybrid dense+sparse retrieval."""

    model_config = SettingsConfigDict(env_prefix="QDRANT_")

    host: str = "localhost"
    port: int = 6333
    grpc_port: int = 6334
    api_key: Optional[str] = None




class RedisSettings(BaseSettings):
    """Redis — OPTIONAL, only for query caching when needed."""

    model_config = SettingsConfigDict(env_prefix="REDIS_")

    url: str = "redis://localhost:6379/0"
    enabled: bool = False  # Disabled by default; PostgreSQL handles parent chunks


class LLMSettings(BaseSettings):
    """LLM inference configuration (LangChain ChatOpenAI / CLIProxyAPI)."""

    model_config = SettingsConfigDict(env_prefix="LLM_")

    base_url: str = "http://127.0.0.1:8317/v1"
    api_key: str = "123456"
    model: str = "gemini-3.8-flash-high"
    timeout: int = 120
    max_retries: int = 2


class ModelSettings(BaseSettings):
    """ML model paths and identifiers."""

    model_config = SettingsConfigDict(env_prefix="")

    embedding_model: str = "NeuML/pubmedbert-base-embeddings"
    reranker_model: str = "BAAI/bge-reranker-large"
    nli_model: str = "microsoft/deberta-v3-large-mnli"
    clinical_llm_model: str = "BioMistral/BioMistral-7B"


class ThresholdSettings(BaseSettings):
    """Clinical safety thresholds — these are non-negotiable cutoffs."""

    model_config = SettingsConfigDict(env_prefix="")

    rerank_score_threshold: float = Field(default=0.65, description="Minimum reranker score to proceed with generation")
    nli_entailment_threshold: float = Field(default=0.98, description="Minimum NLI entailment score for claim verification")

    @field_validator("rerank_score_threshold", "nli_entailment_threshold")
    @classmethod
    def validate_threshold_range(cls, v: float) -> float:
        if not 0.0 <= v <= 1.0:
            raise ValueError(f"Threshold must be between 0.0 and 1.0, got {v}")
        return v


class VectorSettings(BaseSettings):
    """Vector index configuration for Qdrant."""

    model_config = SettingsConfigDict(env_prefix="")

    dense_vector_dim: int = 768  # PubMedBERT base output dimension
    hnsw_m: int = 16
    hnsw_ef_construct: int = 128


class IngestionSettings(BaseSettings):
    """Document ingestion pipeline configuration."""

    model_config = SettingsConfigDict(env_prefix="INGESTION_")

    # OCR settings
    ocr_enabled: bool = True
    ocr_languages: list[str] = Field(default_factory=lambda: ["en"])
    ocr_use_gpu: bool = False  # Set True if CUDA available
    ocr_confidence_threshold: float = 0.5

    # Table extraction
    table_extraction_enabled: bool = True

    # Embedding batch size (lower = less memory)
    embedding_batch_size: int = 32

    # Force sequential model loading to save memory
    sequential_model_loading: bool = True


class RetrievalSettings(BaseSettings):
    """Hybrid retrieval configuration."""

    model_config = SettingsConfigDict(env_prefix="RETRIEVAL_")

    dense_top_k: int = 50
    sparse_top_k: int = 50
    rrf_k: int = 60
    rerank_top_n: int = 30
    final_top_k: int = 5
    enable_kg_expansion: bool = True


class Settings(BaseSettings):
    """Root settings — aggregates all subsettings."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Sub-configurations
    db: DatabaseSettings = Field(default_factory=DatabaseSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    redis: RedisSettings = Field(default_factory=RedisSettings)
    models: ModelSettings = Field(default_factory=ModelSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    thresholds: ThresholdSettings = Field(default_factory=ThresholdSettings)
    vectors: VectorSettings = Field(default_factory=VectorSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)

    # Security
    hmac_secret_key: str = "change_this_to_a_secure_random_key"

    # API
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Data paths
    pubmed_data_dir: Path = PROJECT_ROOT / "pubmed" / "data"
    stw_data_dir: Path = PROJECT_ROOT / "stw_data"

    # PubMed / NCBI
    ncbi_api_key: Optional[str] = None


# Singleton instance
settings = Settings()
