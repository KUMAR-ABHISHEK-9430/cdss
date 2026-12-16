"""
Production Ingestion Runner — Phase 2 Ingestion Pipeline

Executes the Phase 2 document ingestion pipeline on clinical documents:
  - STW data (ICMR Standard Treatment Workflows from stw_data/)
  - PubMed XML articles (from pubmed/data/pubmed_raw/)
  - Individual PDF, JSON, or XML files

Sequential Model Execution:
  Enforces sequential loading and immediate freeing of heavy models
  (Docling, Presidio, PubMedBERT) to prevent RAM exhaustion.

Usage:
  # Ingest STW documents (dry-run, no DB writes)
  python scripts/run_ingestion.py --source stw --dry-run --limit 2

  # Ingest 5 PubMed articles
  python scripts/run_ingestion.py --source pubmed --limit 5

  # Ingest everything
  python scripts/run_ingestion.py --source all --limit 10

  # Ingest a specific file
  python scripts/run_ingestion.py --file pubmed/data/pubmed_raw/Diabetes_Type_II/PMC10354949.xml
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import structlog

from src.config import settings
from src.ingestion.memory_utils import free_memory, log_memory_usage
from src.ingestion.pipeline import IngestionRequest, IngestionResult, ingest_document
from src.ingestion.sources import find_pubmed_requests, find_stw_requests
from src.models.ingestion import EvidenceTier

logger = structlog.get_logger(__name__)


def run_ingestion(
    source: str = "all",
    specific_file: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    skip_phi: bool = False,
    skip_embed: bool = False,
) -> list[IngestionResult]:
    """
    Execute the ingestion workflow across specified sources.
    """
    requests: list[IngestionRequest] = []

    if specific_file:
        path = Path(specific_file)
        if not path.exists():
            print(f"Error: File not found: {path}")
            return []

        suffix = path.suffix.lower()
        source_type = "pubmed" if suffix == ".xml" else ("stw" if suffix == ".json" else "guideline")
        tier = EvidenceTier.TIER_3_RCT if source_type == "pubmed" else EvidenceTier.TIER_1_STATUTORY

        requests.append(
            IngestionRequest(
                file_path=str(path),
                document_id=f"doc_{path.stem}",
                title=f"Document {path.stem}",
                publisher="Clinical Evidence Repository",
                publication_date=date.today(),
                evidence_tier=tier,
                source_type=source_type,
            )
        )
    else:
        if source in ("stw", "all"):
            stw_dir = settings.stw_data_dir
            if stw_dir.exists():
                requests.extend(find_stw_requests(stw_dir, limit=limit))

        if source in ("pubmed", "all"):
            pubmed_dir = settings.pubmed_data_dir
            remaining_limit = (limit - len(requests)) if limit else None
            if remaining_limit is None or remaining_limit > 0:
                if pubmed_dir.exists():
                    requests.extend(find_pubmed_requests(pubmed_dir, limit=remaining_limit))

    if not requests:
        print(f"No documents found to ingest for source={source}.")
        return []

    print(f"\n{'='*70}")
    print(f"  CLINICAL RAG — DOCUMENT INGESTION PIPELINE (PHASE 2)")
    print(f"{'='*70}")
    print(f"  Total documents discovered: {len(requests)}")
    print(f"  Dry run: {dry_run}")
    print(f"  Skip PHI scrub: {skip_phi}")
    print(f"  Skip embeddings: {skip_embed or dry_run}")
    print(f"{'='*70}\n")

    results: list[IngestionResult] = []

    for i, req in enumerate(requests, 1):
        if skip_phi:
            req.skip_phi_scrub = True
        if dry_run or skip_embed:
            req.skip_embedding = True
        req.dry_run = dry_run

        print(f"[{i}/{len(requests)}] Ingesting {req.document_id} ({req.source_type})...")
        log_memory_usage()

        result = ingest_document(req)
        results.append(result)

        if result.success:
            print(
                f"       Success! Pages: {result.total_pages} | "
                f"Parents: {result.parent_chunks} | Children: {result.child_chunks} | "
                f"Vectors: {result.vectors_stored} | PHI scrubbed: {result.phi_detections}"
            )
        else:
            print(f"       FAILED: {result.error}")

        # Enforce memory cleanup between documents
        free_memory()

    # Print summary table
    print(f"\n{'='*70}")
    print(f"  INGESTION SUMMARY")
    print(f"{'='*70}")
    successful = sum(1 for r in results if r.success)
    failed = sum(1 for r in results if not r.success)
    total_parents = sum(r.parent_chunks for r in results)
    total_children = sum(r.child_chunks for r in results)
    total_vectors = sum(r.vectors_stored for r in results)

    print(f"  Total Processed: {len(results)}")
    print(f"  Successful:      {successful}")
    print(f"  Failed:          {failed}")
    print(f"  Total Parents:   {total_parents} (stored in PostgreSQL parent_chunks)")
    print(f"  Total Children:  {total_children} (embedded by PubMedBERT)")
    print(f"  Total Vectors:   {total_vectors} (stored in PostgreSQL child_chunks / pgvector)")
    print(f"{'='*70}\n")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinical Document Ingestion Pipeline")
    parser.add_argument(
        "--source",
        choices=["stw", "pubmed", "all"],
        default="all",
        help="Data source to ingest (default: all)",
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a single file to ingest",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of documents to ingest",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run parsing, scrubbing, and chunking without persisting to the database",
    )
    parser.add_argument(
        "--skip-phi",
        action="store_true",
        help="Skip PHI de-identification stage",
    )
    parser.add_argument(
        "--skip-embed",
        action="store_true",
        help="Skip embedding generation and vector storage",
    )

    args = parser.parse_args()
    run_ingestion(
        source=args.source,
        specific_file=args.file,
        limit=args.limit,
        dry_run=args.dry_run,
        skip_phi=args.skip_phi,
        skip_embed=args.skip_embed,
    )


if __name__ == "__main__":
    main()
