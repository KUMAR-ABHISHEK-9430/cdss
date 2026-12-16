"""Builds ingestion requests for the STW volumes and PubMed Central articles."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import structlog

from src.ingestion.pipeline import IngestionRequest
from src.models.ingestion import EvidenceTier

logger = structlog.get_logger(__name__)

ICMR_STW_URL = "https://www.icmr.gov.in/standard-treatment-workflows-stws"
ICMR_PUBLISHER = "Indian Council of Medical Research (ICMR) / Department of Health Research"


@dataclass(frozen=True)
class STWVolume:
    document_id: str
    title: str
    publication_date: date


# Keyed by the source PDF name recorded in the OCR JSON
STW_VOLUMES: dict[str, STWVolume] = {
    "1725444938_stw_manual_v1_stw_i.pdf": STWVolume(
        "stw_vol1_2019", "Standard Treatment Workflows of India — 2019 Edition, Vol. I", date(2019, 1, 1)
    ),
    "1733131850_stw_vol_3_20222.pdf": STWVolume(
        "stw_vol3_2022", "Standard Treatment Workflows of India — 2022 Edition, Vol. III", date(2022, 1, 1)
    ),
    "1733131852_stw_vol_4_2024.pdf": STWVolume(
        "stw_vol4_2024", "Standard Treatment Workflows of India — 2024 Edition, Vol. IV", date(2024, 1, 1)
    ),
    "1733131854_icmr_stw_ptb_eptb.pdf": STWVolume(
        "stw_tb_special",
        "Standard Treatment Workflows of India — Special Edition on Paediatric and Extrapulmonary Tuberculosis",
        date(2024, 1, 1),
    ),
}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _stw_volume_for(json_path: Path) -> tuple[str, STWVolume]:
    """Identify an STW file by its source PDF."""
    with open(json_path, encoding="utf-8") as f:
        pages = json.load(f)
    first = pages[0] if pages else {}
    source_pdf = (first.get("source") or {}).get("filename") or json_path.name
    if source_pdf in STW_VOLUMES:
        return source_pdf, STW_VOLUMES[source_pdf]

    meta = first.get("metadata") or {}
    version = meta.get("version") or json_path.stem
    year_match = re.search(r"(19|20)\d{2}", f"{version} {meta.get('publication_date') or ''}")
    year = int(year_match.group(0)) if year_match else 2019
    volume = STWVolume(
        document_id=f"stw_{_slug(version)}"[:64],
        title=f"Standard Treatment Workflows of India — {version}",
        publication_date=date(year, 1, 1),
    )
    return source_pdf, volume


def find_stw_requests(stw_dir: Path, limit: int | None = None) -> list[IngestionRequest]:
    """One request per STW volume; re-OCRs of the same PDF are skipped."""
    requests: list[IngestionRequest] = []
    seen_sources: dict[str, Path] = {}

    for json_path in sorted(stw_dir.glob("*.json")):
        try:
            source_pdf, volume = _stw_volume_for(json_path)
        except (OSError, ValueError, json.JSONDecodeError) as e:
            logger.warning("stw_file_unreadable", path=str(json_path), error=str(e))
            continue
        if source_pdf in seen_sources:
            logger.info("stw_duplicate_skipped", path=json_path.name, duplicate_of=seen_sources[source_pdf].name)
            continue
        seen_sources[source_pdf] = json_path

        requests.append(
            IngestionRequest(
                file_path=str(json_path),
                document_id=volume.document_id,
                title=volume.title,
                publisher=ICMR_PUBLISHER,
                publication_date=volume.publication_date,
                evidence_tier=EvidenceTier.TIER_1_STATUTORY,
                source_type="stw",
                source_url=ICMR_STW_URL,
                jurisdiction="IN",
            )
        )
        if limit and len(requests) >= limit:
            break
    return requests


def find_pubmed_requests(pubmed_dir: Path, limit: int | None = None) -> list[IngestionRequest]:
    """One request per PMC article, with conditions merged across folders."""
    raw_dir = pubmed_dir / "pubmed_raw"
    if not raw_dir.exists():
        raw_dir = pubmed_dir

    by_pmc: dict[str, tuple[Path, list[str]]] = {}
    for xml_path in sorted(raw_dir.glob("*/*.xml")):
        condition = xml_path.parent.name.replace("_", " ")
        pmc = xml_path.stem.upper()
        if pmc in by_pmc:
            by_pmc[pmc][1].append(condition)
        else:
            by_pmc[pmc] = (xml_path, [condition])

    requests: list[IngestionRequest] = []
    for pmc, (xml_path, conditions) in by_pmc.items():
        requests.append(
            IngestionRequest(
                file_path=str(xml_path),
                document_id=pmc.lower(),
                title=f"PubMed Central article {pmc}",
                publisher="National Library of Medicine (PubMed Central)",
                publication_date=date(2023, 1, 1),
                evidence_tier=EvidenceTier.TIER_3_RCT,
                source_type="pubmed",
                disease="; ".join(conditions),
                source_url=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmc}/",
                jurisdiction="INTL",
                use_document_metadata=True,
            )
        )
        if limit and len(requests) >= limit:
            break
    return requests
