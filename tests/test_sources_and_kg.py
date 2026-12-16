"""
Tests for corpus discovery (STW volumes, PubMed articles), STW page-aware
chunking and the knowledge-graph seed.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from src.ingestion.chunker import chunk_stw, stw_context_header
from src.ingestion.document_converter import PageContent, ProcessedDocument, convert_stw_json
from src.ingestion.kg_loader import load_kg_seed, read_seed
from src.ingestion.sources import find_pubmed_requests, find_stw_requests
from src.models.ingestion import EvidenceTier


def _stw_page(n: int, section: str | None, title: str | None = None, diseases=None, text="Clinical text " * 20):
    return {
        "page_number": n,
        "source": {"filename": "1725444938_stw_manual_v1_stw_i.pdf", "source_url": None},
        "metadata": {"title": title, "section": section, "disease": diseases or [], "version": "2019 Edition, Vol. I"},
        "content": {"text": text, "workflow_description": ""},
    }


@pytest.fixture
def stw_dir(tmp_path: Path) -> Path:
    pages = [
        _stw_page(1, "Cover Page", "STANDARD TREATMENT WORKFLOWS of India"),
        _stw_page(2, "Foreword"),
        _stw_page(20, None, "Standard Treatment Workflow (STW) for the Management of NECK SPACE INFECTION",
                  ["Neck Space Infection", "Peritonsillar abscess"]),
        _stw_page(21, None, None, [], text="Continuation of the workflow. " * 15),
    ]
    (tmp_path / "stw_ocr.json").write_text(json.dumps(pages))
    (tmp_path / "stw_ocr1.json").write_text(json.dumps(pages))  # re-OCR of the same PDF
    other = [dict(p, source={"filename": "some_new_volume.pdf"}) for p in pages]
    for p in other:
        p["metadata"] = dict(p["metadata"], version="2026 Edition, Vol. V")
    (tmp_path / "stw_new.json").write_text(json.dumps(other))
    return tmp_path


def test_find_stw_requests_dedupes_same_source_pdf(stw_dir: Path):
    requests = find_stw_requests(stw_dir)
    ids = [r.document_id for r in requests]
    assert ids.count("stw_vol1_2019") == 1
    assert len(requests) == 2
    new = next(r for r in requests if r.document_id != "stw_vol1_2019")
    assert new.document_id == "stw_2026_edition_vol_v"
    assert new.publication_date.year == 2026
    assert all(r.evidence_tier == EvidenceTier.TIER_1_STATUTORY for r in requests)


def test_find_pubmed_requests_merges_conditions(tmp_path: Path):
    raw = tmp_path / "pubmed_raw"
    for folder in ("Sepsis", "Neonatal_Sepsis"):
        (raw / folder).mkdir(parents=True)
        (raw / folder / "PMC13469782.xml").write_text("<article/>")
    (raw / "Sepsis" / "PMC1.xml").write_text("<article/>")

    requests = find_pubmed_requests(tmp_path)
    by_id = {r.document_id: r for r in requests}
    assert set(by_id) == {"pmc13469782", "pmc1"}
    assert set(by_id["pmc13469782"].disease.split("; ")) == {"Sepsis", "Neonatal Sepsis"}
    assert by_id["pmc1"].use_document_metadata is True
    assert by_id["pmc1"].source_url.endswith("/PMC1/")


def test_stw_chunking_skips_front_matter_and_carries_topic(stw_dir: Path):
    doc = convert_stw_json(stw_dir / "stw_ocr.json")
    parents, children = chunk_stw(doc, "stw_vol1_2019", EvidenceTier.TIER_1_STATUTORY)

    pages = [p.page_numbers[0] for p in parents]
    assert pages == [20, 21]  # cover + foreword skipped
    assert parents[0].section_title == "Neck Space Infection (p. 20)"
    # continuation page inherits the topic of the workflow it belongs to
    assert parents[1].section_title == "Neck Space Infection (p. 21)"
    assert children[0].content.startswith("ICMR STW: Neck Space Infection")
    assert "Peritonsillar abscess" in children[0].metadata.disease


def test_stw_long_page_is_split_under_embedding_limit():
    long_text = " ".join(f"word{i}" for i in range(900))
    doc = ProcessedDocument(
        source_path="x", full_text=long_text,
        pages=[PageContent(page_number=5, text=long_text, title="Dengue")],
        tables=[], total_pages=1, format_type="stw_json",
    )
    _, children = chunk_stw(doc, "stw_x", EvidenceTier.TIER_1_STATUTORY)
    assert len(children) > 1
    assert all(c.token_count <= 300 for c in children)


def test_stw_context_header_avoids_repeating_topic():
    assert stw_context_header("Dengue", ["Dengue", "Dengue shock syndrome"]) == \
        "ICMR STW: Dengue | Conditions: Dengue shock syndrome"
    assert stw_context_header(None, []) == ""


def test_kg_seed_is_valid_and_has_no_dosing_claims():
    seed = read_seed()
    assert seed["drugs"] and seed["conditions"]
    for drug in seed["drugs"]:
        assert set(drug) <= {"generic_name", "brand_names", "atc_code", "therapeutic_class", "is_essential", "molecule"}
    brands = [b.lower() for d in seed["drugs"] for b in d["brand_names"]]
    assert "dolo" in brands and "glycomet" in brands


def test_kg_seed_rejects_duplicate_generics(tmp_path: Path):
    bad = {"version": "x", "conditions": [], "drugs": [{"generic_name": "A"}, {"generic_name": "a"}]}
    path = tmp_path / "seed.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        read_seed(path)


def test_load_kg_seed_replaces_seed_rows_and_upserts_conditions():
    session = MagicMock()
    counts = load_kg_seed(db_session=session)
    seed = read_seed()
    assert counts == {"drug_registry": len(seed["drugs"]), "conditions": len(seed["conditions"])}
    statements = [str(c.args[0]) for c in session.execute.call_args_list]
    assert "DELETE FROM drug_registry WHERE source_document" in statements[0]
    assert sum("ON CONFLICT (name)" in s for s in statements) == len(seed["conditions"])


def test_nlem_file_has_all_384_medicines():
    data = json.loads((Path(__file__).resolve().parent.parent / "data" / "kg" / "nlem2022.json").read_text())
    assert data["count"] == 384 == len(data["medicines"])
    names = [m["name"] for m in data["medicines"]]
    assert "Benzathine benzylpenicillin" in names and "Zolpidem" in names


def test_canonical_drug_name_strips_component_markers():
    from src.ingestion.kg_loader import canonical_drug_name

    assert canonical_drug_name("Amoxicillin (A) + Clavulanic acid (B)") == "Amoxicillin + Clavulanic acid"
    assert canonical_drug_name("Budesonide (A) +Formoterol (B)") == "Budesonide + Formoterol"
    assert canonical_drug_name("Ascorbic acid (Vitamin C)") == "Ascorbic acid (Vitamin C)"


def test_load_nlem_updates_seed_drugs_and_inserts_the_rest(tmp_path: Path):
    from src.ingestion.kg_loader import load_nlem

    path = tmp_path / "nlem.json"
    path.write_text(json.dumps({"medicines": [
        {"name": "Paracetamol", "categories": ["Analgesics"], "levels": ["P", "S", "T"]},
        {"name": "Artesunate", "categories": [], "levels": []},
    ]}))
    session = MagicMock()
    session.execute.side_effect = lambda sql, params=None: MagicMock(
        rowcount=1 if params and params.get("name") == "Paracetamol" and "UPDATE" in str(sql) else 0
    )
    counts = load_nlem(path, db_session=session)
    assert counts == {"nlem_matched_seed": 1, "nlem_added": 1}
