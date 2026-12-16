"""Tests for drug-drug interaction alerts."""

from __future__ import annotations

import json
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from src.api.main import app
from src.ingestion.kg_loader import read_seed
from src.safety.interactions import INTERACTIONS_PATH, check_interactions


def test_interaction_seed_uses_known_drugs_and_valid_severities():
    data = json.loads(INTERACTIONS_PATH.read_text())
    generics = {d["generic_name"].lower() for d in read_seed()["drugs"]}
    pairs = set()
    for item in data["interactions"]:
        assert item["severity"] in {"minor", "moderate", "major", "contraindicated"}
        assert all(d.lower() in generics for d in item["drugs"]), item["drugs"]
        pair = frozenset(d.lower() for d in item["drugs"])
        assert len(pair) == 2 and pair not in pairs
        pairs.add(pair)


def test_check_interactions_needs_two_drugs():
    session = MagicMock()
    assert check_interactions(["Warfarin"], db_session=session) == []
    session.execute.assert_not_called()


def test_check_interactions_sorts_by_severity():
    session = MagicMock()
    row = {"mechanism": "", "clinical_significance": "", "source": ""}
    session.execute.return_value.mappings.return_value.all.return_value = [
        {"drug_a": "A", "drug_b": "B", "severity": "moderate", **row},
        {"drug_a": "C", "drug_b": "D", "severity": "major", **row},
    ]
    alerts = check_interactions(["A", "B", "C", "D"], db_session=session)
    assert [a["severity"] for a in alerts] == ["major", "moderate"]


def test_check_interactions_never_raises():
    session = MagicMock()
    session.execute.side_effect = RuntimeError("db down")
    assert check_interactions(["Warfarin", "Aspirin"], db_session=session) == []


def test_interactions_endpoint():
    alert = {"drug_a": "Aspirin", "drug_b": "Warfarin", "severity": "major",
             "mechanism": "m", "clinical_significance": "bleeding", "source": "ddi_seed_v1"}
    names = {"ecosprin": ["Aspirin"], "warfarin": ["Warfarin"], "xyz": []}
    with patch("src.safety.interactions.resolve_drug_names", side_effect=lambda n: names[n[0].lower()]), \
         patch("src.safety.interactions.check_interactions", return_value=[alert]):
        resp = TestClient(app).post("/api/v1/interactions", json={"drugs": ["Ecosprin", "Warfarin", "xyz"]})
    body = resp.json()
    assert resp.status_code == 200
    assert body["resolved_drugs"] == ["Aspirin", "Warfarin"]
    assert body["unresolved"] == ["xyz"]
    assert body["alerts"][0]["severity"] == "major"
