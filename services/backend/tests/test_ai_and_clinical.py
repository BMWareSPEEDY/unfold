"""
Unit & Integration Tests for ScanSpace AI Co-Pilot, Brock Risk Engine, and Longitudinal Progression Simulator
"""

import pytest
from fastapi.testclient import TestClient
from src.api.main import app
from src.ai.clinical_scoring import compute_brock_and_fleischner, simulate_progression

client = TestClient(app)


def test_brock_and_fleischner_calculation():
    res = compute_brock_and_fleischner(diameter_mm=23.4, volume_mm3=4214.74)
    assert res["brock_probability_pct"] > 10.0
    assert res["risk_level"] == "high"
    assert "T1c" in res["tnm_size_category"]
    assert "Fleischner" in res["fleischner_guideline"]["citation"]


def test_longitudinal_simulation_trajectories():
    # Baseline
    b0 = simulate_progression(months=0, trajectory="malignant")
    assert b0["scale_factor"] == 1.0
    assert b0["projected_diameter_mm"] == 23.4

    # Malignant growth at 6 months
    m6 = simulate_progression(months=6, trajectory="malignant")
    assert m6["scale_factor"] > 1.25
    assert m6["projected_diameter_mm"] > 29.0
    assert m6["volume_change_pct"] > 100.0

    # Benign stability at 6 months
    s6 = simulate_progression(months=6, trajectory="stable")
    assert 0.99 <= s6["scale_factor"] <= 1.02

    # Therapy response at 6 months
    r6 = simulate_progression(months=6, trajectory="response")
    assert r6["scale_factor"] < 0.80
    assert r6["projected_diameter_mm"] < 19.0


def test_api_risk_and_simulation_routes():
    resp_risk = client.get("/api/cases/case_001/risk-assessment")
    assert resp_risk.status_code == 200
    data_risk = resp_risk.json()
    assert "brock_probability_pct" in data_risk

    resp_sim = client.get("/api/cases/case_001/simulate?months=6&trajectory=malignant")
    assert resp_sim.status_code == 200
    data_sim = resp_sim.json()
    assert data_sim["months"] == 6.0
    assert data_sim["scale_factor"] > 1.2


def test_api_gemini_copilot_chat():
    resp = client.post(
        "/api/ai/chat",
        json={
            "message": "Where is my nodule located and what does 23.4 mm mean?",
            "current_state": {"activeTab": "explore", "axialSlice": 90},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert "reply" in data and len(data["reply"]) > 20
    assert isinstance(data["ui_actions"], list)
    assert isinstance(data["suggested_followups"], list)
