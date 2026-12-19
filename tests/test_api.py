"""Comprehensive FastAPI backend test suite for ORBITAL INSIGHT."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.config import ALERTS_PARQUET_PATH, METRICS_JSON_PATH, ROUND3_CONFIG_PATH
from api.main import create_app
from api.services import TelemetryStore


@pytest.fixture()
def isolated_store(tmp_path: Path) -> TelemetryStore:
    """Use real read-only Round 3 artifacts with an isolated temporary triage log."""
    return TelemetryStore(
        alerts_path=ALERTS_PARQUET_PATH,
        metrics_path=METRICS_JSON_PATH,
        config_path=ROUND3_CONFIG_PATH,
        triage_path=tmp_path / "triage_log.jsonl",
    )


@pytest.fixture()
def client(isolated_store: TelemetryStore) -> TestClient:
    return TestClient(create_app(store=isolated_store))


def test_health_endpoint_ok(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["loaded"] is True
    assert body["rows_loaded"] == 10078
    assert set(body["tracks_available"]) == {"real_goes", "housekeeping_sim"}
    assert body["artifacts_available"]["alerts_parquet"] is True
    assert body["artifacts_available"]["metrics_json"] is True
    assert body["datasets_available"]["goes_telemetry_cleaned"] is True
    assert body["note"] is None


def test_track_separation_real_vs_simulated(client: TestClient) -> None:
    real_resp = client.get("/anomalies", params={"track": "real_goes", "limit": 5})
    hk_resp = client.get("/anomalies", params={"track": "housekeeping_sim", "limit": 5})
    assert real_resp.status_code == 200
    assert hk_resp.status_code == 200

    real_body = real_resp.json()
    hk_body = hk_resp.json()
    assert real_body["track"] == "real_goes"
    assert real_body["is_simulated"] is False
    assert hk_body["track"] == "housekeeping_sim"
    assert hk_body["is_simulated"] is True

    # Ensure channel attribution namespaces stay strictly separated
    real_channels = set(real_body["items"][0]["channel_mse"].keys())
    hk_channels = set(hk_body["items"][0]["channel_mse"].keys())
    assert "mag_total_nT" in real_channels
    assert "battery_voltage_v" not in real_channels
    assert "battery_voltage_v" in hk_channels
    assert "mag_total_nT" not in hk_channels


def test_anomaly_filtering_split_status_min_score(client: TestClient) -> None:
    resp = client.get(
        "/anomalies",
        params={
            "track": "real_goes",
            "split": "val",
            "status": "ACTIONABLE_UNEXPLAINED",
            "min_score": 1.0,
            "score_field": "ae_score",
            "limit": 100,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_matching"] > 0
    for item in body["items"]:
        assert item["split"] == "val"
        assert item["alert_status"] == "ACTIONABLE_UNEXPLAINED"
        assert item["ae_score"] >= 1.0
        assert len(item["top_contributing_channels"]) == 3


def test_utc_date_filtering_and_validation(client: TestClient) -> None:
    start = "2026-12-17T06:35:00Z"
    end = "2026-12-17T06:44:00Z"
    resp = client.get(
        "/anomalies",
        params={"track": "real_goes", "start_utc": start, "end_utc": end, "limit": 50},
    )
    assert resp.status_code == 200
    assert resp.json()["total_matching"] == 10

    # Naive timestamp rejected
    naive = client.get("/anomalies", params={"start_utc": "2026-12-17T06:35:00"})
    assert naive.status_code == 422

    # Inverted range rejected
    inv = client.get(
        "/anomalies",
        params={"start_utc": end, "end_utc": start},
    )
    assert inv.status_code == 422


def test_pagination(client: TestClient) -> None:
    p1 = client.get("/anomalies", params={"track": "real_goes", "limit": 10, "offset": 0}).json()
    p2 = client.get("/anomalies", params={"track": "real_goes", "limit": 10, "offset": 10}).json()
    assert p1["total_matching"] == 10078
    assert p1["returned"] == 10
    assert p2["returned"] == 10
    assert p1["items"][0]["anomaly_id"] != p2["items"][0]["anomaly_id"]
    ids1 = {i["anomaly_id"] for i in p1["items"]}
    ids2 = {i["anomaly_id"] for i in p2["items"]}
    assert ids1.isdisjoint(ids2)


def test_metrics_preserves_both_tracks(client: TestClient) -> None:
    resp = client.get("/metrics")
    assert resp.status_code == 200
    body = resp.json()
    expected = json.loads(METRICS_JSON_PATH.read_text(encoding="utf-8"))
    assert body["rows_preserved"] == expected["rows_preserved"] == 10078
    assert set(body["tracks"].keys()) == {"real_goes", "housekeeping_sim"}
    assert body["tracks"]["real_goes"]["raw_alerts_total"] == expected["tracks"]["real_goes"]["raw_alerts_total"]
    assert (
        body["tracks"]["housekeeping_sim"]["context_gated_alerts_total"]
        == expected["tracks"]["housekeeping_sim"]["context_gated_alerts_total"]
    )


def test_triage_validation_errors(client: TestClient) -> None:
    # Invalid action
    bad_action = client.post(
        "/triage",
        json={"timestamp": "2026-12-17T06:35:00Z", "track": "real_goes", "action": "delete"},
    )
    assert bad_action.status_code == 422

    # Naive timestamp rejected
    naive_ts = client.post(
        "/triage",
        json={"timestamp": "2026-12-17T06:35:00", "track": "real_goes", "action": "ack"},
    )
    assert naive_ts.status_code == 422

    # Missing both anomaly_id and timestamp
    missing_id = client.post("/triage", json={"track": "real_goes", "action": "ack"})
    assert missing_id.status_code == 422

    # Arbitrary file_path field forbidden
    extra_field = client.post(
        "/triage",
        json={
            "timestamp": "2026-12-17T06:35:00Z",
            "track": "real_goes",
            "action": "ack",
            "file_path": "/etc/passwd",
        },
    )
    assert extra_field.status_code == 422

    # Track mismatch inside anomaly_id
    mismatch = client.post(
        "/triage",
        json={
            "anomaly_id": "housekeeping_sim:2026-12-17T06:35:00+00:00",
            "track": "real_goes",
            "action": "ack",
        },
    )
    assert mismatch.status_code == 422

    # Unknown timestamp -> 404
    missing_ts = client.post(
        "/triage",
        json={"timestamp": "2030-01-01T00:00:00Z", "track": "real_goes", "action": "ack"},
    )
    assert missing_ts.status_code == 404


def test_triage_persistence_isolated(tmp_path: Path, client: TestClient, isolated_store: TelemetryStore) -> None:
    payload = {
        "timestamp": "2026-12-17T06:35:00Z",
        "track": "real_goes",
        "action": "escalate",
        "note": "Cross-check proton spike against ground station log.",
    }
    post_resp = client.post("/triage", json=payload)
    assert post_resp.status_code == 201
    created = post_resp.json()
    assert created["action"] == "escalate"
    assert created["track"] == "real_goes"
    assert created["is_simulated"] is False

    # Reload a fresh store pointing at the same JSONL file to confirm disk persistence
    reloaded = TelemetryStore(
        alerts_path=ALERTS_PARQUET_PATH,
        metrics_path=METRICS_JSON_PATH,
        config_path=ROUND3_CONFIG_PATH,
        triage_path=isolated_store.triage_path,
    )
    records = reloaded.list_triage(track="real_goes")
    assert len(records) == 1
    assert records[0].triage_id == created["triage_id"]
    assert records[0].note == payload["note"]

    # Confirm GET /triage returns it
    get_resp = client.get("/triage", params={"track": "real_goes"})
    assert get_resp.status_code == 200
    assert get_resp.json()["total"] == 1


def test_missing_artifact_handling(tmp_path: Path) -> None:
    broken_store = TelemetryStore(
        alerts_path=tmp_path / "missing_alerts.parquet",
        metrics_path=tmp_path / "missing_metrics.json",
        config_path=tmp_path / "missing_config.json",
        triage_path=tmp_path / "triage.jsonl",
    )
    broken_client = TestClient(create_app(store=broken_store))

    health = broken_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "degraded"
    assert health.json()["loaded"] is False
    assert health.json()["rows_loaded"] == 0

    assert broken_client.get("/anomalies").status_code == 503
    assert broken_client.get("/metrics").status_code == 503
