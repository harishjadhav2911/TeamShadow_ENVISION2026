"""Focused unit tests for app/api_client.py (mocked HTTP, zero external network)."""

from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock, patch

import requests

from app.api_client import check_health, fetch_anomalies, fetch_triage_log, submit_triage


def _mock_resp(status_code: int, json_body: dict) -> MagicMock:
    r = MagicMock(spec=requests.Response)
    r.status_code = status_code
    r.json.return_value = json_body
    r.text = str(json_body)
    return r


def test_check_health_connected() -> None:
    with patch("app.api_client.requests.get", return_value=_mock_resp(200, {"status": "ok", "loaded": True, "rows_loaded": 10078})):
        res = check_health("http://127.0.0.1:8000")
    assert res["state"] == "connected"
    assert res["error"] is None
    assert res["data"]["rows_loaded"] == 10078


def test_check_health_degraded() -> None:
    with patch("app.api_client.requests.get", return_value=_mock_resp(200, {"status": "degraded", "loaded": False, "note": "missing parquet"})):
        res = check_health("http://127.0.0.1:8000")
    assert res["state"] == "degraded"
    assert "missing parquet" in res["error"]


def test_check_health_offline() -> None:
    with patch("app.api_client.requests.get", side_effect=requests.exceptions.ConnectionError("refused")):
        res = check_health("http://127.0.0.1:8000")
    assert res["state"] == "offline"
    assert res["data"] is None


def test_fetch_anomalies_passes_filters_and_track() -> None:
    mock_get = MagicMock(return_value=_mock_resp(200, {"track": "housekeeping_sim", "is_simulated": True, "items": []}))
    with patch("app.api_client.requests.get", mock_get):
        ok, body, err = fetch_anomalies(
            "http://127.0.0.1:8000",
            track="housekeeping_sim",
            split="val",
            start_utc=datetime(2026, 12, 17, 0, 0, tzinfo=timezone.utc),
            status="ACTIONABLE_UNEXPLAINED",
            limit=15,
            offset=5,
        )
    assert ok is True
    assert err is None
    assert body["track"] == "housekeeping_sim"
    called_params = mock_get.call_args.kwargs["params"]
    assert called_params["track"] == "housekeeping_sim"
    assert called_params["split"] == "val"
    assert called_params["status"] == "ACTIONABLE_UNEXPLAINED"
    assert called_params["limit"] == 15
    assert called_params["offset"] == 5


def test_submit_triage_sends_only_schema_fields() -> None:
    mock_post = MagicMock(return_value=_mock_resp(201, {"triage_id": "abc", "action": "ack"}))
    with patch("app.api_client.requests.post", mock_post):
        ok, body, err = submit_triage(
            "http://127.0.0.1:8000",
            anomaly_id="real_goes:2026-12-17T06:35:00+00:00",
            track="real_goes",
            action="ack",
            note="  Investigated solar proton spike.  ",
        )
    assert ok is True
    assert err is None
    assert body["triage_id"] == "abc"
    sent = mock_post.call_args.kwargs["json"]
    assert set(sent.keys()) == {"anomaly_id", "track", "action", "note"}
    assert sent["note"] == "Investigated solar proton spike."
    assert "file_path" not in sent


def test_submit_triage_handles_http_error() -> None:
    mock_post = MagicMock(return_value=_mock_resp(422, {"detail": "Track mismatch"}))
    with patch("app.api_client.requests.post", mock_post):
        ok, body, err = submit_triage(
            "http://127.0.0.1:8000",
            anomaly_id="housekeeping_sim:2026-12-17T06:35:00+00:00",
            track="real_goes",
            action="ack",
        )
    assert ok is False
    assert body is None
    assert "422" in err and "Track mismatch" in err


def test_fetch_triage_log_offline() -> None:
    with patch("app.api_client.requests.get", side_effect=requests.exceptions.Timeout("timeout")):
        ok, body, err = fetch_triage_log("http://127.0.0.1:8000", track="real_goes")
    assert ok is False
    assert body is None
    assert "unreachable" in err.lower()
