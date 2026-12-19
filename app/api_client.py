"""
Minimal, offline-safe HTTP client for the ORBITAL INSIGHT FastAPI backend.
Uses only stdlib + already-installed `requests`. Never crashes on offline APIs.
"""

from __future__ import annotations

import os
from datetime import datetime
from typing import Any, Dict, Optional, Tuple

import requests

DEFAULT_API_URL = os.getenv("ORBITAL_INSIGHT_API_URL", "http://127.0.0.1:8000").rstrip("/")


def _normalize_url(base_url: Optional[str]) -> str:
    raw = (base_url or DEFAULT_API_URL).strip().rstrip("/")
    if not raw.startswith(("http://", "https://")):
        return DEFAULT_API_URL
    return raw


def check_health(base_url: Optional[str] = None, timeout: float = 2.0) -> Dict[str, Any]:
    """Query GET /health and return normalized state: connected | degraded | offline."""
    url = f"{_normalize_url(base_url)}/health"
    try:
        resp = requests.get(url, timeout=timeout)
        if resp.status_code != 200:
            return {
                "state": "degraded",
                "data": None,
                "error": f"HTTP {resp.status_code}: {resp.text[:160]}",
            }
        data = resp.json()
        api_status = str(data.get("status", "")).lower()
        if api_status == "ok" and data.get("loaded") is True:
            return {"state": "connected", "data": data, "error": None}
        return {
            "state": "degraded",
            "data": data,
            "error": data.get("note") or f"API status: {api_status or 'unknown'}",
        }
    except requests.exceptions.RequestException as exc:
        return {"state": "offline", "data": None, "error": str(exc)}
    except ValueError as exc:
        return {"state": "degraded", "data": None, "error": f"Invalid JSON response: {exc}"}


def fetch_anomalies(
    base_url: Optional[str] = None,
    *,
    track: str = "real_goes",
    split: Optional[str] = None,
    start_utc: Optional[datetime] = None,
    end_utc: Optional[datetime] = None,
    status: Optional[str] = None,
    min_score: Optional[float] = None,
    score_field: str = "ae_score",
    limit: int = 25,
    offset: int = 0,
    timeout: float = 5.0,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """Query GET /anomalies with strict track separation and pagination."""
    url = f"{_normalize_url(base_url)}/anomalies"
    params: Dict[str, Any] = {
        "track": track,
        "score_field": score_field,
        "limit": limit,
        "offset": offset,
    }
    if split:
        params["split"] = split
    if start_utc is not None:
        params["start_utc"] = start_utc.isoformat()
    if end_utc is not None:
        params["end_utc"] = end_utc.isoformat()
    if status:
        params["status"] = status
    if min_score is not None:
        params["min_score"] = min_score

    try:
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code != 200:
            detail = _extract_error_detail(resp)
            return False, None, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json(), None
    except requests.exceptions.RequestException as exc:
        return False, None, f"API unreachable: {exc}"
    except ValueError as exc:
        return False, None, f"Invalid JSON response: {exc}"


def submit_triage(
    base_url: Optional[str] = None,
    *,
    anomaly_id: str,
    track: str,
    action: str,
    note: Optional[str] = None,
    timeout: float = 5.0,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """
    Submit POST /triage with ONLY fields accepted by api.schemas.TriageRequest:
      anomaly_id, track, action, note (optional).
    Never accepts or sends arbitrary file paths.
    """
    url = f"{_normalize_url(base_url)}/triage"
    payload: Dict[str, Any] = {
        "anomaly_id": anomaly_id,
        "track": track,
        "action": action,
    }
    cleaned_note = (note or "").strip()
    if cleaned_note:
        payload["note"] = cleaned_note

    try:
        resp = requests.post(url, json=payload, timeout=timeout)
        if resp.status_code not in (200, 201):
            detail = _extract_error_detail(resp)
            return False, None, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json(), None
    except requests.exceptions.RequestException as exc:
        return False, None, f"API unreachable: {exc}"
    except ValueError as exc:
        return False, None, f"Invalid JSON response: {exc}"


def fetch_triage_log(
    base_url: Optional[str] = None,
    *,
    track: Optional[str] = None,
    limit: int = 25,
    timeout: float = 5.0,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[str]]:
    """Query GET /triage for recent operator triage records."""
    url = f"{_normalize_url(base_url)}/triage"
    params: Dict[str, Any] = {"limit": limit}
    if track:
        params["track"] = track
    try:
        resp = requests.get(url, params=params, timeout=timeout)
        if resp.status_code != 200:
            detail = _extract_error_detail(resp)
            return False, None, f"HTTP {resp.status_code}: {detail}"
        return True, resp.json(), None
    except requests.exceptions.RequestException as exc:
        return False, None, f"API unreachable: {exc}"
    except ValueError as exc:
        return False, None, f"Invalid JSON response: {exc}"


def _extract_error_detail(resp: requests.Response) -> str:
    try:
        body = resp.json()
        if isinstance(body, dict) and "detail" in body:
            return str(body["detail"])
    except ValueError:
        pass
    return resp.text[:200]
