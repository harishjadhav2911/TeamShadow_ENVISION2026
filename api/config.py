"""Configuration constants and artifact paths for the ORBITAL INSIGHT API."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal

BASE_DIR = Path(__file__).resolve().parent.parent

# Read-only Round 3 / Round 1 paths (API NEVER writes to data/raw or data/processed)
ALERTS_PARQUET_PATH = BASE_DIR / "outputs" / "round3_alerts.parquet"
METRICS_JSON_PATH = BASE_DIR / "outputs" / "metrics.json"
ROUND3_CONFIG_PATH = BASE_DIR / "models" / "round3_config.json"

CLEANED_DATA_PATH = BASE_DIR / "data" / "processed" / "goes_telemetry_cleaned.csv"
COMBINED_DATA_PATH = BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv"

MODEL_ARTIFACTS: Dict[str, Path] = {
    "real_goes_scaler": BASE_DIR / "models" / "real_goes_scaler.joblib",
    "real_goes_iforest": BASE_DIR / "models" / "real_goes_iforest.joblib",
    "real_goes_lstm_ae": BASE_DIR / "models" / "real_goes_lstm_ae.pt",
    "housekeeping_sim_scaler": BASE_DIR / "models" / "housekeeping_sim_scaler.joblib",
    "housekeeping_sim_iforest": BASE_DIR / "models" / "housekeeping_sim_iforest.joblib",
    "housekeeping_sim_lstm_ae": BASE_DIR / "models" / "housekeeping_sim_lstm_ae.pt",
    "round3_config": ROUND3_CONFIG_PATH,
}

# Triage persistence log (kept strictly separate from data/raw and data/processed)
TRIAGE_LOG_PATH = BASE_DIR / "outputs" / "triage_log.jsonl"

# Exact schema constants from outputs/round3_alerts.parquet
TrackName = Literal["real_goes", "housekeeping_sim"]
SplitName = Literal["train", "val", "test"]
AlertStatus = Literal[
    "NORMAL",
    "ACTIONABLE_UNEXPLAINED",
    "CONTEXT_FLARE",
    "CONTEXT_ARCJET",
    "CONTEXT_INTERPOLATED_CADENCE",
]
TriageAction = Literal["ack", "dismiss", "escalate"]

TRACK_PREFIX_MAP: Dict[str, str] = {
    "real_goes": "real",
    "housekeeping_sim": "hk",
}

API_TITLE = "ORBITAL INSIGHT API"
API_VERSION = "1.0.0"
API_DESCRIPTION = (
    "FastAPI service exposing Round 3 anomaly scores, context-gated alerts, "
    "per-channel LSTM Autoencoder MSE attributions, evaluation metrics, and "
    "persistent operator triage for NOAA SWPC GOES-18/19 and [sim] housekeeping telemetry."
)

DEFAULT_LIMIT = 50
MAX_LIMIT = 1000
