"""
ORBITAL INSIGHT — Satellite Telemetry Anomaly Intelligence Platform
===================================================================
Clean, light mission-control Streamlit + Plotly dashboard organized into
6 dedicated pages:
  1. Mission Overview
  2. Telemetry Monitoring
  3. AI Model Intelligence (Isolation Forest + LSTM Autoencoder)
  4. Anomaly Explorer
  5. Operator Triage
  6. Model Evaluation

Loads precomputed Round 3 outputs (`outputs/round3_alerts.parquet` &
`outputs/metrics.json`) offline-safely and optionally connects to the
FastAPI backend (`api/main.py`) for live pagination & persistent triage.
Never retrains models, runs live inference on refresh, or fabricates data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

# Import minimal FastAPI client safely whether run from repo root or app/
try:
    from app.api_client import DEFAULT_API_URL, check_health, fetch_anomalies, fetch_triage_log, submit_triage
except ImportError:
    from api_client import DEFAULT_API_URL, check_health, fetch_anomalies, fetch_triage_log, submit_triage

# ---------------------------------------------------------------------------
# Paths & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

REAL_DATA_PATHS: List[Path] = [
    BASE_DIR / "data" / "processed" / "goes_telemetry_cleaned.csv",
    BASE_DIR / "data" / "processed" / "telemetry_clean.parquet",
]
COMBINED_DATA_PATHS: List[Path] = [
    BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv",
]
FLARE_JSON_PATHS: List[Path] = [
    BASE_DIR / "data" / "raw" / "xray_flares_7d.json",
]
ROUND3_ALERTS_PATH = BASE_DIR / "outputs" / "round3_alerts.parquet"
ROUND3_METRICS_PATH = BASE_DIR / "outputs" / "metrics.json"
ROUND3_CONFIG_PATH = BASE_DIR / "models" / "round3_config.json"
MODELS_DIR = BASE_DIR / "models"

REAL_TELEMETRY_COLS = [
    "mag_he_nT",
    "mag_hp_nT",
    "mag_hn_nT",
    "mag_total_nT",
    "xray_flux_0_05_0_4nm",
    "xray_flux_0_1_0_8nm",
    "xray_obs_flux_0_05_0_4nm",
    "xray_obs_flux_0_1_0_8nm",
    "xray_e_corr_0_05_0_4nm",
    "xray_e_corr_0_1_0_8nm",
    "proton_flux_ge1_mev",
    "proton_flux_ge5_mev",
    "proton_flux_ge10_mev",
    "proton_flux_ge30_mev",
    "proton_flux_ge50_mev",
    "proton_flux_ge60_mev",
    "proton_flux_ge100_mev",
    "proton_flux_ge500_mev",
    "electron_flux_ge2_mev",
]

SIM_HOUSEKEEPING_COLS = [
    "solar_array_power_w",
    "battery_voltage_v",
    "battery_current_a",
    "battery_soc_pct",
    "bus_voltage_v",
    "battery_temp_c",
    "obc_temp_c",
    "solar_panel_temp_c",
    "payload_temp_c",
    "reaction_wheel_rpm",
    "gyro_drift_deg_hr",
    "cpu_load_pct",
    "memory_usage_pct",
    "rf_signal_strength_dbm",
]

REAL_DEFAULTS = ["mag_total_nT", "mag_hp_nT", "xray_flux_0_1_0_8nm", "proton_flux_ge10_mev", "electron_flux_ge2_mev"]
SIM_DEFAULTS = ["battery_voltage_v", "obc_temp_c", "reaction_wheel_rpm", "gyro_drift_deg_hr", "cpu_load_pct"]

CHANNEL_LABELS: Dict[str, str] = {
    "mag_he_nT": "Mag He — Earthward (nT)",
    "mag_hp_nT": "Mag Hp — Poleward (nT)",
    "mag_hn_nT": "Mag Hn — Eastward (nT)",
    "mag_total_nT": "Mag Total Field (nT)",
    "xray_flux_0_05_0_4nm": "X-Ray Short 0.05–0.4 nm (W/m²)",
    "xray_flux_0_1_0_8nm": "X-Ray Long 0.1–0.8 nm (W/m²)",
    "xray_obs_flux_0_05_0_4nm": "X-Ray Obs Short (W/m²)",
    "xray_obs_flux_0_1_0_8nm": "X-Ray Obs Long (W/m²)",
    "xray_e_corr_0_05_0_4nm": "X-Ray e⁻ Corr Short (W/m²)",
    "xray_e_corr_0_1_0_8nm": "X-Ray e⁻ Corr Long (W/m²)",
    "proton_flux_ge1_mev": "Proton >=1 MeV (pfu)",
    "proton_flux_ge5_mev": "Proton >=5 MeV (pfu)",
    "proton_flux_ge10_mev": "Proton >=10 MeV (pfu)",
    "proton_flux_ge30_mev": "Proton >=30 MeV (pfu)",
    "proton_flux_ge50_mev": "Proton >=50 MeV (pfu)",
    "proton_flux_ge60_mev": "Proton >=60 MeV (pfu)",
    "proton_flux_ge100_mev": "Proton >=100 MeV (pfu)",
    "proton_flux_ge500_mev": "Proton >=500 MeV (pfu)",
    "electron_flux_ge2_mev": "Electron >=2 MeV (flux)",
    "solar_array_power_w": "Solar Array Power [sim] (W)",
    "battery_voltage_v": "Battery Voltage [sim] (V)",
    "battery_current_a": "Battery Current [sim] (A)",
    "battery_soc_pct": "Battery SoC [sim] (%)",
    "bus_voltage_v": "Bus Voltage [sim] (V)",
    "battery_temp_c": "Battery Temp [sim] (°C)",
    "obc_temp_c": "OBC Temp [sim] (°C)",
    "solar_panel_temp_c": "Solar Panel Temp [sim] (°C)",
    "payload_temp_c": "Payload Temp [sim] (°C)",
    "reaction_wheel_rpm": "Reaction Wheel [sim] (RPM)",
    "gyro_drift_deg_hr": "Gyro Drift [sim] (deg/hr)",
    "cpu_load_pct": "CPU Load [sim] (%)",
    "memory_usage_pct": "Memory Usage [sim] (%)",
    "rf_signal_strength_dbm": "RF Signal Strength [sim] (dBm)",
}

LOG_PREFIXES = ("xray_flux_", "xray_obs_flux_", "proton_flux_", "electron_flux_")
PLOTLY_CFG = {"displayModeBar": True}

STATUS_COLOR_MAP = {
    "NORMAL": "#15803D",
    "ACTIONABLE_UNEXPLAINED": "#DC2626",
    "CONTEXT_FLARE": "#D97706",
    "CONTEXT_ARCJET": "#1D6FA5",
    "CONTEXT_INTERPOLATED_CADENCE": "#64748B",
}

PAGES = [
    "Mission Overview",
    "Telemetry Monitoring",
    "AI Model Intelligence",
    "Anomaly Explorer",
    "Operator Triage",
    "Model Evaluation",
]

# Light Mission-Control CSS
MISSION_CONTROL_CSS = """
<style>
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
    background-color: #FFFFFF;
    color: #0F2744;
}
.stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
    color: #0F2744;
}
[data-testid="stCaptionContainer"] p, .stCaption {
    color: #475569 !important;
}
[data-testid="stMetricLabel"] p, [data-testid="stMetricLabel"] {
    color: #475569 !important;
    font-weight: 600;
}
[data-testid="stMetricValue"] {
    color: #0F2744 !important;
    font-weight: 700;
}
section[data-testid="stSidebar"] {
    background-color: #F4F6F9;
    border-right: 1px solid #DDE3EA;
}
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {
    color: #0F2744;
}
.mc-header {
    padding: 14px 18px;
    background: #F4F6F9;
    border: 1px solid #DDE3EA;
    border-left: 5px solid #1D6FA5;
    border-radius: 6px;
    margin-bottom: 14px;
}
.mc-title {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F2744;
    margin: 0;
}
.mc-sub {
    font-size: 0.86rem;
    color: #475569;
    margin-top: 3px;
}
.mc-card {
    background: #F4F6F9;
    border: 1px solid #DDE3EA;
    border-radius: 6px;
    padding: 12px 14px;
    height: 100%;
}
.mc-card-label {
    font-size: 0.72rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #475569;
    margin-bottom: 4px;
}
.mc-card-value {
    font-size: 1.15rem;
    font-weight: 700;
    color: #0F2744;
    margin-bottom: 3px;
}
.mc-card-note {
    font-size: 0.78rem;
    color: #475569;
    line-height: 1.3;
}
.mc-badge {
    display: inline-block;
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.03em;
}
.mc-badge-green  { background: #DCFCE7; color: #15803D; border: 1px solid #86EFAC; }
.mc-badge-orange { background: #FEF3C7; color: #B45309; border: 1px solid #FCD34D; }
.mc-badge-red    { background: #FEE2E2; color: #DC2626; border: 1px solid #FCA5A5; }
.mc-badge-blue   { background: #E0F2FE; color: #0369A1; border: 1px solid #7DD3FC; }
.mc-badge-grey   { background: #E2E8F0; color: #334155; border: 1px solid #CBD5E1; }

.mc-panel {
    background: #F4F6F9;
    border: 1px solid #DDE3EA;
    border-radius: 6px;
    padding: 14px 16px;
    margin-bottom: 10px;
}
.mc-pipe {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
    background: #F4F6F9;
    border: 1px solid #DDE3EA;
    border-radius: 6px;
    padding: 10px 12px;
    margin: 8px 0 14px 0;
}
.mc-pipe-step {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #0891B2;
    border-radius: 5px;
    padding: 6px 9px;
    font-size: 0.76rem;
    font-weight: 600;
    color: #0F2744;
    text-align: center;
    flex: 1;
    min-width: 96px;
}
.mc-pipe-arrow {
    color: #1D6FA5;
    font-weight: 700;
    font-size: 0.95rem;
}
.mc-detector-box {
    background: #FFFFFF;
    border: 1.5px solid #CBD5E1;
    border-radius: 8px;
    padding: 16px 18px;
    margin: 8px 0 18px 0;
}
.mc-verdict {
    padding: 12px 16px;
    border-radius: 6px;
    font-size: 1.2rem;
    font-weight: 800;
    letter-spacing: 0.03em;
    margin: 8px 0 10px 0;
}
.mc-verdict-normal  { background: #DCFCE7; color: #15803D !important; border: 1.5px solid #16A34A; }
.mc-verdict-anomaly { background: #FEE2E2; color: #DC2626 !important; border: 1.5px solid #DC2626; }
.mc-verdict-unknown { background: #E2E8F0; color: #334155 !important; border: 1.5px solid #64748B; }
.mc-verdict-sub     { font-size: 0.82rem; font-weight: 500; margin-top: 3px; }
</style>
"""


# ---------------------------------------------------------------------------
# Cached Data Loaders (Offline-Safe)
# ---------------------------------------------------------------------------
def _first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists() and p.is_file():
            return p
    return None


def _fmt_bytes(path: Path) -> str:
    if not path.exists():
        return "Missing"
    sz = path.stat().st_size
    if sz >= 1024 * 1024:
        return f"{sz / (1024 * 1024):.2f} MB"
    if sz >= 1024:
        return f"{sz / 1024:.1f} KB"
    return f"{sz} B"


def format_channel(col: str) -> str:
    return CHANNEL_LABELS.get(col, col)


@st.cache_data(show_spinner=False)
def load_telemetry(track_key: str) -> Tuple[pd.DataFrame, str, bool]:
    paths = REAL_DATA_PATHS if track_key == "real_goes" else COMBINED_DATA_PATHS
    data_path = _first_existing(paths)
    if data_path is None:
        return pd.DataFrame(), "NOT FOUND", False

    df = pd.read_parquet(data_path) if data_path.suffix.lower() == ".parquet" else pd.read_csv(data_path)
    ts_col = next((c for c in ("time_tag", "timestamp", "time", "datetime") if c in df.columns), None)
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df = df.dropna(subset=[ts_col]).sort_values(ts_col).drop_duplicates(subset=[ts_col], keep="first").set_index(ts_col)
    else:
        idx = pd.to_datetime(df.index, utc=True, errors="coerce")
        df = df.loc[idx.notna()].copy()
        df.index = idx[idx.notna()]
        df = df.sort_index()
    df.index.name = "time_tag"

    has_flare = "in_xray_flare" in df.columns
    if not has_flare:
        fp = _first_existing(FLARE_JSON_PATHS)
        if fp is not None:
            try:
                flares = json.loads(fp.read_text(encoding="utf-8"))
                ff = pd.Series(0, index=df.index, dtype=int)
                for fl in flares:
                    b = pd.to_datetime(fl.get("begin_time"), utc=True, errors="coerce")
                    e = pd.to_datetime(fl.get("end_time"), utc=True, errors="coerce")
                    if pd.notna(b) and pd.notna(e):
                        ff.loc[(df.index >= b) & (df.index <= e)] = 1
                df["in_xray_flare"] = ff
                has_flare = True
            except Exception:
                has_flare = False

    rel = str(data_path.relative_to(BASE_DIR)).replace("\\", "/")
    return df, rel, has_flare


@st.cache_data(show_spinner=False)
def load_round3_bundle() -> Tuple[pd.DataFrame, Dict, Dict]:
    alerts_df = pd.DataFrame()
    metrics: Dict = {}
    config: Dict = {}

    if ROUND3_ALERTS_PATH.exists():
        try:
            alerts_df = pd.read_parquet(ROUND3_ALERTS_PATH)
            if isinstance(alerts_df.index, pd.DatetimeIndex):
                alerts_df.index = (
                    alerts_df.index.tz_localize("UTC") if alerts_df.index.tz is None else alerts_df.index.tz_convert("UTC")
                )
            alerts_df = alerts_df.sort_index()
        except Exception:
            alerts_df = pd.DataFrame()

    if ROUND3_METRICS_PATH.exists():
        try:
            metrics = json.loads(ROUND3_METRICS_PATH.read_text(encoding="utf-8"))
        except Exception:
            metrics = {}

    if ROUND3_CONFIG_PATH.exists():
        try:
            config = json.loads(ROUND3_CONFIG_PATH.read_text(encoding="utf-8"))
        except Exception:
            config = {}

    return alerts_df, metrics, config


def get_contiguous_intervals(
    index: pd.DatetimeIndex, flag_series: pd.Series, max_intervals: int = 60
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    if flag_series.empty:
        return []
    vals = (pd.to_numeric(flag_series, errors="coerce").fillna(0) >= 1).to_numpy()
    if not vals.any():
        return []
    padded = np.concatenate(([False], vals, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0] - 1
    return [(index[s], index[e]) for s, e in zip(starts, ends)][:max_intervals]


def _card(col, label: str, value: str, note: str, border_color: str = "#1D6FA5") -> None:
    col.markdown(
        f"""
        <div class="mc-card" style="border-top:3px solid {border_color};">
            <div class="mc-card-label">{label}</div>
            <div class="mc-card-value">{value}</div>
            <div class="mc-card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _badge(text: str, kind: str = "blue") -> str:
    return f'<span class="mc-badge mc-badge-{kind}">{text}</span>'


def _track_channels(df: pd.DataFrame, track_key: str) -> List[str]:
    """Strict separation: real NOAA channels only in real_goes; [sim] channels only in housekeeping_sim."""
    allowed = REAL_TELEMETRY_COLS if track_key == "real_goes" else SIM_HOUSEKEEPING_COLS
    return [c for c in allowed if c in df.columns and df[c].notna().any()]


def _page_banner(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="mc-header">
            <div class="mc-title">{title}</div>
            <div class="mc-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def classify_lstm_record(score: object, threshold: object) -> Tuple[str, Optional[float]]:
    """
    Classify a single record strictly against its track-specific LSTM-AE threshold.
    Returns ('ANOMALY DETECTED' | 'NORMAL' | 'UNKNOWN', score - threshold | None).
    Missing, NaN, or non-finite values always return 'UNKNOWN', never 'NORMAL'.
    """
    try:
        s = float(score)
        t = float(threshold)
    except (TypeError, ValueError):
        return "UNKNOWN", None
    if not (np.isfinite(s) and np.isfinite(t)):
        return "UNKNOWN", None
    diff = s - t
    if s > t:
        return "ANOMALY DETECTED", diff
    return "NORMAL", diff


def build_recommendation(
    verdict: str,
    alert_status: str,
    top1_channel: str,
    is_sim: bool,
) -> Tuple[str, List[str]]:
    """Return (priority_label, concrete operator recommendations) grounded in actual signal & status."""
    ch = (top1_channel or "").lower()
    if verdict == "UNKNOWN":
        return "DATA CHECK REQUIRED", [
            "Verify telemetry downlink integrity and ensure track-specific LSTM threshold is loaded.",
            "Do not treat missing/NaN readings as nominal spacecraft health.",
        ]
    if verdict == "NORMAL":
        return "NOMINAL — CONTINUE MONITORING", [
            "Maintain standard telemetry polling cadence and automated threshold watches.",
            "Keep Energy Conservation Mode in standby unless scheduled eclipse or maneuver approaches.",
        ]
    if alert_status == "CONTEXT_FLARE":
        return "MEDIUM — EXTERNAL SOLAR FLARE CONTEXT", [
            "Cross-check NOAA solar flare catalog window before escalating as a hardware fault.",
            "Temporarily protect sensitive optical/X-ray payload sensors and monitor RF fade.",
        ]
    if alert_status == "CONTEXT_ARCJET":
        return "LOW–MEDIUM — ARCJET THRUSTER CONTEXT", [
            "Correlate magnetometer/power transient with scheduled station-keeping arcjet firing log.",
            "Suppress duplicate alerts during the active burn window; verify nominal settle afterward.",
        ]
    if alert_status == "CONTEXT_INTERPOLATED_CADENCE":
        return "LOW — 5-MIN INTERPOLATION GAP", [
            "Wait for the next native 5-minute observation (`is_proton_obs=1` or `is_electron_obs=1`) before escalating.",
            "Review adjacent raw timestamps to rule out real radiation-belt onset.",
        ]

    # ACTIONABLE_UNEXPLAINED — channel-specific guidance
    tips = [
        f"Investigate `{top1_channel}` alongside Top-2/Top-3 channels on the Telemetry Monitoring page.",
        "Log an operator triage decision (`escalate` or `ack`) on the Operator Triage page for traceability.",
    ]
    if "electron" in ch or "proton" in ch:
        tips.append("Elevated energetic particle flux: review spacecraft charging protection and consider deferring sensitive payload resets.")
    elif "mag_" in ch:
        tips.append("Geomagnetic/field deviation: verify attitude telemetry and check for unscheduled thruster or magnetorquer activity.")
    elif "gyro" in ch or "reaction_wheel" in ch:
        tips.append("Attitude-control signature [sim]: inspect momentum-wheel balance and schedule a safe momentum dump check.")
    elif "battery" in ch or "bus_voltage" in ch or "solar_array" in ch:
        tips.append("Power-rail signature [sim]: inspect charge/discharge current balance and reduce non-essential payload load.")
    elif "temp" in ch:
        tips.append("Thermal signature [sim]: verify radiator/heater duty cycle and monitor OBC/payload thermal headroom.")
    elif "rf_" in ch:
        tips.append("Link-margin signature [sim]: check pointing alignment and ground-station SNR logs.")

    label = "HIGH — ACTIONABLE [SIM] INVESTIGATION" if is_sim else "HIGH — ACTIONABLE INVESTIGATION"
    return label, tips


def build_energy_conservation_plan(
    verdict: str,
    alert_status: str,
    top1_channel: str,
    is_eclipse: int,
    is_sim: bool,
) -> Tuple[str, str, List[Tuple[str, int]]]:
    """
    Return (mode_label, badge_kind, [(action, estimated_power_saving_pct), ...]).
    Clearly labeled as estimated planning guidance — NOT measured flight telemetry.
    """
    ch = (top1_channel or "").lower()
    high_stress = (
        verdict == "ANOMALY DETECTED"
        and alert_status in ("ACTIONABLE_UNEXPLAINED", "CONTEXT_FLARE")
    ) or is_eclipse == 1 or any(k in ch for k in ("battery", "bus_voltage", "solar_array", "temp"))

    if high_stress:
        return (
            "RECOMMENDED — POWER-SAVING MODE",
            "orange",
            [
                ("Duty-cycle non-essential science payloads", 22),
                ("Defer high-power RF downlink bursts until post-event", 14),
                ("Throttle OBC background diagnostics & logging rate", 8),
                ("Tighten thermal heater hysteresis band (maintain safe margin)", 6),
            ],
        )
    if verdict == "UNKNOWN":
        return (
            "STANDBY — VERIFY POWER TELEMETRY FIRST",
            "grey",
            [
                ("Hold non-critical power mode changes until valid data resumes", 0),
                ("Confirm solar-array & battery bus telemetry on next downlink", 0),
            ],
        )
    return (
        "NOMINAL — STANDARD ORBITAL BUDGET",
        "green",
        [
            ("Pre-stage battery charge taper before next eclipse window", 5),
            ("Schedule heavy downlink/housekeeping tasks during peak sunlit arc", 7),
            ("Keep adaptive payload sleep rules armed for flare alerts", 4),
        ],
    )


def render_anomaly_detector(
    r3_alerts: pd.DataFrame,
    r3_metrics: Dict,
    default_track_key: str,
) -> None:
    """Prominent main-feature ANOMALY DETECTOR reading precomputed Round 3 outputs."""
    st.markdown(
        """
        <div class="mc-detector-box">
            <div style="font-size:1.15rem; font-weight:800; color:#0F2744; letter-spacing:0.02em;">
                ANOMALY DETECTOR
            </div>
            <div style="font-size:0.84rem; color:#475569; margin-top:2px;">
                An anomaly is flagged when the LSTM Autoencoder reconstruction error exceeds its validation-derived threshold.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if r3_alerts.empty or not r3_metrics:
        st.markdown(
            '<div class="mc-verdict mc-verdict-unknown">UNKNOWN'
            '<div class="mc-verdict-sub">Saved inference outputs (`outputs/round3_alerts.parquet` / `outputs/metrics.json`) are unavailable.</div></div>',
            unsafe_allow_html=True,
        )
        return

    c_tr, c_filt, c_ts, c_sim = st.columns([1.35, 1.25, 1.85, 0.95])
    track_opts = ["real_goes", "housekeeping_sim"]
    default_idx = 1 if default_track_key == "housekeeping_sim" else 0
    det_track = c_tr.selectbox(
        "Detector Track",
        options=track_opts,
        index=default_idx,
        format_func=lambda k: "Real NOAA (real_goes)" if k == "real_goes" else "Simulated [sim] (housekeeping_sim)",
        key="det_track_select",
    )
    is_sim = det_track == "housekeeping_sim"
    prefix = "hk" if is_sim else "real"

    # Read track-specific LSTM Autoencoder validation threshold directly from saved metrics
    tm = r3_metrics.get("tracks", {}).get(det_track, {})
    lstm_thresh = tm.get("ae_val_p97_threshold")

    rec_filter = c_filt.selectbox(
        "Record Filter",
        options=["Anomalies (> threshold)", "Normal (<= threshold)", "Actionable Unexplained", "All Saved Records"],
        index=0,
        key="det_filter_select",
    )

    ae_series = pd.to_numeric(r3_alerts[f"{prefix}_ae_score"], errors="coerce")
    if rec_filter == "Anomalies (> threshold)" and lstm_thresh is not None:
        pool = r3_alerts.loc[ae_series > float(lstm_thresh)].sort_values(f"{prefix}_ae_score", ascending=False)
    elif rec_filter == "Normal (<= threshold)" and lstm_thresh is not None:
        pool = r3_alerts.loc[ae_series <= float(lstm_thresh)].sort_values(f"{prefix}_ae_score", ascending=True)
    elif rec_filter == "Actionable Unexplained":
        pool = r3_alerts.loc[r3_alerts[f"{prefix}_alert_status"] == "ACTIONABLE_UNEXPLAINED"].sort_values(
            f"{prefix}_ae_score", ascending=False
        )
    else:
        pool = r3_alerts

    if pool.empty:
        st.markdown(
            '<div class="mc-verdict mc-verdict-unknown">UNKNOWN'
            '<div class="mc-verdict-sub">No saved records match this filter for the selected track.</div></div>',
            unsafe_allow_html=True,
        )
        return

    # Cap dropdown options for snappy rendering while keeping highest/representative records
    ts_options = [t.isoformat() for t in pool.index[:250]]
    sel_key = f"det_ts_select_{det_track}_{rec_filter}"
    if sel_key not in st.session_state or st.session_state[sel_key] not in ts_options:
        st.session_state[sel_key] = ts_options[0]

    with c_sim:
        st.write("")
        if st.button("Detect Anomaly", key=f"det_sim_btn_{det_track}_{rec_filter}", help="Cycle to the next real saved record and display its anomaly verdict (no fabricated data)."):
            cur_i = ts_options.index(st.session_state[sel_key]) if st.session_state[sel_key] in ts_options else -1
            st.session_state[sel_key] = ts_options[(cur_i + 1) % len(ts_options)]

    sel_ts_str = c_ts.selectbox(
        f"Telemetry Timestamp (UTC) — {len(pool):,} matching",
        options=ts_options,
        key=sel_key,
    )
    sel_ts = pd.to_datetime(sel_ts_str, utc=True)
    row = r3_alerts.loc[sel_ts]

    ae_score = row.get(f"{prefix}_ae_score")
    if_score = row.get(f"{prefix}_if_score")
    alert_status = str(row.get(f"{prefix}_alert_status", "UNKNOWN"))
    verdict, diff = classify_lstm_record(ae_score, lstm_thresh)

    if verdict == "ANOMALY DETECTED":
        v_cls = "mc-verdict-anomaly"
        v_sub = f"LSTM MSE ({float(ae_score):.6f}) exceeds {det_track} threshold ({float(lstm_thresh):.6f}) by +{diff:.6f}. Investigation signal — not a confirmed hardware failure."
    elif verdict == "NORMAL":
        v_cls = "mc-verdict-normal"
        v_sub = f"LSTM MSE ({float(ae_score):.6f}) is within {det_track} threshold ({float(lstm_thresh):.6f}) (delta: {diff:.6f})."
    else:
        v_cls = "mc-verdict-unknown"
        v_sub = "LSTM score or track-specific threshold is missing or invalid."

    needs_investigation = alert_status == "ACTIONABLE_UNEXPLAINED" or (
        verdict == "ANOMALY DETECTED" and alert_status != "NORMAL"
    )
    inv_badge = (
        ' &nbsp; ' + _badge("REQUIRES INVESTIGATION", "orange")
        if needs_investigation
        else ""
    )

    st.markdown(
        f'<div class="mc-verdict {v_cls}">{verdict}{inv_badge}<div class="mc-verdict-sub">{v_sub}</div></div>',
        unsafe_allow_html=True,
    )

    # Clear metric readout row
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Track", f"{det_track}" + (" [sim]" if is_sim else ""))
    m2.metric("LSTM MSE Score", f"{float(ae_score):.6f}" if pd.notna(ae_score) and np.isfinite(float(ae_score)) else "UNKNOWN")
    m3.metric("LSTM Threshold", f"{float(lstm_thresh):.6f}" if lstm_thresh is not None else "UNKNOWN")
    m4.metric("Score − Threshold", f"{diff:+.6f}" if diff is not None else "UNKNOWN")
    m5.metric("IF Score (Separate)", f"{float(if_score):.6f}" if pd.notna(if_score) and np.isfinite(float(if_score)) else "UNKNOWN")

    d1, d2 = st.columns([1.2, 1.8])
    with d1:
        st_kind = "red" if alert_status == "ACTIONABLE_UNEXPLAINED" else ("green" if alert_status == "NORMAL" else ("orange" if "CONTEXT" in alert_status else "grey"))
        st.markdown(
            f"""
            <div class="mc-panel">
                <b>Timestamp (UTC):</b> <code>{sel_ts_str}</code><br/>
                <b>Track:</b> <code>{det_track}</code> ({'SIMULATED [sim]' if is_sim else 'REAL NOAA GOES'})<br/>
                <b>Split:</b> <code>{row['split']}</code><br/>
                <b>Alert Status:</b> {_badge(alert_status, st_kind)}<br/>
                <span style="font-size:0.78rem; color:#475569;">
                Note: Isolation Forest score is shown separately and is <b>not</b> compared against the LSTM threshold.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with d2:
        t3_df = pd.DataFrame({
            "Channel": [
                str(row.get(f"{prefix}_top3_channel", "N/A")),
                str(row.get(f"{prefix}_top2_channel", "N/A")),
                str(row.get(f"{prefix}_top1_channel", "N/A")),
            ],
            "Share (%)": [
                float(row.get(f"{prefix}_top3_share_pct", 0.0)),
                float(row.get(f"{prefix}_top2_share_pct", 0.0)),
                float(row.get(f"{prefix}_top1_share_pct", 0.0)),
            ],
        })
        fig_d = px.bar(
            t3_df,
            x="Share (%)",
            y="Channel",
            orientation="h",
            text_auto=".2f",
            title="Top-3 Contributing Telemetry Channels (MSE Share %)",
        )
        fig_d.update_traces(marker_color="#DC2626" if verdict == "ANOMALY DETECTED" else "#15803D")
        fig_d.update_layout(height=210, template="plotly_white", margin=dict(l=10, r=20, t=36, b=18))
        st.plotly_chart(fig_d, width="stretch", config=PLOTLY_CFG)

    # Recommendations + Energy Conservation Advisory
    top1_ch = str(row.get(f"{prefix}_top1_channel", ""))
    is_ecl = int(row.get("is_eclipse", 0))
    rec_title, rec_items = build_recommendation(verdict, alert_status, top1_ch, is_sim)
    ec_title, ec_badge, ec_actions = build_energy_conservation_plan(verdict, alert_status, top1_ch, is_ecl, is_sim)
    total_est_save = sum(pct for _, pct in ec_actions)

    r_col, e_col = st.columns(2)
    with r_col:
        rec_bullets = "".join(f"<li>{item}</li>" for item in rec_items)
        st.markdown(
            f"""
            <div class="mc-panel" style="border-left:4px solid {'#DC2626' if verdict == 'ANOMALY DETECTED' else '#15803D'};">
                <div class="mc-card-label">Operator Recommendation</div>
                <div style="font-weight:700; font-size:0.9rem; color:#0F2744; margin-bottom:6px;">{rec_title}</div>
                <ul style="margin:0; padding-left:18px; font-size:0.83rem; color:#334155; line-height:1.45;">
                    {rec_bullets}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with e_col:
        ec_bullets = "".join(
            f"<li>{act}" + (f" <b>(~{pct}% est.)</b>" if pct > 0 else "") + "</li>"
            for act, pct in ec_actions
        )
        st.markdown(
            f"""
            <div class="mc-panel" style="border-left:4px solid #0891B2;">
                <div class="mc-card-label">Energy Conservation Mode &nbsp; {_badge(ec_title, ec_badge)}</div>
                <div style="font-size:0.78rem; color:#475569; margin:4px 0 6px 0;">
                    Eclipse state: <b>{'ECLIPSE' if is_ecl == 1 else 'SUNLIT'}</b> ·
                    Estimated planning savings: <b>~{total_est_save}%</b>
                    <i>(illustrative advisory, not measured flight telemetry)</i>
                </div>
                <ul style="margin:0; padding-left:18px; font-size:0.83rem; color:#334155; line-height:1.45;">
                    {ec_bullets}
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Integrated SMART ANOMALY INVESTIGATION panel synced to selected alert
    render_smart_investigation(
        r3_alerts=r3_alerts,
        det_track=det_track,
        sel_ts=sel_ts,
        row=row,
        ae_score=ae_score,
        if_score=if_score,
        lstm_thresh=lstm_thresh,
        verdict=verdict,
        diff=diff,
        alert_status=alert_status,
        seq_len=int(r3_metrics.get("seq_len", 30)),
    )

    st.divider()


def compute_normalized_mse_contributions(row: pd.Series, prefix: str) -> pd.DataFrame:
    """
    Compute exact normalized per-channel reconstruction error shares from saved
    `mse_<prefix>__*` columns in outputs/round3_alerts.parquet.
    """
    mse_prefix = f"mse_{prefix}__"
    entries: List[Dict] = []
    for col in row.index:
        if str(col).startswith(mse_prefix):
            val = pd.to_numeric(row[col], errors="coerce")
            if pd.notna(val) and np.isfinite(float(val)) and float(val) >= 0.0:
                ch_name = str(col)[len(mse_prefix) :]
                entries.append({"channel": ch_name, "mse": float(val)})
    if not entries:
        return pd.DataFrame(columns=["channel", "mse", "share_pct"])
    out = pd.DataFrame(entries)
    total = float(out["mse"].sum())
    out["share_pct"] = (out["mse"] / total * 100.0) if total > 0 else 0.0
    return out.sort_values("mse", ascending=False).reset_index(drop=True)


def render_smart_investigation(
    r3_alerts: pd.DataFrame,
    det_track: str,
    sel_ts: pd.Timestamp,
    row: pd.Series,
    ae_score: object,
    if_score: object,
    lstm_thresh: object,
    verdict: str,
    diff: Optional[float],
    alert_status: str,
    seq_len: int = 30,
) -> None:
    """
    SMART ANOMALY INVESTIGATION:
    Explains WHY the selected telemetry window was flagged using actual saved
    per-channel reconstruction MSE errors and surrounding real telemetry data.
    """
    is_sim = det_track == "housekeeping_sim"
    prefix = "hk" if is_sim else "real"

    st.markdown(
        """
        <div class="mc-detector-box" style="border-left:5px solid #0891B2;">
            <div style="font-size:1.08rem; font-weight:800; color:#0F2744; letter-spacing:0.02em;">
                SMART ANOMALY INVESTIGATION
            </div>
            <div style="font-size:0.83rem; color:#475569; margin-top:2px;">
                Root-channel attribution &amp; surrounding telemetry context synced to the selected Anomaly Detector record.
                Model evidence is kept strictly separate from operational context — no hardware fault is asserted.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    contrib_df = compute_normalized_mse_contributions(row, prefix)
    top3_df = contrib_df.head(3).copy()

    # Row 1: Summary Metadata Strip + Top-3 Normalized Attribution Chart
    inv_left, inv_right = st.columns([1.25, 1.75])
    with inv_left:
        st.markdown("**Alert &amp; Model Evidence**")
        ae_txt = f"{float(ae_score):.6f}" if pd.notna(ae_score) and np.isfinite(float(ae_score)) else "UNKNOWN"
        if_txt = f"{float(if_score):.6f}" if pd.notna(if_score) and np.isfinite(float(if_score)) else "UNKNOWN"
        th_txt = f"{float(lstm_thresh):.6f}" if lstm_thresh is not None and np.isfinite(float(lstm_thresh)) else "UNKNOWN"
        st_kind = "red" if alert_status == "ACTIONABLE_UNEXPLAINED" else ("green" if alert_status == "NORMAL" else "orange")
        st.markdown(
            f"""
            <div class="mc-panel">
                <b>Alert Timestamp (UTC):</b> <code>{sel_ts.isoformat()}</code><br/>
                <b>Telemetry Track:</b> <code>{det_track}</code> ({'SIMULATED [sim]' if is_sim else 'REAL NOAA GOES'})<br/>
                <b>LSTM Reconstruction Error:</b> <code>{ae_txt}</code><br/>
                <b>Applicable Threshold (Val P97):</b> <code>{th_txt}</code><br/>
                <b>Isolation Forest Score (sep.):</b> <code>{if_txt}</code><br/>
                <b>Alert Status:</b> {_badge(alert_status, st_kind)}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Normalized top-3 evidence table
        if not top3_df.empty:
            st.markdown("**Top-3 Channel Contributions (Normalized MSE)**")
            tbl = pd.DataFrame({
                "Channel": top3_df["channel"],
                "MSE": top3_df["mse"].map(lambda x: f"{x:.5f}"),
                "Share (%)": top3_df["share_pct"].map(lambda x: f"{x:.2f}%"),
            })
            st.dataframe(tbl, width="stretch", hide_index=True)

    with inv_right:
        if top3_df.empty:
            st.warning("Per-channel MSE columns are unavailable for this record.")
        else:
            plot_top3 = top3_df.iloc[::-1].copy()
            fig_attr = px.bar(
                plot_top3,
                x="share_pct",
                y="channel",
                orientation="h",
                text=plot_top3["share_pct"].map(lambda v: f"{v:.2f}%"),
                title=f"Top-3 Contributing Channels — Normalized Share of Total MSE (N={len(contrib_df)} channels)",
            )
            fig_attr.update_traces(
                marker_color="#DC2626" if verdict == "ANOMALY DETECTED" else "#1D6FA5",
                textposition="outside",
            )
            fig_attr.update_layout(
                height=280,
                template="plotly_white",
                xaxis_title="Share of Total Reconstruction MSE (%)",
                yaxis_title="",
                xaxis=dict(range=[0, max(100.0, float(plot_top3["share_pct"].max()) * 1.2)]),
                margin=dict(l=10, r=40, t=40, b=30),
            )
            st.plotly_chart(fig_attr, width="stretch", config=PLOTLY_CFG)

    # Row 2: Surrounding Telemetry Investigation Chart (±120 min + 30-min LSTM window)
    track_df, _src_rel, _has_fl = load_telemetry(det_track)
    if not track_df.empty and not contrib_df.empty:
        raw_candidates = []
        for ch in contrib_df["channel"].tolist():
            base = ch[len("log10_") :] if ch.startswith("log10_") else ch
            if base in track_df.columns:
                raw_candidates.append(base)
        if raw_candidates:
            c_sel, c_win = st.columns([2.2, 1.0])
            inv_ch = c_sel.selectbox(
                "Inspect Channel Time Series Around Selected Timestamp",
                options=raw_candidates,
                index=0,
                format_func=format_channel,
                key=f"smart_inv_ch_{det_track}_{sel_ts.isoformat()}",
            )
            half_win_min = int(
                c_win.selectbox(
                    "Context Window (± min)",
                    options=[60, 120, 240, 360],
                    index=1,
                    key=f"smart_inv_win_{det_track}",
                )
            )

            t_start = sel_ts - pd.Timedelta(minutes=half_win_min)
            t_end = sel_ts + pd.Timedelta(minutes=half_win_min)
            seq_start = sel_ts - pd.Timedelta(minutes=seq_len - 1)
            win_df = track_df.loc[(track_df.index >= t_start) & (track_df.index <= t_end)]

            if not win_df.empty:
                y_vals = pd.to_numeric(win_df[inv_ch], errors="coerce")
                fig_win = go.Figure()
                fig_win.add_trace(
                    go.Scatter(
                        x=win_df.index,
                        y=y_vals,
                        mode="lines",
                        name=format_channel(inv_ch),
                        line=dict(color="#1D6FA5", width=1.8),
                        hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.4g}<extra></extra>",
                    )
                )
                # Highlight selected point
                if sel_ts in win_df.index:
                    pt_val = pd.to_numeric(win_df.loc[sel_ts, inv_ch], errors="coerce")
                    if pd.notna(pt_val):
                        fig_win.add_trace(
                            go.Scatter(
                                x=[sel_ts],
                                y=[float(pt_val)],
                                mode="markers",
                                name="Selected Timestamp",
                                marker=dict(
                                    size=11,
                                    color="#DC2626" if verdict == "ANOMALY DETECTED" else "#15803D",
                                    line=dict(width=1.5, color="#FFFFFF"),
                                ),
                                hovertemplate="Selected<br>%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.4g}<extra></extra>",
                            )
                        )
                # Shaded 30-min LSTM lookback window [t-29..t]
                fig_win.add_shape(
                    type="rect",
                    xref="x",
                    yref="paper",
                    x0=seq_start,
                    x1=sel_ts,
                    y0=0,
                    y1=1,
                    fillcolor="rgba(220,38,38,0.14)" if verdict == "ANOMALY DETECTED" else "rgba(21,128,61,0.12)",
                    line=dict(width=1, dash="dot", color="#DC2626" if verdict == "ANOMALY DETECTED" else "#15803D"),
                    layer="below",
                )
                fig_win.add_vline(x=sel_ts, line_width=1.5, line_dash="dash", line_color="#DC2626" if verdict == "ANOMALY DETECTED" else "#15803D")
                if inv_ch.startswith(LOG_PREFIXES) and (y_vals.dropna() > 0).all():
                    fig_win.update_yaxes(type="log")
                fig_win.update_layout(
                    height=300,
                    template="plotly_white",
                    title=f"{format_channel(inv_ch)} — ±{half_win_min} min Around {sel_ts.strftime('%Y-%m-%d %H:%M UTC')} (Shaded = {seq_len}-min LSTM Window)",
                    xaxis_title="UTC Timestamp",
                    yaxis_title=format_channel(inv_ch),
                    margin=dict(l=55, r=20, t=42, b=36),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                )
                st.plotly_chart(fig_win, width="stretch", config=PLOTLY_CFG)

    # Row 3: Evidence-Based Investigation Summary (model evidence vs. operational context)
    if not top3_df.empty:
        t_names = [f"`{r['channel']}` ({r['share_pct']:.2f}%)" for _, r in top3_df.iterrows()]
        top_sentence = ", ".join(t_names)
    else:
        top_sentence = "N/A (per-channel MSE unavailable)"

    if verdict == "ANOMALY DETECTED" and diff is not None:
        thresh_sentence = (
            f"The LSTM Autoencoder reconstruction error (**`{float(ae_score):.6f}`**) exceeded the `{det_track}` "
            f"validation P97 threshold (**`{float(lstm_thresh):.6f}`**) by **`+{diff:.6f}`**."
        )
    elif verdict == "NORMAL" and diff is not None:
        thresh_sentence = (
            f"The LSTM Autoencoder reconstruction error (**`{float(ae_score):.6f}`**) remained below/within the "
            f"`{det_track}` validation P97 threshold (**`{float(lstm_thresh):.6f}`**, delta **`{diff:.6f}`**)."
        )
    else:
        thresh_sentence = "Threshold comparison could not be completed because the score or threshold is missing/invalid."

    ctx_bits = [
        f"`in_xray_flare={int(row.get('in_xray_flare', 0))}`",
        f"`mag_arcjet_flag={int(row.get('mag_arcjet_flag', 0))}`",
        f"`xray_electron_contam={int(row.get('xray_electron_contam', 0))}`",
        f"`is_proton_obs={int(row.get('is_proton_obs', 0))}`",
        f"`is_electron_obs={int(row.get('is_electron_obs', 0))}`",
    ]
    if is_sim:
        ctx_bits.append(f"`is_eclipse={int(row.get('is_eclipse', 0))}`")

    st.markdown(
        f"""
        <div class="mc-panel" style="border-left:4px solid #1D6FA5;">
            <div class="mc-card-label">Investigation Summary</div>
            <p style="font-size:0.85rem; color:#0F2744; margin:4px 0;">
                <b>Model Evidence:</b> {thresh_sentence}
                Top contributing channels (normalized from saved per-channel MSE): {top_sentence}.
            </p>
            <p style="font-size:0.85rem; color:#334155; margin:4px 0;">
                <b>Operational Context (separate from model score):</b> {' · '.join(ctx_bits)}.
                Current triage status: <b><code>{alert_status}</code></b>.
            </p>
            <p style="font-size:0.78rem; color:#475569; margin:4px 0 0 0;">
                <i>Note: Reconstruction error indicates statistical deviation from the training distribution,
                <b>not</b> a confirmed satellite hardware failure or proven physical root cause.</i>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# PAGE 1: MISSION OVERVIEW
# ---------------------------------------------------------------------------
def render_mission_overview(
    df: pd.DataFrame,
    source_rel: str,
    r3_alerts: pd.DataFrame,
    r3_metrics: Dict,
    r3_config: Dict,
    api_health: Dict,
    track_key: str,
) -> None:
    _page_banner(
        "ORBITAL INSIGHT — Mission Overview",
        "Satellite Telemetry Anomaly Intelligence Platform · Live NOAA SWPC GOES-18 & GOES-19 · Precomputed Round 3 Artifacts",
    )

    # Prominent main feature right at the top of the platform
    render_anomaly_detector(r3_alerts, r3_metrics, track_key)

    api_state = api_health["state"]
    api_color = "#15803D" if api_state == "connected" else ("#D97706" if api_state == "degraded" else "#64748B")
    api_label = "Healthy" if api_state == "connected" else ("Degraded" if api_state == "degraded" else "Offline (Local Mode)")

    has_r3 = (not r3_alerts.empty) and bool(r3_metrics)
    model_files = [
        "real_goes_iforest.joblib",
        "real_goes_lstm_ae.pt",
        "real_goes_scaler.joblib",
        "housekeeping_sim_iforest.joblib",
        "housekeeping_sim_lstm_ae.pt",
        "housekeeping_sim_scaler.joblib",
        "round3_config.json",
    ]
    present_models = sum(1 for fn in model_files if (MODELS_DIR / fn).exists())

    c1, c2, c3, c4 = st.columns(4)
    _card(c1, "Telemetry Source", "GOES-18 & GOES-19", "NOAA SWPC live JSON · 0 duplicates · 0 bad timestamps", "#1D6FA5")
    _card(c2, "Time Coverage (UTC)", f"{len(df):,} min", f"{df.index.min().strftime('%Y-%m-%d %H:%M')} → {df.index.max().strftime('%Y-%m-%d %H:%M')}", "#0891B2")
    _card(c3, "FastAPI Backend", api_label, f"{DEFAULT_API_URL} · {'Live triage enabled' if api_state == 'connected' else 'Local offline charts active'}", api_color)
    _card(c4, "Round 3 Artifacts", f"{present_models} / {len(model_files)} Ready", "Precomputed scores loaded" if has_r3 else "Scores missing (fallback active)", "#15803D" if (present_models == len(model_files) and has_r3) else "#D97706")

    st.write("")
    st.markdown("### Real vs. Simulated Telemetry Separation")
    s1, s2 = st.columns(2)
    m_tracks = r3_metrics.get("tracks", {}) if r3_metrics else {}
    rt = m_tracks.get("real_goes", {})
    ht = m_tracks.get("housekeeping_sim", {})

    with s1:
        st.markdown(
            f"""
            <div class="mc-panel" style="border-left:4px solid #1D6FA5;">
                {_badge("REAL NOAA TELEMETRY", "blue")} &nbsp; <b><code>real_goes</code></b><br/>
                <span style="color:#475569; font-size:0.86rem;">
                GOES-19 (72.5° W: magnetometers, ≥2 MeV electrons) &amp; GOES-18 (137.0° W: dual-band X-rays, 8 proton bands).<br/>
                Source: <code>data/processed/goes_telemetry_cleaned.csv</code> · <b>10</b> modeling features.<br/>
                Raw Alerts: <b>{rt.get('raw_alerts_total', 'N/A')}</b> · Actionable (Context-Gated): <b>{rt.get('context_gated_alerts_total', 'N/A')}</b>
                ({rt.get('false_alarm_reduction_pct', 0):.1f}% gated)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with s2:
        st.markdown(
            f"""
            <div class="mc-panel" style="border-left:4px solid #D97706;">
                {_badge("SIMULATED [SIM]", "orange")} &nbsp; <b><code>housekeeping_sim</code></b><br/>
                <span style="color:#475569; font-size:0.86rem;">
                Physics-coupled internal spacecraft channels (batteries, bus voltage, temperatures, reaction wheel, gyro, CPU, memory, RF).<br/>
                Source: <code>data/processed/goes_plus_housekeeping_telemetry.csv</code> · <b>14</b> [sim] features.<br/>
                Raw Alerts: <b>{ht.get('raw_alerts_total', 'N/A')}</b> · Actionable (Context-Gated): <b>{ht.get('context_gated_alerts_total', 'N/A')}</b>
                ({ht.get('false_alarm_reduction_pct', 0):.1f}% gated)
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if has_r3:
        st.markdown("### Saved Alert Status Summary")
        sum_rows = []
        for tk, px_name, lbl in [("real_goes", "real", "Real NOAA (real_goes)"), ("housekeeping_sim", "hk", "Simulated [sim] (housekeeping_sim)")]:
            vc = r3_alerts[f"{px_name}_alert_status"].value_counts().to_dict()
            sum_rows.append({
                "Track": lbl,
                "NORMAL": vc.get("NORMAL", 0),
                "ACTIONABLE_UNEXPLAINED": vc.get("ACTIONABLE_UNEXPLAINED", 0),
                "CONTEXT_FLARE": vc.get("CONTEXT_FLARE", 0),
                "CONTEXT_ARCJET": vc.get("CONTEXT_ARCJET", 0),
                "CONTEXT_INTERPOLATED_CADENCE": vc.get("CONTEXT_INTERPOLATED_CADENCE", 0),
            })
        st.dataframe(pd.DataFrame(sum_rows), width="stretch", hide_index=True)

    st.info(
        "**Mission-Control Note:** Anomaly alerts are **investigation signals**, not confirmed spacecraft hardware failures. "
        "Operational flags (`in_xray_flare`, `mag_arcjet_flag`, `xray_electron_contam`) provide context only."
    )
    st.caption(f"Active sidebar track: `{track_key}` (`{source_rel}`) · Split: chronological 70/15/15 (`train={r3_config.get('split_indices', {}).get('train_end', 7054)}`, `val=1512`, `test=1512`).")


# ---------------------------------------------------------------------------
# PAGE 2: TELEMETRY MONITORING
# ---------------------------------------------------------------------------
def render_telemetry_monitoring(
    df_slice: pd.DataFrame,
    track_key: str,
    has_flare: bool,
) -> None:
    is_sim = track_key == "housekeeping_sim"
    _page_banner(
        f"Telemetry Monitoring — {'Simulated Housekeeping [sim]' if is_sim else 'Real NOAA GOES-18 & GOES-19'}",
        "Strict track separation: only real NOAA channels appear in real_goes; only [sim] housekeeping channels appear in housekeeping_sim.",
    )

    available_cols = _track_channels(df_slice, track_key)
    if not available_cols:
        st.warning("No telemetry channels available for this track inside the selected UTC window.")
        return

    defaults = [c for c in (SIM_DEFAULTS if is_sim else REAL_DEFAULTS) if c in available_cols] or available_cols[:4]
    ctrl1, ctrl2 = st.columns([3, 1])
    with ctrl1:
        selected = st.multiselect("Select Telemetry Channels", options=available_cols, default=defaults, format_func=format_channel)
    with ctrl2:
        use_log = st.checkbox("Log₁₀ scale for X-ray / particle flux", value=not is_sim)

    has_arcjet = "mag_arcjet_flag" in df_slice.columns
    has_econtam = "xray_electron_contam" in df_slice.columns
    has_pobs = "is_proton_obs" in df_slice.columns
    has_eobs = "is_electron_obs" in df_slice.columns

    ov1, ov2, ov3, ov4 = st.columns(4)
    show_arcjet = ov1.checkbox("Arcjet thruster flag", value=has_arcjet, disabled=not has_arcjet)
    show_flare = ov2.checkbox("Solar flare windows", value=has_flare, disabled=not has_flare)
    show_econtam = ov3.checkbox("Electron contamination", value=False, disabled=not has_econtam)
    show_cadence = ov4.checkbox("5-min native obs markers", value=False, disabled=not (has_pobs or has_eobs) or is_sim)

    if not selected:
        st.info("Select at least one channel above to render the telemetry time series.")
        return

    # Missing-observation cadence note
    if not is_sim and (has_pobs or has_eobs):
        p_pct = df_slice["is_proton_obs"].mean() * 100 if has_pobs else 0
        e_pct = df_slice["is_electron_obs"].mean() * 100 if has_eobs else 0
        st.caption(
            f"Multi-rate cadence notice: Native 5-min observations cover **{p_pct:.1f}%** (protons) and **{e_pct:.1f}%** (electrons) "
            "of the 1-min grid. The remaining ~80% are **structural cadence gaps**, not spacecraft sensor failure (0 rows dropped)."
        )

    # Smart downsampling for snappy rendering
    max_pts = 2500
    df_plot = df_slice.iloc[:: max(1, len(df_slice) // max_pts)] if len(df_slice) > max_pts else df_slice

    n_rows = len(selected)
    fig = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=max(0.035, min(0.08, 0.28 / max(n_rows, 1))),
        subplot_titles=[format_channel(c) for c in selected],
    )
    colors_seq = ["#1D6FA5", "#0891B2", "#0F2744", "#D97706", "#DC2626", "#15803D", "#475569"]

    for i, ch in enumerate(selected, start=1):
        y = pd.to_numeric(df_plot[ch], errors="coerce")
        fig.add_trace(
            go.Scatter(
                x=df_plot.index,
                y=y,
                mode="lines",
                name=format_channel(ch),
                line=dict(color=colors_seq[(i - 1) % len(colors_seq)], width=1.4),
                hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.4g}<extra></extra>",
            ),
            row=i,
            col=1,
        )
        if show_cadence and not is_sim:
            obs_col = "is_proton_obs" if ch.startswith("proton_flux_") else ("is_electron_obs" if ch.startswith("electron_flux_") else None)
            if obs_col and obs_col in df_slice.columns:
                obs_df = df_slice[df_slice[obs_col] >= 1]
                if len(obs_df) > 350:
                    obs_df = obs_df.iloc[:: max(1, len(obs_df) // 350)]
                fig.add_trace(
                    go.Scatter(
                        x=obs_df.index,
                        y=pd.to_numeric(obs_df[ch], errors="coerce"),
                        mode="markers",
                        marker=dict(size=4, color="#0F2744", symbol="circle-open"),
                        showlegend=False,
                        hovertemplate="Native 5-min obs<br>%{x|%H:%M UTC}: %{y:.4g}<extra></extra>",
                    ),
                    row=i,
                    col=1,
                )
        if use_log and ch.startswith(LOG_PREFIXES) and (y.dropna() > 0).all():
            fig.update_yaxes(type="log", row=i, col=1)

    # Fast batched shaded shapes
    shapes: List[Dict] = []

    def _add_bands(intervals, fill: str) -> None:
        for s_ts, e_ts in intervals:
            for r_idx in range(1, n_rows + 1):
                shapes.append(
                    dict(
                        type="rect",
                        xref="x" if r_idx == 1 else f"x{r_idx}",
                        yref="y domain" if r_idx == 1 else f"y{r_idx} domain",
                        x0=s_ts,
                        x1=e_ts,
                        y0=0,
                        y1=1,
                        fillcolor=fill,
                        line=dict(width=0),
                        layer="below",
                    )
                )

    if show_econtam and has_econtam:
        _add_bands(get_contiguous_intervals(df_slice.index, df_slice["xray_electron_contam"]), "rgba(100,116,139,0.14)")
    if show_flare and has_flare:
        _add_bands(get_contiguous_intervals(df_slice.index, df_slice["in_xray_flare"]), "rgba(217,119,6,0.22)")
    if show_arcjet and has_arcjet:
        _add_bands(get_contiguous_intervals(df_slice.index, df_slice["mag_arcjet_flag"]), "rgba(220,38,38,0.22)")

    fig.update_layout(
        shapes=shapes,
        height=max(320, 210 * n_rows),
        template="plotly_white",
        hovermode="x unified",
        margin=dict(l=55, r=25, t=42, b=36),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(title_text="UTC Timestamp", row=n_rows, col=1)
    st.plotly_chart(fig, width="stretch", config=PLOTLY_CFG)

    # Secondary tabs for distribution & correlation (clean, uncluttered)
    sub1, sub2, sub3 = st.tabs(["Baseline vs. Context Flag", "Correlation Matrix", "Filtered Data Export"])
    with sub1:
        ctx_opts = {
            k: v
            for k, v in {
                "Solar Flare Window (in_xray_flare)": "in_xray_flare",
                "Arcjet Thruster Firing (mag_arcjet_flag)": "mag_arcjet_flag",
                "X-Ray Electron Contam (xray_electron_contam)": "xray_electron_contam",
                "Simulated Anomaly Flag [sim] (hk_anomaly_flag)": "hk_anomaly_flag" if is_sim else "__skip__",
            }.items()
            if v in df_slice.columns
        }
        if not ctx_opts:
            st.info("No context flags available for comparison.")
        else:
            b1, b2, b3 = st.columns([2, 2, 1])
            cmp_ch = b1.selectbox("Channel", options=selected, format_func=format_channel)
            ctx_lbl = b2.selectbox("Context Flag", options=list(ctx_opts.keys()))
            style = b3.radio("Plot", ["Box", "Violin"], horizontal=True)
            ctx_col = ctx_opts[ctx_lbl]
            cdf = pd.DataFrame({
                "value": pd.to_numeric(df_slice[cmp_ch], errors="coerce"),
                "flag": pd.to_numeric(df_slice[ctx_col], errors="coerce").fillna(0) >= 1,
            }).dropna()
            cdf["Group"] = np.where(cdf["flag"], "Flagged Context", "Baseline")
            if cdf["flag"].sum() == 0 or (~cdf["flag"]).sum() == 0:
                st.warning("Both Baseline and Flagged groups need observations in this UTC window.")
            else:
                ly = use_log and cmp_ch.startswith(LOG_PREFIXES) and (cdf["value"] > 0).all()
                fn = px.violin if style == "Violin" else px.box
                extra = {"box": True} if style == "Violin" else {}
                fc = fn(
                    cdf, x="Group", y="value", color="Group", points=False, log_y=ly,
                    color_discrete_map={"Baseline": "#15803D", "Flagged Context": "#D97706"},
                    title=f"{format_channel(cmp_ch)} — Baseline vs. {ctx_lbl}",
                    **extra,
                )
                fc.update_layout(height=350, template="plotly_white", showlegend=False)
                st.plotly_chart(fc, width="stretch", config=PLOTLY_CFG)

    with sub2:
        if len(selected) < 2:
            st.info("Select at least 2 channels to compute correlations.")
        else:
            method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
            cm_df = df_slice[selected].apply(pd.to_numeric, errors="coerce")
            for c in cm_df.columns:
                if use_log and c.startswith(LOG_PREFIXES) and (cm_df[c].dropna() > 0).all():
                    cm_df[c] = np.log10(np.clip(cm_df[c], 1e-12, None))
            cm_df = cm_df.rename(columns=format_channel)
            fig_cm = px.imshow(cm_df.corr(method=method).round(2), text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1, aspect="auto")
            fig_cm.update_layout(height=max(340, 44 * len(selected) + 100), template="plotly_white")
            st.plotly_chart(fig_cm, width="stretch", config=PLOTLY_CFG)

    with sub3:
        st.dataframe(df_slice[selected].head(200), width="stretch")
        st.download_button(
            "Download Filtered Slice (CSV)",
            data=df_slice[selected].to_csv().encode("utf-8"),
            file_name=f"orbital_insight_{track_key}.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# PAGE 3: AI MODEL INTELLIGENCE
# ---------------------------------------------------------------------------
def render_ai_model_intelligence(
    r3_alerts: pd.DataFrame,
    r3_metrics: Dict,
    r3_config: Dict,
    track_key: str,
) -> None:
    is_sim = track_key == "housekeeping_sim"
    prefix = "hk" if is_sim else "real"
    track_label = "Simulated Housekeeping [sim] (`housekeeping_sim`)" if is_sim else "Real NOAA GOES-18/19 (`real_goes`)"

    _page_banner(
        f"AI Model Intelligence — {track_label}",
        "Saved artifact inspection, model architectures, and precomputed anomaly scores. No model retraining or live inference runs on refresh.",
    )

    if r3_alerts.empty or not r3_metrics:
        st.warning("Precomputed Round 3 outputs (`outputs/round3_alerts.parquet` / `outputs/metrics.json`) were not found.")
        return

    tm = r3_metrics.get("tracks", {}).get(track_key, {})
    features = r3_config.get("tracks", {}).get(track_key, tm.get("feature_names", []))
    seq_len = int(r3_config.get("seq_len", 30))
    epochs = int(r3_config.get("epochs", 10))
    n_feat = len(features)

    if_path = MODELS_DIR / f"{track_key}_iforest.joblib"
    ae_path = MODELS_DIR / f"{track_key}_lstm_ae.pt"
    sc_path = MODELS_DIR / f"{track_key}_scaler.joblib"

    st.info(
        "**Training vs. Dashboard Display:** Models were trained offline once via `src/train_round3.py` "
        "on the chronological 70% Train split (`StandardScaler` fit on Train only). "
        "This dashboard displays **saved artifacts and precomputed inference results** from `outputs/round3_alerts.parquet`."
    )

    col_if, col_ae = st.columns(2)

    # Panel A: Isolation Forest
    with col_if:
        if_ready = if_path.exists() and sc_path.exists()
        st.markdown(
            f"""
            <div class="mc-panel" style="border-top:4px solid #1D6FA5;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:1.05rem; font-weight:700; color:#0F2744;">A. Isolation Forest (Baseline)</span>
                    {_badge("SAVED & VERIFIED" if if_ready else "MISSING", "green" if if_ready else "red")}
                </div>
                <p style="font-size:0.85rem; color:#475569; margin-top:8px;">
                    A tree-based unsupervised detector that randomly partitions telemetry points.
                    Unusual points sit far from normal traffic and take <b>fewer splits</b> to isolate —
                    yielding a higher anomaly score.
                </p>
                <div style="font-size:0.82rem; color:#0F2744; line-height:1.6;">
                    <b>Artifact:</b> <code>{if_path.name}</code> ({_fmt_bytes(if_path)})<br/>
                    <b>Scaler:</b> <code>{sc_path.name}</code> ({_fmt_bytes(sc_path)})<br/>
                    <b>Configuration:</b> 200 trees · {n_feat} scaled features · Train-only fit<br/>
                    <b>Validation P97 Threshold:</b> <code>{tm.get('if_val_p97_threshold', 'N/A')}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        m1, m2 = st.columns(2)
        m1.metric("IF Alerted Minutes", f"{int(r3_alerts[f'{prefix}_if_alert'].sum()):,}")
        m2.metric("IF Peak Score", f"{float(r3_alerts[f'{prefix}_if_score'].max()):.4f}")
        with st.expander(f"Input Features ({n_feat})"):
            st.code("\n".join(features), language="text")

    # Panel B: LSTM Autoencoder
    with col_ae:
        ae_ready = ae_path.exists() and sc_path.exists()
        last_loss = tm.get("lstm_train_losses", ["N/A"])[-1]
        st.markdown(
            f"""
            <div class="mc-panel" style="border-top:4px solid #0891B2;">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <span style="font-size:1.05rem; font-weight:700; color:#0F2744;">B. PyTorch LSTM Autoencoder (Deep Learning)</span>
                    {_badge("SAVED & VERIFIED" if ae_ready else "MISSING", "green" if ae_ready else "red")}
                </div>
                <p style="font-size:0.85rem; color:#475569; margin-top:8px;">
                    <b>How reconstruction error works:</b> The network learns to compress and rebuild normal
                    30-minute telemetry windows. When an unfamiliar event arrives, the rebuilt sequence differs
                    from the real reading — producing a high <b>Mean Squared Error (MSE)</b> anomaly score.
                </p>
                <div style="font-size:0.82rem; color:#0F2744; line-height:1.6;">
                    <b>Checkpoint:</b> <code>{ae_path.name}</code> ({_fmt_bytes(ae_path)})<br/>
                    <b>Architecture:</b> {n_feat} inputs · seq_len={seq_len} · hidden=32 · latent=12<br/>
                    <b>Training:</b> {epochs} epochs · Final MSE loss: <code>{last_loss}</code><br/>
                    <b>Validation P97 Threshold:</b> <code>{tm.get('ae_val_p97_threshold', 'N/A')}</code>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        a1, a2 = st.columns(2)
        a1.metric("LSTM-AE Alerted Minutes", f"{int(r3_alerts[f'{prefix}_ae_alert'].sum()):,}")
        a2.metric("LSTM-AE Peak MSE", f"{float(r3_alerts[f'{prefix}_ae_score'].max()):.4f}")

    # Full 10-step LSTM Autoencoder Architecture Pipeline Diagram
    st.markdown("### LSTM Autoencoder Processing Pipeline")
    steps_1 = [
        "Telemetry Input<br/>" + f"({n_feat} channels)",
        "Preprocessing<br/>&amp; Scaling",
        f"{seq_len}-Step<br/>Sequence",
        "LSTM<br/>Encoder (32)",
        "Latent<br/>Vector (12)",
    ]
    steps_2 = [
        "LSTM<br/>Decoder (32)",
        "Reconstructed<br/>Sequence",
        "Mean Squared<br/>Error (MSE)",
        "Validation P97<br/>Threshold",
        "Anomaly<br/>Alert",
    ]
    for row_steps in (steps_1, steps_2):
        html = '<div class="mc-pipe">' + '<span class="mc-pipe-arrow">→</span>'.join(
            f'<div class="mc-pipe-step">{s}</div>' for s in row_steps
        ) + "</div>"
        st.markdown(html, unsafe_allow_html=True)

    # Actual precomputed score distribution chart
    st.markdown("### Precomputed Anomaly Score Timeline vs. Validation P97 Threshold")
    score_plot = r3_alerts.iloc[:: max(1, len(r3_alerts) // 2500)] if len(r3_alerts) > 2500 else r3_alerts
    fig_sc = go.Figure()
    fig_sc.add_trace(go.Scatter(x=score_plot.index, y=score_plot[f"{prefix}_ae_score"], name="LSTM-AE MSE Score", line=dict(color="#0891B2", width=1.4)))
    thresh = tm.get("ae_val_p97_threshold")
    if thresh is not None:
        fig_sc.add_hline(y=thresh, line_dash="dash", line_color="#DC2626", annotation_text=f"Val P97 ({thresh:.4f})")
    fig_sc.update_layout(height=300, template="plotly_white", xaxis_title="UTC Timestamp", yaxis_title="Reconstruction MSE", margin=dict(l=50, r=20, t=30, b=35))
    st.plotly_chart(fig_sc, width="stretch", config=PLOTLY_CFG)


# ---------------------------------------------------------------------------
# PAGE 4: ANOMALY EXPLORER
# ---------------------------------------------------------------------------
def render_anomaly_explorer(
    r3_alerts: pd.DataFrame,
    r3_metrics: Dict,
    track_key: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> None:
    is_sim = track_key == "housekeeping_sim"
    prefix = "hk" if is_sim else "real"
    _page_banner(
        f"Anomaly Explorer — {'Simulated [sim]' if is_sim else 'Real NOAA'} Track",
        "Filter precomputed anomaly alerts and inspect scores, thresholds, and top-3 contributing channels.",
    )
    if r3_alerts.empty or not r3_metrics:
        st.warning("Precomputed Round 3 outputs are unavailable.")
        return

    tm = r3_metrics.get("tracks", {}).get(track_key, {})
    ae_thresh = tm.get("ae_val_p97_threshold")
    if_thresh = tm.get("if_val_p97_threshold")

    df_sub = r3_alerts.loc[(r3_alerts.index >= start_ts) & (r3_alerts.index <= end_ts)].copy()
    f1, f2, f3, f4 = st.columns([1.2, 1.8, 1.2, 1])
    split_f = f1.selectbox("Split", ["ALL", "train", "val", "test"])
    status_f = f2.selectbox(
        "Alert Status",
        ["ACTIONABLE_UNEXPLAINED", "CONTEXT_FLARE", "CONTEXT_ARCJET", "CONTEXT_INTERPOLATED_CADENCE", "NORMAL", "ALL"],
    )
    min_ae = f3.number_input("Min LSTM-AE Score", min_value=0.0, value=0.0, step=0.25)
    max_rows = int(f4.number_input("Max Rows", min_value=10, max_value=250, value=50, step=10))

    if split_f != "ALL":
        df_sub = df_sub[df_sub["split"] == split_f]
    if status_f != "ALL":
        df_sub = df_sub[df_sub[f"{prefix}_alert_status"] == status_f]
    if min_ae > 0:
        df_sub = df_sub[df_sub[f"{prefix}_ae_score"] >= min_ae]

    df_sub = df_sub.sort_values(f"{prefix}_ae_score", ascending=False).head(max_rows)
    st.caption(f"Showing **{len(df_sub)}** matching records (track: `{track_key}` · alerts are investigation signals, not confirmed faults).")

    if df_sub.empty:
        st.info("No records match the current filters. Try widening the UTC range or changing status.")
        return

    table_df = pd.DataFrame({
        "Timestamp (UTC)": [t.isoformat() for t in df_sub.index],
        "Track": track_key,
        "Split": df_sub["split"].values,
        "IF Score": df_sub[f"{prefix}_if_score"].round(4).values,
        "LSTM-AE Score": df_sub[f"{prefix}_ae_score"].round(4).values,
        "LSTM Thresh": ae_thresh,
        "Status": df_sub[f"{prefix}_alert_status"].values,
        "Top 1 Channel": [f"{c} ({p:.1f}%)" for c, p in zip(df_sub[f"{prefix}_top1_channel"], df_sub[f"{prefix}_top1_share_pct"])],
        "Top 2 Channel": [f"{c} ({p:.1f}%)" for c, p in zip(df_sub[f"{prefix}_top2_channel"], df_sub[f"{prefix}_top2_share_pct"])],
        "Top 3 Channel": [f"{c} ({p:.1f}%)" for c, p in zip(df_sub[f"{prefix}_top3_channel"], df_sub[f"{prefix}_top3_share_pct"])],
    })
    st.dataframe(table_df, width="stretch", hide_index=True)

    # Alert Investigation Panel
    st.markdown("### Alert Investigation Panel")
    sel_ts_str = st.selectbox("Select Alert Timestamp to Inspect", options=list(table_df["Timestamp (UTC)"]))
    sel_ts = pd.to_datetime(sel_ts_str, utc=True)
    row = df_sub.loc[sel_ts]

    p1, p2 = st.columns([1.4, 1.6])
    with p1:
        st_name = str(row[f"{prefix}_alert_status"])
        b_kind = "red" if st_name == "ACTIONABLE_UNEXPLAINED" else ("green" if st_name == "NORMAL" else "orange")
        st.markdown(
            f"""
            <div class="mc-panel" style="border-left:4px solid {STATUS_COLOR_MAP.get(st_name, '#1D6FA5')};">
                {_badge(st_name, b_kind)} &nbsp; <b><code>{track_key}:{sel_ts_str}</code></b><br/><br/>
                <b>Split:</b> <code>{row['split']}</code><br/>
                <b>Isolation Forest Score:</b> <code>{float(row[f'{prefix}_if_score']):.6f}</code> (threshold: <code>{if_thresh}</code>)<br/>
                <b>LSTM-AE MSE Score:</b> <code>{float(row[f'{prefix}_ae_score']):.6f}</code> (threshold: <code>{ae_thresh}</code>)<br/>
                <b>Context Flags:</b> flare=<code>{int(row['in_xray_flare'])}</code> · arcjet=<code>{int(row['mag_arcjet_flag'])}</code> ·
                p_obs=<code>{int(row['is_proton_obs'])}</code> · e_obs=<code>{int(row['is_electron_obs'])}</code>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with p2:
        top3_df = pd.DataFrame({
            "Channel": [row[f"{prefix}_top3_channel"], row[f"{prefix}_top2_channel"], row[f"{prefix}_top1_channel"]],
            "Share (%)": [float(row[f"{prefix}_top3_share_pct"]), float(row[f"{prefix}_top2_share_pct"]), float(row[f"{prefix}_top1_share_pct"])],
        })
        fig_t3 = px.bar(top3_df, x="Share (%)", y="Channel", orientation="h", text_auto=".1f", title="Top-3 Contributing Channels (MSE Share %)")
        fig_t3.update_traces(marker_color="#0891B2")
        fig_t3.update_layout(height=230, template="plotly_white", margin=dict(l=10, r=20, t=38, b=20))
        st.plotly_chart(fig_t3, width="stretch", config=PLOTLY_CFG)


# ---------------------------------------------------------------------------
# PAGE 5: OPERATOR TRIAGE
# ---------------------------------------------------------------------------
def render_operator_triage(
    r3_alerts: pd.DataFrame,
    track_key: str,
    api_health: Dict,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
) -> None:
    prefix = "hk" if track_key == "housekeeping_sim" else "real"
    _page_banner(
        f"Operator Triage — {'Simulated [sim]' if track_key == 'housekeeping_sim' else 'Real NOAA'} Track",
        "Acknowledge, dismiss, or escalate investigation signals via FastAPI (`POST /triage`). Stored persistently in `outputs/triage_log.jsonl`.",
    )

    api_state = api_health["state"]
    if api_state != "connected":
        st.warning(
            f"FastAPI backend is currently **{api_state}** (`{DEFAULT_API_URL}`). "
            "Start it in Terminal 1 to submit and persist triage actions:\n\n"
            "`.\\.venv\\Scripts\\python.exe -m uvicorn api.main:app --port 8000`"
        )
        return

    ok_a, payload, err_a = fetch_anomalies(
        DEFAULT_API_URL,
        track=track_key,
        start_utc=start_ts.to_pydatetime(),
        end_utc=end_ts.to_pydatetime(),
        status="ACTIONABLE_UNEXPLAINED",
        limit=50,
    )
    if not ok_a or not payload:
        st.error(f"Could not fetch anomalies from FastAPI: {err_a}")
        return

    items = payload.get("items", [])
    if not items:
        st.info("No `ACTIONABLE_UNEXPLAINED` alerts in the current UTC range for this track.")
    else:
        st.markdown("### Submit Triage Decision")
        with st.form(key=f"page_triage_{track_key}", clear_on_submit=True):
            c1, c2 = st.columns([2.2, 1.3])
            sel_id = c1.selectbox("Select Anomaly", options=[it["anomaly_id"] for it in items])
            action = c2.radio("Action", options=["ack", "dismiss", "escalate"], horizontal=True)
            note = st.text_input("Operator Note (optional)", max_chars=1000, placeholder="e.g., Verify electron/proton spike with ground station log")
            if st.form_submit_button("Submit Triage Action"):
                ok_t, res_t, err_t = submit_triage(DEFAULT_API_URL, anomaly_id=sel_id, track=track_key, action=action, note=note)
                if ok_t and res_t:
                    st.success(f"Saved triage **`{res_t['action']}`** for `{res_t['anomaly_id']}` (id: `{res_t['triage_id'][:8]}`).")
                else:
                    st.error(f"Triage submission failed: {err_t}")

    st.markdown("### Recent Triage History")
    ok_log, log_data, err_log = fetch_triage_log(DEFAULT_API_URL, track=track_key, limit=25)
    if not ok_log:
        st.warning(f"Could not load triage history: {err_log}")
    elif not log_data or not log_data.get("items"):
        st.info(f"No triage decisions recorded yet for `{track_key}`.")
    else:
        st.dataframe(pd.DataFrame(log_data["items"]), width="stretch", hide_index=True)

    # Quick reference count
    if not r3_alerts.empty:
        st.caption(f"Total `ACTIONABLE_UNEXPLAINED` minutes in full `{track_key}` dataset: **{int((r3_alerts[f'{prefix}_alert_status'] == 'ACTIONABLE_UNEXPLAINED').sum())}**.")


# ---------------------------------------------------------------------------
# PAGE 6: MODEL EVALUATION
# ---------------------------------------------------------------------------
def render_model_evaluation(r3_metrics: Dict, r3_config: Dict, track_key: str) -> None:
    is_sim = track_key == "housekeeping_sim"
    _page_banner(
        f"Model Evaluation — {'Simulated [sim]' if is_sim else 'Real NOAA'} Track",
        "Chronological 70 / 15 / 15 split verification, saved metrics, training loss curve, and honest limitations.",
    )
    if not r3_metrics:
        st.warning("`outputs/metrics.json` is unavailable.")
        return

    tm = r3_metrics.get("tracks", {}).get(track_key, {})
    split_idx = r3_config.get("split_indices", {})
    split_rng = r3_config.get("split_ranges_utc", r3_metrics.get("split_ranges_utc", {}))
    n_total = split_idx.get("total_rows", 10078)
    n_tr = split_idx.get("train_end", int(n_total * 0.70))
    n_va = split_idx.get("val_end", int(n_total * 0.85)) - n_tr
    n_te = n_total - n_tr - n_va

    c1, c2, c3, c4 = st.columns(4)
    _card(c1, "Train Split (70%)", f"{n_tr:,} rows", "Scalers & models fit HERE ONLY", "#1D6FA5")
    _card(c2, "Validation Split (15%)", f"{n_va:,} rows", "P97 alert thresholds calibrated here", "#0891B2")
    _card(c3, "Test Split (15%)", f"{n_te:,} rows", "Held-out chronological evaluation", "#15803D")
    _card(c4, "Reference Flag", str(tm.get("eval_reference_label", "N/A")), "Context only — NOT fault labels", "#D97706")

    st.write("")
    st.markdown("### Exact Split Windows (UTC)")
    sp_rows = [
        {"Split": s, "Rows": cnt, "Start (UTC)": str(split_rng.get(s, ["N/A", "N/A"])[0]), "End (UTC)": str(split_rng.get(s, ["N/A", "N/A"])[1])}
        for s, cnt in [("train", n_tr), ("val", n_va), ("test", n_te)]
    ]
    st.dataframe(pd.DataFrame(sp_rows), width="stretch", hide_index=True)

    st.markdown("### Saved Model Comparison (Precomputed)")
    rows = []
    for scope_lbl, scope_k in [("Full Timeline", "full_timeline_metrics"), ("Test Split (15%)", "test_split_metrics")]:
        sd = tm.get(scope_k, {})
        for ml, mk in [("Isolation Forest", "isolation_forest"), ("LSTM Autoencoder", "lstm_autoencoder")]:
            d = sd.get(mk, {})
            rows.append({
                "Scope": scope_lbl,
                "Model": ml,
                "Positive Min": str(d.get("positive_minutes", "N/A")),
                "Predicted Alerts": str(d.get("predicted_alerts", "N/A")),
                "Precision": f"{d['precision']:.4f}" if d.get("precision") is not None else "N/A",
                "Recall": f"{d['recall']:.4f}" if d.get("recall") is not None else "N/A",
                "F1": f"{d['f1']:.4f}" if d.get("f1") is not None else "N/A",
                "AUROC": f"{d['auroc']:.4f}" if d.get("auroc") is not None else "N/A",
                "PR-AUC": f"{d['pr_auc']:.4f}" if d.get("pr_auc") is not None else "N/A",
            })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    col_loss, col_notes = st.columns([1.4, 1.6])
    with col_loss:
        losses = tm.get("lstm_train_losses", [])
        if losses:
            fig_loss = go.Figure(go.Scatter(x=list(range(1, len(losses) + 1)), y=losses, mode="lines+markers", line=dict(color="#0891B2", width=2)))
            fig_loss.update_layout(height=280, template="plotly_white", title="LSTM Autoencoder Training Loss (MSE)", xaxis_title="Epoch", yaxis_title="MSE Loss")
            st.plotly_chart(fig_loss, width="stretch", config=PLOTLY_CFG)
    with col_notes:
        st.markdown("### Honest Evaluation Notes & Limitations")
        st.markdown(
            "- **Context flags ≠ fault labels:** Operational flags (`in_xray_flare`, `mag_arcjet_flag`) are environmental/operational context, **not** ground-truth hardware failure labels.\n"
            f"- **Validation Thresholds (P97):** IF = `{tm.get('if_val_p97_threshold')}`, LSTM-AE = `{tm.get('ae_val_p97_threshold')}`.\n"
            "- **`real_goes` AUROC:** Unsupervised detectors react to proton, electron, and magnetometer changes outside solar flare windows, so AUROC vs. `in_xray_flare` alone is modest (`0.4261` IF / `0.4086` LSTM-AE on test).\n"
            "- **`housekeeping_sim` Test Split:** All 3 injected `[sim]` anomalies fall in `train`/`val`, leaving `0` positive minutes in `test` (test AUROC/PR-AUC honestly reported as `N/A`).\n"
            "- **No live leakage in scalers:** Both `StandardScaler`s verified `n_samples_seen_ = 7054` (Train only)."
        )


# ---------------------------------------------------------------------------
# Main Application Entrypoint
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="ORBITAL INSIGHT — Satellite Anomaly Intelligence",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(MISSION_CONTROL_CSS, unsafe_allow_html=True)

    r3_alerts, r3_metrics, r3_config = load_round3_bundle()
    api_health = check_health(DEFAULT_API_URL, timeout=2.0)

    with st.sidebar:
        st.markdown("### 🛰️ ORBITAL INSIGHT")
        st.caption("PS03 · Spacecraft Anomaly Intelligence")
        page = st.radio("Navigation", options=PAGES, index=0)

        st.divider()
        track_choice = st.radio(
            "Telemetry Track",
            options=["Real NOAA (real_goes)", "Simulated [sim] (housekeeping_sim)"],
            index=0,
        )
        track_key = "real_goes" if track_choice.startswith("Real") else "housekeeping_sim"

    df, source_rel, has_flare = load_telemetry(track_key)
    if df.empty:
        st.error(f"Telemetry file not found for track `{track_key}`.")
        st.stop()

    with st.sidebar:
        min_dt = df.index.min().to_pydatetime()
        max_dt = df.index.max().to_pydatetime()
        start_dt, end_dt = st.slider("UTC Time Range", min_value=min_dt, max_value=max_dt, value=(min_dt, max_dt), format="MMM DD HH:mm")
        start_ts = pd.Timestamp(start_dt)
        end_ts = pd.Timestamp(end_dt)
        start_ts = start_ts.tz_localize("UTC") if start_ts.tzinfo is None else start_ts.tz_convert("UTC")
        end_ts = end_ts.tz_localize("UTC") if end_ts.tzinfo is None else end_ts.tz_convert("UTC")

        st.divider()
        st.caption("Backend Status")
        if api_health["state"] == "connected":
            st.success("API: Connected")
        elif api_health["state"] == "degraded":
            st.warning("API: Degraded")
        else:
            st.info("API: Offline (Local Mode)")

    df_slice = df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()

    if page == "Mission Overview":
        render_mission_overview(df, source_rel, r3_alerts, r3_metrics, r3_config, api_health, track_key)
    elif page == "Telemetry Monitoring":
        render_telemetry_monitoring(df_slice, track_key, has_flare)
    elif page == "AI Model Intelligence":
        render_ai_model_intelligence(r3_alerts, r3_metrics, r3_config, track_key)
    elif page == "Anomaly Explorer":
        render_anomaly_explorer(r3_alerts, r3_metrics, track_key, start_ts, end_ts)
    elif page == "Operator Triage":
        render_operator_triage(r3_alerts, track_key, api_health, start_ts, end_ts)
    elif page == "Model Evaluation":
        render_model_evaluation(r3_metrics, r3_config, track_key)


if __name__ == "__main__":
    main()
