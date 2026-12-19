"""
PS03 — Spacecraft Anomaly Intelligence | Round 2 Interactive Dashboard
======================================================================
Streamlit + Plotly telemetry monitoring dashboard built on Round 1's
cleaned live NOAA SWPC GOES-18 & GOES-19 telemetry (2026-12-12 to 2026-12-19 UTC).

Does NOT touch, train, or depend on any Round 3 ML model.

Run:
    streamlit run app/dashboard.py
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

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

CANDIDATE_DATA_PATHS: List[Path] = [
    BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv",
    BASE_DIR / "data" / "processed" / "goes_telemetry_cleaned.csv",
    BASE_DIR / "goes_telemetry_cleaned.csv",
    BASE_DIR / "data" / "processed" / "telemetry_clean.parquet",
    BASE_DIR / "telemetry_clean.parquet",
]

DATASET_OPTIONS: Dict[str, List[Path]] = {
    "Real GOES-18/19 Only (NOAA SWPC)": [
        BASE_DIR / "data" / "processed" / "goes_telemetry_cleaned.csv",
        BASE_DIR / "goes_telemetry_cleaned.csv",
        BASE_DIR / "data" / "processed" / "telemetry_clean.parquet",
        BASE_DIR / "telemetry_clean.parquet",
    ],
    "Combined: Real GOES + Simulated Housekeeping": [
        BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv",
    ],
}

FLARE_JSON_PATHS: List[Path] = [
    BASE_DIR / "data" / "raw" / "xray_flares_7d.json",
    BASE_DIR / "xray_flares_7d.json",
]

PREP_REPORT_PATHS: List[Path] = [
    BASE_DIR / "data" / "processed" / "preprocessing_report.json",
    BASE_DIR / "preprocessing_report.json",
]

DEFAULT_CHANNELS = [
    "mag_total_nT",
    "mag_hp_nT",
    "xray_flux_0_1_0_8nm",
    "proton_flux_ge10_mev",
    "electron_flux_ge2_mev",
]

META_OR_FLAG_COLS = {
    "time_tag",
    "timestamp",
    "mag_satellite",
    "xray_satellite",
    "proton_satellite",
    "electron_satellite",
    "mag_arcjet_flag",
    "xray_electron_contam",
    "is_mag_missing_raw",
    "is_xray_missing_raw",
    "is_proton_obs",
    "is_electron_obs",
    "in_xray_flare",
    "flare_max_class",
    "is_eclipse",
    "hk_anomaly_flag",
}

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

LOG_FRIENDLY_PREFIXES = ("xray_flux_", "xray_obs_flux_", "proton_flux_", "electron_flux_")


# ---------------------------------------------------------------------------
# Data Loading Helpers
# ---------------------------------------------------------------------------
def _first_existing(paths: List[Path]) -> Optional[Path]:
    for p in paths:
        if p.exists() and p.is_file():
            return p
    return None


@st.cache_data(show_spinner="Loading cleaned satellite telemetry...")
def load_telemetry(dataset_label: str = "Real GOES-18/19 Only (NOAA SWPC)") -> Tuple[pd.DataFrame, str, bool]:
    """
    Load cleaned telemetry from CSV (primary) or Parquet (fallback),
    parse UTC timestamps safely, and attach flare windows if available.

    Returns:
        (df_indexed_utc, source_path_str, flares_available_bool)
    """
    paths = DATASET_OPTIONS.get(dataset_label, CANDIDATE_DATA_PATHS)
    data_path = _first_existing(paths) or _first_existing(CANDIDATE_DATA_PATHS)
    if data_path is None:
        return pd.DataFrame(), "NOT FOUND", False

    if data_path.suffix.lower() == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)

    # Identify timestamp column or index
    ts_col = None
    for candidate in ("time_tag", "timestamp", "time", "datetime"):
        if candidate in df.columns:
            ts_col = candidate
            break

    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
        df = df.dropna(subset=[ts_col]).sort_values(ts_col)
        df = df.drop_duplicates(subset=[ts_col], keep="first").set_index(ts_col)
        df.index.name = "time_tag"
    elif isinstance(df.index, pd.DatetimeIndex):
        if df.index.tz is None:
            df.index = df.index.tz_localize("UTC")
        else:
            df.index = df.index.tz_convert("UTC")
        df = df.sort_index()
        df.index.name = "time_tag"
    else:
        # Attempt parsing index as UTC timestamps
        parsed_idx = pd.to_datetime(df.index, utc=True, errors="coerce")
        valid_mask = parsed_idx.notna()
        df = df.loc[valid_mask].copy()
        df.index = parsed_idx[valid_mask]
        df = df.sort_index()
        df.index.name = "time_tag"

    # Attach solar flare window flag from raw JSON if column not already present
    flares_available = "in_xray_flare" in df.columns
    if not flares_available:
        flare_path = _first_existing(FLARE_JSON_PATHS)
        if flare_path is not None:
            try:
                flares = json.loads(flare_path.read_text(encoding="utf-8"))
                if isinstance(flares, list) and len(flares) > 0:
                    flare_flag = pd.Series(0, index=df.index, dtype=int)
                    for fl in flares:
                        b = pd.to_datetime(fl.get("begin_time"), utc=True, errors="coerce")
                        e = pd.to_datetime(fl.get("end_time"), utc=True, errors="coerce")
                        if pd.notna(b) and pd.notna(e):
                            flare_flag.loc[(df.index >= b) & (df.index <= e)] = 1
                    df["in_xray_flare"] = flare_flag
                    flares_available = True
            except Exception:
                flares_available = False

    return df, str(data_path.relative_to(BASE_DIR)).replace("\\", "/"), flares_available


@st.cache_data
def load_prep_report() -> Dict:
    p = _first_existing(PREP_REPORT_PATHS)
    if p is None:
        return {}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {}


def get_contiguous_intervals(
    index: pd.DatetimeIndex, flag_series: pd.Series, max_intervals: int = 120
) -> List[Tuple[pd.Timestamp, pd.Timestamp]]:
    """Run-length encode binary flag == 1 into (start, end) intervals for fast Plotly vrects."""
    if flag_series.empty:
        return []
    vals = (pd.to_numeric(flag_series, errors="coerce").fillna(0) >= 1).to_numpy()
    if not vals.any():
        return []

    padded = np.concatenate(([False], vals, [False]))
    starts = np.where(~padded[:-1] & padded[1:])[0]
    ends = np.where(padded[:-1] & ~padded[1:])[0] - 1

    intervals = [(index[s], index[e]) for s, e in zip(starts, ends)]
    # Guard against excessive vrect DOM elements on very fragmented flags
    if len(intervals) > max_intervals:
        intervals = intervals[:max_intervals]
    return intervals


def format_channel(col: str) -> str:
    return CHANNEL_LABELS.get(col, col)


def compute_rolling_zscore_proxy(df_slice: pd.DataFrame, channels: List[str], window: int = 60) -> pd.DataFrame:
    """
    Exploratory Round 2 channel-contribution proxy using absolute rolling z-score.
    Explicitly NOT a Round 3 ML attribution score.
    """
    scores: Dict[str, float] = {}
    for ch in channels:
        s = pd.to_numeric(df_slice[ch], errors="coerce")
        if s.notna().sum() < 5:
            continue
        if ch.startswith(LOG_FRIENDLY_PREFIXES) and (s.dropna() > 0).all():
            s = np.log10(np.clip(s, 1e-12, None))
        rmean = s.rolling(window=window, min_periods=1).mean()
        rstd = s.rolling(window=window, min_periods=1).std().replace(0, np.nan)
        z = ((s - rmean) / rstd).abs().dropna()
        scores[ch] = float(z.quantile(0.95)) if not z.empty else 0.0

    if not scores:
        return pd.DataFrame(columns=["channel", "label", "proxy_score", "share_pct"])

    out = pd.DataFrame(
        [{"channel": k, "label": format_channel(k), "proxy_score": v} for k, v in scores.items()]
    ).sort_values("proxy_score", ascending=True)
    total = out["proxy_score"].sum()
    out["share_pct"] = (out["proxy_score"] / total * 100.0) if total > 0 else 0.0
    return out


# ---------------------------------------------------------------------------
# UI Layout
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="PS03 | Spacecraft Anomaly Intelligence",
        page_icon="🛰️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .insight-card {
            background: rgba(28, 42, 68, 0.08);
            border-left: 4px solid #1d6fa5;
            border-radius: 6px;
            padding: 12px 14px;
            height: 100%;
        }
        .insight-title {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #4a6278;
            margin-bottom: 4px;
            font-weight: 700;
        }
        .insight-value {
            font-size: 1.15rem;
            font-weight: 700;
            margin-bottom: 4px;
        }
        .insight-sub {
            font-size: 0.8rem;
            color: #526576;
            line-height: 1.3;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.title("🛰️ PS03 — Spacecraft Anomaly Intelligence")
    st.caption(
        "Round 2 Exploratory Telemetry Monitoring Dashboard | Live NOAA SWPC **GOES-18** & **GOES-19** "
        "data (2026-12-12 09:01 UTC → 2026-12-19 08:58 UTC) | Round 3 ML models not loaded."
    )

    available_datasets = [k for k, ps in DATASET_OPTIONS.items() if _first_existing(ps) is not None]
    if not available_datasets:
        available_datasets = list(DATASET_OPTIONS.keys())
    default_ds_idx = 0
    with st.sidebar:
        dataset_choice = st.selectbox(
            "Dataset View",
            options=available_datasets,
            index=default_ds_idx,
            help="Switch between pure live NOAA GOES telemetry and the combined view with simulated internal housekeeping channels.",
        )

    df, source_path, flares_available = load_telemetry(dataset_choice)
    prep_report = load_prep_report()

    if df.empty:
        st.error(
            "Could not locate cleaned telemetry data. Expected one of: "
            "`data/processed/goes_telemetry_cleaned.csv` or `data/processed/telemetry_clean.parquet`."
        )
        st.stop()

    # Detect numeric telemetry channels & drop all-NaN columns cleanly
    candidate_numeric = [
        c for c in df.columns if c not in META_OR_FLAG_COLS and pd.api.types.is_numeric_dtype(df[c])
    ]
    all_nan_cols = [c for c in candidate_numeric if df[c].notna().sum() == 0]
    telemetry_cols = [c for c in candidate_numeric if c not in all_nan_cols]

    if not telemetry_cols:
        st.error("No non-empty numeric telemetry channels were found in the loaded dataset.")
        st.stop()

    # Check optional flag columns
    has_arcjet = "mag_arcjet_flag" in df.columns and df["mag_arcjet_flag"].notna().any()
    has_econtam = "xray_electron_contam" in df.columns and df["xray_electron_contam"].notna().any()
    has_flare = flares_available and "in_xray_flare" in df.columns and df["in_xray_flare"].notna().any()
    has_proton_obs = "is_proton_obs" in df.columns and df["is_proton_obs"].notna().any()
    has_electron_obs = "is_electron_obs" in df.columns and df["is_electron_obs"].notna().any()

    # -----------------------------------------------------------------------
    # Sidebar Filters
    # -----------------------------------------------------------------------
    with st.sidebar:
        st.header("Telemetry Filters")
        st.caption(f"Source: `{source_path}` ({len(df):,} rows)")

        default_sel = [c for c in DEFAULT_CHANNELS if c in telemetry_cols]
        if not default_sel:
            default_sel = telemetry_cols[: min(4, len(telemetry_cols))]

        selected_channels = st.multiselect(
            "Telemetry Channels",
            options=telemetry_cols,
            default=default_sel,
            format_func=format_channel,
            help="Select one or more numeric spacecraft telemetry channels.",
        )

        # UTC time-range slider
        min_ts = df.index.min().to_pydatetime()
        max_ts = df.index.max().to_pydatetime()
        if min_ts < max_ts:
            start_dt, end_dt = st.slider(
                "UTC Time Range",
                min_value=min_ts,
                max_value=max_ts,
                value=(min_ts, max_ts),
                format="MMM DD HH:mm",
            )
            start_ts = pd.Timestamp(start_dt)
            end_ts = pd.Timestamp(end_dt)
            if start_ts.tzinfo is None:
                start_ts = start_ts.tz_localize("UTC")
            if end_ts.tzinfo is None:
                end_ts = end_ts.tz_localize("UTC")
        else:
            start_ts, end_ts = df.index.min(), df.index.max()

        use_log_flux = st.checkbox(
            "Use log₁₀ y-axis for X-ray / particle fluxes",
            value=True,
            help="Recommended because radiation fluxes span multiple orders of magnitude.",
        )

        st.divider()
        st.subheader("Operational Overlays")
        show_arcjet = st.checkbox(
            "Arcjet thruster flag (`mag_arcjet_flag`)",
            value=has_arcjet,
            disabled=not has_arcjet,
        )
        show_flare = st.checkbox(
            "Solar flare windows (`in_xray_flare`)" if has_flare else "Solar flare windows (exploratory — unavailable)",
            value=has_flare,
            disabled=not has_flare,
        )
        show_econtam = st.checkbox(
            "X-ray electron contamination (`xray_electron_contam`)",
            value=False,
            disabled=not has_econtam,
            help="Active for ~81.7% of the 7-day window; off by default for visual clarity.",
        )
        show_cadence = st.checkbox(
            "Show 5-min downlink markers (`is_proton_obs` / `is_electron_obs`)",
            value=False,
            disabled=not (has_proton_obs or has_electron_obs),
            help="Highlights native 5-minute raw telemetry timestamps vs. 1-minute interpolated points.",
        )

        if all_nan_cols:
            st.divider()
            st.warning(f"Hidden all-NaN columns: {', '.join(all_nan_cols)}")

    # -----------------------------------------------------------------------
    # Pinned Round 1 Insights (exact verified metrics)
    # -----------------------------------------------------------------------
    st.subheader("Pinned Round 1 Insights")
    c1, c2, c3, c4, c5 = st.columns(5)

    cards = [
        (
            "Dataset Coverage",
            "10,078 Rows",
            "2026-12-12 09:01 → 2026-12-19 08:58 UTC · 0 duplicates · 0 malformed timestamps",
            "#1d6fa5",
        ),
        (
            "Magnetometer Integrity",
            "0.000524 nT MAE",
            "Vector-norm |total − √(He²+Hp²+Hn²)| error across GOES-19 (0 rows > 1 nT)",
            "#2a9d8f",
        ),
        (
            "Solar Flare Context",
            "32 Flares / 655 min",
            "6.50% of timeline overlaps NOAA cataloged X-ray flare windows (GOES-18)",
            "#e76f51",
        ),
        (
            "Operational Flags",
            "148 min Arcjet",
            "mag_arcjet_flag = 1 (1.47%) · xray_electron_contam = 1 for 8,233 min (81.69%)",
            "#e63946",
        ),
        (
            "Multi-Rate Cadence",
            "~80% Structural Gaps",
            "Protons/electrons transmit every 5 min; masked via is_proton_obs / is_electron_obs",
            "#6a4c93",
        ),
    ]
    for col, (title, val, sub, color) in zip((c1, c2, c3, c4, c5), cards):
        col.markdown(
            f"""
            <div class="insight-card" style="border-left-color:{color};">
                <div class="insight-title">{title}</div>
                <div class="insight-value">{val}</div>
                <div class="insight-sub">{sub}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    # -----------------------------------------------------------------------
    # Slice & Edge-Case Guards
    # -----------------------------------------------------------------------
    df_slice = df.loc[(df.index >= start_ts) & (df.index <= end_ts)].copy()

    if df_slice.empty:
        st.warning("No telemetry records fall inside the selected UTC time range. Please widen the slider.")
        return

    if not selected_channels:
        st.info("Please select at least one telemetry channel from the sidebar to render the charts.")
        return

    valid_selected = [c for c in selected_channels if df_slice[c].notna().any()]
    dropped_in_slice = [c for c in selected_channels if c not in valid_selected]
    if dropped_in_slice:
        st.warning(f"Skipping channel(s) with all missing values in the selected window: {', '.join(dropped_in_slice)}")

    if not valid_selected:
        st.warning("All selected telemetry channels are empty/NaN inside this time range.")
        return

    # -----------------------------------------------------------------------
    # Main Time-Series Chart
    # -----------------------------------------------------------------------
    st.subheader("1. Multi-Channel Telemetry Time Series")
    if not has_flare:
        st.info("Flare catalog overlay is unavailable in this workspace (exploratory mode).")

    n_rows = len(valid_selected)
    fig_ts = make_subplots(
        rows=n_rows,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=max(0.03, min(0.08, 0.28 / max(n_rows, 1))),
        subplot_titles=[format_channel(c) for c in valid_selected],
    )

    palette = px.colors.qualitative.Safe + px.colors.qualitative.Plotly

    # Smart downsampling for ultra-fast rendering on wide 7-day views
    max_pts = 2500
    if len(df_slice) > max_pts:
        step = max(1, len(df_slice) // max_pts)
        df_plot = df_slice.iloc[::step]
    else:
        df_plot = df_slice

    for i, ch in enumerate(valid_selected, start=1):
        color = palette[(i - 1) % len(palette)]
        y_vals = pd.to_numeric(df_plot[ch], errors="coerce")
        fig_ts.add_trace(
            go.Scatter(
                x=df_plot.index,
                y=y_vals,
                mode="lines",
                name=format_channel(ch),
                line=dict(color=color, width=1.4),
                hovertemplate="%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.4g}<extra></extra>",
            ),
            row=i,
            col=1,
        )

        # Optional 5-min downlink cadence markers
        if show_cadence:
            obs_col = None
            if ch.startswith("proton_flux_") and has_proton_obs:
                obs_col = "is_proton_obs"
            elif ch.startswith("electron_flux_") and has_electron_obs:
                obs_col = "is_electron_obs"
            if obs_col is not None:
                obs_mask = pd.to_numeric(df_slice[obs_col], errors="coerce").fillna(0) >= 1
                obs_df = df_slice.loc[obs_mask]
                # Downsample marker display if huge slice so plot stays snappy
                if len(obs_df) > 400:
                    obs_df = obs_df.iloc[:: max(1, len(obs_df) // 400)]
                fig_ts.add_trace(
                    go.Scatter(
                        x=obs_df.index,
                        y=pd.to_numeric(obs_df[ch], errors="coerce"),
                        mode="markers",
                        name=f"{ch} native obs",
                        marker=dict(size=4.5, color="#111111", symbol="circle-open"),
                        showlegend=False,
                        hovertemplate="Native 5-min obs<br>%{x|%Y-%m-%d %H:%M UTC}<br>%{y:.4g}<extra></extra>",
                    ),
                    row=i,
                    col=1,
                )

        if use_log_flux and ch.startswith(LOG_FRIENDLY_PREFIXES) and (y_vals.dropna() > 0).all():
            fig_ts.update_yaxes(type="log", row=i, col=1)

    # Shaded operational overlay bands built in ONE fast batch (avoids slow add_vrect loop)
    overlay_legend_items: List[str] = []
    shapes: List[Dict] = []

    def _add_band_shapes(intervals: List[Tuple[pd.Timestamp, pd.Timestamp]], fillcolor: str) -> None:
        for s_ts, e_ts in intervals:
            for row_idx in range(1, n_rows + 1):
                xref = "x" if row_idx == 1 else f"x{row_idx}"
                yref = "y domain" if row_idx == 1 else f"y{row_idx} domain"
                shapes.append(
                    dict(
                        type="rect",
                        xref=xref,
                        yref=yref,
                        x0=s_ts,
                        x1=e_ts,
                        y0=0,
                        y1=1,
                        fillcolor=fillcolor,
                        line=dict(width=0),
                        layer="below",
                    )
                )

    if show_econtam and has_econtam:
        _add_band_shapes(
            get_contiguous_intervals(df_slice.index, df_slice["xray_electron_contam"], max_intervals=60),
            "rgba(148, 163, 184, 0.16)",
        )
        overlay_legend_items.append("Slate shading = `xray_electron_contam = 1`")

    if show_flare and has_flare:
        _add_band_shapes(
            get_contiguous_intervals(df_slice.index, df_slice["in_xray_flare"], max_intervals=60),
            "rgba(244, 162, 97, 0.30)",
        )
        overlay_legend_items.append("Amber shading = NOAA X-ray flare window")

    if show_arcjet and has_arcjet:
        _add_band_shapes(
            get_contiguous_intervals(df_slice.index, df_slice["mag_arcjet_flag"], max_intervals=60),
            "rgba(230, 57, 70, 0.35)",
        )
        overlay_legend_items.append("Red shading = `mag_arcjet_flag = 1`")

    fig_ts.update_layout(
        shapes=shapes,
        height=max(340, 220 * n_rows),
        margin=dict(l=55, r=25, t=40, b=40),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.35)",
    )
    fig_ts.update_xaxes(title_text="UTC Timestamp", row=n_rows, col=1)
    st.plotly_chart(fig_ts, width="stretch", config={"displayModeBar": True})

    if overlay_legend_items:
        st.caption("Overlays active: " + "  |  ".join(overlay_legend_items))

    # -----------------------------------------------------------------------
    # Normal vs. Abnormal Distribution Comparison
    # -----------------------------------------------------------------------
    st.subheader("2. Baseline vs. Flagged Window Comparison")
    st.info(
        "**Important Context:** Operational flags (`mag_arcjet_flag`, `xray_electron_contam`) and "
        "cataloged flare windows are **environmental/operational context labels** — NOT ground-truth "
        "spacecraft fault labels."
    )

    context_options: Dict[str, str] = {}
    if has_flare:
        context_options["NOAA Solar Flare Window (in_xray_flare)"] = "in_xray_flare"
    if has_arcjet:
        context_options["Arcjet Thruster Firing (mag_arcjet_flag)"] = "mag_arcjet_flag"
    if has_econtam:
        context_options["X-Ray Electron Contamination (xray_electron_contam)"] = "xray_electron_contam"

    if not context_options:
        st.warning("No operational flag or flare columns are available for baseline vs. flagged comparison.")
    else:
        col_ctrl1, col_ctrl2, col_ctrl3 = st.columns([2, 2, 1])
        with col_ctrl1:
            cmp_channel = st.selectbox(
                "Channel to Compare",
                options=valid_selected,
                format_func=format_channel,
            )
        with col_ctrl2:
            ctx_label = st.selectbox("Context Flag / Window", options=list(context_options.keys()))
            ctx_col = context_options[ctx_label]
        with col_ctrl3:
            plot_kind = st.radio("Chart Style", ["Box", "Violin"], horizontal=True)

        cmp_df = pd.DataFrame(
            {
                "value": pd.to_numeric(df_slice[cmp_channel], errors="coerce"),
                "flag": pd.to_numeric(df_slice[ctx_col], errors="coerce").fillna(0) >= 1,
            }
        ).dropna(subset=["value"])
        cmp_df["Group"] = np.where(cmp_df["flag"], "Flagged / Context Active", "Baseline (Unflagged)")

        n_flagged = int(cmp_df["flag"].sum())
        n_base = int((~cmp_df["flag"]).sum())

        if cmp_df.empty or n_flagged == 0 or n_base == 0:
            st.warning(
                f"Both Baseline and Flagged groups need data in the selected window for `{ctx_col}` "
                f"(found Baseline={n_base:,}, Flagged={n_flagged:,}). Widen the UTC range or choose another flag."
            )
        else:
            apply_log_cmp = use_log_flux and cmp_channel.startswith(LOG_FRIENDLY_PREFIXES) and (cmp_df["value"] > 0).all()
            if plot_kind == "Violin":
                fig_cmp = px.violin(
                    cmp_df,
                    x="Group",
                    y="value",
                    color="Group",
                    box=True,
                    points=False,
                    color_discrete_map={
                        "Baseline (Unflagged)": "#2a9d8f",
                        "Flagged / Context Active": "#e76f51",
                    },
                    log_y=apply_log_cmp,
                    title=f"{format_channel(cmp_channel)} — Baseline vs. {ctx_label}",
                )
            else:
                fig_cmp = px.box(
                    cmp_df,
                    x="Group",
                    y="value",
                    color="Group",
                    points=False,
                    color_discrete_map={
                        "Baseline (Unflagged)": "#2a9d8f",
                        "Flagged / Context Active": "#e76f51",
                    },
                    log_y=apply_log_cmp,
                    title=f"{format_channel(cmp_channel)} — Baseline vs. {ctx_label}",
                )

            fig_cmp.update_layout(
                height=390,
                template="plotly_white",
                showlegend=False,
                yaxis_title=format_channel(cmp_channel),
                xaxis_title="",
            )

            col_plot, col_stats = st.columns([3, 2])
            with col_plot:
                st.plotly_chart(fig_cmp, width="stretch")
            with col_stats:
                summary_tbl = (
                    cmp_df.groupby("Group")["value"]
                    .agg(
                        Count="count",
                        Mean="mean",
                        Median="median",
                        Std="std",
                        P95=lambda s: s.quantile(0.95),
                        Max="max",
                    )
                    .reset_index()
                )
                st.markdown("**Distribution Summary (Exploratory)**")
                st.dataframe(summary_tbl, width="stretch", hide_index=True)

    # -----------------------------------------------------------------------
    # Alert / Flag Timeline & Channel Contribution Placeholder
    # -----------------------------------------------------------------------
    st.subheader("3. Operational Flag Timeline & Channel-Contribution Placeholder")

    col_left, col_right = st.columns([3, 2])

    with col_left:
        flag_cols = [c for c in ("mag_arcjet_flag", "in_xray_flare", "xray_electron_contam") if c in df_slice.columns]
        if not flag_cols:
            st.warning("No operational flag columns found to build the hourly count timeline.")
        else:
            hourly = df_slice[flag_cols].apply(pd.to_numeric, errors="coerce").fillna(0).resample("1h").sum()
            fig_alerts = go.Figure()
            color_map = {
                "mag_arcjet_flag": "#e63946",
                "in_xray_flare": "#f4a261",
                "xray_electron_contam": "#64748b",
            }
            label_map = {
                "mag_arcjet_flag": "Arcjet Flag (min/hr)",
                "in_xray_flare": "Flare Window (min/hr)",
                "xray_electron_contam": "Electron Contam (min/hr)",
            }
            for fc in flag_cols:
                fig_alerts.add_trace(
                    go.Bar(
                        x=hourly.index,
                        y=hourly[fc],
                        name=label_map.get(fc, fc),
                        marker_color=color_map.get(fc, "#1d6fa5"),
                    )
                )
            fig_alerts.update_layout(
                barmode="stack",
                height=360,
                template="plotly_white",
                title="Hourly Operational Flag & Flare Minute Counts",
                xaxis_title="UTC Hour",
                yaxis_title="Minutes Flagged per Hour",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                margin=dict(l=45, r=15, t=55, b=40),
            )
            st.plotly_chart(fig_alerts, width="stretch")

    with col_right:
        contrib_df = compute_rolling_zscore_proxy(df_slice, valid_selected, window=60)
        if contrib_df.empty:
            st.warning("Insufficient valid points to compute exploratory channel contributions.")
        else:
            fig_contrib = go.Figure(
                go.Bar(
                    x=contrib_df["share_pct"],
                    y=contrib_df["label"],
                    orientation="h",
                    marker_color="#457b9d",
                    text=[f"{p:.1f}%" for p in contrib_df["share_pct"]],
                    textposition="outside",
                    hovertemplate="%{y}<br>95th pct |z|: %{customdata:.2f}<br>Proxy share: %{x:.1f}%<extra></extra>",
                    customdata=contrib_df["proxy_score"],
                )
            )
            fig_contrib.update_layout(
                height=360,
                template="plotly_white",
                title="Channel Contribution (Round 3 Placeholder)",
                xaxis_title="Relative Share of 95th-Pct Rolling |z|-Score (%)",
                yaxis_title="",
                xaxis=dict(range=[0, max(100.0, float(contrib_df["share_pct"].max()) * 1.25)]),
                margin=dict(l=20, r=40, t=55, b=40),
            )
            st.plotly_chart(fig_contrib, width="stretch")
            st.caption(
                "Exploratory Round 2 placeholder using 60-min rolling |z|-score (not ML attribution). "
                "Drop-in ready for Round 3 Autoencoder / LSTM per-channel reconstruction errors."
            )

    # -----------------------------------------------------------------------
    # Cross-Channel Correlation Heatmap (Interactive)
    # -----------------------------------------------------------------------
    st.subheader("4. Interactive Cross-Channel Correlation Matrix")
    if len(valid_selected) < 2:
        st.info("Select at least 2 telemetry channels in the sidebar to inspect correlations.")
    else:
        corr_method = st.radio("Correlation Method", ["pearson", "spearman"], horizontal=True)
        corr_data = df_slice[valid_selected].apply(pd.to_numeric, errors="coerce")
        for col_c in list(corr_data.columns):
            if use_log_flux and col_c.startswith(LOG_FRIENDLY_PREFIXES) and (corr_data[col_c].dropna() > 0).all():
                corr_data[col_c] = np.log10(np.clip(corr_data[col_c], 1e-12, None))
        corr_data = corr_data.rename(columns=format_channel)
        corr_mat = corr_data.corr(method=corr_method).round(2)
        fig_corr = px.imshow(
            corr_mat,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            title=f"{corr_method.title()} Correlation Matrix ({len(df_slice):,} min window)",
        )
        fig_corr.update_layout(
            height=max(360, 48 * len(valid_selected) + 120),
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(15,23,42,0.35)",
            margin=dict(l=20, r=20, t=55, b=20),
        )
        st.plotly_chart(fig_corr, width="stretch", config={"displayModeBar": True})

    # -----------------------------------------------------------------------
    # Raw Data Preview & CSV Export
    # -----------------------------------------------------------------------
    with st.expander("Inspect & Download Filtered Telemetry Slice"):
        display_cols = list(
            dict.fromkeys(
                valid_selected
                + [c for c in ("mag_arcjet_flag", "xray_electron_contam", "in_xray_flare", "is_proton_obs", "is_electron_obs") if c in df_slice.columns]
            )
        )
        st.dataframe(df_slice[display_cols].head(200), width="stretch")
        csv_bytes = df_slice[display_cols].to_csv().encode("utf-8")
        st.download_button(
            label="Download Filtered Slice (CSV)",
            data=csv_bytes,
            file_name="filtered_satellite_telemetry.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    main()
