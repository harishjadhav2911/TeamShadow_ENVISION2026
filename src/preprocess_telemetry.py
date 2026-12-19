"""
Satellite Telemetry Cleaning & Feature Engineering Pipeline
===========================================================
Round 1 preprocessing pipeline for NOAA SWPC GOES satellite telemetry.

Steps:
  1. Inspect raw per-instrument CSVs for duplicates, dtypes, and timestamp gaps.
  2. Build a uniform 1-minute UTC timeline covering the full observed span.
  3. Clean invalid records:
       - Non-positive flux values (<= 0) on physical radiation/X-ray channels
         are replaced with NaN (sensors report non-positive/sentinel values
         during dropouts or calibration).
       - Boolean flags (`mag_arcjet_flag`, `xray_electron_contam`) are
         normalized to clean integers (0/1).
       - Magnetometer component consistency verified against `mag_total_nT`.
  4. Handle missing values using a documented, modality-aware strategy:
       - Record binary missingness masks for 1-minute channels before imputation.
       - 1-minute channels (magnetometer, X-ray): time-based linear interpolation
         for gaps <= 15 minutes; remaining edge NaNs filled with nearest valid value.
       - 5-minute channels (protons, electrons): time-based linear interpolation
         across the 1-minute grid (max gap 30 min) so no artificial step artifacts
         are introduced; raw observation indicator (`is_proton_obs`, `is_electron_obs`)
         is preserved.
  5. Engineer time-based, statistical, physical, and anomaly-readiness features:
       - Cyclical UTC time encodings (hour of day, day of week)
       - Log10 transforms for multi-order-of-magnitude flux channels
       - Rolling statistics (mean, std, rolling z-score) over 15m, 60m, and 360m windows
       - First-order rates of change (1-min & 5-min deltas)
       - Lag features (5m, 15m, 60m)
       - Physical ratios: X-ray spectral hardness ratio (short / long band),
         magnetometer Hp/total ratio, proton spectral ratio (>=10 / >=1 MeV)
       - Reference event flag (`in_xray_flare`) from NOAA 7-day flare catalog
         (strictly for EDA validation, NOT used as a feature in unsupervised training).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("preprocess_telemetry")

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")

MAG_COLS = ["mag_he_nT", "mag_hp_nT", "mag_hn_nT", "mag_total_nT"]
XRAY_COLS = [
    "xray_flux_0_05_0_4nm",
    "xray_flux_0_1_0_8nm",
    "xray_obs_flux_0_05_0_4nm",
    "xray_obs_flux_0_1_0_8nm",
]
XRAY_CORR_COLS = ["xray_e_corr_0_05_0_4nm", "xray_e_corr_0_1_0_8nm"]
PROTON_COLS = [
    "proton_flux_ge1_mev",
    "proton_flux_ge5_mev",
    "proton_flux_ge10_mev",
    "proton_flux_ge30_mev",
    "proton_flux_ge50_mev",
    "proton_flux_ge60_mev",
    "proton_flux_ge100_mev",
    "proton_flux_ge500_mev",
]
ELECTRON_COLS = ["electron_flux_ge2_mev"]


def audit_raw_instrument(csv_path: Path, subset_cols: list[str]) -> dict[str, Any]:
    """Audit an individual raw instrument CSV for duplicates and timestamp consistency."""
    if not csv_path.exists():
        return {"exists": False}
    df = pd.read_csv(csv_path)
    df["time_tag"] = pd.to_datetime(df["time_tag"], utc=True, errors="coerce")
    n_rows = int(len(df))
    n_bad_ts = int(df["time_tag"].isna().sum())
    n_exact_dups = int(df.duplicated().sum())
    n_key_dups = int(df.duplicated(subset=subset_cols).sum())
    ts_sorted = df["time_tag"].dropna().sort_values().drop_duplicates()
    diffs = ts_sorted.diff().dropna().dt.total_seconds()
    mode_cadence = float(diffs.mode().iloc[0]) if not diffs.empty else None
    n_gaps = int((diffs > mode_cadence * 1.5).sum()) if mode_cadence else 0
    max_gap_sec = float(diffs.max()) if not diffs.empty else 0.0
    return {
        "exists": True,
        "rows": n_rows,
        "invalid_timestamps": n_bad_ts,
        "exact_duplicate_rows": n_exact_dups,
        "key_duplicate_rows": n_key_dups,
        "unique_timestamps": int(len(ts_sorted)),
        "expected_cadence_sec": mode_cadence,
        "timestamp_gaps": n_gaps,
        "max_gap_sec": max_gap_sec,
        "time_start": str(ts_sorted.min()) if not ts_sorted.empty else None,
        "time_end": str(ts_sorted.max()) if not ts_sorted.empty else None,
    }


def _to_bool_int(series: pd.Series) -> pd.Series:
    mapped = series.map(
        {
            True: 1,
            False: 0,
            "True": 1,
            "False": 0,
            "true": 1,
            "false": 0,
            1: 1,
            0: 0,
            1.0: 1,
            0.0: 0,
        }
    )
    return mapped.astype("float")


def load_and_clean() -> tuple[pd.DataFrame, dict[str, Any]]:
    raw_path = RAW_DIR / "goes_telemetry_raw.csv"
    df_raw = pd.read_csv(raw_path)
    df_raw["time_tag"] = pd.to_datetime(df_raw["time_tag"], utc=True, errors="coerce")

    report: dict[str, Any] = {
        "raw_merged_shape": [int(df_raw.shape[0]), int(df_raw.shape[1])],
        "raw_exact_duplicates": int(df_raw.duplicated().sum()),
        "raw_duplicate_timestamps": int(df_raw.duplicated(subset=["time_tag"]).sum()),
        "raw_invalid_timestamps": int(df_raw["time_tag"].isna().sum()),
        "instrument_audits": {
            "magnetometers": audit_raw_instrument(RAW_DIR / "magnetometers_raw.csv", ["time_tag"]),
            "xrays": audit_raw_instrument(RAW_DIR / "xrays_raw.csv", ["time_tag", "energy"]),
            "integral_protons": audit_raw_instrument(RAW_DIR / "integral_protons_raw.csv", ["time_tag", "energy"]),
            "integral_electrons": audit_raw_instrument(RAW_DIR / "integral_electrons_raw.csv", ["time_tag", "energy"]),
        },
        "invalid_values_replaced": {},
        "missing_before_imputation": {},
        "missing_after_imputation": {},
    }

    # Drop invalid timestamps / duplicate timestamps if any
    df = df_raw.dropna(subset=["time_tag"]).drop_duplicates(subset=["time_tag"], keep="first")
    df = df.set_index("time_tag").sort_index()

    # Reindex to a strictly uniform 1-minute UTC timeline
    full_index = pd.date_range(start=df.index.min(), end=df.index.max(), freq="1min", tz="UTC", name="time_tag")
    report["uniform_grid_rows"] = int(len(full_index))
    report["inserted_missing_timestamps"] = int(len(full_index) - len(df))
    df = df.reindex(full_index)

    # Preserve raw column availability
    available_mag = [c for c in MAG_COLS if c in df.columns]
    available_xray = [c for c in XRAY_COLS if c in df.columns]
    available_xray_corr = [c for c in XRAY_CORR_COLS if c in df.columns]
    available_prot = [c for c in PROTON_COLS if c in df.columns]
    available_elec = [c for c in ELECTRON_COLS if c in df.columns]

    # Normalize boolean flag columns
    for flag_col in ["mag_arcjet_flag", "xray_electron_contam"]:
        if flag_col in df.columns:
            df[flag_col] = _to_bool_int(df[flag_col])

    # Coerce numeric columns cleanly
    for col in available_mag + available_xray + available_xray_corr + available_prot + available_elec:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Sanity check: invalid non-positive radiation / X-ray flux values -> NaN
    positive_flux_cols = available_xray + available_prot + available_elec
    for col in positive_flux_cols:
        bad_mask = df[col].notna() & ((df[col] <= 0) | (~np.isfinite(df[col])))
        n_bad = int(bad_mask.sum())
        if n_bad > 0:
            df.loc[bad_mask, col] = np.nan
        report["invalid_values_replaced"][col] = n_bad

    # Verify magnetometer vector norm consistency
    if all(c in df.columns for c in ["mag_he_nT", "mag_hp_nT", "mag_hn_nT", "mag_total_nT"]):
        computed_total = np.sqrt(df["mag_he_nT"] ** 2 + df["mag_hp_nT"] ** 2 + df["mag_hn_nT"] ** 2)
        diff_total = (df["mag_total_nT"] - computed_total).abs()
        report["mag_vector_consistency"] = {
            "mean_abs_error_nT": round(float(diff_total.mean()), 6),
            "max_abs_error_nT": round(float(diff_total.max()), 6),
            "rows_gt_1nT_diff": int((diff_total > 1.0).sum()),
        }
        # Flag extreme non-physical magnetometer values if any
        bad_mag = df["mag_total_nT"].notna() & ((df["mag_total_nT"] <= 0) | (df["mag_total_nT"] > 5000))
        report["invalid_values_replaced"]["mag_total_nT_out_of_range"] = int(bad_mag.sum())
        if bad_mag.any():
            df.loc[bad_mag, available_mag] = np.nan

    # Record missingness masks BEFORE imputation
    df["is_mag_missing_raw"] = df[available_mag].isna().any(axis=1).astype(int) if available_mag else 0
    df["is_xray_missing_raw"] = df[available_xray].isna().any(axis=1).astype(int) if available_xray else 0
    df["is_proton_obs"] = df[available_prot].notna().any(axis=1).astype(int) if available_prot else 0
    df["is_electron_obs"] = df[available_elec].notna().any(axis=1).astype(int) if available_elec else 0

    all_num_cols = available_mag + available_xray + available_xray_corr + available_prot + available_elec
    for col in all_num_cols:
        report["missing_before_imputation"][col] = {
            "count": int(df[col].isna().sum()),
            "pct": round(float(df[col].isna().mean() * 100), 3),
        }

    # Documented imputation:
    # - 1-min channels: time-based linear interpolation (limit=15 mins), then bfill/ffill edges
    for col in available_mag + available_xray + available_xray_corr:
        df[col] = df[col].interpolate(method="time", limit=15, limit_direction="both")
        df[col] = df[col].ffill().bfill()

    # - 5-min channels: time-based linear interpolation (limit=30 mins), then bfill/ffill edges
    for col in available_prot + available_elec:
        df[col] = df[col].interpolate(method="time", limit=30, limit_direction="both")
        df[col] = df[col].ffill().bfill()

    # Flag columns: forward/backward fill discrete state flags
    for flag_col in ["mag_arcjet_flag", "xray_electron_contam"]:
        if flag_col in df.columns:
            df[flag_col] = df[flag_col].ffill().bfill().fillna(0).astype(int)

    # Satellite ID columns: forward/backward fill integer IDs
    for sat_col in ["mag_satellite", "xray_satellite", "proton_satellite", "electron_satellite"]:
        if sat_col in df.columns:
            df[sat_col] = df[sat_col].ffill().bfill().astype(int)

    for col in all_num_cols:
        report["missing_after_imputation"][col] = {
            "count": int(df[col].isna().sum()),
            "pct": round(float(df[col].isna().mean() * 100), 3),
        }

    report["cleaned_shape"] = [int(df.shape[0]), int(df.shape[1])]
    report["total_remaining_nulls"] = int(df.isna().sum().sum())
    return df, report


def engineer_features(df_clean: pd.DataFrame) -> pd.DataFrame:
    df = df_clean.copy()
    idx = df.index

    # 1. Cyclical time-based features (UTC)
    df["hour_utc"] = idx.hour + idx.minute / 60.0
    df["day_of_week"] = idx.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_utc"] / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_utc"] / 24.0)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7.0)
    df["elapsed_hours"] = (idx - idx[0]).total_seconds() / 3600.0

    # 2. Log10 transforms for multi-decade skewed radiation & X-ray fluxes
    eps = 1e-12
    log_cols = [
        "xray_flux_0_05_0_4nm",
        "xray_flux_0_1_0_8nm",
        "proton_flux_ge1_mev",
        "proton_flux_ge10_mev",
        "proton_flux_ge100_mev",
        "electron_flux_ge2_mev",
    ]
    for col in log_cols:
        if col in df.columns:
            df[f"log10_{col}"] = np.log10(np.clip(df[col].values, eps, None))

    # 3. Physical cross-channel ratios
    if "xray_flux_0_05_0_4nm" in df.columns and "xray_flux_0_1_0_8nm" in df.columns:
        df["xray_hardness_ratio"] = df["xray_flux_0_05_0_4nm"] / np.clip(df["xray_flux_0_1_0_8nm"], eps, None)
    if "mag_hp_nT" in df.columns and "mag_total_nT" in df.columns:
        df["mag_hp_to_total_ratio"] = df["mag_hp_nT"] / np.clip(df["mag_total_nT"], 1e-6, None)
    if "proton_flux_ge10_mev" in df.columns and "proton_flux_ge1_mev" in df.columns:
        df["proton_ge10_to_ge1_ratio"] = df["proton_flux_ge10_mev"] / np.clip(df["proton_flux_ge1_mev"], eps, None)

    # 4. Rolling window features, z-scores, and rates of change on core channels
    core_channels = [
        c
        for c in [
            "mag_total_nT",
            "mag_hp_nT",
            "mag_he_nT",
            "mag_hn_nT",
            "log10_xray_flux_0_1_0_8nm",
            "log10_xray_flux_0_05_0_4nm",
            "log10_proton_flux_ge10_mev",
            "log10_electron_flux_ge2_mev",
        ]
        if c in df.columns
    ]

    for col in core_channels:
        # First-order and 5-minute deltas
        df[f"{col}_diff1"] = df[col].diff(1).fillna(0.0)
        df[f"{col}_diff5"] = df[col].diff(5).fillna(0.0)
        # Lags
        df[f"{col}_lag15"] = df[col].shift(15).bfill()
        df[f"{col}_lag60"] = df[col].shift(60).bfill()
        # Rolling stats (15m, 60m, 360m)
        for win in (15, 60, 360):
            rmean = df[col].rolling(window=win, min_periods=1).mean()
            rstd = df[col].rolling(window=win, min_periods=1).std().fillna(0.0)
            df[f"{col}_rmean_{win}m"] = rmean
            df[f"{col}_rstd_{win}m"] = rstd
            if win == 60:
                df[f"{col}_rzscore_60m"] = np.where(rstd > 1e-9, (df[col] - rmean) / rstd, 0.0)

    # 5. Reference X-ray flare event annotation (for EDA validation only)
    flare_path = RAW_DIR / "xray_flares_7d.json"
    df["in_xray_flare"] = 0
    df["flare_max_class"] = "NONE"
    if flare_path.exists():
        flares = json.loads(flare_path.read_text(encoding="utf-8"))
        for fl in flares:
            b = pd.to_datetime(fl.get("begin_time"), utc=True, errors="coerce")
            e = pd.to_datetime(fl.get("end_time"), utc=True, errors="coerce")
            cls = str(fl.get("max_class") or "UNKNOWN")
            if pd.notna(b) and pd.notna(e):
                mask = (df.index >= b) & (df.index <= e)
                df.loc[mask, "in_xray_flare"] = 1
                df.loc[mask, "flare_max_class"] = cls

    return df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Loading and cleaning raw telemetry...")
    df_clean, report = load_and_clean()

    clean_path = OUT_DIR / "goes_telemetry_cleaned.csv"
    df_clean.to_csv(clean_path)
    log.info("Saved cleaned telemetry to %s (%d rows x %d cols)", clean_path, len(df_clean), df_clean.shape[1])

    log.info("Engineering time-based and statistical features...")
    df_feat = engineer_features(df_clean)
    feat_path = OUT_DIR / "goes_telemetry_featured.csv"
    df_feat.to_csv(feat_path)
    log.info("Saved featured telemetry to %s (%d rows x %d cols)", feat_path, len(df_feat), df_feat.shape[1])

    report["featured_shape"] = [int(df_feat.shape[0]), int(df_feat.shape[1])]
    report["flare_minutes_labeled"] = int(df_feat["in_xray_flare"].sum())
    report["flare_pct_labeled"] = round(float(df_feat["in_xray_flare"].mean() * 100), 2)
    report["arcjet_minutes"] = int(df_clean["mag_arcjet_flag"].sum()) if "mag_arcjet_flag" in df_clean.columns else 0
    report["electron_contam_minutes"] = (
        int(df_clean["xray_electron_contam"].sum()) if "xray_electron_contam" in df_clean.columns else 0
    )

    report_path = OUT_DIR / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("Saved preprocessing report to %s", report_path)


if __name__ == "__main__":
    main()
