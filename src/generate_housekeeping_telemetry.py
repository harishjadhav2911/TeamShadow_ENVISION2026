"""
Simulated Internal Spacecraft Housekeeping Telemetry Generator
==============================================================
Generates realistic internal subsystem telemetry (batteries, temperature
monitors, sensors, and internal avionics components) coupled to the REAL
NOAA SWPC GOES-18 & GOES-19 UTC timeline (`data/processed/goes_telemetry_cleaned.csv`).

IMPORTANT PROVENANCE NOTE:
  Public NOAA SWPC feeds provide external space-environment & magnetometer
  telemetry only — NOT proprietary internal bus housekeeping. All generated
  channels in this script are explicitly tagged as **synthetic/simulated**
  (`housekeeping_origin = "simulated_physics_coupled"`) and saved separately
  in `data/processed/goes_plus_housekeeping_telemetry.csv` so the original
  real `goes_telemetry_cleaned.csv` remains completely untouched.

Injected subtle internal anomalies (for EDA & Round 3 validation):
  1. Battery voltage sag & internal resistance spike (Day 2, 180 min)
  2. OBC / payload thermal drift (Day 4, 240 min)
  3. Reaction-wheel jitter + gyro drift (Day 6, 150 min)

Plus physical coupling to REAL GOES events:
  - Real `mag_arcjet_flag = 1` triggers thruster power draw, bus voltage dip,
    battery discharge, and slight CPU/reaction-wheel activity.
  - Real solar flare windows (`xray_flares_7d.json`) induce mild RF signal
    degradation and elevated OBC processing load.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("housekeeping_gen")

BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = BASE_DIR / "data" / "processed" / "goes_telemetry_cleaned.csv"
FLARE_JSON = BASE_DIR / "data" / "raw" / "xray_flares_7d.json"
OUT_CSV = BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv"
OUT_MANIFEST = BASE_DIR / "data" / "processed" / "housekeeping_generation_manifest.json"


def _load_flare_mask(index: pd.DatetimeIndex) -> pd.Series:
    mask = pd.Series(0, index=index, dtype=int)
    if not FLARE_JSON.exists():
        return mask
    try:
        flares = json.loads(FLARE_JSON.read_text(encoding="utf-8"))
        for fl in flares:
            b = pd.to_datetime(fl.get("begin_time"), utc=True, errors="coerce")
            e = pd.to_datetime(fl.get("end_time"), utc=True, errors="coerce")
            if pd.notna(b) and pd.notna(e):
                mask.loc[(index >= b) & (index <= e)] = 1
    except Exception:
        pass
    return mask


def _smooth_bump(n: int, start: int, duration: int, ramp: int = 20) -> np.ndarray:
    """Create a smooth trapezoidal [0..1] envelope for realistic gradual anomalies."""
    env = np.zeros(n, dtype=float)
    end = min(n, start + duration)
    if start >= n or end <= start:
        return env
    env[start:end] = 1.0
    r = min(ramp, (end - start) // 3)
    if r > 1:
        env[start : start + r] = np.linspace(0.0, 1.0, r)
        env[end - r : end] = np.linspace(1.0, 0.0, r)
    return env


def generate_housekeeping(seed: int = 42) -> None:
    if not CLEAN_CSV.exists():
        raise FileNotFoundError(f"Missing real cleaned telemetry: {CLEAN_CSV}")

    rng = np.random.default_rng(seed)
    df = pd.read_csv(CLEAN_CSV, parse_dates=["time_tag"]).set_index("time_tag").sort_index()
    n = len(df)
    idx = df.index

    # Real GOES context signals
    arcjet = pd.to_numeric(df.get("mag_arcjet_flag", pd.Series(0, index=idx)), errors="coerce").fillna(0).to_numpy()
    flare = _load_flare_mask(idx).to_numpy()

    # Orbital local-time proxy for GOES-19 (~72.5° W => solar noon ~16:50 UTC, midnight ~04:50 UTC)
    hour_utc = idx.hour.to_numpy() + idx.minute.to_numpy() / 60.0
    local_solar_angle = 2.0 * np.pi * ((hour_utc - 16.83) / 24.0)
    sun_cos = np.cos(local_solar_angle)
    # Realistic geostationary eclipse around local midnight (~72 min per day)
    is_eclipse = (np.abs(((hour_utc - 4.83 + 12.0) % 24.0) - 12.0) < 0.60).astype(int)

    # Smooth synthetic internal component anomaly envelopes
    anom_batt_sag = _smooth_bump(n, start=int(n * 0.24), duration=180, ramp=25)
    anom_thermal = _smooth_bump(n, start=int(n * 0.54), duration=240, ramp=40)
    anom_wheel = _smooth_bump(n, start=int(n * 0.80), duration=150, ramp=20)
    hk_anomaly_flag = ((anom_batt_sag > 0.2) | (anom_thermal > 0.2) | (anom_wheel > 0.2)).astype(int)

    # --- 1. POWER & BATTERIES ---
    solar_array_power_w = np.where(
        is_eclipse == 1,
        rng.normal(0.0, 2.0, n).clip(0.0, 12.0),
        (1650.0 + 380.0 * np.clip(sun_cos, 0.15, 1.0) + rng.normal(0.0, 18.0, n)).clip(400.0, 2200.0),
    )

    # Battery current (positive = charging, negative = discharging)
    battery_current_a = (
        np.where(is_eclipse == 1, -18.5, 4.2 + 2.5 * np.clip(sun_cos, 0.0, 1.0))
        - 6.8 * arcjet
        - 4.5 * anom_batt_sag
        + rng.normal(0.0, 0.55, n)
    )

    # Integrate state of charge (SoC) realistically within [55%, 100%]
    soc = np.empty(n, dtype=float)
    soc[0] = 96.5
    for i in range(1, n):
        delta = battery_current_a[i] * 0.012  # ~1-min step scaling for 80 Ah-class pack
        # Gentle recharge bias when sunlit
        if is_eclipse[i] == 0 and soc[i - 1] < 97.5:
            delta += 0.05
        soc[i] = float(np.clip(soc[i - 1] + delta, 55.0, 100.0))
    battery_soc_pct = soc

    # Battery voltage (nominal 28.4 V, responds to SoC, eclipse, arcjet, and sag anomaly)
    battery_voltage_v = (
        27.15
        + 0.0155 * battery_soc_pct
        - 0.38 * is_eclipse
        - 0.52 * arcjet
        - 1.35 * anom_batt_sag
        + rng.normal(0.0, 0.045, n)
    )

    # Regulated spacecraft bus voltage (nominal 28.0 V)
    bus_voltage_v = (
        28.02
        - 0.08 * is_eclipse
        - 0.16 * arcjet
        - 0.42 * anom_batt_sag
        + rng.normal(0.0, 0.025, n)
    )

    # --- 2. TEMPERATURE MONITORS (with thermal inertia / EMA smoothing) ---
    solar_panel_temp_target = np.where(is_eclipse == 1, -46.0, 18.0 + 56.0 * np.clip(sun_cos, 0.0, 1.0))
    solar_panel_temp_c = pd.Series(solar_panel_temp_target).ewm(span=22).mean().to_numpy() + rng.normal(0.0, 0.7, n)

    battery_temp_target = 19.5 + 0.16 * np.abs(battery_current_a) + 3.2 * is_eclipse + 1.8 * arcjet + 5.8 * anom_batt_sag
    battery_temp_c = pd.Series(battery_temp_target).ewm(span=45).mean().to_numpy() + rng.normal(0.0, 0.18, n)

    obc_temp_target = 34.0 + 1.5 * np.clip(sun_cos, -1.0, 1.0) + 1.6 * arcjet + 0.8 * flare + 7.4 * anom_thermal
    obc_temp_c = pd.Series(obc_temp_target).ewm(span=35).mean().to_numpy() + rng.normal(0.0, 0.22, n)

    payload_temp_target = 21.0 + 0.7 * np.sin(local_solar_angle) + 0.9 * flare + 3.6 * anom_thermal
    payload_temp_c = pd.Series(payload_temp_target).ewm(span=50).mean().to_numpy() + rng.normal(0.0, 0.12, n)

    # --- 3. SENSORS & INTERNAL COMPONENTS ---
    reaction_wheel_rpm = (
        2200.0
        + 110.0 * np.sin(local_solar_angle * 0.5)
        + 185.0 * arcjet
        + 420.0 * anom_wheel * np.sin(np.linspace(0, 16 * np.pi, n))
        + rng.normal(0.0, 12.0, n)
    )

    gyro_drift_deg_hr = np.abs(
        0.015
        + 0.004 * np.sin(local_solar_angle)
        + 0.018 * arcjet
        + 0.095 * anom_wheel
        + rng.normal(0.0, 0.003, n)
    )

    cpu_load_pct = np.clip(
        40.0
        + 3.5 * np.sin(local_solar_angle * 2.0)
        + 14.0 * arcjet
        + 9.5 * flare
        + 18.0 * anom_thermal
        + rng.normal(0.0, 1.8, n),
        12.0,
        98.0,
    )

    # Slow memory utilization ramp with periodic housekeeping GC resets
    mem_cycle = ((np.arange(n) % 2880) / 2880.0) * 14.0
    memory_usage_pct = np.clip(56.0 + mem_cycle + 4.5 * anom_thermal + rng.normal(0.0, 0.45, n), 40.0, 96.0)

    rf_signal_strength_dbm = (
        -68.0
        - 0.6 * is_eclipse
        - 2.4 * flare
        - 0.8 * anom_wheel
        + rng.normal(0.0, 0.35, n)
    )

    # Build housekeeping dataframe & combine with real GOES cleaned data
    hk = pd.DataFrame(
        {
            "is_eclipse": is_eclipse,
            "solar_array_power_w": np.round(solar_array_power_w, 2),
            "battery_voltage_v": np.round(battery_voltage_v, 3),
            "battery_current_a": np.round(battery_current_a, 3),
            "battery_soc_pct": np.round(battery_soc_pct, 2),
            "bus_voltage_v": np.round(bus_voltage_v, 3),
            "battery_temp_c": np.round(battery_temp_c, 2),
            "obc_temp_c": np.round(obc_temp_c, 2),
            "solar_panel_temp_c": np.round(solar_panel_temp_c, 2),
            "payload_temp_c": np.round(payload_temp_c, 2),
            "reaction_wheel_rpm": np.round(reaction_wheel_rpm, 1),
            "gyro_drift_deg_hr": np.round(gyro_drift_deg_hr, 5),
            "cpu_load_pct": np.round(cpu_load_pct, 2),
            "memory_usage_pct": np.round(memory_usage_pct, 2),
            "rf_signal_strength_dbm": np.round(rf_signal_strength_dbm, 2),
            "in_xray_flare": flare,
            "hk_anomaly_flag": hk_anomaly_flag,
        },
        index=idx,
    )

    # Avoid duplicate `in_xray_flare` if already present in cleaned CSV
    drop_cols = [c for c in hk.columns if c in df.columns]
    combined = pd.concat([df.drop(columns=drop_cols), hk], axis=1)
    combined.index.name = "time_tag"
    combined.to_csv(OUT_CSV)
    log.info("Saved combined telemetry to %s (%d rows x %d cols)", OUT_CSV, len(combined), combined.shape[1])

    def _window(mask_arr: np.ndarray) -> dict:
        w = np.where(mask_arr > 0.2)[0]
        if len(w) == 0:
            return {}
        return {
            "start_utc": str(idx[w[0]]),
            "end_utc": str(idx[w[-1]]),
            "minutes": int(len(w)),
        }

    manifest = {
        "output_file": str(OUT_CSV.relative_to(BASE_DIR)).replace("\\", "/"),
        "base_real_data": str(CLEAN_CSV.relative_to(BASE_DIR)).replace("\\", "/"),
        "housekeeping_origin": "simulated_physics_coupled",
        "disclaimer": (
            "NOAA SWPC GOES public feeds do not publish internal bus housekeeping telemetry. "
            "Battery, thermal, sensor, and internal component channels are synthetically simulated "
            "and physically coupled to the real GOES-18/19 UTC timeline, arcjet thruster flags, "
            "and cataloged solar flare windows."
        ),
        "random_seed": seed,
        "rows": int(len(combined)),
        "total_columns": int(combined.shape[1]),
        "added_channels": list(hk.columns),
        "eclipse_minutes": int(is_eclipse.sum()),
        "injected_anomalies": {
            "battery_voltage_sag": _window(anom_batt_sag),
            "obc_payload_thermal_drift": _window(anom_thermal),
            "reaction_wheel_jitter_gyro_drift": _window(anom_wheel),
        },
        "total_hk_anomaly_minutes": int(hk_anomaly_flag.sum()),
        "total_hk_anomaly_pct": round(float(hk_anomaly_flag.mean() * 100), 2),
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Saved manifest to %s", OUT_MANIFEST)


if __name__ == "__main__":
    generate_housekeeping()
