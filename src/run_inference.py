"""
ORBITAL INSIGHT — Live Saved-Model Inference Demo
=================================================
Loads the ALREADY-TRAINED Isolation Forest, PyTorch LSTM Autoencoder, and
StandardScaler artifacts from `models/` (ZERO retraining) and runs real
forward-pass inference on selected UTC timestamps from `data/processed/`.

Outputs:
  - Prints clean per-timestamp inference results for both `real_goes` and
    `housekeeping_sim` tracks.
  - Saves JSON snapshot to `outputs/live_inference_sample.json`.

Usage:
    .\.venv\Scripts\python.exe src/run_inference.py
    .\.venv\Scripts\python.exe src/run_inference.py --track real_goes --timestamp "2026-12-15T21:20:00Z"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import torch

from train_round3 import LSTMAutoencoder

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_CSV = BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv"
MODELS_DIR = BASE_DIR / "models"
METRICS_JSON = BASE_DIR / "outputs" / "metrics.json"
OUT_JSON = BASE_DIR / "outputs" / "live_inference_sample.json"


def _build_feature_frame(df: pd.DataFrame, feature_names: List[str]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for fn in feature_names:
        if fn.startswith("log10_"):
            base = fn[len("log10_") :]
            raw_v = pd.to_numeric(df[base], errors="coerce")
            out[fn] = np.log10(np.clip(raw_v.values, 1e-12, None))
        else:
            out[fn] = pd.to_numeric(df[fn], errors="coerce")
    return out


def infer_timestamps(track: str, timestamps: List[str], df: pd.DataFrame, metrics: Dict) -> List[Dict]:
    """Load saved artifacts and run live IF + LSTM-AE forward-pass inference on target UTC timestamps."""
    scaler = joblib.load(MODELS_DIR / f"{track}_scaler.joblib")
    iforest = joblib.load(MODELS_DIR / f"{track}_iforest.joblib")
    ckpt = torch.load(MODELS_DIR / f"{track}_lstm_ae.pt", map_location="cpu", weights_only=False)

    feature_names: List[str] = ckpt["feature_names"]
    seq_len: int = int(ckpt["seq_len"])
    tm = metrics["tracks"][track]
    if_thresh = float(tm["if_val_p97_threshold"])
    ae_thresh = float(tm["ae_val_p97_threshold"])

    model = LSTMAutoencoder(
        n_features=int(ckpt["n_features"]),
        hidden_size=int(ckpt["hidden_size"]),
        latent_dim=int(ckpt["latent_dim"]),
    )
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval()

    X_df = _build_feature_frame(df, feature_names)
    X_scaled = np.clip(scaler.transform(X_df.to_numpy(dtype=np.float64)), -10.0, 10.0).astype(np.float32)

    results: List[Dict] = []
    for ts_str in timestamps:
        ts = pd.to_datetime(ts_str, utc=True)
        if ts not in df.index:
            results.append({"track": track, "timestamp_utc": ts.isoformat(), "error": "Timestamp not found in dataset"})
            continue

        pos = int(df.index.get_loc(ts))
        if pos < seq_len - 1:
            results.append({"track": track, "timestamp_utc": ts.isoformat(), "error": f"Insufficient history (< {seq_len} min)"})
            continue

        # Strictly past-and-current 30-min window [pos - seq_len + 1 .. pos]
        window = X_scaled[pos - seq_len + 1 : pos + 1]
        bx = torch.from_numpy(window).unsqueeze(0)  # shape (1, seq_len, n_features)

        with torch.no_grad():
            recon = model(bx)
            per_ch_mse = ((recon[0, -1, :] - bx[0, -1, :]) ** 2).cpu().numpy()

        ae_score = float(per_ch_mse.mean())
        if_score = float(-iforest.score_samples(X_scaled[pos : pos + 1])[0])

        total_mse = float(np.clip(per_ch_mse.sum(), 1e-12, None))
        order = np.argsort(-per_ch_mse)
        top3 = [
            {
                "channel": feature_names[int(i)],
                "mse": round(float(per_ch_mse[int(i)]), 5),
                "share_pct": round(float(per_ch_mse[int(i)] / total_mse * 100.0), 2),
            }
            for i in order[:3]
        ]

        verdict = "ANOMALY DETECTED" if ae_score > ae_thresh else "NORMAL"
        results.append(
            {
                "track": track,
                "is_simulated": (track == "housekeeping_sim"),
                "timestamp_utc": ts.isoformat(),
                "window_start_utc": df.index[pos - seq_len + 1].isoformat(),
                "window_end_utc": ts.isoformat(),
                "window_shape": list(bx.shape),
                "lstm_ae_mse": round(ae_score, 6),
                "lstm_val_p97_threshold": round(ae_thresh, 6),
                "lstm_delta": round(ae_score - ae_thresh, 6),
                "iforest_score": round(if_score, 6),
                "iforest_val_p97_threshold": round(if_thresh, 6),
                "iforest_flag": int(if_score > if_thresh),
                "verdict": verdict,
                "top3_contributing_channels": top3,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live inference with saved Round 3 models (no retraining).")
    parser.add_argument("--track", choices=["both", "real_goes", "housekeeping_sim"], default="both")
    parser.add_argument("--timestamp", type=str, default=None, help="Single UTC timestamp (ISO-8601) to infer.")
    args = parser.parse_args()

    df = pd.read_csv(DATA_CSV, parse_dates=["time_tag"]).set_index("time_tag").sort_index()
    metrics = json.loads(METRICS_JSON.read_text(encoding="utf-8"))

    default_samples = {
        "real_goes": [
            "2026-12-15T21:20:00Z",  # Peak actionable real anomaly
            "2026-12-13T21:59:00Z",  # Representative real normal record
        ],
        "housekeeping_sim": [
            "2026-12-18T00:15:00Z",  # Peak [sim] anomaly
            "2026-12-13T12:02:00Z",  # Representative [sim] normal record
        ],
    }

    tracks = ["real_goes", "housekeeping_sim"] if args.track == "both" else [args.track]
    all_results: Dict[str, List[Dict]] = {}

    for tr in tracks:
        ts_list = [args.timestamp] if args.timestamp else default_samples[tr]
        res = infer_timestamps(tr, ts_list, df, metrics)
        all_results[tr] = res
        print(f"\n=== LIVE INFERENCE: {tr} ===")
        for item in res:
            if "error" in item:
                print(f"  {item['timestamp_utc']} -> ERROR: {item['error']}")
                continue
            print(
                f"  {item['timestamp_utc']} | {item['verdict']:16s} | "
                f"LSTM MSE={item['lstm_ae_mse']:.6f} (thresh {item['lstm_val_p97_threshold']:.6f}, Δ={item['lstm_delta']:+.6f}) | "
                f"IF={item['iforest_score']:.6f}"
            )
            t3 = ", ".join(f"{c['channel']} ({c['share_pct']:.2f}%)" for c in item["top3_contributing_channels"])
            print(f"    Top-3: {t3}")

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\nSaved live inference snapshot to {OUT_JSON}")


if __name__ == "__main__":
    main()
