"""
Round 3 — Dual-Track Spacecraft Anomaly Detection & Explainability Pipeline
===========================================================================
Trains unsupervised anomaly detectors on the cleaned/featured datasets in
`data/processed/` WITHOUT modifying `data/raw/`, `data/processed/`, or any
Round 1–2 artifacts.

Key Guarantees:
  - Strictly preserves ALL 10,078 rows (no row deletion for 5-min proton/electron gaps).
  - Strict chronological 70% / 15% / 15% split (Train / Val / Test).
  - Scalers (`StandardScaler`) fit EXCLUSIVELY on Train.
  - Dual-track modeling:
      1. `real_goes`: Live NOAA SWPC GOES-18 & GOES-19 telemetry (10 channels)
      2. `housekeeping_sim`: Physics-coupled `[sim]` internal spacecraft telemetry (14 channels)
  - Two detectors per track:
      1. Isolation Forest (tabular baseline)
      2. PyTorch LSTM Autoencoder (sequence deep-learning model, seq_len=30)
  - Per-channel reconstruction MSE error -> exact Top-3 contributing channels per timestamp.
  - Context-gated alerts using `in_xray_flare`, `mag_arcjet_flag`, and 5-min cadence masks
    (`is_proton_obs`, `is_electron_obs`) to separate explained events from actionable alerts.

Outputs:
  - models/<track>_scaler.joblib
  - models/<track>_iforest.joblib
  - models/<track>_lstm_ae.pt
  - models/round3_config.json
  - outputs/round3_alerts.parquet
  - outputs/metrics.json
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("train_round3")

BASE_DIR = Path(__file__).resolve().parent.parent
COMBINED_CSV = BASE_DIR / "data" / "processed" / "goes_plus_housekeeping_telemetry.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

SEED = 42
SEQ_LEN = 30
BATCH_SIZE = 128
EPOCHS = 10
LR = 1e-3
THRESHOLD_PCTL = 97.0  # Calibrated on Validation split only

REAL_LOG_COLS = [
    "xray_flux_0_05_0_4nm",
    "xray_flux_0_1_0_8nm",
    "proton_flux_ge1_mev",
    "proton_flux_ge10_mev",
    "proton_flux_ge100_mev",
    "electron_flux_ge2_mev",
]

REAL_MAG_COLS = [
    "mag_he_nT",
    "mag_hp_nT",
    "mag_hn_nT",
    "mag_total_nT",
]

HOUSEKEEPING_COLS = [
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

FIVE_MIN_REAL_CHANNELS = {
    "proton_flux_ge1_mev",
    "proton_flux_ge10_mev",
    "proton_flux_ge100_mev",
    "electron_flux_ge2_mev",
}


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMAutoencoder(nn.Module):
    """Compact sequence-to-sequence LSTM Autoencoder for CPU-fast multivariate anomaly detection."""

    def __init__(self, n_features: int, hidden_size: int = 32, latent_dim: int = 12) -> None:
        super().__init__()
        self.encoder = nn.LSTM(input_size=n_features, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.to_latent = nn.Linear(hidden_size, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_size)
        self.decoder = nn.LSTM(input_size=hidden_size, hidden_size=hidden_size, num_layers=1, batch_first=True)
        self.output_layer = nn.Linear(hidden_size, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enc_out, _ = self.encoder(x)
        # Compress last hidden state into bottleneck latent vector
        z = torch.tanh(self.to_latent(enc_out[:, -1, :]))
        dec_in = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        dec_out, _ = self.decoder(dec_in)
        return self.output_layer(dec_out)


def make_sequences(arr: np.ndarray, seq_len: int) -> np.ndarray:
    """Create sliding windows of shape (N - seq_len + 1, seq_len, F) without dropping any index."""
    n = arr.shape[0]
    if n < seq_len:
        raise ValueError(f"Array length {n} is smaller than seq_len {seq_len}")
    # Efficient zero-copy view converted to contiguous float32
    windows = np.lib.stride_tricks.sliding_window_view(arr, window_shape=seq_len, axis=0)
    # sliding_window_view gives (N-seq_len+1, F, seq_len) -> transpose to (N-seq_len+1, seq_len, F)
    return np.transpose(windows, (0, 2, 1)).astype(np.float32, copy=True)


def safe_metrics(y_true: np.ndarray, scores: np.ndarray, preds: np.ndarray) -> Dict:
    y = (np.asarray(y_true) > 0).astype(int)
    out = {
        "positive_minutes": int(y.sum()),
        "positive_pct": round(float(y.mean() * 100.0), 2),
        "predicted_alerts": int(preds.sum()),
        "predicted_pct": round(float(preds.mean() * 100.0), 2),
        "precision": round(float(precision_score(y, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y, preds, zero_division=0)), 4),
    }
    if len(np.unique(y)) == 2:
        out["auroc"] = round(float(roc_auc_score(y, scores)), 4)
        out["pr_auc"] = round(float(average_precision_score(y, scores)), 4)
    else:
        out["auroc"] = None
        out["pr_auc"] = None
    return out


def top3_from_mse(mse_mat: np.ndarray, feature_names: List[str]) -> Tuple[List[str], List[str], List[str], List[float], List[float], List[float]]:
    """Extract top-3 contributing channel names and percentage shares for every timestamp."""
    row_sums = np.clip(mse_mat.sum(axis=1, keepdims=True), 1e-12, None)
    shares = (mse_mat / row_sums) * 100.0
    order = np.argsort(-mse_mat, axis=1)
    top1_idx = order[:, 0]
    top2_idx = order[:, 1] if len(feature_names) > 1 else top1_idx
    top3_idx = order[:, 2] if len(feature_names) > 2 else top2_idx

    r = np.arange(len(mse_mat))
    return (
        [feature_names[i] for i in top1_idx],
        [feature_names[i] for i in top2_idx],
        [feature_names[i] for i in top3_idx],
        np.round(shares[r, top1_idx], 2).tolist(),
        np.round(shares[r, top2_idx], 2).tolist(),
        np.round(shares[r, top3_idx], 2).tolist(),
    )


def run_track(
    track_name: str,
    X_df: pd.DataFrame,
    train_end: int,
    val_end: int,
    context_df: pd.DataFrame,
    val_label_col: str,
) -> Tuple[pd.DataFrame, Dict]:
    """Train Isolation Forest + LSTM Autoencoder for one telemetry track."""
    t0 = time.perf_counter()
    feature_names = list(X_df.columns)
    n_rows, n_feat = X_df.shape
    log.info("=== Track [%s] | %d rows x %d features ===", track_name, n_rows, n_feat)

    X_raw = X_df.to_numpy(dtype=np.float64)
    # Chronological split — fit scaler EXCLUSIVELY on Train
    scaler = StandardScaler()
    scaler.fit(X_raw[:train_end])
    X_scaled = np.clip(scaler.transform(X_raw), -10.0, 10.0).astype(np.float32)

    joblib.dump(scaler, MODELS_DIR / f"{track_name}_scaler.joblib")

    # ------------------------------------------------------------------
    # Model 1: Isolation Forest (tabular baseline, fit on Train only)
    # ------------------------------------------------------------------
    iforest = IsolationForest(
        n_estimators=200,
        max_samples="auto",
        contamination="auto",
        random_state=SEED,
        n_jobs=-1,
    )
    iforest.fit(X_scaled[:train_end])
    joblib.dump(iforest, MODELS_DIR / f"{track_name}_iforest.joblib")

    if_scores = -iforest.score_samples(X_scaled)  # Higher = more anomalous
    if_thresh = float(np.percentile(if_scores[train_end:val_end], THRESHOLD_PCTL))
    if_raw_alert = (if_scores > if_thresh).astype(int)

    # ------------------------------------------------------------------
    # Model 2: PyTorch LSTM Autoencoder (sequence model, fit on Train)
    # ------------------------------------------------------------------
    train_seqs = make_sequences(X_scaled[:train_end], SEQ_LEN)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_seqs)), batch_size=BATCH_SIZE, shuffle=True)

    device = torch.device("cpu")
    model = LSTMAutoencoder(n_features=n_feat, hidden_size=32, latent_dim=12).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    train_losses: List[float] = []
    model.train()
    for epoch in range(1, EPOCHS + 1):
        ep_loss = 0.0
        n_batches = 0
        for (batch_x,) in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ep_loss += float(loss.item())
            n_batches += 1
        avg_loss = ep_loss / max(n_batches, 1)
        train_losses.append(round(avg_loss, 6))
        if epoch in (1, 5, EPOCHS):
            log.info("  [%s] LSTM AE Epoch %2d/%d | loss = %.6f", track_name, epoch, EPOCHS, avg_loss)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "n_features": n_feat,
            "feature_names": feature_names,
            "seq_len": SEQ_LEN,
            "hidden_size": 32,
            "latent_dim": 12,
        },
        MODELS_DIR / f"{track_name}_lstm_ae.pt",
    )

    # Score ALL timestamps (strictly preserving all 10,078 rows!)
    model.eval()
    all_seqs = make_sequences(X_scaled, SEQ_LEN)
    per_ch_mse_all = np.zeros((n_rows, n_feat), dtype=np.float32)

    with torch.no_grad():
        for start in range(0, len(all_seqs), 512):
            end = min(len(all_seqs), start + 512)
            bx = torch.from_numpy(all_seqs[start:end]).to(device)
            recon = model(bx)
            # Last timestep reconstruction error attributes error precisely to current UTC minute
            last_err = ((recon[:, -1, :] - bx[:, -1, :]) ** 2).cpu().numpy()
            per_ch_mse_all[start + SEQ_LEN - 1 : end + SEQ_LEN - 1] = last_err

    # Backfill the initial (SEQ_LEN - 1) warm-up minutes using the first valid window's error
    per_ch_mse_all[: SEQ_LEN - 1] = per_ch_mse_all[SEQ_LEN - 1]
    ae_scores = per_ch_mse_all.mean(axis=1)
    ae_thresh = float(np.percentile(ae_scores[train_end:val_end], THRESHOLD_PCTL))
    ae_raw_alert = (ae_scores > ae_thresh).astype(int)

    # Combined raw anomaly alert
    raw_alert = ((ae_raw_alert == 1) | (if_raw_alert == 1)).astype(int)

    # Top-3 contributing channels per timestamp
    t1, t2, t3, s1, s2, s3 = top3_from_mse(per_ch_mse_all, feature_names)

    # ------------------------------------------------------------------
    # Context Gating (`in_xray_flare`, `mag_arcjet_flag`, 5-min cadence)
    # ------------------------------------------------------------------
    flare_flag = context_df["in_xray_flare"].to_numpy()
    arcjet_flag = context_df["mag_arcjet_flag"].to_numpy()
    p_obs = context_df["is_proton_obs"].to_numpy()
    e_obs = context_df["is_electron_obs"].to_numpy()

    status = np.full(n_rows, "NORMAL", dtype=object)
    gated_alert = np.zeros(n_rows, dtype=int)
    for i in range(n_rows):
        if raw_alert[i] == 0:
            continue
        if track_name == "real_goes":
            if flare_flag[i] == 1:
                status[i] = "CONTEXT_FLARE"
            elif arcjet_flag[i] == 1:
                status[i] = "CONTEXT_ARCJET"
            elif ("proton_flux_" in t1[i] and p_obs[i] == 0) or (
                "electron_flux_" in t1[i] and e_obs[i] == 0
            ):
                status[i] = "CONTEXT_INTERPOLATED_CADENCE"
            else:
                status[i] = "ACTIONABLE_UNEXPLAINED"
                gated_alert[i] = 1
        else:
            # Housekeeping track: explain bursts coinciding with real orbital thruster/flare load
            if arcjet_flag[i] == 1:
                status[i] = "CONTEXT_ARCJET"
            elif flare_flag[i] == 1:
                status[i] = "CONTEXT_FLARE"
            else:
                status[i] = "ACTIONABLE_UNEXPLAINED"
                gated_alert[i] = 1

    # Build output dataframe slice for this track
    prefix = "real" if track_name == "real_goes" else "hk"
    out_cols = {
        f"{prefix}_if_score": np.round(if_scores, 6),
        f"{prefix}_if_alert": if_raw_alert,
        f"{prefix}_ae_score": np.round(ae_scores, 6),
        f"{prefix}_ae_alert": ae_raw_alert,
        f"{prefix}_raw_alert": raw_alert,
        f"{prefix}_gated_alert": gated_alert,
        f"{prefix}_alert_status": status,
        f"{prefix}_top1_channel": t1,
        f"{prefix}_top1_share_pct": s1,
        f"{prefix}_top2_channel": t2,
        f"{prefix}_top2_share_pct": s2,
        f"{prefix}_top3_channel": t3,
        f"{prefix}_top3_share_pct": s3,
    }
    # Store per-channel MSE columns for interactive dashboard attribution
    for j, fn in enumerate(feature_names):
        out_cols[f"mse_{prefix}__{fn}"] = np.round(per_ch_mse_all[:, j], 6)

    track_out = pd.DataFrame(out_cols, index=X_df.index)

    # Metrics summary
    eval_full_label = context_df[val_label_col].to_numpy()
    status_counts = pd.Series(status).value_counts().to_dict()
    raw_total = int(raw_alert.sum())
    gated_total = int(gated_alert.sum())
    reduction_pct = round(((raw_total - gated_total) / raw_total * 100.0), 2) if raw_total > 0 else 0.0

    # Global top contributing channels across raw alerted rows
    alert_mask = raw_alert == 1
    if alert_mask.any():
        mean_mse = per_ch_mse_all[alert_mask].mean(axis=0)
    else:
        mean_mse = per_ch_mse_all.mean(axis=0)
    global_order = np.argsort(-mean_mse)
    global_sum = float(np.clip(mean_mse.sum(), 1e-12, None))
    top_global = [
        {"channel": feature_names[idx], "mean_mse": round(float(mean_mse[idx]), 5), "share_pct": round(float(mean_mse[idx] / global_sum * 100.0), 2)}
        for idx in global_order[:5]
    ]

    metrics = {
        "track": track_name,
        "n_features": n_feat,
        "feature_names": feature_names,
        "duration_seconds": round(time.perf_counter() - t0, 2),
        "if_val_p97_threshold": round(if_thresh, 6),
        "ae_val_p97_threshold": round(ae_thresh, 6),
        "lstm_train_losses": train_losses,
        "raw_alerts_total": raw_total,
        "context_gated_alerts_total": gated_total,
        "false_alarm_reduction_pct": reduction_pct,
        "status_breakdown": {k: int(v) for k, v in status_counts.items()},
        "top_contributing_channels_on_alerts": top_global,
        "eval_reference_label": val_label_col,
        "full_timeline_metrics": {
            "isolation_forest": safe_metrics(eval_full_label, if_scores, if_raw_alert),
            "lstm_autoencoder": safe_metrics(eval_full_label, ae_scores, ae_raw_alert),
        },
        "test_split_metrics": {
            "isolation_forest": safe_metrics(eval_full_label[val_end:], if_scores[val_end:], if_raw_alert[val_end:]),
            "lstm_autoencoder": safe_metrics(eval_full_label[val_end:], ae_scores[val_end:], ae_raw_alert[val_end:]),
        },
    }
    log.info(
        "  [%s] Done in %.2fs | raw alerts=%d -> context-gated=%d (%.1f%% gated)",
        track_name,
        metrics["duration_seconds"],
        raw_total,
        gated_total,
        reduction_pct,
    )
    return track_out, metrics


def main() -> None:
    set_seeds(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if not COMBINED_CSV.exists():
        raise FileNotFoundError(f"Expected dataset not found: {COMBINED_CSV}")

    df = pd.read_csv(COMBINED_CSV, parse_dates=["time_tag"]).set_index("time_tag").sort_index()
    n = len(df)
    log.info("Loaded %s (%d rows x %d cols) — strictly preserving ALL rows.", COMBINED_CSV.name, n, df.shape[1])

    # Strict chronological 70/15/15 split
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    split_col = np.array(["train"] * train_end + ["val"] * (val_end - train_end) + ["test"] * (n - val_end))

    # Build Track A: Real GOES (log10 positive fluxes + magnetometer vectors)
    real_features = pd.DataFrame(index=df.index)
    for col in REAL_MAG_COLS:
        real_features[col] = pd.to_numeric(df[col], errors="coerce")
    for col in REAL_LOG_COLS:
        raw_v = pd.to_numeric(df[col], errors="coerce")
        real_features[f"log10_{col}"] = np.log10(np.clip(raw_v.values, 1e-12, None))

    # Build Track B: [sim] Housekeeping
    hk_features = df[HOUSEKEEPING_COLS].apply(pd.to_numeric, errors="coerce").copy()

    # Context columns (NEVER passed as model inputs!)
    context_df = pd.DataFrame(
        {
            "in_xray_flare": pd.to_numeric(df["in_xray_flare"], errors="coerce").fillna(0).astype(int),
            "mag_arcjet_flag": pd.to_numeric(df["mag_arcjet_flag"], errors="coerce").fillna(0).astype(int),
            "xray_electron_contam": pd.to_numeric(df["xray_electron_contam"], errors="coerce").fillna(0).astype(int),
            "is_proton_obs": pd.to_numeric(df["is_proton_obs"], errors="coerce").fillna(0).astype(int),
            "is_electron_obs": pd.to_numeric(df["is_electron_obs"], errors="coerce").fillna(0).astype(int),
            "is_eclipse": pd.to_numeric(df["is_eclipse"], errors="coerce").fillna(0).astype(int),
            "hk_anomaly_flag": pd.to_numeric(df["hk_anomaly_flag"], errors="coerce").fillna(0).astype(int),
        },
        index=df.index,
    )

    real_out, real_metrics = run_track("real_goes", real_features, train_end, val_end, context_df, "in_xray_flare")
    hk_out, hk_metrics = run_track("housekeeping_sim", hk_features, train_end, val_end, context_df, "hk_anomaly_flag")

    # Combine into unified scored parquet (all 10,078 rows preserved!)
    meta_out = pd.DataFrame({"split": split_col}, index=df.index)
    alerts_df = pd.concat([meta_out, context_df, real_out, hk_out], axis=1)
    alerts_df.index.name = "time_tag"
    assert len(alerts_df) == n, "Row count changed — strict preservation violated!"

    parquet_path = OUTPUTS_DIR / "round3_alerts.parquet"
    alerts_df.to_parquet(parquet_path)
    log.info("Saved %s (%d rows x %d cols)", parquet_path, len(alerts_df), alerts_df.shape[1])

    config = {
        "seed": SEED,
        "seq_len": SEQ_LEN,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LR,
        "threshold_percentile_val": THRESHOLD_PCTL,
        "split_indices": {"train_end": train_end, "val_end": val_end, "total_rows": n},
        "split_ranges_utc": {
            "train": [str(df.index[0]), str(df.index[train_end - 1])],
            "val": [str(df.index[train_end]), str(df.index[val_end - 1])],
            "test": [str(df.index[val_end]), str(df.index[-1])],
        },
        "tracks": {
            "real_goes": list(real_features.columns),
            "housekeeping_sim": list(hk_features.columns),
        },
    }
    (MODELS_DIR / "round3_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metrics_payload = {
        "generated_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "input_dataset": str(COMBINED_CSV.relative_to(BASE_DIR)).replace("\\", "/"),
        "rows_preserved": n,
        "rows_dropped": 0,
        "split_strategy": "chronological_70_15_15",
        "scaler_fit_partition": "train_only",
        "split_ranges_utc": config["split_ranges_utc"],
        "models_used": ["IsolationForest", "PyTorch_LSTM_Autoencoder"],
        "tracks": {
            "real_goes": real_metrics,
            "housekeeping_sim": hk_metrics,
        },
    }
    metrics_path = OUTPUTS_DIR / "metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    log.info("Saved %s", metrics_path)


if __name__ == "__main__":
    main()
