# ORBITAL INSIGHT — Satellite Telemetry Analysis & Monitoring Platform

**Repository:** `TeamShadow_ENVISION2026`  
**Stack:** Python · Pandas · NumPy · Scikit-learn · PyTorch · FastAPI · Streamlit · Plotly

> **Responsible Interpretation Notice:** Anomaly alerts raised by ORBITAL INSIGHT are **investigation signals**, not confirmed spacecraft hardware failures. Operational and environmental flags (`in_xray_flare`, `mag_arcjet_flag`, `xray_electron_contam`) provide **context only**, not ground-truth fault labels.

---

## 1. Project Overview & Problem Statement
Satellites generate continuous multivariate telemetry where early anomalies often appear as subtle, coupled changes across channels rather than single fixed-threshold breaches. Because spacecraft cannot be physically repaired in orbit and labeled fault examples are rare, operators need:
1. High-integrity, multi-rate telemetry ingestion and auditing.
2. Unsupervised anomaly detection that adapts to orbital cycles and heavy-tailed space weather.
3. Explainable per-channel attribution and context gating to reduce alert fatigue.
4. Interactive visualization and persistent operator triage.

---

## 2. Architecture & Data Flow

```text
NOAA SWPC GOES-18 & GOES-19 Public JSON APIs (7 live feeds, 43 discovered)
        │
        ▼  src/scrape_telemetry.py  (HTTP retry/backoff + SHA-256 manifest)
data/raw/  (JSON feeds, per-instrument CSVs, merged raw CSV, scrape_manifest.json)
        │
        ▼  src/preprocess_telemetry.py  (1-min UTC grid, norm check, imputation, 135 features)
data/processed/
  ├── goes_telemetry_cleaned.csv   (10,078 × 30 incl. time_tag, 0 nulls)
  ├── goes_telemetry_featured.csv  (10,078 × 136 incl. time_tag, 0 nulls)
  └── preprocessing_report.json
        │
        ▼  src/generate_housekeeping_telemetry.py  (physics-coupled [sim] channels)
data/processed/
  ├── goes_plus_housekeeping_telemetry.csv (10,078 × 47 incl. time_tag, 0 nulls)
  └── housekeeping_generation_manifest.json (provenance: simulated_physics_coupled)
        │
        ▼  src/train_round3.py  (chronological 70/15/15, Train-only scaler, IF + LSTM-AE)
models/  (7 saved artifacts: 2 scalers, 2 IForest, 2 PyTorch LSTM-AE, round3_config.json)
outputs/ (round3_alerts.parquet: 10,078 × 58; metrics.json)
        │
        ├──► api/main.py          (FastAPI: /health, /anomalies, /metrics, /triage)
        └──► app/dashboard.py     (Streamlit + Plotly; offline-safe local + live API)
```

---

## 3. Data Sources & Track Separation
- **Real Operational Telemetry (`real_goes`):** Live public feeds from **NOAA Space Weather Prediction Center (SWPC)** (`https://services.swpc.noaa.gov/json/goes/primary/`, no API key required), window **`2026-12-12 09:01 UTC` → `2026-12-19 08:58 UTC`** (`10,078` 1-min rows):
  - **GOES-19** (72.5° W): 3-axis magnetometer (`He`, `Hp`, `Hn`, `total`, `arcjet_flag`), integral electrons (`>=2 MeV`).
  - **GOES-18** (137.0° W): dual-band solar X-ray flux (`0.05–0.4 nm` & `0.1–0.8 nm`, electron correction/contamination flags), integral protons (`>=1` to `>=500 MeV`), and `32` cataloged NOAA solar flares (`655 min / 6.50%`).
  - Verified integrity: `0` duplicates, `0` malformed timestamps, magnetometer vector-norm MAE **`0.000524 nT`** (max `0.063216 nT`).
- **Simulated Housekeeping (`housekeeping_sim`, labeled `[sim]`):** Public NOAA feeds do not include proprietary internal bus telemetry. `src/generate_housekeeping_telemetry.py` generates `16` physics-coupled `[sim]` channels (batteries, bus voltage, temperatures, reaction wheel, gyro drift, CPU/memory, RF signal) stored in a separate file (`goes_plus_housekeeping_telemetry.csv`) while leaving `goes_telemetry_cleaned.csv` untouched. Real and `[sim]` tracks are **never merged or mislabeled**.

---

## 4. Missingness & Observation-Mask Handling
- Isolated 1-minute dropouts were rare: `2` magnetometer rows (`0.02%`) and `3` X-ray rows (`0.03%`).
- The `~80%` NaN rate in proton (`8,066`) and electron (`8,065`) columns on the 1-minute grid is a **structural multi-rate cadence mismatch** (5-minute native downlink), **not spacecraft sensor failure**.
- **Zero rows were dropped.** Modality-aware time-linear interpolation aligned all channels to a uniform 1-minute UTC grid while preserving binary observation masks (`is_mag_missing_raw`, `is_xray_missing_raw`, `is_proton_obs`, `is_electron_obs`).

---

## 5. Round 3 Modeling (Dual-Track, Unsupervised)
Trained in `src/train_round3.py` with a strict **chronological 70% / 15% / 15% split** (`train=7,054`, `val=1,512`, `test=1,512`) and `StandardScaler` fit **exclusively on Train** (`n_samples_seen_=7054`):
- **Isolation Forest** (`n_estimators=200`, `random_state=42`): tabular baseline.
- **PyTorch LSTM Autoencoder** (`seq_len=30`, `hidden_size=32`, `latent_dim=12`, 10 epochs): sequence reconstruction model with per-channel MSE attribution (top-3 contributing channels per timestamp).
- **Thresholds:** Calibrated at the **97th percentile of the Validation split**.
- **Context Gating:** Separates alerts into `ACTIONABLE_UNEXPLAINED`, `CONTEXT_FLARE`, `CONTEXT_ARCJET`, `CONTEXT_INTERPOLATED_CADENCE`, and `NORMAL`.

Verified summary from `outputs/metrics.json` (in-memory inference reproducibility verified across all `10,078` rows: `0` alert mismatches, `100.00%` top-1 channel match):
- **`real_goes`:** `735` raw alerts → **`293` actionable** (`60.14%` gated: `256` interpolated cadence, `152` flare, `34` arcjet). Test AUROC vs. `in_xray_flare`: `0.4261` (IF) / `0.4086` (LSTM-AE).
- **`housekeeping_sim` `[sim]`:** `644` raw alerts → **`464` actionable** (`27.95%` gated: `143` arcjet, `37` flare). Full-timeline AUROC vs. `hk_anomaly_flag`: `0.9305` (IF) / `0.7722` (LSTM-AE, precision `0.9787`). *Test split contains `0` injected `hk_anomaly_flag` positives, so test AUROC/PR-AUC is reported as `null`/`N/A`.*

---

## 6. FastAPI Endpoints (`api/`)
Cached in-memory Parquet loading via `TelemetryStore` (loaded once at startup; never retrains models or modifies raw/processed data):
- **`GET /health`** — API status (`ok` / `degraded`), loaded row count, track/artifact/dataset availability.
- **`GET /anomalies`** — Filterable & paginated (`track`, `split`, `start_utc`, `end_utc`, `status`, `min_score`, `score_field`, `limit`, `offset`) returning scores, thresholds, alert status, top-3 contributing channels, per-channel MSE, and context flags.
- **`GET /metrics`** — Returns `outputs/metrics.json` preserving both tracks.
- **`POST /triage`** — Accepts `anomaly_id` (or `timestamp`) + `track`, `action` (`ack` | `dismiss` | `escalate`), and optional `note`. Persists to `outputs/triage_log.jsonl` (strict Pydantic validation, no arbitrary file paths).
- **`GET /triage`** — Lists recent triage entries filtered by optional `track` and `limit`.

---

## 7. Streamlit Dashboard Features (`app/dashboard.py`)
- Sidebar **Dataset View** switcher (`Real GOES-18/19 Only` vs. `Combined: Real GOES + Simulated Housekeeping [sim]`), channel multi-select, UTC time-range slider, log₁₀ toggle, operational overlay toggles (`mag_arcjet_flag`, `in_xray_flare`, `xray_electron_contam`, 5-min downlink markers), and **FastAPI Backend** status indicator (`Connected / healthy`, `Degraded`, `Offline / unavailable`).
- **Pinned Round 1 Insights** (5 verified metric cards).
- **Section 1:** Multi-channel Plotly time series with batched overlay bands and smart downsampling.
- **Section 2:** Baseline vs. Flagged Box/Violin comparison & summary stats (labeled as operational context, not fault labels).
- **Section 3:** Round 3 context-gated alert KPIs, hourly status breakdown, real per-channel LSTM-AE MSE attribution chart, Top-15 alert table, and optional **Live API Anomalies & Operator Triage** panel (`POST /triage`).
- **Section 4:** Interactive Pearson / Spearman correlation heatmap + filtered CSV download.
- **Offline Safe:** When the FastAPI server is stopped, all local charts and Round 3 views remain fully usable with zero fake API data.

---

## 8. Installation, Launch & Test Commands

```powershell
# 1. Install dependencies (clean UTF-8 requirements.txt)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Run automated test suite (FastAPI + API client)
.\.venv\Scripts\python.exe -m pytest -v tests/

# 3. Terminal 1 — Launch FastAPI backend (Swagger UI: http://127.0.0.1:8000/docs)
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8000

# 4. Terminal 2 — Launch Streamlit dashboard
# Optional: $env:ORBITAL_INSIGHT_API_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

---

## 9. Repository Layout
- `src/` — Scraping, preprocessing, simulated housekeeping generator, notebook/PDF builders, and `train_round3.py`.
- `api/` — Modular FastAPI backend (`config.py`, `schemas.py`, `services.py`, `main.py`).
- `app/` — Streamlit dashboard (`dashboard.py`) and offline-safe HTTP client (`api_client.py`).
- `data/raw/` & `data/processed/` — Untouched NOAA raw feeds, cleaned/featured/combined CSVs, and provenance manifests.
- `models/` — Saved scalers, Isolation Forests, PyTorch LSTM Autoencoders, and `round3_config.json`.
- `outputs/` — `round3_alerts.parquet`, `metrics.json`, and runtime `triage_log.jsonl`.
- `notebooks/`, `reports/`, `tests/` — Executed Round 1 notebook, PDF/markdown reports, figures, and pytest suite.

*(Note: `browser.py` and `archive/Round1_Satellite_Telemetry_Submission.zip` remain untouched from earlier work.)*

---

## 10. Known Limitations
1. **Context flags are not ground-truth hardware faults:** Evaluating unsupervised multi-channel detectors against `in_xray_flare` alone yields modest AUROC (`0.4261` / `0.4086`) because the models also respond to proton, electron, and magnetometer changes outside solar flare windows.
2. **Retrospective preprocessing imputation:** `src/preprocess_telemetry.py` uses two-sided `interpolate(method="time", limit_direction="both")` and `.bfill()` for short/5-min gaps (minor local lookahead). Production streaming inference should use causal forward-fill plus measurement-age features (`minutes_since_last_obs`).
3. **`housekeeping_sim` test slice:** All 3 injected `[sim]` anomalies fall in `train`/`val`, leaving `0` positives in `test` (`auroc: null`).
4. **Initial warm-up backfill:** Minutes `0..28` in `train` copy window `29` so all `10,078` rows are preserved.
5. **Cosmetic Plotly notices:** Streamlit logs minor deprecation notices recommending `config` for a few chart kwargs; no functional impact.
