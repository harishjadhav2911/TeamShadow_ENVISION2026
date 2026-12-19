# ORBITAL INSIGHT — Demo Guide (3–5 Minutes)

## 1. Two-Terminal Startup

**Terminal 1 — FastAPI Backend:**
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8000
```
Verify: open `http://127.0.0.1:8000/health` (expect `"status": "ok"`, `"rows_loaded": 10078`) or Swagger docs at `http://127.0.0.1:8000/docs`.

**Terminal 2 — Streamlit Dashboard:**
```powershell
# Optional override if running API on a different host/port:
# $env:ORBITAL_INSIGHT_API_URL="http://127.0.0.1:8000"
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

---

## 2. Suggested 3–5 Minute Demo Sequence

1. **Overview & Provenance (30 s)**
   - Point to the **Pinned Round 1 Insights** cards (`10,078` rows, `0` duplicates, `0.000524 nT` mag norm MAE, `32` flares / `655 min`, `148 min` arcjet, `~80%` 5-min downlink gaps).
   - Emphasize: **live NOAA SWPC GOES-18 & GOES-19 data**, zero rows dropped for 5-min cadence mismatch, and anomalies are **investigation signals — not confirmed hardware failures**.
   - Show the sidebar **FastAPI Backend** badge: `Connected / healthy`.

2. **Section 1 & 2 — Multi-Channel Time Series & Context Comparison (60 s)**
   - Keep **Dataset View** on `Real GOES-18/19 Only (NOAA SWPC)`.
   - Toggle **Arcjet thruster flag**, **Solar flare windows**, and **5-min downlink markers** (`is_proton_obs` / `is_electron_obs`) to show how native observations differ from interpolated minutes.
   - Scroll to **Section 2** (Box/Violin plot) to compare baseline vs. flare/arcjet distributions.

3. **Section 3 — Real Anomaly Example (`real_goes`) (60 s)**
   - Highlight KPI strip: `735` raw alerts → **`293` actionable** (**`60.1%` reduction** via context gating).
   - Call out the **highest-scoring saved `ACTIONABLE_UNEXPLAINED` real anomaly**:
     - **Timestamp:** `2026-12-15T21:20:00+00:00` (`split=train`, native 5-min obs `is_proton_obs=1`, `is_electron_obs=1`)
     - **Scores:** LSTM-AE MSE **`6.455430`** (val P97 threshold `1.321759`) | IF **`0.559337`** (val P97 threshold `0.530048`)
     - **Context:** `in_xray_flare=0`, `mag_arcjet_flag=0` (unexplained by cataloged flare or thruster firing)
     - **Top-3 MSE Contributors:** `log10_electron_flux_ge2_mev` (**`61.01%`**), `log10_proton_flux_ge100_mev` (**`19.32%`**), `log10_proton_flux_ge10_mev` (**`17.20%`**)

4. **Track Switch — Simulated Housekeeping Example (`housekeeping_sim`) (45 s)**
   - Switch sidebar **Dataset View** to `Combined: Real GOES + Simulated Housekeeping`.
   - Point out that `[sim]` channels are clearly labeled and strictly separated from real NOAA data.
   - Call out the **highest-scoring saved `ACTIONABLE_UNEXPLAINED` `[sim]` anomaly**:
     - **Timestamp:** `2026-12-17T23:42:00+00:00` (`split=val`, `hk_anomaly_flag=1`)
     - **Scores:** LSTM-AE MSE **`7.057205`** (val P97 threshold `6.633313`) | IF **`0.504991`** (val P97 threshold `0.582908`)
     - **Context:** `in_xray_flare=0`, `mag_arcjet_flag=0`, `is_eclipse=0`
     - **Top-3 MSE Contributors:** `gyro_drift_deg_hr` (**`83.64%`**), `reaction_wheel_rpm` (**`11.84%`**), `memory_usage_pct` (**`1.32%`**)

5. **Operator Triage Demo (`POST /triage`) (45 s)**
   - Expand **`Live API Anomalies & Operator Triage (Optional)`** under Section 3.
   - Keep status filter on `ACTIONABLE_UNEXPLAINED`.
   - Pick an anomaly ID (e.g., `real_goes:2026-12-15T21:20:00+00:00`), choose **`escalate`** (or `ack` / `dismiss`), enter a brief note (e.g., `"Verify electron/proton spike with ground station"`), and click **Submit Triage**.
   - Show the confirmation banner and the persisted entry appearing in **Recent Triage Log** (`outputs/triage_log.jsonl`, separate from `data/raw/` and `data/processed/`).

6. **Offline Fallback Demo (30 s)**
   - Stop Terminal 1 (`Ctrl+C`) and press **`R`** in Streamlit.
   - Show that the sidebar cleanly flips to **`Offline / unavailable — using local files`**, zero fake API data appears, and **all 4 dashboard sections remain fully usable** from local `outputs/round3_alerts.parquet` & `outputs/metrics.json`.

---

## 3. Likely Evaluator Questions & Concise Answers
- **Why are ~80% of proton/electron values missing on the 1-min grid?**  
  They natively downlink every 5 minutes (300 s), not every 1 minute (60 s). Dropping those rows would discard 80% of valid magnetometer/X-ray data; we keep all `10,078` rows and preserve `is_proton_obs` / `is_electron_obs` masks.
- **Are the battery, thermal, and reaction-wheel channels real?**  
  No — NOAA public feeds only publish external space-environment and magnetometer data. Internal housekeeping channels are explicitly tagged `simulated_physics_coupled` and `[sim]`, stored separately from the untouched real-only dataset.
- **How do you prevent data leakage?**  
  Strict chronological 70/15/15 split (`train=7,054`, `val=1,512`, `test=1,512`), `StandardScaler` fit exclusively on Train (`n_samples_seen_=7054`), and thresholds calibrated at validation P97. *(We transparently disclose that Round 1 preprocessing used two-sided time-linear interpolation for short/5-min gaps and recommend causal forward-fill + measurement-age features for live streaming.)*
- **Why is test AUROC `N/A` on `housekeeping_sim` and `~0.41` on `real_goes`?**  
  On `housekeeping_sim`, all 3 injected anomalies lie in `train`/`val` (`0` positives in `test`). On `real_goes`, unsupervised detectors respond to proton, electron, and magnetometer anomalies outside solar flare windows — reinforcing that context flags are not ground-truth fault labels.
- **Are the models genuinely trained and reproducible?**  
  Yes — Phase 2A verified `load_state_dict(strict=True)` and re-ran full forward-pass inference across all `10,078` rows on both tracks with `0` alert mismatches and `100.00%` top-1 channel match (max score diff `<= 9.54e-07`, float32 rounding).
