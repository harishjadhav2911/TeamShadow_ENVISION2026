# Round 1 Data-Quality Summary & Key Findings

## 1. Data Source & Scraping Summary
- **Source:** NOAA Space Weather Prediction Center (SWPC) — live GOES Primary operational satellite telemetry (`https://services.swpc.noaa.gov/json/goes/primary/`)
- **Scraper Script:** `scrape_telemetry.py` (dynamic HTML feed discovery, retry/backoff session, rate limiting, SHA-256 manifest)
- **Discovered Feeds:** 43 JSON endpoints
- **Time Window (UTC):** `2026-12-12 09:01:00+00:00` to `2026-12-19 08:58:00+00:00` (7 days)
- **Spacecraft Mapping:**
  - **GOES-19** (72.5° W): Magnetometers (`He`, `Hp`, `Hn`, `total`, `arcjet_flag`), Integral Electrons (`>=2 MeV`)
  - **GOES-18** (137.0° W): Solar X-Ray Flux (`0.05–0.4 nm` & `0.1–0.8 nm`), Integral Protons (`>=1` to `>=500 MeV`)
- **Reference Events:** 32 cataloged NOAA X-ray solar flares (`xray_flares_7d.json`)

## 2. Raw Data Audit (Duplicates, Dtypes & Timestamp Consistency)

| Subsystem | Raw Rows | Unique Timestamps | Native Cadence | Invalid Timestamps | Exact Duplicates | Key Duplicates | Timestamp Gaps | Max Gap (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Magnetometers (`GOES-19`) | 10,076 | 10,076 | 60 s | 0 | 0 | 0 | 2 | 120 |
| X-Rays (`GOES-18`, 2 bands) | 20,150 | 10,075 | 60 s | 0 | 0 | 0 | 2 | 120 |
| Integral Protons (`GOES-18`, 8 bands) | 16,096 | 2,012 | 300 s | 0 | 0 | 0 | 2 | 600 |
| Integral Electrons (`GOES-19`, 1 band) | 2,013 | 2,013 | 300 s | 0 | 0 | 0 | 1 | 600 |

- **Merged Raw Wide Table:** `10,078 rows × 26 columns` (`data/raw/goes_telemetry_raw.csv`)
- **Duplicates / Malformed Timestamps:** `0` exact duplicates, `0` duplicate timestamps, `0` invalid timestamps.
- **Physical Consistency Check:** Magnetometer vector norm `|mag_total_nT - sqrt(He² + Hp² + Hn²)|` yielded:
  - Mean Absolute Error: **`0.000524 nT`**
  - Max Absolute Error: **`0.063216 nT`**
  - Rows exceeding `1.0 nT` discrepancy: **`0`**

## 3. Missing-Value Analysis & Documented Cleaning Method

| Channel Group | Missing Before Imputation | Root Cause | Cleaning / Imputation Method | Missing After |
| :--- | :---: | :--- | :--- | :---: |
| Magnetometers (`mag_*_nT`) | 2 (0.020%) | Isolated 1-min dropouts | Time-based linear interpolation (limit 15m) + edge fill | 0 (0.0%) |
| X-Ray Flux (`xray_*`) | 3 (0.030%) | Isolated 1-min dropouts | Non-positive check (`0` replaced) + time-linear interpolation (limit 15m) | 0 (0.0%) |
| Integral Protons (`proton_*`) | 8,066 (80.036%) | **Structural multi-rate mismatch** (5-min vs 1-min grid) | Time-linear interpolation (limit 30m); `is_proton_obs` mask preserved | 0 (0.0%) |
| Integral Electrons (`electron_*`) | 8,065 (80.026%) | **Structural multi-rate mismatch** (5-min vs 1-min grid) | Time-linear interpolation (limit 30m); `is_electron_obs` mask preserved | 0 (0.0%) |
| Discrete Flags (`mag_arcjet_flag`, `xray_electron_contam`) | 2–3 (≤0.03%) | Aligned to raw dropout rows | Normalized to binary `0/1` and forward/backward filled | 0 (0.0%) |

- **Invalid non-positive radiation/X-ray readings replaced:** `0`
- **Out-of-range magnetometer readings (`≤0` or `>5000 nT`) replaced:** `0`
- **Final Cleaned Dataset:** `data/processed/goes_telemetry_cleaned.csv` (`10,078 rows × 29 columns`, **`0` remaining nulls**)

## 4. Time-Based Feature Engineering Summary
Saved in `data/processed/goes_telemetry_featured.csv` (`10,078 rows × 135 columns`):
- **Cyclical UTC Encodings:** `hour_utc`, `day_of_week`, `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `elapsed_hours`
- **Skew-Correction Transforms:** `log10` transforms of X-ray, proton, and electron flux channels
- **Physical Ratios:** `xray_hardness_ratio`, `mag_hp_to_total_ratio`, `proton_ge10_to_ge1_ratio`
- **Temporal Dynamics:** 1-min and 5-min deltas (`diff1`, `diff5`), 15-min and 60-min lags (`lag15`, `lag60`)
- **Rolling Window Statistics:** 15m, 60m, and 360m rolling mean/std, plus 60m rolling z-score (`rzscore_60m`)
- **Validation-Only Labels (exclude from unsupervised model inputs):** `in_xray_flare`, `flare_max_class`

## 5. Key Findings
1. **Multi-Rate Telemetry Needs Modality-Aware Imputation:** The 80% NaN rate in particle flux channels is caused by 5-minute downlink cadence, not sensor failure. Dropping NaN rows would discard 80% of high-frequency magnetometer and X-ray telemetry.
2. **Real Operational & Space-Weather Signals Are Present:**
   - **Arcjet thruster flag (`mag_arcjet_flag = 1`):** Active for **148 minutes (1.47%)** — a known spacecraft operational disturbance source.
   - **X-ray electron contamination flag (`xray_electron_contam = 1`):** Active for **8,233 minutes (81.69%)**.
   - **Cataloged solar flares:** **32 flares** overlapping **655 minutes (6.50%)** of the timeline, producing clear multi-decade X-ray spikes.
3. **Diurnal Baseline Shift in Magnetometer:** Geostationary orbit creates a smooth ~24-hour cycle in `mag_total_nT`, proving why cyclical UTC encodings (`hour_sin`, `hour_cos`) are essential to avoid false alerts.
4. **Heavy-Tailed Distributions Require Log Scaling:** X-ray and energetic particle fluxes remain right-skewed even after `log10` transformation, confirming why adaptive/windowed multivariate detectors are superior to fixed global thresholds.
5. **Recommended Split for Round 3 Modeling:** Use a strict **chronological 70% / 15% / 15% split** and fit all scalers on the training partition only.

## 6. Generated Artifacts
- `scrape_telemetry.py` — Live NOAA SWPC GOES telemetry web scraper
- `preprocess_telemetry.py` — Automated cleaning, auditing & feature engineering pipeline
- `round1_eda.ipynb` — Executed Round 1 EDA notebook (28 cells, embedded plots & tables)
- `data/raw/goes_telemetry_raw.csv` & `data/raw/scrape_manifest.json` — Raw scraped data & provenance manifest
- `data/processed/goes_telemetry_cleaned.csv` — Cleaned uniform 1-min telemetry (`10,078 × 29`, 0 nulls)
- `data/processed/goes_telemetry_featured.csv` — Feature-engineered modeling table (`10,078 × 135`)
- `data/processed/preprocessing_report.json` — Machine-readable audit report
- `figures/` — 7 high-resolution EDA plots (`01_missingness_audit.png` through `07_diurnal_cycle.png`)
