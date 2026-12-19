# Round 2 — Interactive Data Visualization Dashboard (PS03)

**App File:** `app/dashboard.py`  
**Stack:** Streamlit 1.50 + Plotly 7.1 + Pandas + NumPy  
**Data Sources:**
- Real NOAA SWPC GOES-18 & GOES-19 telemetry (`data/processed/goes_telemetry_cleaned.csv`, `10,078 × 29`)
- Optional Combined view with simulated internal housekeeping (`data/processed/goes_plus_housekeeping_telemetry.csv`, `10,078 × 46`, explicitly tagged `[sim]`)

## Run Locally
```powershell
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

## Dashboard Views Included
1. **Pinned Round 1 Insight Cards:** Coverage (`10,078` rows, `0` duplicates), Magnetometer Integrity (`0.000524 nT` MAE), Solar Flares (`32` flares / `655 min`), Operational Flags (`148 min` arcjet, `8,233 min` electron contam), and Multi-Rate Cadence (`~80%` structural 5-min downlink gaps).
2. **Multi-Channel Telemetry Time Series:** Stacked Plotly subplots with shared UTC axis, smart downsampling for fast rendering, batched shaded event bands (`mag_arcjet_flag`, `in_xray_flare`, `xray_electron_contam`), log₁₀ toggle, and 5-min downlink cadence markers (`is_proton_obs` / `is_electron_obs`).
3. **Baseline vs. Flagged Comparison:** Interactive Box / Violin plot + summary statistics table (explicitly labeled as operational context, not ground-truth fault labels).
4. **Operational Flag Timeline & Channel-Contribution Placeholder:** Hourly flag-minute bar timeline + 60-min rolling `|z|`-score proxy bar chart ready for Round 3 ML attributions.
5. **Interactive Cross-Channel Correlation Matrix:** Live Pearson / Spearman heatmap over the filtered UTC window with log₁₀ transform support for radiation fluxes.
6. **Filtered Data Preview & CSV Export:** Inspect first 200 rows and download the filtered slice as CSV.
