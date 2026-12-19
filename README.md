# PS03 — Spacecraft Anomaly Intelligence

End-to-end satellite telemetry scraping, exploratory data analysis, monitoring dashboard, and anomaly-detection-ready feature store built on **live NOAA SWPC GOES-18 & GOES-19** geostationary satellite telemetry (plus optional physics-coupled simulated internal housekeeping channels).

## Project Structure

```text
Roiund1-EDA/
├── src/                                    # Reusable Python pipeline modules
│   ├── scrape_telemetry.py                 # Live NOAA SWPC GOES-18/19 web scraper
│   ├── preprocess_telemetry.py             # Cleaning, validation & 135-feature builder
│   ├── generate_housekeeping_telemetry.py  # Physics-coupled simulated housekeeping generator
│   ├── build_eda_notebook.py               # Programmatic builder for Round 1 EDA notebook
│   └── generate_data_reference_pdf.py      # Judge-ready 4-page PDF report generator
├── app/
│   └── dashboard.py                        # Round 2 interactive Streamlit + Plotly dashboard
├── notebooks/
│   └── round1_eda.ipynb                    # Executed Round 1 EDA notebook (28 cells)
├── data/
│   ├── raw/                                # Raw JSON feeds, per-instrument CSVs & manifest
│   └── processed/                          # Cleaned, featured & combined datasets + reports
├── reports/
│   ├── PS03_Data_Reference_Report.pdf      # Judge-ready Data Reference Report (4 pages)
│   ├── data_quality_summary.md             # Data-quality audit & key findings summary
│   └── figures/                            # 7 high-resolution EDA plots (01..07)
├── archive/
│   └── Round1_Satellite_Telemetry_Submission.zip  # Portable Round 1 submission archive
├── models/                                 # Reserved for Round 3 ML models
├── requirements.txt                        # Pinned Python dependencies
├── .gitignore                              # Git ignore rules
└── README.md                               # This guide
```

## Quick Start

```powershell
# 1. Activate the virtual environment
.\.venv\Scripts\Activate.ps1

# 2. (Round 1) Scrape live 7-day NOAA SWPC GOES telemetry
.\.venv\Scripts\python.exe src/scrape_telemetry.py --window 7-day --satellite primary

# 3. (Round 1) Clean data & engineer 135 time-based features
.\.venv\Scripts\python.exe src/preprocess_telemetry.py

# 4. (Optional) Generate physics-coupled simulated housekeeping channels
.\.venv\Scripts\python.exe src/generate_housekeeping_telemetry.py

# 5. (Round 2) Launch the interactive Streamlit + Plotly dashboard
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py

# 6. Regenerate the judge-ready PDF Data Reference Report
.\.venv\Scripts\python.exe src/generate_data_reference_pdf.py
```

## Data Sources & Provenance
- **Real Operational Telemetry (NOAA SWPC GOES Primary):**
  - Root: `https://services.swpc.noaa.gov/json/goes/primary/`
  - **GOES-19** (72.5° W): Magnetometers (`He`, `Hp`, `Hn`, `total`, `arcjet_flag`), Electrons (`>=2 MeV`)
  - **GOES-18** (137.0° W): Solar X-Ray Flux (`0.05–0.4 nm` & `0.1–0.8 nm`), Integral Protons (`>=1` to `>=500 MeV`), Flare Event Log
- **Simulated Housekeeping Channels (`goes_plus_housekeeping_telemetry.csv`):**
  - Explicitly tagged `simulated_physics_coupled` in `data/processed/housekeeping_generation_manifest.json` and labeled `[sim]` in the dashboard.
  - Original real-only dataset (`data/processed/goes_telemetry_cleaned.csv`) remains completely untouched.
