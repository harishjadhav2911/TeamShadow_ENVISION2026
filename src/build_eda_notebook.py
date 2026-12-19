"""Generate the Round 1 Satellite Telemetry EDA Jupyter Notebook (round1_eda.ipynb)."""

import nbformat as nbf
from pathlib import Path

nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    },
    "language_info": {
        "name": "python",
        "version": "3.9",
    },
}

cells = []


def md(text: str):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(src: str):
    cells.append(nbf.v4.new_code_cell(src.strip()))


# Title
md("""
# Round 1: Satellite Telemetry Data Scraping & Exploratory Data Analysis (EDA)

**Project:** Satellite Telemetry Anomaly Detection & Monitoring (24-Hour Datathon)  
**Data Source:** Live operational geostationary satellite telemetry scraped from **NOAA SWPC GOES** public JSON feeds (`https://services.swpc.noaa.gov/json/goes/primary/`) via `scrape_telemetry.py`  
**Window:** 7-day rolling operational window (1-minute unified UTC timeline)

### Objectives
1. Load and inspect the scraped telemetry records and define the physical meaning of every parameter.
2. Audit data types, missing values, duplicate records, and timestamp consistency across instruments.
3. Document cleaning of invalid readings and modality-aware missing-value imputation (distinguishing true dropouts from multi-rate sampling).
4. Plot telemetry channels over time and inspect spikes, shifts, thruster firings (`arcjet_flag`), and solar flare events.
5. Study parameter distributions and cross-channel correlations (Pearson & Spearman).
6. Prepare and verify time-based features and a chronological split strategy for anomaly detection modeling.
""")

# Section 1: Setup & Load
md("## 1. Setup & Data Loading")
code("""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

sns.set_theme(style="whitegrid", palette="deep", context="notebook")
plt.rcParams["figure.dpi"] = 120
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.titleweight"] = "bold"

RAW_DIR = Path("../data/raw")
PROC_DIR = Path("../data/processed")
FIG_DIR = Path("../reports/figures")
FIG_DIR.mkdir(exist_ok=True)

df_raw = pd.read_csv(RAW_DIR / "goes_telemetry_raw.csv", parse_dates=["time_tag"])
df_clean = pd.read_csv(PROC_DIR / "goes_telemetry_cleaned.csv", parse_dates=["time_tag"]).set_index("time_tag")
df_feat = pd.read_csv(PROC_DIR / "goes_telemetry_featured.csv", parse_dates=["time_tag"]).set_index("time_tag")

with open(PROC_DIR / "preprocessing_report.json", encoding="utf-8") as f:
    prep_report = json.load(f)
with open(RAW_DIR / "instrument_sources.json", encoding="utf-8") as f:
    inst_sources = json.load(f)[0]
with open(RAW_DIR / "satellite_longitudes.json", encoding="utf-8") as f:
    sat_lons = {row["satellite"]: row["longitude"] for row in json.load(f)}
with open(RAW_DIR / "xray_flares_7d.json", encoding="utf-8") as f:
    flares = json.load(f)

print(f"Raw merged shape     : {df_raw.shape}")
print(f"Cleaned shape        : {df_clean.shape}")
print(f"Featured shape       : {df_feat.shape}")
print(f"Time span (UTC)      : {df_clean.index.min()}  ->  {df_clean.index.max()}")
print(f"Cataloged X-ray flares in window: {len(flares)}")
print("\\nPrimary Instrument Sources:")
for k in ["magnetometers", "xrays", "protons", "electrons"]:
    sat_id = inst_sources[k]["primary"]
    print(f"  - {k:14s}: GOES-{sat_id} (lon = {sat_lons.get(sat_id)}° W)")
""")

md("""
**Observation:** We successfully scraped a complete 7-day operational telemetry stream spanning **10,078 one-minute UTC timestamps** across four satellite subsystems served by two primary geostationary spacecraft:
- **GOES-19** (72.5° W longitude) provides **magnetometer** and **electron flux** telemetry.
- **GOES-18** (137.0° W longitude) provides **X-ray flux** and **proton flux** telemetry.

In addition, **32 real cataloged X-ray solar flare events** occurred inside this exact window, giving us valuable physical ground-truth context for validating unusual telemetry spikes.
""")

# Section 2: Parameter Dictionary
md("## 2. Parameter Inspection & Telemetry Dictionary")
code("""
param_dict = pd.DataFrame([
    ("time_tag", "UTC timestamp", "1 min grid", "Synchronized observation timestamp (ISO-8601 UTC)"),
    ("mag_he_nT", "nT", "1 min", "Earthward magnetic field vector component (GOES-19)"),
    ("mag_hp_nT", "nT", "1 min", "Northward / poleward magnetic field component (parallel to Earth spin axis)"),
    ("mag_hn_nT", "nT", "1 min", "Eastward / normal magnetic field component"),
    ("mag_total_nT", "nT", "1 min", "Total magnetic field magnitude: sqrt(He² + Hp² + Hn²)"),
    ("mag_arcjet_flag", "binary (0/1)", "1 min", "Arcjet thruster firing flag — operational disturbance source"),
    ("xray_flux_0_05_0_4nm", "W/m²", "1 min", "Corrected short-wavelength solar X-ray flux (hard band)"),
    ("xray_flux_0_1_0_8nm", "W/m²", "1 min", "Corrected long-wavelength solar X-ray flux (flare classification band)"),
    ("xray_obs_flux_0_05_0_4nm", "W/m²", "1 min", "Raw observed short-band X-ray flux prior to electron correction"),
    ("xray_obs_flux_0_1_0_8nm", "W/m²", "1 min", "Raw observed long-band X-ray flux prior to electron correction"),
    ("xray_e_corr_*", "W/m²", "1 min", "Estimated energetic electron contamination correction term"),
    ("xray_electron_contam", "binary (0/1)", "1 min", "Flag indicating possible electron contamination of X-ray detector"),
    ("proton_flux_ge1..500_mev", "pfu (p/cm²·s·sr)", "5 min", "Integral solar proton flux above 1, 5, 10, 30, 50, 60, 100, 500 MeV"),
    ("electron_flux_ge2_mev", "e/cm²·s·sr", "5 min", "Integral high-energy (>=2 MeV) electron flux (surface-charging risk)"),
], columns=["Parameter", "Unit", "Native Cadence", "Physical Meaning"])

pd.set_option("display.max_colwidth", 100)
display(param_dict)
display(df_raw.head(6).T)
""")

md("""
**Interpretation:** Each subsystem monitors a distinct physical aspect of spacecraft health and environment:
- **Magnetometer (`He`, `Hp`, `Hn`, `total`)** tracks the geomagnetic field surrounding the spacecraft; sudden dips/spikes signal geomagnetic substorms or onboard **arcjet thruster firings** (`mag_arcjet_flag`).
- **X-ray flux (`0.05–0.4 nm` & `0.1–0.8 nm`)** captures solar flares over multiple orders of magnitude (A/B/C/M/X classes), driving upper-atmosphere ionization and radio blackouts.
- **Proton & electron fluxes** measure energetic radiation hazards linked to solar particle events and spacecraft surface/internal charging.
""")

# Section 3: Data Quality Audit
md("## 3. Data Types, Missing Values, Duplicates & Timestamp Consistency")
code("""
audit_df = pd.DataFrame.from_dict(prep_report["instrument_audits"], orient="index")
display(audit_df[["rows", "unique_timestamps", "expected_cadence_sec", "invalid_timestamps",
                  "exact_duplicate_rows", "key_duplicate_rows", "timestamp_gaps", "max_gap_sec"]])

# Missingness breakdown before imputation
miss_df = pd.DataFrame.from_dict(prep_report["missing_before_imputation"], orient="index").sort_values("pct", ascending=False)
print("\\nMissingness Summary BEFORE imputation (on 1-minute unified grid):")
display(miss_df)

fig, ax = plt.subplots(figsize=(10, 5.5))
colors = ["#d9534f" if p > 10 else "#2a9d8f" for p in miss_df["pct"]]
ax.barh(miss_df.index, miss_df["pct"], color=colors)
ax.invert_yaxis()
ax.set_xlabel("Missing Values on 1-Minute Grid (%)")
ax.set_title("Raw Missingness by Telemetry Channel (Red = 5-Min Cadence Structural NaNs)")
for i, (idx, row) in enumerate(miss_df.iterrows()):
    ax.text(row["pct"] + 0.8, i, f"{row['pct']:.2f}% ({int(row['count'])})", va="center", fontsize=8)
ax.set_xlim(0, 98)
plt.tight_layout()
plt.savefig(FIG_DIR / "01_missingness_audit.png", bbox_inches="tight")
plt.show()
""")

md("""
**Key Data-Quality Discovery:**
- **Zero duplicates & zero malformed timestamps** were found across all four raw instrument feeds.
- **True dropouts are extremely rare (< 0.05%)**: only **2 missing timestamps** in Magnetometers (0.02%, max gap 120 s) and **3 missing timestamps** in X-rays (0.03%, max gap 120 s).
- **The ~80% missingness in Protons (8,066 rows) and Electrons (8,065 rows) is NOT sensor failure** — it is a **multi-rate cadence mismatch**. Those instruments natively downlink every **5 minutes (300 s)** rather than every 1 minute (60 s), creating 4 empty 1-minute slots per 5-minute measurement.
- Treating this blindly by dropping rows would throw away 80% of magnetometer and X-ray telemetry! Instead, we apply **modality-aware time-based interpolation** while preserving observation indicator flags (`is_proton_obs`, `is_electron_obs`).
""")

# Section 4: Cleaning & Verification
md("## 4. Invalid Record Cleaning & Imputation Verification")
code("""
mv = prep_report["mag_vector_consistency"]
print("Magnetometer vector-norm consistency check: |total - sqrt(He² + Hp² + Hn²)|")
print(f"  Mean absolute error : {mv['mean_abs_error_nT']:.6f} nT")
print(f"  Max absolute error  : {mv['max_abs_error_nT']:.6f} nT")
print(f"  Rows with error > 1 nT: {mv['rows_gt_1nT_diff']}")
print(f"\\nTotal invalid non-positive flux values replaced: {sum(prep_report['invalid_values_replaced'].values())}")
print(f"Remaining NaNs across entire cleaned dataset     : {prep_report['total_remaining_nulls']}")
print(f"Arcjet thruster flag active minutes              : {prep_report['arcjet_minutes']} ({prep_report['arcjet_minutes']/len(df_clean)*100:.2f}%)")
print(f"X-ray electron contamination flag active minutes : {prep_report['electron_contam_minutes']} ({prep_report['electron_contam_minutes']/len(df_clean)*100:.2f}%)")

# Compare raw vs imputed on a zoomed 2-hour window for 5-min proton flux
sample_slice = slice("2026-12-14 00:00:00+00:00", "2026-12-14 03:00:00+00:00")
raw_idx = df_raw.set_index("time_tag").sort_index()

fig, ax = plt.subplots(figsize=(11, 4))
ax.plot(df_clean.loc[sample_slice].index, df_clean.loc[sample_slice, "proton_flux_ge10_mev"],
        label="Imputed 1-min (time-linear)", color="#1f77b4", linewidth=1.8)
ax.scatter(raw_idx.loc[sample_slice].dropna(subset=["proton_flux_ge10_mev"]).index,
           raw_idx.loc[sample_slice].dropna(subset=["proton_flux_ge10_mev"])["proton_flux_ge10_mev"],
           color="#d62728", s=32, zorder=5, label="Native 5-min raw observations")
ax.set_title("Verification of Modality-Aware Time Interpolation: Proton Flux (>=10 MeV)")
ax.set_ylabel("Proton Flux (pfu)")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "02_imputation_verification.png", bbox_inches="tight")
plt.show()
""")

md("""
**Verification:**
- The magnetometer vector norm satisfies $B_{total} = \\sqrt{H_e^2 + H_p^2 + H_n^2}$ to within **0.0005 nT mean error** (max 0.063 nT, zero rows > 1 nT), confirming high internal sensor integrity.
- **Zero invalid non-positive radiation/X-ray readings** required replacement in this 7-day window, and **0 missing values** remain after documented time-based linear interpolation.
- The zoomed verification plot confirms that time-linear interpolation smoothly connects native 5-minute proton telemetry points without introducing artificial step artifacts.
""")

# Section 5: Time-Series Exploration & Spike/Shift Inspection
md("## 5. Multi-Channel Time-Series Analysis & Anomaly/Shift Inspection")
code("""
fig, axes = plt.subplots(4, 1, figsize=(14, 12), sharex=True)

# 1. Magnetometer total & Hp
axes[0].plot(df_clean.index, df_clean["mag_total_nT"], label="Total B (nT)", color="#1d3557", linewidth=1.0)
axes[0].plot(df_clean.index, df_clean["mag_hp_nT"], label="Hp Poleward (nT)", color="#457b9d", linewidth=0.9, alpha=0.85)
arc = df_clean[df_clean["mag_arcjet_flag"] == 1]
if not arc.empty:
    axes[0].scatter(arc.index, arc["mag_total_nT"], color="#e63946", s=10, label=f"Arcjet Flag ({len(arc)} min)", zorder=5)
axes[0].set_ylabel("Field (nT)")
axes[0].set_title("GOES-19 Magnetometer Telemetry (Diurnal Cycle & Arcjet Thruster Events)")
axes[0].legend(loc="upper right", ncol=3, fontsize=9)

# 2. X-ray Flux (log scale) with solar flare shading
axes[1].plot(df_clean.index, df_clean["xray_flux_0_1_0_8nm"], label="Long 0.1–0.8 nm", color="#e76f51", linewidth=1.0)
axes[1].plot(df_clean.index, df_clean["xray_flux_0_05_0_4nm"], label="Short 0.05–0.4 nm", color="#2a9d8f", linewidth=0.8, alpha=0.8)
for i, fl in enumerate(flares):
    b = pd.to_datetime(fl["begin_time"], utc=True)
    e = pd.to_datetime(fl["end_time"], utc=True)
    axes[1].axvspan(b, e, color="#f4a261", alpha=0.22, label="NOAA Flare Window" if i == 0 else None)
axes[1].set_yscale("log")
axes[1].set_ylabel("Flux (W/m²)")
axes[1].set_title(f"GOES-18 Solar X-Ray Flux (Log Scale) with {len(flares)} Cataloged Flares")
axes[1].legend(loc="upper right", ncol=3, fontsize=9)

# 3. Proton Flux (log scale)
axes[2].plot(df_clean.index, df_clean["proton_flux_ge1_mev"], label=">=1 MeV", color="#264653", linewidth=0.9)
axes[2].plot(df_clean.index, df_clean["proton_flux_ge10_mev"], label=">=10 MeV", color="#e9c46a", linewidth=0.9)
axes[2].plot(df_clean.index, df_clean["proton_flux_ge100_mev"], label=">=100 MeV", color="#d62828", linewidth=0.9)
axes[2].set_yscale("log")
axes[2].set_ylabel("Proton Flux (pfu)")
axes[2].set_title("GOES-18 Integral Proton Flux (Radiation Environment)")
axes[2].legend(loc="upper right", ncol=3, fontsize=9)

# 4. Electron Flux (>=2 MeV, log scale)
axes[3].plot(df_clean.index, df_clean["electron_flux_ge2_mev"], label=">=2 MeV Electrons", color="#6a4c93", linewidth=1.0)
axes[3].set_yscale("log")
axes[3].set_ylabel("Electron Flux")
axes[3].set_xlabel("UTC Time")
axes[3].set_title("GOES-19 High-Energy Electron Flux (>=2 MeV, Surface Charging Indicator)")
axes[3].legend(loc="upper right", fontsize=9)
axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))

plt.tight_layout()
plt.savefig(FIG_DIR / "03_multichannel_timeseries.png", bbox_inches="tight")
plt.show()
""")

md("""
**Observations from Multi-Channel Time Series:**
- **Magnetometer:** Shows a pronounced **~24-hour diurnal cycle** caused by Earth's magnetosphere rotating past the spacecraft in geostationary orbit. Overlaid red markers highlight **148 minutes of active arcjet thruster firings**, which create localized operational perturbations.
- **X-ray Flux:** Exhibits sharp, multi-order-of-magnitude spikes that align closely with the **32 NOAA cataloged solar flare windows** (shaded amber), especially visible in the short `0.05–0.4 nm` band.
- **Electron & Proton Fluxes:** Display slower, broader shifts and baseline modulations alongside localized bursts — demonstrating why **single fixed thresholds** either miss subtle regime shifts or trigger excessive false alarms.
""")

# Spike detection inspection via rolling z-score
code("""
z_cols = [
    ("mag_total_nT_rzscore_60m", "Mag Total (|z|>3)"),
    ("log10_xray_flux_0_1_0_8nm_rzscore_60m", "log10 X-Ray Long (|z|>3)"),
    ("log10_xray_flux_0_05_0_4nm_rzscore_60m", "log10 X-Ray Short (|z|>3)"),
    ("log10_proton_flux_ge10_mev_rzscore_60m", "log10 Proton >=10 MeV (|z|>3)"),
    ("log10_electron_flux_ge2_mev_rzscore_60m", "log10 Electron >=2 MeV (|z|>3)"),
]

spike_summary = []
for col, label in z_cols:
    vals = df_feat[col]
    n_3 = int((vals.abs() > 3).sum())
    n_4 = int((vals.abs() > 4).sum())
    peak_idx = vals.abs().idxmax()
    spike_summary.append({
        "Channel": label,
        "|z|>3 (min)": n_3,
        "|z|>3 (%)": round(n_3 / len(vals) * 100, 2),
        "|z|>4 (min)": n_4,
        "Peak |z|": round(float(vals.abs().max()), 2),
        "Peak Time (UTC)": str(peak_idx),
    })

display(pd.DataFrame(spike_summary))

# Plot top flare event zoom if available
flare_df = pd.DataFrame(flares)
if not flare_df.empty and "max_xrlong" in flare_df.columns:
    top_fl = flare_df.sort_values("max_xrlong", ascending=False).iloc[0]
    t0 = pd.to_datetime(top_fl["begin_time"], utc=True) - pd.Timedelta(minutes=30)
    t1 = pd.to_datetime(top_fl["end_time"], utc=True) + pd.Timedelta(minutes=30)
    zoom = df_feat.loc[t0:t1]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(zoom.index, zoom["xray_flux_0_1_0_8nm"], color="#e76f51", label="0.1–0.8 nm (Long)")
    ax.plot(zoom.index, zoom["xray_flux_0_05_0_4nm"], color="#2a9d8f", label="0.05–0.4 nm (Short)")
    ax.axvspan(pd.to_datetime(top_fl["begin_time"], utc=True), pd.to_datetime(top_fl["end_time"], utc=True),
               color="#f4a261", alpha=0.25, label=f"Flare {top_fl['max_class']}")
    ax.set_yscale("log")
    ax.set_title(f"Zoom on Strongest Flare Event in Window: {top_fl['max_class']} ({top_fl['max_time']})")
    ax.set_ylabel("X-Ray Flux (W/m²)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "04_top_flare_zoom.png", bbox_inches="tight")
    plt.show()
""")

md("""
**Spike Inspection:**
Using a 60-minute rolling z-score (`|z| > 3` and `|z| > 4`) reveals clear transient anomalies across both magnetic and radiation channels — including sharp bursts during the strongest X-ray flare event of the week. Because these anomalies occur over localized time windows and often co-vary across wavelengths (e.g., short-band X-ray spikes faster and steeper than long-band), **multivariate rolling/windowed anomaly detectors** (Round 3: Isolation Forest / Autoencoder / LSTM) are well suited here.
""")

# Section 6: Distributions & Correlations
md("## 6. Distribution & Skewness Analysis")
code("""
dist_cols = [
    ("mag_total_nT", "Mag Total (nT)"),
    ("mag_hp_nT", "Mag Hp (nT)"),
    ("mag_he_nT", "Mag He (nT)"),
    ("log10_xray_flux_0_1_0_8nm", "log10 X-Ray Long"),
    ("log10_xray_flux_0_05_0_4nm", "log10 X-Ray Short"),
    ("log10_proton_flux_ge10_mev", "log10 Proton >=10 MeV"),
    ("log10_electron_flux_ge2_mev", "log10 Electron >=2 MeV"),
    ("xray_hardness_ratio", "X-Ray Hardness Ratio"),
]

stats_rows = []
for col, label in dist_cols:
    s = df_feat[col]
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    n_out = int(((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum())
    stats_rows.append({
        "Feature": label,
        "Mean": round(float(s.mean()), 4),
        "Std": round(float(s.std()), 4),
        "Skew": round(float(s.skew()), 3),
        "Min": round(float(s.min()), 4),
        "Median": round(float(s.median()), 4),
        "Max": round(float(s.max()), 4),
        "IQR Outliers (%)": round(n_out / len(s) * 100, 2),
    })
display(pd.DataFrame(stats_rows))

fig, axes = plt.subplots(2, 4, figsize=(16, 7))
palette = sns.color_palette("tab10", len(dist_cols))
for ax, (col, label), color in zip(axes.ravel(), dist_cols, palette):
    sns.histplot(df_feat[col], bins=45, kde=True, ax=ax, color=color, edgecolor="white", linewidth=0.3)
    ax.set_title(label, fontsize=10)
    ax.set_xlabel("")
    ax.set_ylabel("Count" if ax in axes[:, 0] else "")
plt.suptitle("Telemetry Channel Distributions (Log10-Transformed Fluxes)", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(FIG_DIR / "05_distributions.png", bbox_inches="tight")
plt.show()
""")

md("""
**Distribution Findings:**
- Even after `log10` transformation, solar X-ray channels and the **X-ray hardness ratio** remain noticeably **right-skewed** with heavy upper tails driven by solar flares.
- Magnetometer components (`mag_total_nT`, `mag_hp_nT`, `mag_he_nT`) are **bounded and smooth** (often bimodal or skewed due to the 24-hour orbital/magnetospheric diurnal cycle).
- Log-scaling flux channels before feeding them to neural autoencoders or LSTMs is **essential** to prevent extreme flare spikes from dominating gradient updates.
""")

# Correlation Heatmaps
md("## 7. Cross-Channel Correlation Analysis (Pearson vs Spearman)")
code("""
corr_cols = [
    "mag_he_nT", "mag_hp_nT", "mag_hn_nT", "mag_total_nT",
    "log10_xray_flux_0_05_0_4nm", "log10_xray_flux_0_1_0_8nm",
    "xray_hardness_ratio",
    "log10_proton_flux_ge1_mev", "log10_proton_flux_ge10_mev",
    "log10_electron_flux_ge2_mev", "mag_arcjet_flag", "in_xray_flare"
]
corr_df = df_feat[corr_cols].rename(columns={
    "mag_he_nT": "Mag He",
    "mag_hp_nT": "Mag Hp",
    "mag_hn_nT": "Mag Hn",
    "mag_total_nT": "Mag Total",
    "log10_xray_flux_0_05_0_4nm": "log10 XR Short",
    "log10_xray_flux_0_1_0_8nm": "log10 XR Long",
    "xray_hardness_ratio": "XR Hardness",
    "log10_proton_flux_ge1_mev": "log10 P >=1MeV",
    "log10_proton_flux_ge10_mev": "log10 P >=10MeV",
    "log10_electron_flux_ge2_mev": "log10 E >=2MeV",
    "mag_arcjet_flag": "Arcjet Flag",
    "in_xray_flare": "Flare Event",
})

fig, axes = plt.subplots(1, 2, figsize=(17, 6.8))
mask = np.triu(np.ones_like(corr_df.corr(), dtype=bool), k=1)

sns.heatmap(corr_df.corr(method="pearson"), mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, ax=axes[0], annot_kws={"size": 7.5}, square=True)
axes[0].set_title("Pearson Correlation (Linear Relationships)")

sns.heatmap(corr_df.corr(method="spearman"), mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", vmin=-1, vmax=1, ax=axes[1], annot_kws={"size": 7.5}, square=True)
axes[1].set_title("Spearman Correlation (Monotonic Relationships)")

plt.tight_layout()
plt.savefig(FIG_DIR / "06_correlation_heatmaps.png", bbox_inches="tight")
plt.show()
""")

md("""
**Correlation Insights:**
- **Strong intra-subsystem coupling:** Short- and long-band X-ray fluxes (`log10 XR Short` vs `log10 XR Long`) and `mag_hp_nT` vs `mag_total_nT` are tightly correlated — meaning any sudden *divergence* between paired channels (e.g., spectral hardness jump) is a high-signal anomaly indicator.
- **Physical flare signature:** `in_xray_flare` shows clear positive correlation with both `log10 XR Short`, `log10 XR Long`, and `XR Hardness`.
- **Cross-subsystem independence:** On quiet 7-day timescales, geomagnetic field variations (`GOES-19`) and solar X-ray spikes (`GOES-18`) are largely decoupled, underscoring the value of **multivariate anomaly scoring** that combines both subsystems with channel-level attribution.
""")

# Section 8: Feature Engineering & Chronological Split Readiness
md("## 8. Time-Based Feature Engineering & Modeling Readiness")
code("""
n_total = len(df_feat)
train_end = int(n_total * 0.70)
val_end = int(n_total * 0.85)

split_summary = pd.DataFrame([
    ("Train (70%)", df_feat.index[0], df_feat.index[train_end - 1], train_end, int(df_feat.iloc[:train_end]["in_xray_flare"].sum())),
    ("Validation (15%)", df_feat.index[train_end], df_feat.index[val_end - 1], val_end - train_end, int(df_feat.iloc[train_end:val_end]["in_xray_flare"].sum())),
    ("Test (15%)", df_feat.index[val_end], df_feat.index[-1], n_total - val_end, int(df_feat.iloc[val_end:]["in_xray_flare"].sum())),
], columns=["Split", "Start (UTC)", "End (UTC)", "Rows (1-min)", "Flare Minutes"])
display(split_summary)

# Feature groups
feat_groups = {
    "Raw & cleaned telemetry": len(df_clean.columns),
    "Cyclical UTC time encodings (sin/cos + elapsed)": 7,
    "Log10 radiation/X-ray transforms": sum(c.startswith("log10_") and "_" not in c[6:9] and "diff" not in c and "lag" not in c and "rmean" not in c and "rstd" not in c and "rzscore" not in c for c in df_feat.columns),
    "Physical spectral/vector ratios": 3,
    "Rolling stats (15m/60m/360m mean, std, z-score)": sum(("rmean_" in c or "rstd_" in c or "rzscore_" in c) for c in df_feat.columns),
    "Deltas (diff1, diff5) & Lags (15m, 60m)": sum(("diff" in c or "lag" in c) for c in df_feat.columns),
    "Reference validation labels (excluded from training)": 2,
}
print(f"\\nTotal engineered columns in goes_telemetry_featured.csv: {df_feat.shape[1]}")
for k, v in feat_groups.items():
    print(f"  - {k:54s}: {v}")

# Plot diurnal cycle of Magnetometer Total Field using hour_utc
fig, ax = plt.subplots(figsize=(10.5, 4))
hourly = df_feat.groupby(df_feat.index.hour)["mag_total_nT"].agg(["mean", "std"])
ax.plot(hourly.index, hourly["mean"], color="#1d3557", linewidth=2, marker="o", label="Hourly Mean B_total (nT)")
ax.fill_between(hourly.index, hourly["mean"] - hourly["std"], hourly["mean"] + hourly["std"],
                color="#457b9d", alpha=0.22, label="±1 Std Dev")
ax.set_xticks(range(0, 24, 2))
ax.set_xlabel("Hour of Day (UTC)")
ax.set_ylabel("Magnetic Field Magnitude (nT)")
ax.set_title("Learned Diurnal Orbital Cycle Captured by Cyclical Time Features (hour_sin, hour_cos)")
ax.legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "07_diurnal_cycle.png", bbox_inches="tight")
plt.show()
""")

md("""
**Modeling Readiness:**
- We generated **135 total columns** saved in `data/processed/goes_telemetry_featured.csv`, including cyclical UTC encodings (`hour_sin/cos`, `dow_sin/cos`), `log10` radiation transforms, physical ratios (`xray_hardness_ratio`, `mag_hp_to_total_ratio`, `proton_ge10_to_ge1_ratio`), 1m/5m deltas, 15m/60m lags, and rolling statistics over 15m, 60m, and 360m windows.
- Because telemetry is strictly temporal, downstream anomaly detection models **must** use the **chronological 70% / 15% / 15% split** shown above — fitting scalers exclusively on the training partition to prevent data leakage.
- The diurnal magnetometer plot confirms why cyclical time features (`hour_sin`, `hour_cos`) are vital: without them, models may confuse normal orbital local-time shifts with genuine anomalies.
""")

# Final Summary (strictly following notebook-guidance rules)
md("""
## Final Summary

### Q&A
- **What telemetry parameters were collected and what do they mean?**  
  Live 7-day operational telemetry was scraped from NOAA SWPC GOES primary spacecraft: **GOES-19** (72.5° W: 3-axis magnetometer `He`/`Hp`/`Hn`/`total`, `arcjet_flag`, and `>=2 MeV` electron flux) and **GOES-18** (137.0° W: short/long X-ray flux, electron correction/contamination flags, and 8 integral proton flux channels from `>=1` to `>=500 MeV`), alongside 32 cataloged X-ray flare events.
- **How were data quality issues, duplicates, and missing values handled?**  
  Zero duplicate rows and zero malformed timestamps were found. True sensor dropouts were tiny (`2` rows / `0.02%` for magnetometers, `3` rows / `0.03%` for X-rays). The `~80%` missingness in protons and electrons on the 1-minute grid was identified as **multi-rate cadence mismatch** (5-minute native downlink). All channels were aligned to a uniform 1-minute UTC grid and imputed via documented modality-aware time-linear interpolation (leaving `0` NaNs) while retaining observation masks (`is_proton_obs`, `is_electron_obs`).
- **What features are ready for anomaly detection modeling?**  
  `data/processed/goes_telemetry_featured.csv` provides `10,078` rows × `135` features including cyclical UTC time encodings, `log10` flux transforms, physical spectral/vector ratios, deltas, lags, and rolling mean/std/z-score windows (15m, 60m, 360m).

### Data Analysis Key Findings
- **Dataset Scale & Integrity:** `10,078` uniform 1-minute UTC timestamps spanning 7 days with `0` duplicates, `0` invalid non-positive flux values, and magnetometer vector-norm error averaging `0.000524 nT` (max `0.063216 nT`).
- **Operational Disturbances & Space-Weather Events:** `148` minutes (`1.47%`) featured active arcjet thruster firings (`mag_arcjet_flag = 1`), `8,233` minutes (`81.69%`) carried the X-ray electron contamination flag, and `655` minutes (`6.50%`) overlapped the `32` cataloged solar flare windows.
- **Heavy-Tailed Distributions:** Solar X-ray and proton fluxes span multiple orders of magnitude and remain right-skewed even after `log10` transformation, confirming the need for log-scaling and robust/adaptive window thresholds rather than static global thresholds.
- **Strong Intra-Subsystem Coupling:** Short- and long-band X-ray fluxes and magnetometer components (`Hp`, `total`) are strongly correlated, making cross-channel divergence (e.g., spectral hardness ratio shifts) an informative multivariate anomaly signal.

### Insights or Next Steps
- **Round 2 (Visualization & Dashboard):** Build an interactive Streamlit/Plotly dashboard reading `goes_telemetry_featured.csv` with channel filters, date-range zoom, flare/arcjet overlays, and rolling z-score alert markers.
- **Round 3 (Anomaly Detection & Explainability):** Using the strict chronological 70/15/15 split, fit scalers on training data only and compare a baseline detector (Isolation Forest / rolling Mahalanobis) against a sequence Autoencoder or LSTM, attributing every window's anomaly score back to individual telemetry channels.
""")

nb.cells = cells
out_path = Path("notebooks/round1_eda.ipynb")
out_path.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, out_path)
print(f"Wrote {out_path} with {len(nb.cells)} cells.")
