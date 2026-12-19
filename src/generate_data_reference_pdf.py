"""
Generate Judge-Ready PDF Data Reference Report for PS03 (Spacecraft Anomaly Intelligence)
Output: PS03_Data_Reference_Report.pdf
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROC_DIR = BASE_DIR / "data" / "processed"
FIG_DIR = BASE_DIR / "reports" / "figures"
OUT_PDF = BASE_DIR / "reports" / "PS03_Data_Reference_Report.pdf"

# Color palette — mission-control navy + clean teal/coral accents
NAVY = colors.HexColor("#0F2744")
BLUE = colors.HexColor("#1D6FA5")
TEAL = colors.HexColor("#2A9D8F")
CORAL = colors.HexColor("#E76F51")
SLATE = colors.HexColor("#4A607A")
DARK_TEXT = colors.HexColor("#1E293B")
LIGHT_BG = colors.HexColor("#F1F5F9")
ALT_ROW = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
LINK_BLUE = "#0B5ED7"


def fmt_size(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def draw_header_footer(canvas, doc) -> None:
    canvas.saveState()
    w, h = A4
    page_num = canvas.getPageNumber()

    # Running header (skip page 1 banner clutter)
    if page_num > 1:
        canvas.setStrokeColor(BORDER)
        canvas.setLineWidth(0.6)
        canvas.line(16 * mm, h - 14 * mm, w - 16 * mm, h - 14 * mm)
        canvas.setFont("Helvetica-Bold", 7.5)
        canvas.setFillColor(NAVY)
        canvas.drawString(16 * mm, h - 11.5 * mm, "PS03  |  SPACECRAFT ANOMALY INTELLIGENCE")
        canvas.setFont("Helvetica", 7.5)
        canvas.setFillColor(SLATE)
        canvas.drawRightString(w - 16 * mm, h - 11.5 * mm, "Data Reference Report  •  NOAA SWPC GOES-18 & GOES-19")

    # Footer on every page
    canvas.setStrokeColor(BORDER)
    canvas.setLineWidth(0.6)
    canvas.line(16 * mm, 13 * mm, w - 16 * mm, 13 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(SLATE)
    canvas.drawString(16 * mm, 8.8 * mm, "Source: NOAA Space Weather Prediction Center (Public Open Telemetry)  •  No API Key Required")
    canvas.setFont("Helvetica-Bold", 7.5)
    canvas.setFillColor(NAVY)
    canvas.drawRightString(w - 16 * mm, 8.8 * mm, f"Page {page_num}")
    canvas.restoreState()


def build_styles():
    styles = getSampleStyleSheet()
    s = {
        "kicker": ParagraphStyle(
            "kicker", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=8.5, textColor=colors.HexColor("#7DD3FC"), spaceAfter=4, leading=11,
        ),
        "hero_title": ParagraphStyle(
            "hero_title", parent=styles["Title"], fontName="Helvetica-Bold",
            fontSize=21, textColor=colors.white, leading=25, spaceAfter=5, alignment=0,
        ),
        "hero_sub": ParagraphStyle(
            "hero_sub", parent=styles["Normal"], fontName="Helvetica",
            fontSize=10, textColor=colors.HexColor("#E2E8F0"), leading=14, spaceAfter=0,
        ),
        "h1": ParagraphStyle(
            "h1", parent=styles["Heading1"], fontName="Helvetica-Bold",
            fontSize=13, textColor=NAVY, spaceBefore=10, spaceAfter=4, leading=16,
        ),
        "h2": ParagraphStyle(
            "h2", parent=styles["Heading2"], fontName="Helvetica-Bold",
            fontSize=10, textColor=BLUE, spaceBefore=7, spaceAfter=3, leading=13,
        ),
        "body": ParagraphStyle(
            "body", parent=styles["Normal"], fontName="Helvetica",
            fontSize=8.6, textColor=DARK_TEXT, leading=12.5, spaceAfter=4,
        ),
        "small": ParagraphStyle(
            "small", parent=styles["Normal"], fontName="Helvetica",
            fontSize=7.4, textColor=SLATE, leading=10,
        ),
        "tbl_hdr": ParagraphStyle(
            "tbl_hdr", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=7.6, textColor=colors.white, leading=9.5,
        ),
        "tbl_cell": ParagraphStyle(
            "tbl_cell", parent=styles["Normal"], fontName="Helvetica",
            fontSize=7.3, textColor=DARK_TEXT, leading=9.6,
        ),
        "tbl_link": ParagraphStyle(
            "tbl_link", parent=styles["Normal"], fontName="Helvetica",
            fontSize=6.5, textColor=colors.HexColor(LINK_BLUE), leading=8.5, wordWrap="CJK",
        ),
        "kpi_label": ParagraphStyle(
            "kpi_label", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=6.8, textColor=SLATE, leading=9, alignment=1,
        ),
        "kpi_val": ParagraphStyle(
            "kpi_val", parent=styles["Normal"], fontName="Helvetica-Bold",
            fontSize=11.5, textColor=NAVY, leading=14.5, alignment=1,
        ),
        "kpi_sub": ParagraphStyle(
            "kpi_sub", parent=styles["Normal"], fontName="Helvetica",
            fontSize=6.5, textColor=SLATE, leading=8.5, alignment=1,
        ),
        "bullet": ParagraphStyle(
            "bullet", parent=styles["Normal"], fontName="Helvetica",
            fontSize=8.4, textColor=DARK_TEXT, leading=12, leftIndent=12, firstLineIndent=-8, spaceAfter=3,
        ),
        "caption": ParagraphStyle(
            "caption", parent=styles["Normal"], fontName="Helvetica-Oblique",
            fontSize=7.3, textColor=SLATE, leading=9.5, spaceBefore=2, spaceAfter=6, alignment=1,
        ),
    }
    return s


def make_table(data, col_widths, header_color=NAVY):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), header_color),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, ALT_ROW]),
        ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def build_pdf() -> None:
    manifest = json.loads((RAW_DIR / "scrape_manifest.json").read_text(encoding="utf-8"))
    prep = json.loads((PROC_DIR / "preprocessing_report.json").read_text(encoding="utf-8"))

    # Compute exact total raw downloaded bytes & total data folder size
    raw_api_bytes = 0
    raw_api_records = 0
    for grp in ("telemetry_files", "metadata_files", "event_files"):
        for v in manifest.get(grp, {}).values():
            raw_api_bytes += int(v["bytes"])
            raw_api_records += int(v["records"])

    data_files = sorted(p for p in (BASE_DIR / "data").rglob("*") if p.is_file())
    total_data_disk = sum(p.stat().st_size for p in data_files)

    styles = build_styles()
    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=18 * mm,
        bottomMargin=17 * mm,
        title="PS03 Spacecraft Anomaly Intelligence — Data Reference Report",
        author="PS03 Datathon Team",
    )

    content_w = A4[0] - 32 * mm
    story: List = []

    # =========================================================================
    # PAGE 1 — EXECUTIVE COVER, OVERVIEW & SPACECRAFT MAPPING
    # =========================================================================
    hero_tbl = Table(
        [[
            Paragraph(
                "24-HOUR DATATHON  •  PS03  •  DATA REFERENCE REPORT",
                styles["kicker"],
            )
        ], [
            Paragraph(
                "Spacecraft Anomaly Intelligence:<br/>Data Sources, Size, Quality &amp; Relevance",
                styles["hero_title"],
            )
        ], [
            Paragraph(
                "Live Operational Geostationary Satellite Telemetry — NOAA SWPC GOES-18 &amp; GOES-19<br/>"
                "Window: 2026-12-12 09:01 UTC to 2026-12-19 08:58 UTC  •  Scraped: 2026-12-19 09:01 UTC",
                styles["hero_sub"],
            )
        ]],
        colWidths=[content_w],
    )
    hero_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 16),
        ("RIGHTPADDING", (0, 0), (-1, -1), 16),
        ("TOPPADDING", (0, 0), (0, 0), 14),
        ("TOPPADDING", (0, 1), (0, 1), 2),
        ("TOPPADDING", (0, 2), (0, 2), 6),
        ("BOTTOMPADDING", (0, 2), (0, 2), 14),
        ("LINEBELOW", (0, 2), (0, 2), 3, TEAL),
    ]))
    story.append(hero_tbl)
    story.append(Spacer(1, 10))

    # KPI Cards Row
    kpis = [
        ("UNIFIED TIMELINE", "10,078 rows", "1-min UTC grid (7 full days)"),
        ("RAW API RECORDS", f"{raw_api_records:,}", "Across 7 live JSON feeds"),
        ("RAW JSON / FULL DATA", f"{raw_api_bytes/(1024*1024):.2f} / {total_data_disk/(1024*1024):.2f} MB", "API payload / raw + processed"),
        ("DATA INTEGRITY", "0 Duplicates", "0 bad timestamps • 0.0005 nT MAE"),
    ]
    kpi_cells = [[
        Paragraph(f"{lbl}", styles["kpi_label"]) for lbl, _, _ in kpis
    ], [
        Paragraph(f"{val}", styles["kpi_val"]) for _, val, _ in kpis
    ], [
        Paragraph(f"{sub}", styles["kpi_sub"]) for _, _, sub in kpis
    ]]
    kpi_tbl = Table(kpi_cells, colWidths=[content_w / 4.0] * 4)
    kpi_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("BOX", (0, 0), (0, -1), 0.7, BORDER),
        ("BOX", (1, 0), (1, -1), 0.7, BORDER),
        ("BOX", (2, 0), (2, -1), 0.7, BORDER),
        ("BOX", (3, 0), (3, -1), 0.7, BORDER),
        ("LINEABOVE", (0, 0), (0, 0), 2.5, BLUE),
        ("LINEABOVE", (1, 0), (1, 0), 2.5, TEAL),
        ("LINEABOVE", (2, 0), (2, 0), 2.5, CORAL),
        ("LINEABOVE", (3, 0), (3, 0), 2.5, NAVY),
        ("TOPPADDING", (0, 0), (-1, 0), 7),
        ("BOTTOMPADDING", (0, 2), (-1, 2), 7),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.append(kpi_tbl)
    story.append(Spacer(1, 10))

    # Section 1: Executive Summary
    story.append(Paragraph("1. Executive Overview &amp; Why This Dataset", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))
    story.append(Paragraph(
        "Rather than relying on synthetic or outdated benchmark CSVs, our solution scrapes <b>real, live, operational "
        "spacecraft telemetry</b> published by the <b>NOAA Space Weather Prediction Center (SWPC)</b> from the "
        "Geostationary Operational Environmental Satellites (<b>GOES-18</b> &amp; <b>GOES-19</b>). Every channel reflects "
        "actual orbital conditions — diurnal magnetospheric cycles, solar flare radiation spikes, onboard arcjet thruster "
        "disturbances, and multi-rate downlink cadence gaps — mirroring the exact challenges faced by mission control teams.",
        styles["body"],
    ))
    story.append(Spacer(1, 4))

    # Key properties bullet list
    for txt in [
        "<b>Authentic Multi-Channel Telemetry:</b> Combines 3-axis magnetometers, dual-band X-ray sensors, 8 integral proton energy channels, and high-energy electron flux on a synchronized 1-minute UTC timeline.",
        "<b>Real Operational &amp; Event Context:</b> Contains <b>32 cataloged NOAA X-ray solar flares</b> (655 min / 6.50%), <b>148 min</b> of active arcjet thruster firings (<i>mag_arcjet_flag = 1</i>), and <b>8,233 min</b> of electron contamination flags (<i>xray_electron_contam = 1</i>).",
        "<b>Real-World Data Engineering Challenge:</b> Demonstrates multi-rate downlink harmonization — 1-minute magnetometers/X-rays combined with 5-minute proton/electron downlinks without discarding 80% of valid observations.",
        "<b>100% Open &amp; Reproducible:</b> Public U.S. Government data, zero API keys or paywalls, dynamically scraped with SHA-256 checksums recorded in <i>data/raw/scrape_manifest.json</i>.",
    ]:
        story.append(Paragraph(f"• {txt}", styles["bullet"]))

    story.append(Spacer(1, 6))

    # Section 2: Spacecraft & Instrument Mapping
    story.append(Paragraph("2. Spacecraft Constellation &amp; Instrument Mapping", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    sc_rows = [
        [
            Paragraph("Spacecraft", styles["tbl_hdr"]),
            Paragraph("Orbital Slot", styles["tbl_hdr"]),
            Paragraph("Subsystem(s)", styles["tbl_hdr"]),
            Paragraph("Key Channels &amp; Units", styles["tbl_hdr"]),
            Paragraph("Cadence", styles["tbl_hdr"]),
        ],
        [
            Paragraph("<b>GOES-19</b><br/>(Primary)", styles["tbl_cell"]),
            Paragraph("72.5° W<br/>Geostationary", styles["tbl_cell"]),
            Paragraph("Magnetometer<br/>&amp; Energetic Electrons", styles["tbl_cell"]),
            Paragraph("He, Hp, Hn, total (nT), arcjet_flag;<br/>Integral electrons ≥2 MeV (flux)", styles["tbl_cell"]),
            Paragraph("Mag: 60 s<br/>Elec: 300 s", styles["tbl_cell"]),
        ],
        [
            Paragraph("<b>GOES-18</b><br/>(Primary)", styles["tbl_cell"]),
            Paragraph("137.0° W<br/>Geostationary", styles["tbl_cell"]),
            Paragraph("Solar X-Ray Sensor<br/>&amp; Integral Protons", styles["tbl_cell"]),
            Paragraph("0.05–0.4 nm &amp; 0.1–0.8 nm (W/m<sup>2</sup>), e<sup>-</sup> corr;<br/>8 proton bands &gt;=1 to &gt;=500 MeV (pfu)", styles["tbl_cell"]),
            Paragraph("X-ray: 60 s<br/>Prot: 300 s", styles["tbl_cell"]),
        ],
    ]
    story.append(make_table(sc_rows, [24 * mm, 24 * mm, 33 * mm, 76 * mm, 21 * mm]))
    story.append(Spacer(1, 8))

    # Pipeline Architecture mini-strip
    story.append(Paragraph("3. End-to-End Solution Alignment", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))
    pipe_rows = [[
        Paragraph("<b>ROUND 1 (Completed)</b><br/>Data Scraping &amp; EDA<br/><i>scrape_telemetry.py<br/>preprocess_telemetry.py<br/>round1_eda.ipynb</i>", styles["tbl_cell"]),
        Paragraph("<b>ROUND 2 (Completed)</b><br/>Interactive Dashboard<br/><i>app/dashboard.py<br/>Streamlit + Plotly<br/>Overlays &amp; Proxies</i>", styles["tbl_cell"]),
        Paragraph("<b>ROUND 3 (Ready)</b><br/>ML Anomaly Detection<br/><i>Chronological 70/15/15<br/>Baseline + AE / LSTM<br/>Channel Attribution</i>", styles["tbl_cell"]),
    ]]
    pipe_tbl = Table(pipe_rows, colWidths=[content_w / 3.0] * 3)
    pipe_tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#E6F4F1")),
        ("BACKGROUND", (1, 0), (1, 0), colors.HexColor("#E6F0F8")),
        ("BACKGROUND", (2, 0), (2, 0), colors.HexColor("#F1F5F9")),
        ("BOX", (0, 0), (0, 0), 0.7, TEAL),
        ("BOX", (1, 0), (1, 0), 0.7, BLUE),
        ("BOX", (2, 0), (2, 0), 0.7, SLATE),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ]))
    story.append(pipe_tbl)

    # =========================================================================
    # PAGE 2 — EXACT SOURCE LINKS, SIZES, CHECKSUMS & GOVERNANCE
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("4. Live Data Source Inventory, URLs &amp; Checksums", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))
    story.append(Paragraph(
        f"Our scraper dynamically discovered <b>{len(manifest['discovered_feeds'])} JSON feeds</b> at the "
        f"<a href='https://services.swpc.noaa.gov/json/goes/primary/' color='{LINK_BLUE}'>"
        "NOAA SWPC GOES Primary Directory</a> and collected 7 operational telemetry, metadata, and event endpoints "
        "on <b>2026-12-19 09:01 UTC</b> (19.99 s total runtime, HTTP 200 OK on all feeds).",
        styles["body"],
    ))

    api_rows = [[
        Paragraph("Feed Name", styles["tbl_hdr"]),
        Paragraph("Direct Source URL (Clickable)", styles["tbl_hdr"]),
        Paragraph("Records", styles["tbl_hdr"]),
        Paragraph("Raw Size", styles["tbl_hdr"]),
        Paragraph("SHA-256 (12)", styles["tbl_hdr"]),
    ]]

    feed_labels = {
        "magnetometers": "Magnetometers (7-day)",
        "xrays": "Solar X-Ray Flux (7-day)",
        "integral_protons": "Integral Protons (7-day)",
        "integral_electrons": "Integral Electrons (7-day)",
        "instrument_sources": "Instrument Sources (Meta)",
        "satellite_longitudes": "Satellite Longitudes (Meta)",
        "xray_flares_7d": "X-Ray Flare Log (7-day)",
    }

    for grp in ("telemetry_files", "metadata_files", "event_files"):
        for key, info in manifest.get(grp, {}).items():
            url = info["url"]
            api_rows.append([
                Paragraph(feed_labels.get(key, key), styles["tbl_cell"]),
                Paragraph(f"<a href='{url}' color='{LINK_BLUE}'>{url}</a>", styles["tbl_link"]),
                Paragraph(f"{info['records']:,}", styles["tbl_cell"]),
                Paragraph(fmt_size(int(info["bytes"])), styles["tbl_cell"]),
                Paragraph(f"<font name='Courier' size='6.6'>{info['sha256'][:12]}</font>", styles["tbl_cell"]),
            ])

    # Total row
    api_rows.append([
        Paragraph("<b>TOTAL (7 Live Feeds)</b>", styles["tbl_cell"]),
        Paragraph("All endpoints verified HTTP 200 OK", styles["tbl_cell"]),
        Paragraph(f"<b>{raw_api_records:,}</b>", styles["tbl_cell"]),
        Paragraph(f"<b>{fmt_size(raw_api_bytes)}</b>", styles["tbl_cell"]),
        Paragraph("—", styles["tbl_cell"]),
    ])
    story.append(make_table(api_rows, [31 * mm, 88 * mm, 15 * mm, 18 * mm, 26 * mm]))
    story.append(Spacer(1, 10))

    # Local Processed & Raw Dataset Sizes Table
    story.append(Paragraph("5. Project Dataset Sizes &amp; Deliverable Footprint", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    file_desc = [
        ("data/raw/goes_telemetry_raw.csv", "10,078 × 26", "Merged raw wide telemetry (pre-cleaning)"),
        ("data/processed/goes_telemetry_cleaned.csv", "10,078 × 29", "Cleaned 1-min uniform UTC grid (0 nulls)"),
        ("data/processed/goes_telemetry_featured.csv", "10,078 × 135", "Modeling-ready time/rolling/lag/ratio features"),
        ("data/raw/xrays_raw.csv", "20,150 × 7", "Raw long-format X-ray telemetry"),
        ("data/raw/magnetometers_raw.csv", "10,076 × 6", "Raw magnetometer telemetry"),
        ("data/raw/integral_protons_raw.csv", "16,096 × 4", "Raw long-format proton telemetry (8 bands)"),
        ("data/raw/integral_electrons_raw.csv", "2,013 × 4", "Raw electron flux telemetry (≥2 MeV)"),
        ("round1_eda.ipynb", "28 cells", "Executed EDA notebook with embedded plots"),
        ("Round1_Satellite_Telemetry_Submission.zip", "Full Archive", "Portable Round 1 submission bundle"),
    ]
    disk_rows = [[
        Paragraph("File Path", styles["tbl_hdr"]),
        Paragraph("Shape / Scope", styles["tbl_hdr"]),
        Paragraph("Disk Size", styles["tbl_hdr"]),
        Paragraph("Role in Pipeline", styles["tbl_hdr"]),
    ]]
    for rel, shape, desc in file_desc:
        fp = BASE_DIR / rel
        sz = fmt_size(fp.stat().st_size) if fp.exists() else "N/A"
        disk_rows.append([
            Paragraph(f"<font name='Courier' size='6.5'>{rel}</font>", styles["tbl_cell"]),
            Paragraph(shape, styles["tbl_cell"]),
            Paragraph(sz, styles["tbl_cell"]),
            Paragraph(desc, styles["tbl_cell"]),
        ])
    story.append(make_table(disk_rows, [67 * mm, 24 * mm, 20 * mm, 67 * mm]))
    story.append(Spacer(1, 10))

    # Official Documentation & License Reference Links
    story.append(Paragraph("6. Official Reference Links, Licensing &amp; Reproducibility", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    ref_rows = [
        [
            Paragraph("Resource", styles["tbl_hdr"]),
            Paragraph("URL", styles["tbl_hdr"]),
            Paragraph("Purpose / License", styles["tbl_hdr"]),
        ],
        [
            Paragraph("NOAA SWPC Data Service", styles["tbl_cell"]),
            Paragraph(f"<a href='https://www.swpc.noaa.gov/' color='{LINK_BLUE}'>https://www.swpc.noaa.gov/</a>", styles["tbl_link"]),
            Paragraph("Official mission portal &amp; public-domain open data", styles["tbl_cell"]),
        ],
        [
            Paragraph("GOES Primary JSON Root", styles["tbl_cell"]),
            Paragraph(f"<a href='https://services.swpc.noaa.gov/json/goes/primary/' color='{LINK_BLUE}'>https://services.swpc.noaa.gov/json/goes/primary/</a>", styles["tbl_link"]),
            Paragraph("Live rolling 6h / 1d / 3d / 7d telemetry feeds", styles["tbl_cell"]),
        ],
        [
            Paragraph("GOES Secondary JSON Root", styles["tbl_cell"]),
            Paragraph(f"<a href='https://services.swpc.noaa.gov/json/goes/secondary/' color='{LINK_BLUE}'>https://services.swpc.noaa.gov/json/goes/secondary/</a>", styles["tbl_link"]),
            Paragraph("Redundant backup spacecraft for cross-check", styles["tbl_cell"]),
        ],
        [
            Paragraph("SWPC General JSON Index", styles["tbl_cell"]),
            Paragraph(f"<a href='https://services.swpc.noaa.gov/json/' color='{LINK_BLUE}'>https://services.swpc.noaa.gov/json/</a>", styles["tbl_link"]),
            Paragraph("Additional solar wind &amp; geomagnetic indices", styles["tbl_cell"]),
        ],
    ]
    story.append(make_table(ref_rows, [39 * mm, 76 * mm, 63 * mm], header_color=BLUE))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "<b>Reproducibility Command:</b> Any judge or reviewer can re-scrape the latest live 7-day telemetry stream "
        "and regenerate every processed CSV and audit JSON in under 30 seconds:<br/>"
        "<font name='Courier' size='7.8'>python scrape_telemetry.py --window 7-day --satellite primary &amp;&amp; "
        "python preprocess_telemetry.py</font>",
        styles["body"],
    ))

    # =========================================================================
    # PAGE 3 — DATA QUALITY SCORECARD, RELEVANCE MATRIX & DIAGNOSTIC CHARTS
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("7. Data-Quality Audit &amp; Cleaning Verification", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    mv = prep["mag_vector_consistency"]
    dq_rows = [
        [
            Paragraph("Audit Dimension", styles["tbl_hdr"]),
            Paragraph("Measured Result", styles["tbl_hdr"]),
            Paragraph("Root Cause / Interpretation", styles["tbl_hdr"]),
            Paragraph("Action Taken", styles["tbl_hdr"]),
        ],
        [
            Paragraph("Exact Duplicates &amp; Key Dups", styles["tbl_cell"]),
            Paragraph("<b>0</b> / <b>0</b> rows", styles["tbl_cell"]),
            Paragraph("Clean NOAA packet indexing", styles["tbl_cell"]),
            Paragraph("Verified across all 4 feeds", styles["tbl_cell"]),
        ],
        [
            Paragraph("Malformed Timestamps", styles["tbl_cell"]),
            Paragraph("<b>0</b> invalid UTC tags", styles["tbl_cell"]),
            Paragraph("Strict ISO-8601 UTC format", styles["tbl_cell"]),
            Paragraph("Aligned to uniform 1-min grid", styles["tbl_cell"]),
        ],
        [
            Paragraph("Mag Vector-Norm Check", styles["tbl_cell"]),
            Paragraph(f"MAE <b>{mv['mean_abs_error_nT']:.6f} nT</b><br/>Max {mv['max_abs_error_nT']:.4f} nT", styles["tbl_cell"]),
            Paragraph("Matches √(He² + Hp² + Hn²) physically", styles["tbl_cell"]),
            Paragraph("0 rows &gt; 1 nT discrepancy", styles["tbl_cell"]),
        ],
        [
            Paragraph("Invalid Non-Positive Flux", styles["tbl_cell"]),
            Paragraph("<b>0</b> replaced values", styles["tbl_cell"]),
            Paragraph("No negative/zero sentinel corruption", styles["tbl_cell"]),
            Paragraph("Automated guard active in pipeline", styles["tbl_cell"]),
        ],
        [
            Paragraph("1-Min Dropouts (Mag/X-Ray)", styles["tbl_cell"]),
            Paragraph("2 (0.02%) / 3 (0.03%)", styles["tbl_cell"]),
            Paragraph("Isolated 1-min packet gaps (max 120 s)", styles["tbl_cell"]),
            Paragraph("Time-linear interp. (limit 15 min)", styles["tbl_cell"]),
        ],
        [
            Paragraph("5-Min Gaps (Proton/Elec)", styles["tbl_cell"]),
            Paragraph("8,066 (80.0%) / 8,065 (80.0%)", styles["tbl_cell"]),
            Paragraph("<b>Structural cadence mismatch</b> (300 s vs 60 s)", styles["tbl_cell"]),
            Paragraph("Time-linear interp.; kept <i>is_*_obs</i> masks", styles["tbl_cell"]),
        ],
        [
            Paragraph("Final Null Count", styles["tbl_cell"]),
            Paragraph("<b>0</b> remaining NaNs", styles["tbl_cell"]),
            Paragraph("Full 10,078 × 29 clean matrix ready", styles["tbl_cell"]),
            Paragraph("Verified prior to feature engineering", styles["tbl_cell"]),
        ],
    ]
    story.append(make_table(dq_rows, [39 * mm, 33 * mm, 56 * mm, 50 * mm]))
    story.append(Spacer(1, 8))

    # Relevance to PS03 Matrix
    story.append(Paragraph("8. Direct Relevance to PS03 (Spacecraft Anomaly Intelligence)", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    rel_rows = [
        [
            Paragraph("PS03 Challenge / Subsystem", styles["tbl_hdr"]),
            Paragraph("Telemetry Evidence in This Dataset", styles["tbl_hdr"]),
            Paragraph("Operational &amp; Modeling Relevance", styles["tbl_hdr"]),
        ],
        [
            Paragraph("<b>Multi-Channel Coupling</b><br/>(subtle combined shifts)", styles["tbl_cell"]),
            Paragraph("19 numeric channels across magnetometer, X-ray, proton &amp; electron bands", styles["tbl_cell"]),
            Paragraph("Detects divergence across paired bands (e.g., X-ray hardness ratio jump) invisible to single-channel alerts", styles["tbl_cell"]),
        ],
        [
            Paragraph("<b>Failure of Fixed Thresholds</b><br/>(heavy-tailed signals)", styles["tbl_cell"]),
            Paragraph("X-ray &amp; particle fluxes span multiple orders of magnitude + diurnal mag cycle", styles["tbl_cell"]),
            Paragraph("Justifies log<sub>10</sub> scaling, cyclical UTC features (<i>hour_sin/cos</i>), and adaptive windowed detectors over static rules", styles["tbl_cell"]),
        ],
        [
            Paragraph("<b>Scarce Fault Labels</b><br/>(unsupervised / context)", styles["tbl_cell"]),
            Paragraph("32 cataloged solar flares (655 min / 6.50%) + 148 min arcjet flag (1.47%)", styles["tbl_cell"]),
            Paragraph("Flags serve as <i>external context</i> for validation &amp; false-alarm triage, NOT leaked supervised fault labels", styles["tbl_cell"]),
        ],
        [
            Paragraph("<b>Explainable Operator Alerts</b><br/>(trust &amp; actionability)", styles["tbl_cell"]),
            Paragraph("Physical units, flare/arcjet masks, and 60-min rolling z-score proxies", styles["tbl_cell"]),
            Paragraph("Directly supports Round 2 dashboard attribution and Round 3 Autoencoder / LSTM per-channel error ranking", styles["tbl_cell"]),
        ],
    ]
    story.append(make_table(rel_rows, [41 * mm, 63 * mm, 74 * mm], header_color=TEAL))
    story.append(Spacer(1, 10))

    # Side-by-side embedded charts
    story.append(Paragraph("9. Key Diagnostic Visuals (Missingness &amp; Correlations)", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    img1_path = FIG_DIR / "01_missingness_audit.png"
    img2_path = FIG_DIR / "06_correlation_heatmaps.png"
    if img1_path.exists() and img2_path.exists():
        img_tbl = Table(
            [[
                Image(str(img1_path), width=85 * mm, height=47 * mm, kind="proportional"),
                Image(str(img2_path), width=91 * mm, height=47 * mm, kind="proportional"),
            ], [
                Paragraph("Fig 1. Raw missingness audit distinguishing <0.05% dropouts (teal) from 5-min cadence mismatch (red).", styles["caption"]),
                Paragraph("Fig 2. Pearson vs. Spearman correlations showing strong intra-subsystem coupling.", styles["caption"]),
            ]],
            colWidths=[87 * mm, 91 * mm],
        )
        img_tbl.setStyle(TableStyle([
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("LEFTPADDING", (0, 0), (-1, -1), 2),
            ("RIGHTPADDING", (0, 0), (-1, -1), 2),
            ("TOPPADDING", (0, 0), (-1, -1), 2),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ]))
        story.append(img_tbl)

    # =========================================================================
    # PAGE 4 — 7-DAY TIME SERIES, JUDGE TALKING POINTS & SUBMISSION INDEX
    # =========================================================================
    story.append(PageBreak())
    story.append(Paragraph("10. Synchronized 7-Day Multi-Channel Telemetry Overview", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    ts_img = FIG_DIR / "03_multichannel_timeseries.png"
    if ts_img.exists():
        story.append(Image(str(ts_img), width=content_w, height=104 * mm, kind="proportional"))
        story.append(Paragraph(
            "Fig 3. Seven-day synchronized telemetry from GOES-19 (magnetometer + &gt;=2 MeV electrons) and GOES-18 "
            "(solar X-rays + integral protons). Red markers indicate 148 min of arcjet thruster firings; amber bands highlight 32 cataloged NOAA solar flares.",
            styles["caption"],
        ))
    story.append(Spacer(1, 5))

    # Judge Talking Points box
    story.append(Paragraph("11. Key Talking Points for Judges (30-Second Brief)", styles["h1"]))
    story.append(HRFlowable(width="100%", thickness=0.8, color=BLUE, spaceAfter=5))

    tp_bullets = [
        "<b>Real Live Data, Not Toy Data:</b> Directly scraped from NOAA SWPC's operational GOES-18 &amp; GOES-19 geostationary satellites with SHA-256 provenance verification and zero API-key lock-in.",
        "<b>Smart Multi-Rate Engineering:</b> Proved that 80% NaNs in proton/electron channels are 5-minute downlink cadences—not broken sensors—preventing massive data loss through modality-aware time-linear interpolation and observation masks.",
        "<b>Scientifically Verified Quality:</b> 0 duplicates, 0 bad timestamps, 0 remaining nulls, and a magnetometer vector-norm error averaging just <b>0.000524 nT</b>.",
        "<b>Built for Explainability &amp; Safe ML:</b> Operational flags (<i>mag_arcjet_flag</i>, <i>xray_electron_contam</i>, 32 flares) are preserved strictly as contextual overlays, and Round 3 modeling follows a leak-free chronological 70/15/15 split with 135 engineered features.",
        "<b>End-to-End Readiness:</b> Round 1 EDA notebook (<i>round1_eda.ipynb</i>), Round 2 interactive dashboard (<i>app/dashboard.py</i>), and Round 3-ready feature store (<i>goes_telemetry_featured.csv</i>) are all reproducible locally.",
    ]
    tp_content = [[Paragraph(f"• {b}", styles["bullet"])] for b in tp_bullets]
    tp_box = Table(tp_content, colWidths=[content_w])
    tp_box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), LIGHT_BG),
        ("LINEBEFORE", (0, 0), (0, -1), 3.5, NAVY),
        ("LEFTPADDING", (0, 0), (-1, -1), 10),
        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(KeepTogether(tp_box))
    story.append(Spacer(1, 5))

    # Deliverable Quick Reference
    zip_fp = BASE_DIR / "archive" / "Round1_Satellite_Telemetry_Submission.zip"
    zip_sz = fmt_size(zip_fp.stat().st_size) if zip_fp.exists() else "N/A"
    story.append(Paragraph("12. Submission Artifacts Quick Index", styles["h2"]))
    idx_rows = [
        [
            Paragraph("Deliverable", styles["tbl_hdr"]),
            Paragraph("Path", styles["tbl_hdr"]),
            Paragraph("Purpose", styles["tbl_hdr"]),
        ],
        [Paragraph("Web Scraper", styles["tbl_cell"]), Paragraph("scrape_telemetry.py", styles["tbl_cell"]), Paragraph("Scrapes live NOAA SWPC JSON feeds &amp; builds SHA-256 manifest", styles["tbl_cell"])],
        [Paragraph("Preprocessing Pipeline", styles["tbl_cell"]), Paragraph("preprocess_telemetry.py", styles["tbl_cell"]), Paragraph("Cleans, validates vector norm, imputes &amp; builds 135 features", styles["tbl_cell"])],
        [Paragraph("Round 1 EDA Notebook", styles["tbl_cell"]), Paragraph("round1_eda.ipynb", styles["tbl_cell"]), Paragraph("28-cell executed notebook with inline tables &amp; 7 saved charts", styles["tbl_cell"])],
        [Paragraph("Round 2 Dashboard", styles["tbl_cell"]), Paragraph("app/dashboard.py", styles["tbl_cell"]), Paragraph("Interactive Streamlit + Plotly telemetry &amp; flag monitoring UI", styles["tbl_cell"])],
        [Paragraph("Data-Quality Summary", styles["tbl_cell"]), Paragraph("data_quality_summary.md", styles["tbl_cell"]), Paragraph("Detailed markdown audit report &amp; cleaning log", styles["tbl_cell"])],
        [Paragraph("Round 1 ZIP Bundle", styles["tbl_cell"]), Paragraph("Round1_Satellite_Telemetry_Submission.zip", styles["tbl_cell"]), Paragraph(f"One-click portable archive ({zip_sz}) for upload/Colab", styles["tbl_cell"])],
    ]
    story.append(make_table(idx_rows, [38 * mm, 64 * mm, 76 * mm]))

    doc.build(story, onFirstPage=draw_header_footer, onLaterPages=draw_header_footer)
    print(f"Generated {OUT_PDF} ({fmt_size(OUT_PDF.stat().st_size)})")


if __name__ == "__main__":
    build_pdf()
