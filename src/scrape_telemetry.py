"""
Satellite Telemetry Web Scraper (NOAA SWPC GOES Primary/Secondary)
==================================================================
Discovers and scrapes real-time operational geostationary satellite telemetry
from NOAA's Space Weather Prediction Center (SWPC) public JSON service.

No API key or authentication is required.

Collected telemetry subsystems (default: 7-day rolling window):
  - Magnetometer (He, Hp, Hn, total field, arcjet_flag)
  - X-ray flux (0.05-0.4 nm short & 0.1-0.8 nm long bands + observed flux)
  - Integral proton flux (>=1, >=5, >=10, >=30, >=50, >=60, >=100, >=500 MeV)
  - Integral electron flux (>=0.8 MeV, >=2 MeV)
  - Instrument sources & satellite orbital longitudes (metadata)
  - X-ray flare event log (reference event context for anomaly validation)

Usage:
    python scrape_telemetry.py
    python scrape_telemetry.py --window 3-day --satellite primary
    python scrape_telemetry.py --window 7-day --satellite secondary --output-dir data/raw_secondary
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "https://services.swpc.noaa.gov/json/goes"
USER_AGENT = "SatelliteTelemetryDatathonScraper/1.0 (Round1-EDA; educational)"

DEFAULT_CHANNELS = {
    "magnetometers": "magnetometers-{window}.json",
    "xrays": "xrays-{window}.json",
    "integral_protons": "integral-protons-{window}.json",
    "integral_electrons": "integral-electrons-{window}.json",
}

METADATA_ENDPOINTS = {
    "instrument_sources": f"{BASE_URL}/instrument-sources.json",
    "satellite_longitudes": f"{BASE_URL}/satellite-longitudes.json",
}

EVENT_ENDPOINTS = {
    "xray_flares_7d": "{base}/{sat}/xray-flares-7-day.json",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("telemetry_scraper")


def create_session(max_retries: int = 3, backoff_factor: float = 1.0) -> requests.Session:
    """Create a resilient HTTP session with retry and backoff."""
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json, text/html"})
    retry = Retry(
        total=max_retries,
        read=max_retries,
        connect=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def discover_available_feeds(session: requests.Session, satellite: str, timeout: int = 20) -> list[str]:
    """Scrape the NOAA SWPC directory listing HTML to discover available JSON feeds."""
    dir_url = f"{BASE_URL}/{satellite}/"
    log.info("Discovering available feeds at %s", dir_url)
    resp = session.get(dir_url, timeout=timeout)
    resp.raise_for_status()
    feeds = sorted(set(re.findall(r'href=["\']([^"\']+\.json)["\']', resp.text)))
    log.info("Discovered %d JSON telemetry feeds", len(feeds))
    return feeds


def fetch_json(session: requests.Session, url: str, timeout: int = 30) -> tuple[Any, bytes, int]:
    """Fetch JSON payload and return (parsed_data, raw_bytes, status_code)."""
    log.info("Fetching %s", url)
    resp = session.get(url, timeout=timeout)
    resp.raise_for_status()
    raw = resp.content
    return resp.json(), raw, resp.status_code


def save_raw_json(data: Any, raw_bytes: bytes, path: Path) -> dict[str, Any]:
    """Write raw JSON bytes to disk and return manifest metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    record_count = len(data) if isinstance(data, list) else 1
    sample_keys = (
        list(data[0].keys())
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict)
        else (list(data.keys()) if isinstance(data, dict) else [])
    )
    return {
        "file": str(path).replace("\\", "/"),
        "bytes": len(raw_bytes),
        "sha256": sha256,
        "records": record_count,
        "columns": sample_keys,
    }


def _safe_energy_label(energy: str) -> str:
    """Convert energy band string like '>=10 MeV' or '0.1-0.8nm' into a clean column suffix."""
    label = str(energy).strip().lower()
    label = label.replace(">=", "ge").replace("<=", "le").replace(">", "gt").replace("<", "lt")
    label = re.sub(r"[^a-z0-9]+", "_", label).strip("_")
    return label


def build_merged_wide_csv(output_dir: Path, merged_path: Path) -> dict[str, Any]:
    """
    Merge raw JSON telemetry files into a single wide-format CSV indexed by UTC timestamp.
    Preserves duplicate timestamps only when raw rows genuinely conflict; otherwise aligns
    on exact `time_tag` so EDA can inspect missingness, gaps, and cross-channel correlations.
    """
    import pandas as pd

    dfs: list[pd.DataFrame] = []

    # 1. Magnetometers (1-min cadence)
    mag_file = output_dir / "magnetometers.json"
    if mag_file.exists():
        mag = pd.read_json(mag_file)
        if not mag.empty:
            mag["time_tag"] = pd.to_datetime(mag["time_tag"], utc=True, errors="coerce")
            mag_raw_count = len(mag)
            mag = mag.rename(
                columns={
                    "satellite": "mag_satellite",
                    "He": "mag_he_nT",
                    "Hp": "mag_hp_nT",
                    "Hn": "mag_hn_nT",
                    "total": "mag_total_nT",
                    "arcjet_flag": "mag_arcjet_flag",
                }
            )
            mag_csv = output_dir / "magnetometers_raw.csv"
            mag.to_csv(mag_csv, index=False)
            log.info("Saved %s (%d rows)", mag_csv, mag_raw_count)
            # Keep last if exact duplicate timestamp for wide merge (raw CSV preserves all)
            mag_wide = mag.drop_duplicates(subset=["time_tag"], keep="first").set_index("time_tag")
            dfs.append(mag_wide)

    # 2. X-rays (1-min cadence, 2 energy bands)
    xray_file = output_dir / "xrays.json"
    if xray_file.exists():
        xr = pd.read_json(xray_file)
        if not xr.empty:
            xr["time_tag"] = pd.to_datetime(xr["time_tag"], utc=True, errors="coerce")
            xr_csv = output_dir / "xrays_raw.csv"
            xr.to_csv(xr_csv, index=False)
            log.info("Saved %s (%d rows)", xr_csv, len(xr))
            xr["energy_key"] = xr["energy"].map(_safe_energy_label)
            xr_dedup = xr.drop_duplicates(subset=["time_tag", "energy_key"], keep="first")
            xr_flux = xr_dedup.pivot(index="time_tag", columns="energy_key", values="flux")
            xr_flux.columns = [f"xray_flux_{c}" for c in xr_flux.columns]
            xr_obs = xr_dedup.pivot(index="time_tag", columns="energy_key", values="observed_flux")
            xr_obs.columns = [f"xray_obs_flux_{c}" for c in xr_obs.columns]
            xr_ecorr = xr_dedup.pivot(index="time_tag", columns="energy_key", values="electron_correction")
            xr_ecorr.columns = [f"xray_e_corr_{c}" for c in xr_ecorr.columns]
            xr_sat = xr_dedup.groupby("time_tag")["satellite"].first().rename("xray_satellite")
            xr_contam = (
                xr_dedup.groupby("time_tag")["electron_contaminaton"].any().rename("xray_electron_contam")
                if "electron_contaminaton" in xr_dedup.columns
                else None
            )
            parts = [xr_sat, xr_flux, xr_obs, xr_ecorr]
            if xr_contam is not None:
                parts.append(xr_contam)
            dfs.append(pd.concat(parts, axis=1))

    # 3. Integral Protons (5-min cadence, multiple energy bands)
    prot_file = output_dir / "integral_protons.json"
    if prot_file.exists():
        pr = pd.read_json(prot_file)
        if not pr.empty:
            pr["time_tag"] = pd.to_datetime(pr["time_tag"], utc=True, errors="coerce")
            pr_csv = output_dir / "integral_protons_raw.csv"
            pr.to_csv(pr_csv, index=False)
            log.info("Saved %s (%d rows)", pr_csv, len(pr))
            pr["energy_key"] = pr["energy"].map(_safe_energy_label)
            pr_dedup = pr.drop_duplicates(subset=["time_tag", "energy_key"], keep="first")
            pr_wide = pr_dedup.pivot(index="time_tag", columns="energy_key", values="flux")
            pr_wide.columns = [f"proton_flux_{c}" for c in pr_wide.columns]
            pr_sat = pr_dedup.groupby("time_tag")["satellite"].first().rename("proton_satellite")
            dfs.append(pd.concat([pr_sat, pr_wide], axis=1))

    # 4. Integral Electrons (5-min cadence, >=0.8 & >=2 MeV)
    elec_file = output_dir / "integral_electrons.json"
    if elec_file.exists():
        el = pd.read_json(elec_file)
        if not el.empty:
            el["time_tag"] = pd.to_datetime(el["time_tag"], utc=True, errors="coerce")
            el_csv = output_dir / "integral_electrons_raw.csv"
            el.to_csv(el_csv, index=False)
            log.info("Saved %s (%d rows)", el_csv, len(el))
            el["energy_key"] = el["energy"].map(_safe_energy_label)
            el_dedup = el.drop_duplicates(subset=["time_tag", "energy_key"], keep="first")
            el_wide = el_dedup.pivot(index="time_tag", columns="energy_key", values="flux")
            el_wide.columns = [f"electron_flux_{c}" for c in el_wide.columns]
            el_sat = el_dedup.groupby("time_tag")["satellite"].first().rename("electron_satellite")
            dfs.append(pd.concat([el_sat, el_wide], axis=1))

    if not dfs:
        raise RuntimeError("No telemetry JSON files were available to merge.")

    merged = pd.concat(dfs, axis=1).sort_index()
    merged.index.name = "time_tag"
    merged_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(merged_path)
    log.info("Merged raw wide telemetry saved to %s (%d rows x %d cols)", merged_path, len(merged), merged.shape[1])

    return {
        "file": str(merged_path).replace("\\", "/"),
        "rows": int(len(merged)),
        "columns": int(merged.shape[1]),
        "column_names": list(merged.columns),
        "time_start": str(merged.index.min()),
        "time_end": str(merged.index.max()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scrape live NOAA SWPC GOES satellite telemetry JSON feeds.")
    parser.add_argument(
        "--window",
        choices=["6-hour", "1-day", "3-day", "7-day"],
        default="7-day",
        help="Rolling telemetry time window to scrape (default: 7-day).",
    )
    parser.add_argument(
        "--satellite",
        choices=["primary", "secondary"],
        default="primary",
        help="GOES operational satellite role (default: primary).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory to save raw JSON/CSV files and manifest (default: data/raw).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.4,
        help="Polite delay in seconds between HTTP requests (default: 0.4).",
    )
    parser.add_argument(
        "--skip-merge",
        action="store_true",
        help="Only download raw JSON files; skip CSV conversion and wide merge.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started_at = datetime.now(timezone.utc)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    session = create_session()
    manifest: dict[str, Any] = {
        "source": "NOAA SWPC GOES Real-Time Satellite Telemetry",
        "base_url": BASE_URL,
        "satellite_role": args.satellite,
        "window": args.window,
        "scraped_at_utc": started_at.isoformat(),
        "discovered_feeds": [],
        "telemetry_files": {},
        "metadata_files": {},
        "event_files": {},
        "errors": [],
    }

    # Step 1: Discover available JSON feeds by scraping directory listing HTML
    try:
        manifest["discovered_feeds"] = discover_available_feeds(session, args.satellite)
    except Exception as exc:
        log.warning("Could not scrape directory listing: %s", exc)
        manifest["errors"].append({"step": "discover_feeds", "error": str(exc)})

    # Step 2: Scrape main telemetry channels
    for name, template in DEFAULT_CHANNELS.items():
        filename = template.format(window=args.window)
        url = f"{BASE_URL}/{args.satellite}/{filename}"
        try:
            data, raw, status = fetch_json(session, url)
            info = save_raw_json(data, raw, args.output_dir / f"{name}.json")
            info["url"] = url
            info["http_status"] = status
            manifest["telemetry_files"][name] = info
            log.info("  -> Saved %s (%d records, %.1f KB)", name, info["records"], info["bytes"] / 1024)
        except Exception as exc:
            log.error("Failed to fetch %s (%s): %s", name, url, exc)
            manifest["errors"].append({"channel": name, "url": url, "error": str(exc)})
        time.sleep(args.delay)

    # Step 3: Scrape satellite metadata endpoints
    for name, url in METADATA_ENDPOINTS.items():
        try:
            data, raw, status = fetch_json(session, url)
            info = save_raw_json(data, raw, args.output_dir / f"{name}.json")
            info["url"] = url
            info["http_status"] = status
            manifest["metadata_files"][name] = info
        except Exception as exc:
            log.warning("Failed to fetch metadata %s: %s", name, exc)
            manifest["errors"].append({"metadata": name, "url": url, "error": str(exc)})
        time.sleep(args.delay)

    # Step 4: Scrape reference solar flare events (useful for anomaly validation)
    for name, template in EVENT_ENDPOINTS.items():
        url = template.format(base=BASE_URL, sat=args.satellite)
        try:
            data, raw, status = fetch_json(session, url)
            info = save_raw_json(data, raw, args.output_dir / f"{name}.json")
            info["url"] = url
            info["http_status"] = status
            manifest["event_files"][name] = info
        except Exception as exc:
            log.warning("Failed to fetch events %s: %s", name, exc)
            manifest["errors"].append({"events": name, "url": url, "error": str(exc)})
        time.sleep(args.delay)

    # Step 5: Build raw wide-format merged CSV for EDA
    if not args.skip_merge:
        try:
            merged_info = build_merged_wide_csv(args.output_dir, args.output_dir / "goes_telemetry_raw.csv")
            manifest["merged_raw_dataset"] = merged_info
        except Exception as exc:
            log.error("Failed to build merged raw CSV: %s", exc)
            manifest["errors"].append({"step": "merge_wide_csv", "error": str(exc)})

    finished_at = datetime.now(timezone.utc)
    manifest["duration_seconds"] = round((finished_at - started_at).total_seconds(), 2)
    manifest_path = args.output_dir / "scrape_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info("Scrape complete in %.2fs. Manifest written to %s", manifest["duration_seconds"], manifest_path)


if __name__ == "__main__":
    main()
