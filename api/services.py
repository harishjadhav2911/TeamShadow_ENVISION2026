"""Service layer for loading cached Round 3 artifacts and persisting operator triage."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from api.config import (
    ALERTS_PARQUET_PATH,
    CLEANED_DATA_PATH,
    COMBINED_DATA_PATH,
    METRICS_JSON_PATH,
    MODEL_ARTIFACTS,
    ROUND3_CONFIG_PATH,
    TRACK_PREFIX_MAP,
    TRIAGE_LOG_PATH,
)
from api.schemas import (
    AnomaliesResponse,
    AnomalyRecord,
    ChannelContribution,
    ContextFlags,
    Thresholds,
    TriageRecord,
    TriageRequest,
)


def make_anomaly_id(track: str, ts: pd.Timestamp) -> str:
    ts_utc = ts.tz_convert("UTC") if ts.tzinfo is not None else ts.tz_localize("UTC")
    return f"{track}:{ts_utc.isoformat()}"


class ArtifactUnavailableError(RuntimeError):
    """Raised when required Round 3 outputs are missing or unreadable."""


class TelemetryStore:
    """Thread-safe, in-memory cached loader over existing Round 3 outputs + JSONL triage log."""

    def __init__(
        self,
        alerts_path: Path = ALERTS_PARQUET_PATH,
        metrics_path: Path = METRICS_JSON_PATH,
        config_path: Path = ROUND3_CONFIG_PATH,
        triage_path: Path = TRIAGE_LOG_PATH,
    ) -> None:
        self.alerts_path = alerts_path
        self.metrics_path = metrics_path
        self.config_path = config_path
        self.triage_path = triage_path

        self._lock = threading.Lock()
        self.alerts_df: pd.DataFrame = pd.DataFrame()
        self.metrics: Dict[str, Any] = {}
        self.round3_config: Dict[str, Any] = {}
        self.load_error: Optional[str] = None
        self.loaded: bool = False

        self.load()

    def load(self) -> None:
        """Load Parquet, metrics, and config once into memory safely."""
        with self._lock:
            self.load_error = None
            self.loaded = False
            self.alerts_df = pd.DataFrame()
            self.metrics = {}
            self.round3_config = {}

            errors: List[str] = []

            if self.alerts_path.exists():
                try:
                    df = pd.read_parquet(self.alerts_path)
                    if isinstance(df.index, pd.DatetimeIndex):
                        df.index = (
                            df.index.tz_localize("UTC")
                            if df.index.tz is None
                            else df.index.tz_convert("UTC")
                        )
                    else:
                        parsed = pd.to_datetime(df.index, utc=True, errors="coerce")
                        df = df.loc[parsed.notna()].copy()
                        df.index = parsed[parsed.notna()]
                    self.alerts_df = df.sort_index()
                except Exception as exc:
                    errors.append(f"Failed to read alerts parquet: {exc}")
            else:
                errors.append(f"Missing alerts parquet: {self.alerts_path.name}")

            if self.metrics_path.exists():
                try:
                    self.metrics = json.loads(self.metrics_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    errors.append(f"Failed to read metrics JSON: {exc}")
            else:
                errors.append(f"Missing metrics JSON: {self.metrics_path.name}")

            if self.config_path.exists():
                try:
                    self.round3_config = json.loads(self.config_path.read_text(encoding="utf-8"))
                except Exception as exc:
                    errors.append(f"Failed to read round3_config JSON: {exc}")

            if errors:
                self.load_error = "; ".join(errors)

            self.loaded = (not self.alerts_df.empty) and bool(self.metrics)

    def artifact_availability(self) -> Dict[str, bool]:
        status = {name: p.exists() for name, p in MODEL_ARTIFACTS.items()}
        status["alerts_parquet"] = self.alerts_path.exists()
        status["metrics_json"] = self.metrics_path.exists()
        return status

    def dataset_availability(self) -> Dict[str, bool]:
        return {
            "goes_telemetry_cleaned": CLEANED_DATA_PATH.exists(),
            "goes_plus_housekeeping_telemetry": COMBINED_DATA_PATH.exists(),
        }

    def available_tracks(self) -> List[str]:
        if self.alerts_df.empty:
            return []
        tracks: List[str] = []
        for track, prefix in TRACK_PREFIX_MAP.items():
            if f"{prefix}_ae_score" in self.alerts_df.columns:
                tracks.append(track)
        return tracks

    def get_metrics(self) -> Dict[str, Any]:
        if not self.metrics:
            raise ArtifactUnavailableError(self.load_error or "outputs/metrics.json is unavailable.")
        return self.metrics

    def _track_thresholds(self, track: str) -> Thresholds:
        tm = self.metrics.get("tracks", {}).get(track, {})
        return Thresholds(
            if_val_p97_threshold=tm.get("if_val_p97_threshold"),
            ae_val_p97_threshold=tm.get("ae_val_p97_threshold"),
        )

    def query_anomalies(
        self,
        track: str,
        split: Optional[str] = None,
        start_utc: Optional[datetime] = None,
        end_utc: Optional[datetime] = None,
        status: Optional[str] = None,
        min_score: Optional[float] = None,
        score_field: str = "ae_score",
        limit: int = 50,
        offset: int = 0,
    ) -> AnomaliesResponse:
        if self.alerts_df.empty:
            raise ArtifactUnavailableError(self.load_error or "outputs/round3_alerts.parquet is unavailable.")

        prefix = TRACK_PREFIX_MAP[track]
        ae_col = f"{prefix}_ae_score"
        if_col = f"{prefix}_if_score"
        if ae_col not in self.alerts_df.columns:
            raise ArtifactUnavailableError(f"Track '{track}' columns missing from alerts parquet.")

        df = self.alerts_df

        if split is not None:
            df = df.loc[df["split"] == split]

        if start_utc is not None:
            s_ts = pd.Timestamp(start_utc)
            s_ts = s_ts.tz_localize("UTC") if s_ts.tzinfo is None else s_ts.tz_convert("UTC")
            df = df.loc[df.index >= s_ts]

        if end_utc is not None:
            e_ts = pd.Timestamp(end_utc)
            e_ts = e_ts.tz_localize("UTC") if e_ts.tzinfo is None else e_ts.tz_convert("UTC")
            df = df.loc[df.index <= e_ts]

        if status is not None:
            df = df.loc[df[f"{prefix}_alert_status"] == status]

        if min_score is not None:
            target_col = if_col if score_field == "if_score" else ae_col
            df = df.loc[df[target_col] >= min_score]

        total_matching = int(len(df))
        page_df = df.iloc[offset : offset + limit]

        mse_prefix = f"mse_{prefix}__"
        mse_cols = [c for c in self.alerts_df.columns if c.startswith(mse_prefix)]
        thresholds = self._track_thresholds(track)
        is_sim = track == "housekeeping_sim"

        items: List[AnomalyRecord] = []
        for ts, row in page_df.iterrows():
            ts_py = ts.tz_convert("UTC").to_pydatetime()
            channel_mse = {c[len(mse_prefix) :]: float(row[c]) for c in mse_cols}
            top_contribs = [
                ChannelContribution(
                    rank=rank,
                    channel=str(row[f"{prefix}_top{rank}_channel"]),
                    share_pct=float(row[f"{prefix}_top{rank}_share_pct"]),
                    mean_mse=channel_mse.get(str(row[f"{prefix}_top{rank}_channel"])),
                )
                for rank in (1, 2, 3)
            ]
            items.append(
                AnomalyRecord(
                    anomaly_id=make_anomaly_id(track, ts),
                    timestamp=ts_py,
                    track=track,  # type: ignore[arg-type]
                    is_simulated=is_sim,
                    split=str(row["split"]),  # type: ignore[arg-type]
                    if_score=float(row[if_col]),
                    if_alert=int(row[f"{prefix}_if_alert"]),
                    ae_score=float(row[ae_col]),
                    ae_alert=int(row[f"{prefix}_ae_alert"]),
                    raw_alert=int(row[f"{prefix}_raw_alert"]),
                    gated_alert=int(row[f"{prefix}_gated_alert"]),
                    alert_status=str(row[f"{prefix}_alert_status"]),  # type: ignore[arg-type]
                    thresholds=thresholds,
                    top_contributing_channels=top_contribs,
                    channel_mse=channel_mse,
                    context_flags=ContextFlags(
                        in_xray_flare=int(row["in_xray_flare"]),
                        mag_arcjet_flag=int(row["mag_arcjet_flag"]),
                        xray_electron_contam=int(row["xray_electron_contam"]),
                        is_proton_obs=int(row["is_proton_obs"]),
                        is_electron_obs=int(row["is_electron_obs"]),
                        is_eclipse=int(row["is_eclipse"]),
                        hk_anomaly_flag=int(row["hk_anomaly_flag"]),
                    ),
                )
            )

        return AnomaliesResponse(
            track=track,  # type: ignore[arg-type]
            is_simulated=is_sim,
            total_matching=total_matching,
            limit=limit,
            offset=offset,
            returned=len(items),
            items=items,
        )

    def _resolve_triage_target(self, req: TriageRequest) -> Tuple[str, pd.Timestamp]:
        """Resolve and validate anomaly_id / timestamp against track and loaded UTC index."""
        if req.anomaly_id:
            if ":" not in req.anomaly_id:
                raise ValueError("anomaly_id must follow '<track>:<ISO-8601 UTC timestamp>'.")
            id_track, id_ts_str = req.anomaly_id.split(":", 1)
            if id_track != req.track:
                raise ValueError(
                    f"Track mismatch: anomaly_id references '{id_track}', but track is '{req.track}'."
                )
            ts = pd.to_datetime(id_ts_str, utc=True, errors="coerce")
            if pd.isna(ts):
                raise ValueError(f"Invalid UTC timestamp inside anomaly_id: {id_ts_str!r}")
        else:
            ts = pd.Timestamp(req.timestamp)
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")

        if not self.alerts_df.empty and ts not in self.alerts_df.index:
            raise LookupError(f"Timestamp '{ts.isoformat()}' not found in scored Round 3 index.")

        return make_anomaly_id(req.track, ts), ts

    def record_triage(self, req: TriageRequest) -> TriageRecord:
        """Append a validated operator triage decision to outputs/triage_log.jsonl."""
        anomaly_id, ts = self._resolve_triage_target(req)
        now_utc = datetime.now(timezone.utc)
        rec = TriageRecord(
            triage_id=str(uuid.uuid4()),
            recorded_at_utc=now_utc,
            anomaly_id=anomaly_id,
            timestamp=ts.to_pydatetime(),
            track=req.track,
            is_simulated=(req.track == "housekeeping_sim"),
            action=req.action,
            note=req.note,
        )

        with self._lock:
            self.triage_path.parent.mkdir(parents=True, exist_ok=True)
            with self.triage_path.open("a", encoding="utf-8") as fh:
                fh.write(rec.model_dump_json() + "\n")

        return rec

    def list_triage(self, track: Optional[str] = None, limit: int = 100) -> List[TriageRecord]:
        if not self.triage_path.exists():
            return []
        records: List[TriageRecord] = []
        with self._lock:
            for line in self.triage_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                rec = TriageRecord.model_validate_json(line)
                if track is None or rec.track == track:
                    records.append(rec)
        return records[-limit:][::-1]
