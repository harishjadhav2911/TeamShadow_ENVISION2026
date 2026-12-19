"""Pydantic v2 request/response schemas grounded in existing Round 3 outputs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from api.config import AlertStatus, SplitName, TrackName, TriageAction


class HealthResponse(BaseModel):
    status: str = Field(..., description="ok | degraded")
    service: str
    version: str
    loaded: bool
    rows_loaded: int
    tracks_available: List[str]
    artifacts_available: Dict[str, bool]
    datasets_available: Dict[str, bool]
    triage_store_path: str
    note: Optional[str] = None


class ChannelContribution(BaseModel):
    rank: int
    channel: str
    share_pct: float
    mean_mse: Optional[float] = None


class Thresholds(BaseModel):
    if_val_p97_threshold: Optional[float] = None
    ae_val_p97_threshold: Optional[float] = None


class ContextFlags(BaseModel):
    in_xray_flare: int
    mag_arcjet_flag: int
    xray_electron_contam: int
    is_proton_obs: int
    is_electron_obs: int
    is_eclipse: int
    hk_anomaly_flag: int


class AnomalyRecord(BaseModel):
    anomaly_id: str = Field(..., description="Deterministic identifier: <track>:<ISO-8601 UTC timestamp>")
    timestamp: datetime
    track: TrackName
    is_simulated: bool
    split: SplitName
    if_score: float
    if_alert: int
    ae_score: float
    ae_alert: int
    raw_alert: int
    gated_alert: int
    alert_status: AlertStatus
    thresholds: Thresholds
    top_contributing_channels: List[ChannelContribution]
    channel_mse: Dict[str, float]
    context_flags: ContextFlags
    context_note: str = Field(
        default="Operational/environmental flags provide context only, not confirmed hardware fault labels."
    )


class AnomaliesResponse(BaseModel):
    track: TrackName
    is_simulated: bool
    total_matching: int
    limit: int
    offset: int
    returned: int
    items: List[AnomalyRecord]


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    anomaly_id: Optional[str] = Field(
        default=None,
        description="Deterministic anomaly id '<track>:<ISO UTC timestamp>' (optional if timestamp + track provided).",
    )
    timestamp: Optional[datetime] = Field(
        default=None,
        description="UTC-aware timestamp matching a scored record (required if anomaly_id omitted).",
    )
    track: TrackName = Field(..., description="Telemetry track: real_goes or housekeeping_sim.")
    action: TriageAction = Field(..., description="Operator action: ack | dismiss | escalate.")
    note: Optional[str] = Field(default=None, max_length=1000, description="Optional operator triage note.")

    @field_validator("timestamp")
    @classmethod
    def ensure_utc_aware(cls, value: Optional[datetime]) -> Optional[datetime]:
        if value is not None and value.tzinfo is None:
            raise ValueError("timestamp must include a timezone offset (UTC required, e.g. 'Z' or '+00:00').")
        return value

    @field_validator("note")
    @classmethod
    def strip_note(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        cleaned = value.strip()
        return cleaned if cleaned else None

    @model_validator(mode="after")
    def require_identifier(self) -> "TriageRequest":
        if not self.anomaly_id and self.timestamp is None:
            raise ValueError("Provide either anomaly_id or timestamp alongside track.")
        return self


class TriageRecord(BaseModel):
    triage_id: str
    recorded_at_utc: datetime
    anomaly_id: str
    timestamp: datetime
    track: TrackName
    is_simulated: bool
    action: TriageAction
    note: Optional[str] = None


class TriageListResponse(BaseModel):
    total: int
    items: List[TriageRecord]


class MetricsEnvelope(BaseModel):
    model_config = ConfigDict(extra="allow")
    generated_at_utc: Optional[str] = None
    rows_preserved: Optional[int] = None
    tracks: Dict[str, Any]
