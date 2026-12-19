"""
ORBITAL INSIGHT — FastAPI Backend Entrypoint
--------------------------------------------
Run locally:
    .\.venv\Scripts\python.exe -m uvicorn api.main:app --reload --port 8000
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException, Query

from api.config import (
    API_DESCRIPTION,
    API_TITLE,
    API_VERSION,
    DEFAULT_LIMIT,
    MAX_LIMIT,
    AlertStatus,
    SplitName,
    TrackName,
)
from api.schemas import (
    AnomaliesResponse,
    HealthResponse,
    TriageListResponse,
    TriageRecord,
    TriageRequest,
)
from api.services import ArtifactUnavailableError, TelemetryStore

# Single cached store instance loaded once at startup (never per-request)
_store: Optional[TelemetryStore] = None


def get_store() -> TelemetryStore:
    global _store
    if _store is None:
        _store = TelemetryStore()
    return _store


def create_app(store: Optional[TelemetryStore] = None) -> FastAPI:
    app = FastAPI(title=API_TITLE, version=API_VERSION, description=API_DESCRIPTION)

    if store is not None:
        app.dependency_overrides[get_store] = lambda: store

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(svc: TelemetryStore = Depends(get_store)) -> HealthResponse:
        return HealthResponse(
            status="ok" if svc.loaded else "degraded",
            service=API_TITLE,
            version=API_VERSION,
            loaded=svc.loaded,
            rows_loaded=int(len(svc.alerts_df)),
            tracks_available=svc.available_tracks(),
            artifacts_available=svc.artifact_availability(),
            datasets_available=svc.dataset_availability(),
            triage_store_path=svc.triage_path.name,
            note=svc.load_error,
        )

    @app.get("/anomalies", response_model=AnomaliesResponse, tags=["telemetry"])
    def list_anomalies(
        track: TrackName = Query(default="real_goes", description="real_goes or housekeeping_sim"),
        split: Optional[SplitName] = Query(default=None, description="train | val | test"),
        start_utc: Optional[datetime] = Query(default=None, description="Inclusive ISO-8601 UTC start"),
        end_utc: Optional[datetime] = Query(default=None, description="Inclusive ISO-8601 UTC end"),
        status: Optional[AlertStatus] = Query(default=None, description="Alert status filter"),
        min_score: Optional[float] = Query(default=None, ge=0.0, description="Minimum anomaly score"),
        score_field: Literal["ae_score", "if_score"] = Query(
            default="ae_score", description="Score column used by min_score filter"
        ),
        limit: int = Query(default=DEFAULT_LIMIT, ge=1, le=MAX_LIMIT),
        offset: int = Query(default=0, ge=0),
        svc: TelemetryStore = Depends(get_store),
    ) -> AnomaliesResponse:
        if start_utc is not None and start_utc.tzinfo is None:
            raise HTTPException(status_code=422, detail="start_utc must be timezone-aware (UTC).")
        if end_utc is not None and end_utc.tzinfo is None:
            raise HTTPException(status_code=422, detail="end_utc must be timezone-aware (UTC).")
        if start_utc is not None and end_utc is not None and start_utc > end_utc:
            raise HTTPException(status_code=422, detail="start_utc must be <= end_utc.")

        try:
            return svc.query_anomalies(
                track=track,
                split=split,
                start_utc=start_utc,
                end_utc=end_utc,
                status=status,
                min_score=min_score,
                score_field=score_field,
                limit=limit,
                offset=offset,
            )
        except ArtifactUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/metrics", tags=["telemetry"])
    def metrics(svc: TelemetryStore = Depends(get_store)) -> Dict[str, Any]:
        try:
            return svc.get_metrics()
        except ArtifactUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.post("/triage", response_model=TriageRecord, status_code=201, tags=["triage"])
    def create_triage(
        payload: TriageRequest,
        svc: TelemetryStore = Depends(get_store),
    ) -> TriageRecord:
        try:
            return svc.record_triage(payload)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/triage", response_model=TriageListResponse, tags=["triage"])
    def get_triage_log(
        track: Optional[TrackName] = Query(default=None),
        limit: int = Query(default=100, ge=1, le=1000),
        svc: TelemetryStore = Depends(get_store),
    ) -> TriageListResponse:
        items = svc.list_triage(track=track, limit=limit)
        return TriageListResponse(total=len(items), items=items)

    return app


app = create_app()
