from __future__ import annotations

from typing import Literal, Optional

from fastapi import APIRouter, File, HTTPException, Query, Request, UploadFile

from ...config.settings import MAX_UPLOAD_BYTES
from ...preprocessing.cleaning import load_and_validate
from ..services import to_records

router = APIRouter(prefix="/api/v1")


@router.get("/bonds")
def bonds(request: Request, limit: int = Query(100, ge=1, le=5000), offset: int = Query(0, ge=0),
          search: Optional[str] = Query(None, max_length=64)):
    db = request.app.state.services.db
    return {"total": db.count_bonds(), "bonds": db.latest_bonds(limit, offset, search)}


@router.post("/bonds/upload")
def upload(request: Request, file: UploadFile = File(...), save: bool = True):
    content = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file exceeds 5 MB")
    result = load_and_validate(content)
    svc = request.app.state.services
    stored, conflicts = 0, []
    if save and len(result.clean):
        records = to_records(result.clean)
        # uploads may not overwrite the built-in sample records
        sample = {b["bond_id"] for b in svc.db.latest_bonds(limit=100000, source="sample")}
        conflicts = sorted({r["bond_id"] for r in records} & sample)
        records = [r for r in records if r["bond_id"] not in sample]
        svc.db.upsert_bonds(records, "upload")
        stored = len(records)
        svc.version += 1
    rejected = result.rejected.head(200).astype(object)
    return {"report": result.report, "stored_rows": stored, "skipped_sample_id_conflicts": conflicts[:50],
            "rejected_preview": rejected.where(rejected.notna(), None).to_dict("records"),
            "note": "Uploading does not retrain the model."}


@router.get("/portfolio")
def portfolio(request: Request):
    return {"bonds": request.app.state.services.portfolio()}


@router.get("/valuations/recent")
def recent(request: Request, limit: int = Query(20, ge=1, le=200)):
    return {"valuations": request.app.state.services.db.recent_valuations(limit)}


@router.get("/model/metrics")
def metrics(request: Request):
    m = request.app.state.services.metrics
    return {k: m[k] for k in ("meta", "comparison", "timings_seconds", "monthly", "data_quality")}


@router.get("/model/calibration")
def calibration(request: Request):
    m = request.app.state.services.metrics
    return {"uncertainty": m["uncertainty"], "exchangeability_diagnostic": m["exchangeability_diagnostic"],
            "warnings": m["meta"]["calibration_warnings"],
            "interpretation": "Marginal split-conformal coverage assumes calibration and new data are exchangeable. "
                              "It is not a per-bond probability and can fail under drift."}


@router.get("/model/drift")
def drift(request: Request, source: Literal["test_window", "uploads"] = "test_window"):
    return request.app.state.services.drift(source)


@router.get("/model/importance")
def importance(request: Request):
    return {"importance": request.app.state.services.explainer.global_importance()}
