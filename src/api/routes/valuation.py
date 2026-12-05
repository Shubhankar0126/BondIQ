from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from ...scenarios.simulator import simulate, stress
from ..schemas import BatchRequest, BondRef, Level, ScenarioRequest, StressRequest

router = APIRouter(prefix="/api/v1")


def resolve(request: Request, ref: BondRef) -> dict:
    if ref.bond is not None:
        return ref.bond.record()
    bond = request.app.state.services.current_bond(ref.bond_id)
    if bond is None:
        raise HTTPException(404, f"unknown bond_id: {ref.bond_id}")
    return bond


@router.post("/valuation/predict")
def predict(ref: BondRef, request: Request):
    svc = request.app.state.services
    result = svc.engine.value(resolve(request, ref), ref.confidence_level)
    svc.db.log_valuations([result])
    return result


@router.post("/valuation/batch")
def batch(req: BatchRequest, request: Request):
    svc = request.app.state.services
    bonds = [b.record() for b in req.bonds]
    for i in req.bond_ids:
        bonds.append(svc.current_bond(i) or {"bond_id": i})
    results = svc.engine.value_many(bonds, req.confidence_level)
    svc.db.log_valuations(results)
    failed = sum("error" in r for r in results)
    return {"count": len(results), "failed": failed, "results": results}


@router.get("/valuation/{bond_id}")
def by_id(bond_id: str, request: Request, confidence_level: float = Query(0.9)):
    if confidence_level not in (0.8, 0.9, 0.95):
        raise HTTPException(422, "confidence_level must be 0.8, 0.9 or 0.95")
    return predict(BondRef(bond_id=bond_id, confidence_level=confidence_level), request)


@router.post("/comparables")
def comparables(ref: BondRef, request: Request):
    return {"comparables": request.app.state.services.engine.comparables_table(resolve(request, ref))}


@router.post("/explain")
def explain(ref: BondRef, request: Request):
    return request.app.state.services.explainer.explain(resolve(request, ref))


@router.post("/stress-test")
def stress_test(req: StressRequest, request: Request):
    return stress(request.app.state.services.engine, resolve(request, req), req.severities, req.confidence_level)


@router.post("/scenario/simulate")
def scenario(req: ScenarioRequest, request: Request):
    return simulate(request.app.state.services.engine, resolve(request, req),
                    req.changes.model_dump(), req.confidence_level)
