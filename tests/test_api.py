from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.api.main import create_app


@pytest.fixture(scope="module")
def client(services):
    with TestClient(create_app(services)) as c:
        yield c


def test_get_endpoints(client):
    for path in ["health", "bonds?limit=5", "model/metrics", "model/calibration", "model/drift",
                 "model/drift?source=uploads", "model/importance", "portfolio", "valuations/recent"]:
        r = client.get(f"/api/v1/{path}")
        assert r.status_code == 200, (path, r.text)


def test_valuation_flows(client, bond):
    bond_id = client.get("/api/v1/bonds?limit=1").json()["bonds"][0]["bond_id"]
    assert client.get(f"/api/v1/valuation/{bond_id}").status_code == 200
    assert client.get("/api/v1/valuation/NOPE").status_code == 404
    assert client.get(f"/api/v1/valuation/{bond_id}?confidence_level=0.5").status_code == 422
    for path, body in [("valuation/predict", {"bond": bond}), ("explain", {"bond": bond}),
                       ("comparables", {"bond": bond}), ("stress-test", {"bond_id": bond_id}),
                       ("scenario/simulate", {"bond": bond, "changes": {"rate_shift_bps": 100}}),
                       ("valuation/batch", {"bonds": [bond], "bond_ids": [bond_id, "NOPE"]})]:
        r = client.post(f"/api/v1/{path}", json=body)
        assert r.status_code == 200, (path, r.text)
    assert r.json()["failed"] == 1


@pytest.mark.parametrize("change", [{"face_value": -1}, {"coupon_frequency": 3}, {"maturity_date": "2000-01-01"},
                                    {"rating": "XYZ"}, {"unexpected": 1}, {"yield_to_maturity": 99}])
def test_invalid_requests(client, bond, change):
    r = client.post("/api/v1/valuation/predict", json={"bond": {**bond, **change}})
    assert r.status_code == 422 and r.json()["detail"]


def test_missing_field_and_non_finite(client, bond):
    b = dict(bond)
    del b["coupon_rate"]
    assert client.post("/api/v1/valuation/predict", json={"bond": b}).status_code == 422
    r = client.post("/api/v1/valuation/predict", content='{"bond_id":"x","confidence_level":NaN}',
                    headers={"content-type": "application/json"})
    assert r.status_code == 422


def test_upload(client, workspace, bond):
    import pandas as pd
    good = pd.DataFrame([{**bond, "bond_id": "UP_1"}, {**bond, "bond_id": "UP_2", "rating": None}])
    r = client.post("/api/v1/bonds/upload", files={"file": ("a.csv", good.to_csv(index=False))}).json()
    assert r["stored_rows"] == 1 and r["report"]["critical_missing"] == 1
    assert client.get("/api/v1/valuation/UP_1").status_code == 200
    assert client.post("/api/v1/bonds/upload", files={"file": ("a.csv", "")}).status_code == 422
    big = b"x" * (5 * 1024 * 1024 + 1)
    assert client.post("/api/v1/bonds/upload", files={"file": ("a.csv", big)}).status_code == 413


def test_concurrent_api(client, bond):
    call = lambda _: client.post("/api/v1/valuation/predict", json={"bond": bond}).json()["estimated_fair_value"]
    with ThreadPoolExecutor(8) as ex:
        assert len(set(ex.map(call, range(32)))) == 1
