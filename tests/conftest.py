"""Trains one model per test session on a smaller synthetic market."""
import pytest

from src.config import settings
from src.datagen.synthetic import generate


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    from src.models.training import train
    d = tmp_path_factory.mktemp("bondiq")
    obs, curves = generate(seed=7, n_issuers=120, n_bonds=500)
    obs.to_csv(d / "obs.csv", index=False)
    curves.to_csv(d / "curves.csv", index=False)
    metrics = train(d / "obs.csv", d / "curves.csv", d / "bundle.joblib", d / "metrics.json", seed=7)
    return {"dir": d, "obs": obs, "metrics": metrics}


@pytest.fixture(scope="session")
def services(workspace):
    from src.api.services import Services
    d = workspace["dir"]
    old = settings.METRICS_PATH
    settings.METRICS_PATH = d / "metrics.json"
    svc = Services(d / "bundle.joblib", f"sqlite:///{d / 'test.db'}", d / "obs.csv")
    settings.METRICS_PATH = old
    return svc


@pytest.fixture(scope="session")
def engine(services):
    return services.engine


@pytest.fixture()
def bond():
    return {"bond_id": "TEST_1", "issuer": "SynthIssuer 001", "face_value": 10000.0, "coupon_rate": 0.085,
            "coupon_frequency": 2, "day_count": "30/360", "issue_date": "2022-03-15", "maturity_date": "2031-03-15",
            "rating": "AA", "sector": "Power", "currency": "INR", "observation_date": "2026-11-30",
            "trades_90d": 12.0, "bid_ask_bps": 60.0, "days_since_last_trade": 15.0, "volume_90d": 11.0,
            "issue_size": 250.0}
