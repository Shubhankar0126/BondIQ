import numpy as np
import pandas as pd
import pytest

from src.preprocessing.feature_engineering import FEATURES, add_instrument_features
from src.preprocessing.validation import normalize_rating, validate_frame
from src.valuation.curve import CurveStore


@pytest.fixture()
def frame(bond):
    return pd.DataFrame([{**bond, "bond_id": f"B{i}", "market_price": 9900.0} for i in range(6)])


def test_classification_of_problems(frame):
    frame.loc[0, "face_value"] = np.nan                     # critical
    frame.loc[1, "maturity_date"] = "2020-01-01"            # invalid
    frame.loc[2, "bid_ask_bps"] = np.nan                    # imputable
    frame.loc[3, "rating"] = "ZZZ"
    r = validate_frame(frame)
    assert r.report["rows_rejected"] == 3
    reasons = " ".join(r.rejected.reasons)
    assert "CRITICAL: missing face_value" in reasons and "maturity_date not after" in reasons
    kept = r.clean.set_index("bond_id")
    assert np.isnan(kept.loc["B2", "bid_ask_bps"])          # never turned into zero
    assert "bid_ask_bps" in kept.loc["B2", "imputable_missing"]


def test_duplicates_never_pass(frame):
    dup = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    conflict = frame.iloc[[1]].assign(market_price=5000.0)
    r = validate_frame(pd.concat([dup, conflict], ignore_index=True))
    assert not r.clean.duplicated(["bond_id", "observation_date"]).any()
    assert "B1" not in set(r.clean.bond_id)                 # conflicting versions both rejected
    assert r.report["duplicates"] == 3


def test_missing_column_and_bad_types(frame):
    with pytest.raises(ValueError, match="required columns"):
        validate_frame(frame.drop(columns="coupon_rate"))
    frame["coupon_rate"] = frame.coupon_rate.astype(object)
    frame.loc[0, "coupon_rate"] = "eight"
    assert validate_frame(frame).report["rows_rejected"] == 1


@pytest.mark.parametrize("raw,expected", [("CRISIL AAA", "AAA"), ("[ICRA]AA+", "AA+"), ("Baa2", "BBB"),
                                          (" bbb- ", "BBB-"), ("CARE A1+", None), (None, None), ("junk", None)])
def test_rating_normalisation(raw, expected):
    assert normalize_rating(raw) == expected


def test_price_never_leaks_into_features(workspace, frame):
    curves = CurveStore(pd.read_csv(workspace["dir"] / "curves.csv"))
    a = add_instrument_features(validate_frame(frame).clean, curves)
    frame["market_price"] = 8000.0
    b = add_instrument_features(validate_frame(frame).clean, curves)
    cols = [c for c in FEATURES if c in a.columns]
    pd.testing.assert_frame_equal(a[cols], b[cols])
    assert (b.spread > a.spread).all()
