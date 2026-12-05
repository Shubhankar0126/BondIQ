# BondIQ
**Explainable Bond Valuation with Uncertainty Calibration and Liquidity Intelligence.**
Yubi Engineering Campus Challenge, Problem 2.

> **All bundled data is SYNTHETIC.** Every metric below measures performance on a simulated market, not on real bonds. Outputs are model estimates, not traded or executable prices.

## Run
```sh
docker compose up --build          # API :8000 (docs at /docs), dashboard :8501
```
Without Docker (Python 3.13):
```sh
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
sh run.sh
```
First start generates data and trains. **Verification status:** `sh run.sh` on a clean clone, dependencies already installed, was ready in 35.5 s; installing `requirements.txt` into a new virtualenv took 13 s in the build workspace. **The Docker image has not been built or run**: Docker Hub was blocked there. Only `docker compose config` was validated. Run it yourself before submitting.

## Problem
Estimate the fair value of illiquid bonds when recent trades are missing or insufficient, with defensible uncertainty, reliability signals and explanations.

## Features
DCF / yield / comparable / ML valuation; conformal prediction intervals (80/90/95%); CSV validation; liquidity score; liquidity stress lab; SHAP explanations; what-if scenarios; drift and calibration monitoring; REST API; 8-page dashboard.

## Architecture
```mermaid
flowchart LR
  CSV[CSV / synthetic generator] --> V[Validation] --> F[Features + point-in-time comparables]
  C[Benchmark curve] --> F
  F --> T[Training, selection, conformal calibration] --> B[(Model bundle)]
  B --> E[Valuation engine: ML spread + DCF]
  E --> X[SHAP / stress / scenarios]
  E --> API[FastAPI] --> UI[Streamlit]
  X --> API
  API <--> DB[(SQLite)]
  B --> M[Metrics + drift] --> API
```

## Stack
Python 3.13, FastAPI, Pydantic, NumPy, pandas, SciPy, scikit-learn, SHAP, SQLAlchemy, Streamlit, Plotly, pytest, Hypothesis. XGBoost was left out: scikit-learn's histogram boosting provides monotonic constraints and quantile loss without another heavy dependency. PostgreSQL via `DATABASE_URL` plus `requirements-postgres.txt` is **untested**.

## Dataset
Public sources could not be reached from the build workspace (FRED and US Treasury hosts were refused), so the fallback generator `src/datagen/synthetic.py` is used. Seed 42: 14,939 monthly observations, Dec 2023 to Nov 2026, INR-like curve. Assumptions are in the module docstring: Nelson-Siegel curve, rating/sector/issuer/term/liquidity spread components, market AR(1) factor, heteroscedastic Student-t noise. Latent liquidity and issuer effects are hidden from the model. Real data would need licensed trade prices (for India, candidates to evaluate include FIMMDA, CCIL, NSE and BSE debt reporting).

**Replacing the data:** supply an observations CSV (columns as in the dashboard template; 1000+ priced rows, 12+ dates) and a curve CSV (`date,t0.25,...,t30`, decimals):
`python scripts/train_model.py --data obs.csv --curves curves.csv`, then delete `data/bondiq.db` so the store is re-seeded (the seed reads `data/sample/observations.csv`, so replace that file too).

## Mathematics
- Dirty price `P = Σ CF_k / (1+y/m)^{n_k}`, `n_k` = time in coupon periods; clean = dirty − accrued.
- Day counts 30/360 (US), ACT/ACT (ICMA), ACT/365F; schedule backwards from maturity, end-of-month rule, short first stub. No holiday calendar or long stubs.
- Reported fair value and dirty price use `Decimal`; solving, bounds and risk measures use float64.
- Benchmark = curve interpolated at remaining maturity; spread = yield − benchmark (G-spread).
- Checked against Microsoft's PRICE, YIELD, DURATION and MDURATION examples plus closed forms.

## Training
| Split | Issuers | Observation months | Rows |
|---|---|---|---|
| fit | 153 train | Dec 2023 – Sep 2025 | 6,670 |
| validation | train | Oct 2025 – Jan 2026 | 1,043 |
| calibration (seen / unseen) | train / 33 held out | Feb – Jun 2026 | 1,256 / 282 |
| test (seen / unseen) | train / 33 other held out | Jul – Nov 2026 | 1,218 / 274 |

The model predicts yield spread; the row's own price is never a feature. Comparables use only strictly earlier observations of other bonds from training issuers. Candidates: rating-matrix baseline, comparable median, ridge, random forest, histogram boosting (plain and monotone). The **monotone** model is served by design so that worse liquidity or rating cannot reduce spread (holding other inputs fixed). It costs 3.2% in validation MAE against plain boosting.

## Uncertainty
Normalized split conformal: score `|y − μ(x)| / σ(x)`, where σ is fitted on issuer-grouped out-of-fold residuals. With n calibration scores the threshold is the `ceil((n+1)(1−α))`-th smallest; if that exceeds n, no finite interval is issued. The spread interval maps to price monotonically, so coverage carries over and the interval contains the estimate. Seen and unseen issuers are calibrated separately.

These are **prediction intervals**, not confidence intervals on a parameter (the API field `confidence_level` is the nominal coverage). Coverage is marginal, assumes exchangeability, is not a per-bond probability and is not guaranteed under drift. Observations of one bond are correlated, so effective sample size is below the row count; bracketed ranges below resample issuers.

## Measured results (seed 42, synthetic test window)
| Model | Spread MAE bps seen / unseen | RMSE seen / unseen | R² seen / unseen | Price MAE per 100 seen / unseen |
|---|---|---|---|---|
| rating matrix | 37.17 / 40.04 | 47.75 / 51.77 | .655 / .673 | 1.100 / 1.017 |
| comparables | 33.04 / 39.01 | 43.86 / 53.47 | .709 / .651 | 0.996 / 0.970 |
| ridge | 28.50 / **35.31** | 37.44 / 45.37 | .788 / .749 | 0.855 / **0.858** |
| random forest | 24.26 / 35.20 | 33.25 / 46.61 | .833 / .735 | 0.722 / 0.874 |
| boosting | **24.10** / 36.41 | 32.66 / 48.24 | .839 / .716 | **0.720** / 0.908 |
| boosting monotone (served) | 24.70 / 35.63 | 33.34 / 46.76 | .832 / .733 | 0.741 / 0.900 |

Price R²: served .957 seen, .909 unseen (inflated by coupon and maturity differences; prefer spread R²). On unseen issuers the ML advantage nearly vanishes and ridge matches or beats it.

| Nominal | Coverage seen | Coverage unseen | Mean price width per 100, seen / unseen |
|---|---|---|---|
| 80% | 78.2% [75.9, 80.6] | 75.5% [67.6, 82.7] | 2.30 / 2.87 |
| 90% | 89.6% [87.6, 91.5] | 90.1% [86.6, 93.3] | 3.11 / 3.89 |
| 95% | 95.4% [94.2, 96.6] | 96.7% [94.6, 98.5] | 3.84 / 5.06 |

At 90%, raw quantile regression covered 88.1% / 77.7%; CQR 92.5% / 90.9% with wider seen-issuer intervals. `python scripts/evaluate_model.py` prints everything.

**Disclosure:** the generator was corrected after test results had been seen (see the audit log). On the earlier flawed dataset, seen-issuer 90% coverage was 86.2%; shuffling calibration and test months restored 90.0%, indicating time shift. Treat coverage as variable across datasets and periods.

## Performance
2 vCPU Intel Xeon 2.10 GHz, 7 GB, Python 3.13.18; `python scripts/benchmark.py`.

| Measure | p50 / p95 ms | n |
|---|---|---|
| engine valuation | 7.3 / 10.0 | 300 |
| API predict | 11.8 / 16.7 | 200 |
| API explain | 17.6 / 24.9 | 50 |
| API stress (4 levels) | 16.1 / 21.9 | 50 |

Batch: 908 bonds/s (300 bonds, in process). API throughput: 70 req/s with 1 client, 47 req/s with 8 (single process; contention, so more clients do not help). Pinning `OMP_NUM_THREADS=1` for serving cut median predict latency from 39.8 to 12.7 ms in an A/B run.

| Scale | Rows | Preprocess s | Train+eval s | Total s | Bundle MB |
|---|---|---|---|---|---|
| 1x | 14,939 | 9.4 | 15.1 | 25.2 | 2.7 |
| 10x | 154,087 | 226.0 | 82.5 | 312.4 | 14.9 |

**10x would break the three-minute budget** if training at startup. The bottleneck is the per-row comparable search (pool scan per query). Fixes: bucket the pool by rating and date, vectorize, cache features, or train offline. Larger runs also use a different simulated market, so errors are not comparable across rows.

## Liquidity, stress, explanations, scenarios, drift
- **Score** (0–100): frequency .25, bid-ask .30, recency .20, volume .15, comparables .10; transforms in `src/liquidity/scoring.py`. Weights are judgemental. Missing parts are dropped, and the basis is labelled observed or proxy.
- **Stress** s: trades and volume ×(1−s), bid-ask ÷(1−s), recency (d+1)/(1−s)−1; the model is re-run. Response is step-like. Exit cost is shown separately. Out-of-range states are flagged.
- **SHAP**: additive in spread bps; price effects are order-dependent.
- **Scenarios**: rate shocks hold spread constant; other changes rebuild cash flows and re-run the model.
- **Drift**: PSI (<0.10, 0.10–0.25, >0.25) plus KS. The test window shows significant drift, led by calendar-driven features (curve slope, benchmark rate, age) and comparable spread. This does not prove degradation.

## Reliability status
Rules are in `valuation_engine.py`. Most stored sample bonds are rated Low (512 of 729; 131 Moderate, 74 High, 12 Unreliable): old observations are aged to the latest curve date, and wide intervals, very low liquidity and out-of-range inputs all downgrade. The thresholds are design choices that have not been validated against realised errors.

## API
`GET /api/v1/` `health`, `bonds`, `valuation/{bond_id}`, `portfolio`, `valuations/recent`, `model/metrics`, `model/calibration`, `model/drift`, `model/importance`.
`POST /api/v1/` `valuation/predict`, `valuation/batch`, `bonds/upload`, `comparables`, `explain`, `stress-test`, `scenario/simulate`.
```sh
curl -X POST localhost:8000/api/v1/valuation/predict -H 'content-type: application/json' \
  -d '{"bond_id":"BOND_00002","confidence_level":0.9}'
```
Response (abridged, from the sample data):
```json
{"bond_id":"BOND_00002","face_value":1000.0,"estimated_fair_value":916.81,"lower_bound":878.2,
 "upper_bound":957.52,"confidence_level":0.9,"valuation_method":"Hybrid Valuation",
 "calibration_group":"unseen","reliability_status":"Moderate",
 "reliability_reasons":["interval half-width 4.3% of value","liquidity is partly proxy-based","issuer not in training data"]}
```
```sh
curl -X POST localhost:8000/api/v1/scenario/simulate -H 'content-type: application/json' \
  -d '{"bond_id":"BOND_00002","changes":{"rate_shift_bps":100}}'
```

## Tests
`pytest -q` — 70 tests: reference pricing, property-based invariants, validation, leakage, conformal ranks, concurrency, stress monotonicity, API errors.

## Screenshots
See `docs/screenshots/`.

## Limitations and next steps
Synthetic data only. No callable, puttable, floating, amortising or perpetual bonds; INR only; C/D ratings rejected. Intervals exclude curve and rate risk and are unvalidated for stressed or hypothetical states. The comparable pool is frozen at training; uploads do not join it or retrain. No authentication or rate limiting; the model file is pickle-based, so load only your own. Next: real data, rolling recalibration, faster comparables, multiple API workers, Docker CI.
