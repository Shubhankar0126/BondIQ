# Problem 2 — Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** [Shubhankar Pandey]
**Institution & Roll Identifier:** [Vellore Institute of Technology | 23BAI11053]
**GitHub Repository Link:** [https://github.com/Shubhankar0126/BondIQ]
**Target Commit Hash:** [cdd770a653e4c29e0710055259d42c02fbd60cdc]

## 1. Problem Definition
Illiquid bonds lack reliable recent prices. A useful system must estimate fair value, quantify uncertainty, explain itself, and never present estimates as trades.

## 2. Solution Approach with Use Case
BondIQ predicts a bond's yield spread over a benchmark curve, then discounts its cash flows. Use case: an analyst values a thinly traded AA- NCD, sees a 90% prediction interval, reliability reasons and comparables, then stresses liquidity. Rating-matrix, comparable-bond and ridge models provide benchmarks. **All data is synthetic** (public sources were unreachable during development).

## 3. User Interface Design
Eight Streamlit pages in a dark finance theme: overview, valuation, portfolio explorer, liquidity stress, SHAP explanations, scenarios, monitoring and data upload.

## 4. System Architecture & Technical Approach
Validation → features and point-in-time comparables → monotone gradient boosting → DCF engine → FastAPI → Streamlit, with SQLite storage. Pricing supports 30/360, ACT/ACT and ACT/365F, accrued interest and short stubs. Uncertainty uses normalized split conformal prediction, calibrated separately for seen and unseen issuers. Splits are separated by time, with held-out issuer groups.

## 5. Invariants, Concurrency & Edge Conditions
Tested: positive prices, price falling as yield rises, yield round-trip, coupon schedules, no duplicate or price-feature leakage, missing values never zero-filled, ordered intervals containing the estimate, insufficient calibration, out-of-range warnings, meaningful API errors and concurrent requests. The model is read-only after loading; SHAP is lock-protected.

## 6. Empirical Benchmarks & Performance Metrics
Synthetic test window; 2 vCPU, seed 42.

| Metric | Seen issuers | Unseen issuers |
|---|---|---|
| Spread MAE / RMSE (bps) | 24.70 / 33.34 | 35.63 / 46.76 |
| Spread R² | 0.832 | 0.733 |
| Price MAE per 100 | 0.741 | 0.900 |
| Rating baseline price MAE | 1.100 | 1.017 |
| 90% interval coverage | 89.6% | 90.1% |
| Mean 90% width per 100 | 3.11 | 3.89 |

80% coverage was 78.2% / 75.5%; 95% was 95.4% / 96.7%. API predict p50 11.8 ms, p95 16.7 ms; 70 requests/s single client. Preprocessing 9.4 s; training and evaluation 15.1 s. Clean-clone local startup: 35.5 s with dependencies installed. 70 tests passed. **Docker image build was not verified** because the registry was blocked.

## 7. Trade-Off Analysis & Scalability Limits
Monotonic constraints give coherent stress behaviour but cost 3.2% validation MAE. Ridge matches or beats the served model on unseen issuers. Conformal coverage assumes exchangeability and is not guaranteed under drift; an earlier dataset version covered only 86.2% at 90% on seen issuers. At 10x data (154,087 rows), training took 312 s, mainly comparable search; it needs indexing or offline training. Eight concurrent clients reduced throughput to 47 requests/s. Callable and floating-rate bonds are unsupported.

## 8. AI Assistance Audit Log
Claude (configured model `claude-sonnet-5-5`) generated the design, code, tests and documentation from a build prompt. Full log: `docs/AI_AUDIT_LOG.md`.

Actual flaw: the AI-written data generator forced at least one trade per 90 days. Genuinely stale bonds therefore looked out-of-distribution. The reliability distribution exposed it; the cause was a `poisson(1 + …)` floor. The fix allowed zero trades with consistent recency, then retrained and retested. This occurred after test results had been viewed, so reported test figures are not a pristine first look.

Another: single-row inference suffered thread oversubscription; limiting serving to one OpenMP thread cut median latency from 39.8 to 12.7 ms in an A/B run.
