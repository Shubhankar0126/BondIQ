# AI development audit log

**Tool:** Claude (Anthropic), agentic coding session; configured model id `claude-sonnet-5-5`. Date: 5 Dec 2026.
**Delegated:** one master build prompt covering design, all code, tests, benchmarks and documentation. The candidate should review the code and add their own verification here.

## Verification performed
Published Excel pricing examples; Hypothesis invariants; 70 automated tests; clean-clone `run.sh`; headless-browser pass over all 8 pages; measured benchmarks.

## Defects in AI-generated work that actually occurred
| # | Defect | Found by | Diagnosis | Fix |
|---|---|---|---|---|
| 1 | `[ICRA]AA+` normalised to unknown | failing unit test | prefix matching ran before brackets were removed | strip brackets first |
| 2 | Stored bonds were valued at their last trade date, not the current date | code review during build | API passed the stored record unchanged | `roll_forward` ages indicators; old price kept as history; test added |
| 3 | Generator always gave at least 1 trade in 90 days, so truly stale bonds were out of distribution | reliability chart and screenshots | `poisson(1 + ...)` floor | allow zero trades with consistent recency; regenerate and retrain. Done **after** test results were seen; metrics changed (seen 90% coverage 86.2% → 89.6%) |
| 4 | API predict about 3x slower than expected | benchmark and A/B run | OpenMP oversubscription on single-row inference | `OMP_NUM_THREADS=1` when serving (39.8 → 12.7 ms median) |
| 5 | A "ready after 11 ms" startup measurement was false | implausible value | an earlier server was still bound to the ports | killed processes, repeated: 35.5 s |
| 6 | Training code warned on a 3% model-gap threshold while serving the monotone model regardless | training log | rule and behaviour disagreed | documented as a design choice and the cost recorded in metadata |

## Not verified
Docker image build (registry blocked), PostgreSQL, real market data.
