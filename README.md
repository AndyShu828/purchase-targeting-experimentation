# Purchase Propensity Targeting & Experimentation Platform

[![ci](https://github.com/AndyShu828/purchase-targeting-experimentation/actions/workflows/ci.yml/badge.svg)](https://github.com/AndyShu828/purchase-targeting-experimentation/actions/workflows/ci.yml)

日本語の概要は [README_ja.md](README_ja.md) にあります。

An end-to-end data platform on public e-commerce event data (109,950,743 events), set in a BNPL
business: Parquet storage, data-quality checks, a feature pipeline written twice (SQL and PySpark),
an Airflow DAG that scores every day and checks drift, BigQuery and a Looker Studio dashboard. On
top of it: predict who will purchase in the next 14 days, test whether a zero-fee instalment coupon
creates incremental purchases, and choose how many coupons to send.

| Phase | Scope | Status |
| --- | --- | --- |
| P0 | Environment, CSV → Parquet ingestion, development sample | Done (`v0.1-p0`) |
| P1 | Data quality, 30-minute sessionization, analysis SQL, BigQuery load, pruning experiments | Done |
| P2 | Feature pipeline: 20 features at three cutoffs, in DuckDB SQL and PySpark, leakage checks | Done |
| P3 | Purchase propensity: RFM and logistic baselines, LightGBM, Platt calibration, SHAP, MLflow, batch scoring | Done (`v0.3-p3`) |
| P4 | Pre-registered coupon experiment (simulated effects), power analysis, CUPED, profit curve | Done (`v0.4-p4`) |
| P5 | Airflow daily scoring, PSI drift monitoring, 48-day replay | Done |
| P6 | Performance alarm (lift@10%), Looker Studio dashboard: funnel and retention | Done |

Built with an AI coding assistant; the design decisions and the reasons for them are recorded in
[`docs/`](docs/).

## Architecture

```mermaid
flowchart LR
    raw["REES46 CSV<br/>14.7 GB"] -->|convert + verify row counts| pq["Parquet<br/>61 daily partitions, 2.0 GB"]
    pq --> sql["Analysis SQL<br/>DuckDB, BigQuery dialect"]
    pq -->|export + load + assertions| bq[("BigQuery")]
    pq --> feat["Features at 3 cutoffs<br/>DuckDB SQL = PySpark"]
    feat --> model["LightGBM + Platt<br/>MLflow"]
    model --> exp["Coupon experiment<br/>simulated effects"]
    subgraph dag["Airflow DAG daily_score"]
        direction LR
        score["score"] --> psi["psi"] --> alert["alert<br/>PSI ≥ 0.25 fails"]
    end
    model --> dag
    sql -->|result tables as Parquet, bq load| bq
    bq --> looker["Looker Studio"]
```

CI (GitHub Actions) runs `ruff`, `sqlfluff` (BigQuery dialect) and `pytest` on every pull request.

## Key findings

### The data (P1)

All figures are on the full data (109,950,743 events) and link to the query that produces them.

**1. The data has a 38.4-hour purchase blackout, and it overturned an earlier conclusion.**
No purchase event was recorded from 2019-11-14 18:09:37 to 2019-11-16 08:32:34 UTC, while views and
carts ran at a record rate. Every earlier check reconciled totals, and a missing day breaks no
total, so it went unnoticed until a per-day, per-event-type check was added. Removing the sessions
that overlap it shrinks the apparent rise in cart abandonment from October to late November from
15.4pp to about 2.1pp,
moves strict cart → purchase conversion from 40.45% to 48.50%, and moved the experiment's
observation window to 11/18–11/30.
→ [docs/incident_2019_11_15.md](docs/incident_2019_11_15.md)

**2. `user_session` is a cookie, not a session, so sessions are re-cut on a 30-minute timeout.**
99.996% of `user_session` values map to one user, but the longest gap inside one is 57 days, and
that maximum grows in step with the observation window (8.62× for an 8.71× longer window) — no
timeout is being applied. Using it as a session undercounts sessions by 2.13% and overstates
session purchase conversion by 1.9% relative, in a fixed direction.
→ [docs/data_quality.md](docs/data_quality.md) (check five), [docs/sessionization.md](docs/sessionization.md)

**3. "How soon do customers buy again" depends on what counts as one purchase — by a factor of two.**
The 80th-percentile repurchase interval is 5.96 days if every purchase event counts, and 10.88 days
if purchases less than 30 minutes apart are one shopping occasion. Both are upper bounds because of
the blackout; dropping the intervals that span it gives 3.63 and 6.95 days. The absolute figures
move, the ratio does not (1.83 and 1.91), so a coupon timing rule has to name its definition.
→ [repurchase_interval_distribution.sql](sql/analysis/repurchase_interval_distribution.sql),
[repurchase_interval_outage_sensitivity.sql](sql/analysis/repurchase_interval_outage_sensitivity.sql)

Also measured:

- **A third of purchase sessions never pass through a cart.** 29.56% of purchase sessions bought a
  product the user never carted anywhere in the 61 days, so the view → cart → purchase funnel is not
  the path most purchases take here.
  → [session_funnel_purchase_decomposition.sql](sql/analysis/session_funnel_purchase_decomposition.sql)
- **Category conversion spans 39.5×**, 0.21% to 8.19% across the 338 categories with at least
  100 purchasing sessions. → [category_conversion_rate.sql](sql/analysis/category_conversion_rate.sql)
- **A green dry run is not a working query.** Two-argument `LOG` takes its arguments in opposite
  orders on DuckDB and BigQuery; every file dry-ran clean, and only running them for real caught it.
  → [docs/sql_dialects.md](docs/sql_dialects.md)

### Storage, engines and cost

Measured, not assumed.

- **Parquet: 7.3× smaller than CSV, about 50× faster to aggregate.** 14.7 GB of CSV becomes 2.0 GB
  of zstd Parquet in 61 daily partitions, row counts reconciled per month. A daily purchase count
  for October takes 2.23 s on the CSV and about 0.04 s on Parquet (DuckDB, warm cache).
  → [docs/storage.md](docs/storage.md)
- **On BigQuery, filtering on a non-clustered column cost more than no filter** (967 MB against
  679 MB), because a columnar engine must read every column a `WHERE` clause names. Clustering on
  `event_type` cut a partition-pruned scan by a further 3.0×.
  → [docs/sql_performance.md](docs/sql_performance.md)
- **The same 20 features in DuckDB SQL and in PySpark agree exactly, and DuckDB is 1.4–5× faster
  on one machine.** Outputs were compared column by column per user at all three cutoffs: zero
  differing rows in all 18 group × cutoff pairs. The gap is widest on light per-user counts (Spark's
  fixed overhead) and narrowest on sessionization.
  → [docs/spark_vs_duckdb.md](docs/spark_vs_duckdb.md)

### The daily pipeline (P5)

One Airflow 3 DAG, `daily_score`: `score` builds the cutoff's features with Spark and scores every
user, `psi` compares the score and the top five SHAP features with the validation population
(cutoff 2019-11-01, cuts frozen), and `alert` fails the run if any PSI reaches 0.25. Each task runs
a script in the project's environment, so the DAG holds no logic and the scripts run without
Airflow. The thresholds were committed before the replay.
→ [docs/pipeline.md](docs/pipeline.md)

![daily_score replayed over 48 cutoffs, 2019-10-15 to 2019-12-01, all green](docs/figures/p5_replay_grid.png)

**1. No alert in 48 days; three values were logged.** No PSI reached 0.25. Three were between 0.1
and 0.25 and went to the log: the score on 11-17 (0.1230) and 11-18 (0.1179), and
`days_since_last_event` on 11-18 (0.1071).

**2. The purchase blackout did not show up.** Windows covering 11-14 to 11-16 (cutoffs 11-15 to
11-30) kept `n_purchases_per_day` at 0.0064 or below. On the reference it has two bins, zero
(90.1% of users) and above zero, so its PSI only sees the share of buyers.

**3. The score drifted on 11-05 while the five monitored features did not** (0.0010 → 0.0489).
The five carry about 64% of the SHAP importance; finding the feature behind it is left open.

**4. Four cutoffs ran out of Spark memory at 16 threads.** 11-24, 11-25, 11-26 and 11-29 failed in
`score` twice each; the 8g driver's execution memory is shared by the running tasks. Scoring now
uses 8 threads, and all four passed.

### Monitoring and dashboard (P6)

**A performance alarm fixed before any realized lift was computed.** Drift (PSI) is known on the
cutoff day; whether the ranking still works is known only when the 14-day label window closes. The
alarm is lift@10% below 3.43: validation's 4.2920 less 20%, wider than the 12.8% decay already seen
on test, so the known decay does not trigger it. lift@10% rather than AP, because AP moves with the
purchase rate and cannot be compared across dates.
→ [docs/monitoring.md](docs/monitoring.md)

**Looker Studio, page 1: funnel and retention.** The result tables are computed on the full data
in DuckDB, saved as Parquet and loaded to BigQuery by script, so the dashboard shows the same
numbers as the docs and can be rebuilt after the sandbox tables expire. 5.98% of sessions end in a
purchase; 12.78% of buyers buy again the following calendar week, pooled over eight weekly cohorts.
→ [docs/dashboard.md](docs/dashboard.md)

![Looker Studio page 1: session purchase rate 5.98, bought again next week 12.78%, cohort heatmap](docs/figures/p6_page1_funnel_retention.png)

### The model (P3)

Test set: users active in the 14 days before 2019-11-18, labelled on purchases 11/18–11/30,
evaluated once against a checklist fixed before any label was read.
→ [docs/model_report.md](docs/model_report.md)

**1. The ranking survives the move to the November sale; the probability level does not.**
LightGBM's ROC-AUC goes from 0.7657 on validation to 0.7614 on test, but after Platt calibration
on validation it still overstates the test-period purchase rate 1.59× (adjusted for the 13-day
label window) and 1.75× in the top decile, where coupons go. So P4 targets by share, which needs
only the ranking, and takes the purchase level from its control group.

**2. The simpler model wins the top decile.** LightGBM leads logistic regression on ROC-AUC, AP and
lift@20%, but in the test period's top decile the logistic is ahead: lift@10% +0.027, paired
bootstrap 95% interval [+0.008, +0.046]. The model was frozen before the test, so it stays
LightGBM.

**3. Users who have never bought rank behind lapsed buyers.** Against a past buyer who does not
come back, a future first-time buyer in the window is ranked higher only 10.7% of the time, and
first-time buyers are 57% of test buyers. RFM cannot rank them at all (ROC-AUC 0.5000); the
model's gain over RFM comes mostly from them.

Also found along the way: a category id above int32 that LightGBM silently turned into NaN when
declared categorical, and outage-corrected `*_per_day` features that the trees never used because
they tied with the raw counts on the training data (§8 of the report).

### The coupon experiment (P4) — effects simulated

The control group's outcomes are real; the treatment group's are the real outcomes plus an
injected effect. These results show whether the method recovers a known effect, not what a real
coupon does.
→ [docs/experiment_report.md](docs/experiment_report.md)

**1. The pre-registered primary test was expected to miss, and did.** In decile 1 the minimum
detectable effect is 0.479pp and the injected effect 0.1pp, so power is 8.5%. Result: +0.047pp,
95% CI [−0.257, +0.351]pp — no effect detected, and that is not evidence that the coupon does not
work.

**2. Sending to the highest scores is the worst of the three policies.** Sending to 10% of users,
targeting by estimated uplift (decile 5) adds 1,383 orders, random sending 760.8, and the top
scores (decile 1) 231: the top decile buys anyway. The coupon's cost is set by k, the waived fee
rate over the margin on incremental GMV; at k ≥ 5%, sending by score loses money at every volume,
and decile 1 breaks even only below k = 0.59%.

**3. The test was checked before it was trusted.** A/A over 1,000 salts: 50 false positives
overall and 39 in decile 1 (pass band 37–64). Sample ratio mismatch: p = 0.0175, no alarm; a
counterexample that drops 2.9% of low-activity users from treatment is caught (p = 1.8e-90) and,
left in, would have produced a false "the coupon works" (+0.061pp, p = 0.004). Recovery over
1,000 re-randomizations: every one of 44 intervals covered the true value 940–970 times.

## Data

[REES46 eCommerce behavior data](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store),
October–November 2019 (109,950,743 events), treated as a partner merchant's web events.
Treatment effects in the experiment (P4) are simulated, labelled as such wherever they appear, and
never reported as real effects.

Known defects, documented rather than silently cleaned:

- **Purchase tracking outage**, 2019-11-14 18:09:37 → 2019-11-16 08:32:34 UTC (finding 1).
- **Exact duplicate events**, zero prices, and missing `brand` / `category_code` —
  see [docs/data_quality.md](docs/data_quality.md) for each rule and its reason.

## Reproduce

Raw data is not committed. Download `2019-Oct.csv` and `2019-Nov.csv` into `data/raw/`, then:

```bash
pip install -e ".[dev]"
python -m pte.ingest.convert convert   # CSV -> Parquet partitioned by event_date (UTC)
python -m pte.ingest.convert verify    # row-count reconciliation
python -m pte.ingest.convert sample    # 2019-10-01..07 development sample
```

Run any analysis query locally with DuckDB. Queries are written in BigQuery SQL; the runner exposes
the data as a view named `events`.

```bash
python scripts/run_sql.py sql/analysis/session_funnel.sql          # development sample
python scripts/run_sql.py sql/analysis/session_funnel.sql --full   # all 61 days
python scripts/run_sql.py -e "SELECT event_type, COUNT(*) FROM events GROUP BY 1"
```

BigQuery (October only, sandbox project): create the table with
[sql/ddl/create_events.sql](sql/ddl/create_events.sql), export with
`scripts/export_bq_parquet.py --month 2019-10`, load with `scripts/load_bq_month.sh`, then run
[sql/ddl/assert_events_loaded.sql](sql/ddl/assert_events_loaded.sql) — zero rows means the load
is correct.

Features and models run under WSL / Linux (Spark needs Linux here), with `PTE_ENV=wsl`:

```bash
python scripts/build_features.py                      # feature and label tables at three cutoffs
python scripts/compare_models.py                      # baselines, LightGBM, calibration, segments on valid
python scripts/register_model.py                      # LightGBM + Platt -> MLflow, alias champion
python scripts/evaluate_test.py                       # the one test-set evaluation
python scripts/score_users.py --cutoff 2019-12-01     # batch scoring: probability and decile per user
python scripts/build_psi_reference.py                 # freeze the PSI cuts and shares on validation
python scripts/daily_psi.py --cutoff 2019-12-01       # one cutoff's PSI against the reference
python scripts/psi_alert.py --cutoff 2019-12-01       # fails if any PSI >= 0.25
```

The DAG in `dags/daily_score.py` runs `score_users.py`, `daily_psi.py` and `psi_alert.py` for each
cutoff; the reference is built once, outside it. Airflow 3.3 lives in
its own virtualenv and runs with `airflow standalone`, its DAG folder pointed at `dags/`
([docs/pipeline.md](docs/pipeline.md) §2).

CI runs `ruff check`, `ruff format --check`, `sqlfluff lint sql/` (BigQuery dialect) and `pytest`
on every pull request.

## Repository layout

```
configs/         environment settings (dev / staging / prod / wsl)
sql/analysis/    analysis and data-quality queries, BigQuery dialect
sql/ddl/         BigQuery table definition and post-load assertions
src/pte/         ingestion, features (PySpark), model, experiment, monitoring (PSI)
scripts/         query runner, BigQuery export/load, feature build, model, scoring and PSI scripts
dags/            the Airflow DAG daily_score
tests/           unit tests
docs/            design notes and findings
```

| Document | What it answers |
| --- | --- |
| [data_quality.md](docs/data_quality.md) | Eight checks on the raw events and the cleaning rules they led to |
| [sessionization.md](docs/sessionization.md) | Why sessions are re-cut, and what the choice changes |
| [incident_2019_11_15.md](docs/incident_2019_11_15.md) | The purchase blackout: detection, impact, corrected figures |
| [storage.md](docs/storage.md) | CSV vs Parquet: 14.7 GB of CSV becomes 2.0 GB of Parquet |
| [sql_performance.md](docs/sql_performance.md) | BigQuery pruning experiments: bytes scanned and billed per variant |
| [sql_dialects.md](docs/sql_dialects.md) | DuckDB vs BigQuery differences, each tested on both engines |
| [spark_vs_duckdb.md](docs/spark_vs_duckdb.md) | The same features on two engines: equality check, timings, one Spark optimization |
| [features.md](docs/features.md) | The three cutoffs and the 20 features |
| [leakage.md](docs/leakage.md) | Every leakage rule, and the test-set pre-registration |
| [model_report.md](docs/model_report.md) | P3 results: baselines, decay, SHAP, calibration, segments |
| [experiment_report.md](docs/experiment_report.md) | P4 results: what each step found, and what is real, simulated or assumed |
| [pipeline.md](docs/pipeline.md) | P5: the DAG, the cutoff it runs for, PSI and its thresholds, the replay |
| [monitoring.md](docs/monitoring.md) | Drift and performance monitoring, and why the alarm is lift@10% below 3.43 |
| [dashboard.md](docs/dashboard.md) | P6: how data reaches Looker Studio, and the choices behind page 1 |

`model_report.md` and `storage.md` are in English; the other design notes are in Chinese.
