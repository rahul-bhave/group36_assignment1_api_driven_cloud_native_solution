# AIMLCZG549 Assignment I — Hotel Booking Cancellation Pipeline

A Prefect data pipeline that pre-processes and explores the Kaggle **Hotel booking demand**
dataset every 2 minutes, logs every step to the Prefect Cloud dashboard, and exposes its
details through Prefect's built-in REST API.

| Assignment item | Where it is done |
|---|---|
| 1.1 Business understanding | Section "Business problem" below |
| 1.2 Data ingestion | `pipeline.py` → `ingest_data` |
| 1.3 Pre-processing | `summary_statistics`, `display_data_types`, `check_missing_values`, `impute_missing`, `normalize_data` |
| 1.4 EDA | `correlation_analysis`, `binning`, `encode_features`, `feature_importance`, `visualize` |
| 1.5 DataOps | `hotel_booking_pipeline` flow, served on a 120-second interval; logs + artifacts on Prefect Cloud |
| 3.1 / 3.2 API access | `api_client.py` (7 application details via the Prefect REST API) |
| 3.3 API testing | `postman_collection.json` (13 requests with status-code tests) |

## Business problem (1.1)

Hotels lose revenue when a confirmed booking is cancelled late: the room often stays empty or is
resold at a discount. In this dataset **37.04%** of 119,390 bookings were cancelled. If the hotel
can tell at booking time which reservations are likely to cancel, it can overbook safely, ask for
a deposit, or send targeted retention offers. The pipeline prepares the data and finds the
factors that drive cancellation, as groundwork for a cancellation-prediction model.

## Dataset (1.2)

- **Hotel booking demand** — Kaggle: `jessemostipak/hotel-booking-demand`
  (source paper: Antonio, Almeida & Nunes, *Data in Brief*, 2019)
- 119,390 rows × 32 columns; a City Hotel and a Resort Hotel in Portugal, arrivals July 2015 – August 2017
- Target: `is_canceled` (1 = cancelled)
- Each run first downloads the file directly from Kaggle with `kagglehub`. If that fails (no internet, Kaggle unreachable),
  it falls back to the local copy in `data/hotel_bookings.csv`, and only if that is also missing to a public mirror.
  The log line `Data source: ...` shows which one was used.

## Run it

```bash
pip install -r requirements.txt

# 1. Connect to Prefect Cloud (free account at https://app.prefect.cloud)
prefect cloud login            # choose "Log in with a web browser"

# 2. Optional: one manual run to check everything works
python pipeline.py --once

# 3. Start the scheduled deployment - leave this terminal open
python pipeline.py
```

Step 3 registers the deployment `hotel-eda-every-2-min` and starts a run every 2 minutes.
In Prefect Cloud you will see:

- **Deployments** → `hotel-eda-every-2-min` with schedule "Every 2 minutes"
- **Runs** → a new flow run every 2 minutes, each with 12 task runs and the full log
- **Artifacts** → 7 result tables and the `pipeline-run-report` summary, refreshed on every run

Charts are written to `outputs/plots/` (8 PNG files) and the normalised data to
`outputs/hotel_bookings_normalized.csv`.

Stop with `Ctrl+C` when you have your screenshots and video, so the runs do not keep accumulating.

## API access (Sub-objective 2)

```bash
python api_client.py
```

The script reads the API URL and key from the Prefect profile created by `prefect cloud login`,
calls the endpoints below, prints the details, checks each HTTP status code, and saves every
request/response to `outputs/api_responses.json`.

| # | Detail retrieved | Endpoint | Expected |
|---|---|---|---|
| 1 | Flow (id, name, created) | `POST /flows/filter` | 200 |
| 2 | Deployment (name, status, entrypoint, schedule) | `POST /deployments/filter` | 200 |
| 3 | Recent flow runs (state, start, duration) | `POST /flow_runs/filter` | 200 |
| 4 | Run counts | `POST /flow_runs/count` | 200 |
| 5 | Task runs of the latest run | `POST /task_runs/filter` | 200 |
| 6 | Logs of the latest run | `POST /logs/filter` | 200 |
| 7 | Artifacts published | `POST /artifacts/latest/filter` | 200 |
| 8–10 | Flow / deployment / flow run by id | `GET /flows/{id}` etc. | 200 |
| 11 | Unknown flow id | `GET /flows/{random-uuid}` | 404 |
| 12 | Invalid request body | `POST /flows/filter` | 422 |
| 13 | No API key (Cloud only) | `GET /flows/{id}` | 401 |

### Postman

1. Import `postman_collection.json`.
2. In the collection's **Variables** tab set
   - `base_url` = output of `prefect config view` → `PREFECT_API_URL`
     (looks like `https://api.prefect.cloud/api/accounts/<account-id>/workspaces/<workspace-id>`)
   - `api_key` = an API key from Prefect Cloud → profile icon → **API Keys** → Create
3. Run requests 1, 2, 3 in order — they store `flow_id`, `deployment_id`, `flow_run_id` automatically —
   then the rest. Each request has a status-code test, so the **Test Results** tab shows PASS.

## What the pipeline does

**Pre-processing (1.3)**
- Summary statistics for the 20 numeric columns; data types for all 32 columns.
- Missing values found in 4 columns: `company` (94.3%), `agent` (13.7%), `country` (0.4%), `children` (4 rows).
- Imputation: `children` → median. `agent` and `company` are ID codes, so missing means
  "no agent / no company" and is filled with 0 rather than a median. `country` → most frequent value.
- Min-Max normalisation of 17 numeric feature columns to [0, 1] (target and ID columns excluded).

**EDA (1.4)**
- Pearson correlation matrix; correlation of each numeric feature with the target; top correlated pairs.
- Cramér's V for categorical features against the target.
- Binning: fixed-width bins for `lead_time`, quartile bins for `adr`, stay-length bins — with cancellation rate per bin.
- Encoding: ordinal (month), label encoding (`country`, `assigned_room_type`), one-hot for the 7 low-cardinality columns.
- Feature importance: Random Forest (100 trees) on a 30,000-row random sample.
  `reservation_status` and `reservation_status_date` are dropped first because they record the outcome (target leakage).
- 8 charts: 3 univariate, 4 bivariate, 1 feature-importance.

**Findings from the run**
- Lead time is the strongest numeric signal (r = 0.29): cancellation climbs from 9.6% for bookings made
  0–7 days ahead to 67.7% for bookings made more than a year ahead.
- Deposit type is the strongest categorical signal (Cramér's V = 0.48), followed by country (0.36) and market segment (0.27).
- Special requests (r = −0.23) and a requested parking space (r = −0.20) go with lower cancellation.
- Random Forest out-of-bag accuracy: 0.877. Top features: lead time, country, deposit type, ADR.

## Report outline (for `<groupid>.docx`)

1. Title page — course, assignment, group id, member names and BITS IDs
2. Business problem and dataset (text above)
3. Architecture — laptop runs `pipeline.py` (flow + scheduler polling) → Prefect Cloud stores runs, logs, artifacts → REST API → Python client / Postman
4. Pre-processing — code snippets + screenshot of each task's log in Prefect Cloud
5. EDA — the 8 plots from `outputs/plots/` with one or two lines of interpretation each
6. DataOps — screenshots: deployment page with the 2-minute schedule, runs list showing runs 2 minutes apart, a flow-run graph, the logs tab, the artifacts page
7. API access — `api_client.py` output, and for each Postman request a screenshot showing URL, body, status code and response
8. Contribution of each group member
9. Link to the demo video

## Video checklist

1. Show the dataset on Kaggle and state the business problem.
2. Walk through `pipeline.py` briefly (tasks → flow → `serve(interval=120)`).
3. Run `python pipeline.py`; show the terminal picking up a scheduled run.
4. Prefect Cloud: deployment and schedule, runs list (2 minutes apart), one run's task graph and logs, artifacts.
5. Open two or three plots from `outputs/plots/`.
6. Run `python api_client.py`, then the Postman collection with status codes and test results.
