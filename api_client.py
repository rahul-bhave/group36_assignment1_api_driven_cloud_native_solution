"""
Sub-Objective 2 - API access.

Uses Prefect's built-in REST API to retrieve and display application details:
flow, deployment + schedule, flow runs, task runs, logs and artifacts.

The API URL and key are read from the active Prefect profile, so after
`prefect cloud login` this works with no extra configuration:

    python api_client.py
"""
import json
import uuid
from pathlib import Path

import requests
from prefect.settings import PREFECT_API_KEY, PREFECT_API_URL

FLOW_NAME = "hotel-booking-data-pipeline"
BASE = (PREFECT_API_URL.value() or "http://127.0.0.1:4200/api").rstrip("/")
KEY = PREFECT_API_KEY.value()
HEADERS = {"Content-Type": "application/json"}
if KEY:
    HEADERS["Authorization"] = f"Bearer {KEY.get_secret_value() if hasattr(KEY, 'get_secret_value') else KEY}"

results = []  # (label, method, path, status, expected)
saved = {}


def call(label, method, path, body=None, expected=200, headers=HEADERS):
    r = requests.request(method, BASE + path, headers=headers, json=body, timeout=30)
    ok = "PASS" if r.status_code == expected else "FAIL"
    results.append((label, method, path, r.status_code, expected, ok))
    try:
        data = r.json()
    except ValueError:
        data = r.text
    saved[label] = {"request": {"method": method, "url": BASE + path, "body": body},
                    "status_code": r.status_code, "response": data}
    print(f"\n[{ok}] {label}\n      {method} {path}  ->  HTTP {r.status_code}")
    return data


def show(title, rows):
    print(f"      --- {title} ---")
    for k, v in rows.items():
        print(f"      {k:<27}: {v}")


print(f"Prefect API: {BASE}")

# 1. Flow ------------------------------------------------------------------
flows = call("1. Flow details", "POST", "/flows/filter", {"flows": {"name": {"any_": [FLOW_NAME]}}})
flow = flows[0]
show("Flow", {"id": flow["id"], "name": flow["name"], "created": flow["created"], "tags": flow["tags"]})

# 2. Deployment + schedule -------------------------------------------------
deps = call("2. Deployment details", "POST", "/deployments/filter", {"flows": {"id": {"any_": [flow["id"]]}}})
dep = deps[0]
sched = dep["schedules"][0] if dep.get("schedules") else {}
show("Deployment", {
    "id": dep["id"], "name": dep["name"], "status": dep.get("status"),
    "entrypoint": dep.get("entrypoint"), "tags": dep.get("tags"),
    "schedule interval (s)": sched.get("schedule", {}).get("interval"),
    "schedule active": sched.get("active"),
})

# 3. Flow runs -------------------------------------------------------------
runs = call("3. Recent flow runs", "POST", "/flow_runs/filter", {
    "flows": {"id": {"any_": [flow["id"]]}},
    "flow_runs": {"state": {"type": {"any_": ["COMPLETED", "FAILED", "CRASHED"]}}},
    "sort": "START_TIME_DESC", "limit": 5,
})
print(f"      --- Last {len(runs)} finished runs ---")
print(f"      {'run name':<26}{'state':<12}{'start time':<28}{'duration (s)'}")
for r in runs:
    print(f"      {r['name']:<26}{r['state_name']:<12}{str(r['start_time'])[:26]:<28}{r['total_run_time']:.1f}")
latest = runs[0]

# 4. Run counts ------------------------------------------------------------
total = call("4. Flow run count", "POST", "/flow_runs/count", {"flows": {"id": {"any_": [flow["id"]]}}})
done = call("4b. Completed run count", "POST", "/flow_runs/count", {
    "flows": {"id": {"any_": [flow["id"]]}}, "flow_runs": {"state": {"type": {"any_": ["COMPLETED"]}}}})
show("Counts", {"all runs (incl. scheduled)": total, "completed": done})

# 5. Task runs of the latest run --------------------------------------------
tasks = call("5. Task runs of latest flow run", "POST", "/task_runs/filter", {
    "flow_runs": {"id": {"any_": [latest["id"]]}}, "sort": "EXPECTED_START_TIME_ASC", "limit": 50})
print(f"      --- {len(tasks)} task runs in '{latest['name']}' ---")
for t in tasks:
    print(f"      {t['name']:<40}{t['state_name']:<12}{t['total_run_time']:.2f}s")

# 6. Logs of the latest run --------------------------------------------------
logs = call("6. Logs of latest flow run", "POST", "/logs/filter", {
    "logs": {"flow_run_id": {"any_": [latest["id"]]}}, "sort": "TIMESTAMP_ASC", "limit": 200})
print(f"      --- {len(logs)} log records; first 8 shown ---")
for entry in logs[:8]:
    print(f"      {entry['timestamp'][11:19]}  {entry['message'].splitlines()[0][:90]}")

# 7. Artifacts ---------------------------------------------------------------
arts = call("7. Latest artifacts", "POST", "/artifacts/latest/filter", {"limit": 20})
print(f"      --- {len(arts)} artifacts published by the pipeline ---")
for a in arts:
    print(f"      {a['key']:<28}{a['type']:<10}{a.get('description') or ''}")

# 8. Single-resource GETs ----------------------------------------------------
call("8. GET flow by id", "GET", f"/flows/{flow['id']}")
call("9. GET deployment by id", "GET", f"/deployments/{dep['id']}")
call("10. GET flow run by id", "GET", f"/flow_runs/{latest['id']}")

# 9. Negative tests - verify error status codes -------------------------------
call("11. Unknown flow id (expect 404)", "GET", f"/flows/{uuid.uuid4()}", expected=404)
call("12. Invalid body (expect 422)", "POST", "/flows/filter", {"limit": "not-a-number"}, expected=422)
if KEY:  # only meaningful on Prefect Cloud, where the API requires a key
    call("13. Missing API key (expect 401)", "GET", f"/flows/{flow['id']}", expected=401,
         headers={"Content-Type": "application/json"})

# Summary ---------------------------------------------------------------------
print("\n" + "=" * 96)
print(f"{'API test':<38}{'method':<8}{'status':<8}{'expected':<10}result")
print("-" * 96)
for label, method, path, status, expected, ok in results:
    print(f"{label:<38}{method:<8}{status:<8}{expected:<10}{ok}")
print("=" * 96)

out = Path(__file__).resolve().parent / "outputs" / "api_responses.json"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(saved, indent=2, default=str))
print(f"Full request/response details saved to {out}")
