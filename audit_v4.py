
import json
import csv
from pathlib import Path
from econagent.benchmark import load_tasks

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
HARNESS_NAMES = ["direct", "plan_execute", "tool_loop"]

def parse_answer(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except Exception:
        try:
            start, end = text.find("{"), text.rfind("}")
            if start >= 0 and end > start:
                return json.loads(text[start:end+1])
        except Exception:
            pass
    return None

tasks = {t["task_id"]: t for t in load_tasks()}
summaries = []
issues = []

for name in HARNESS_NAMES:
    path = RESULTS / f"{name}.jsonl"
    records = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    parsed = 0
    alpha_ok = 0
    beta_ok = 0
    required_ok = 0
    total_tokens = 0
    total_runtime = 0
    tool_calls = 0
    decisions = 0
    interventions = 0

    for r in records:
        tid = r.get("task_id")
        task = tasks.get(tid)
        ans = parse_answer(r.get("answer"))

        if task is None:
            issues.append({"harness": name, "task_id": tid,
                           "issue": "Task ID not found"})
            continue

        if ans is None:
            issues.append({"harness": name, "task_id": tid,
                           "issue": "Answer JSON parse failed"})
        else:
            parsed += 1
            ref = task.get("reference", {})
            scoring = task.get("scoring", {})
            a_tol = scoring.get("alpha_abs_tolerance", 0.12)
            b_tol = scoring.get("beta_abs_tolerance", 0.12)

            a = ans.get("alpha")
            b = ans.get("beta")

            if isinstance(a, (int, float)) and abs(a-ref["dgp_alpha"]) <= a_tol:
                alpha_ok += 1
            else:
                issues.append({"harness": name, "task_id": tid,
                               "issue": "Alpha outside tolerance"})

            if isinstance(b, (int, float)) and abs(b-ref["dgp_beta"]) <= b_tol:
                beta_ok += 1
            else:
                issues.append({"harness": name, "task_id": tid,
                               "issue": "Beta outside tolerance"})

            required = scoring.get("required_fields", [])
            if all(k in ans and ans[k] is not None for k in required):
                required_ok += 1
            else:
                issues.append({"harness": name, "task_id": tid,
                               "issue": "Missing required fields"})

        usage = r.get("usage") or {}
        total_tokens += usage.get("total_tokens", 0)
        total_runtime += r.get("runtime_seconds", 0)
        tool_calls += r.get("tool_call_count", 0)
        decisions += r.get("decision_count", 0)
        interventions += r.get("controller_intervention_count", 0)

    n = len(records)
    summaries.append({
        "harness": name,
        "tasks": n,
        "parse_rate": parsed / n if n else 0,
        "alpha_accuracy": alpha_ok / n if n else 0,
        "beta_accuracy": beta_ok / n if n else 0,
        "required_fields_rate": required_ok / n if n else 0,
        "mean_tokens": total_tokens / n if n else 0,
        "total_tokens": total_tokens,
        "mean_runtime_seconds": total_runtime / n if n else 0,
        "mean_tool_calls": tool_calls / n if n else 0,
        "mean_decisions": decisions / n if n else 0,
        "interventions": interventions
    })

for s in summaries:
    print("\n", s["harness"])
    for k, v in s.items():
        if k != "harness":
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

for filename, rows in [
    ("audit_summary.csv", summaries),
    ("audit_issues.csv", issues)
]:
    if rows:
        with (RESULTS / filename).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

print("\nAudit completed.")
print("Issues:", len(issues))
print("Results:", RESULTS)
