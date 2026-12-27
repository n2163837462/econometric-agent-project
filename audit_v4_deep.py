
import json
import csv
from pathlib import Path
from econagent.benchmark import load_tasks

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
NAMES = ["direct", "plan_execute", "tool_loop"]

tasks = {t["task_id"]: t for t in load_tasks()}
summaries = []
all_errors = []

def parse_answer(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(raw)
    except Exception:
        try:
            start, end = raw.find("{"), raw.rfind("}")
            return json.loads(raw[start:end+1]) if start >= 0 else None
        except Exception:
            return None

for name in NAMES:
    records = [
        json.loads(line)
        for line in (RESULTS / f"{name}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    n = len(records)
    answer_matches = 0
    answer_checks = 0
    alpha_errors = []
    beta_errors = []
    alpha_hits = 0
    beta_hits = 0

    for r in records:
        tid = r["task_id"]
        task = tasks[tid]
        ans = parse_answer(r.get("answer"))
        trace = r.get("trace", [])

        if ans is None:
            all_errors.append({
                "harness": name, "task_id": tid,
                "issue": "Answer parsing failed"
            })
            continue

        # Find actual OLS tool result in execution trace
        tool_result = None
        for item in trace:
            if item.get("tool") == "run_ols" and isinstance(item.get("result"), dict):
                tool_result = item["result"]
                break

        if tool_result is None:
            for item in trace:
                result = item.get("result")
                if isinstance(result, dict) and "alpha" in result and "beta" in result:
                    tool_result = result
                    break

        if tool_result is None:
            all_errors.append({
                "harness": name, "task_id": tid,
                "issue": "OLS tool result missing from trace"
            })
            continue

        for key in ["alpha", "beta"]:
            av = ans.get(key)
            tv = tool_result.get(key)

            if isinstance(av, (int, float)) and isinstance(tv, (int, float)):
                answer_checks += 1
                if abs(av - tv) <= 1e-6:
                    answer_matches += 1
                else:
                    all_errors.append({
                        "harness": name,
                        "task_id": tid,
                        "issue": f"{key} differs from OLS tool result",
                        "answer_value": av,
                        "tool_value": tv
                    })

        ref = task["reference"]
        a_true = ref["dgp_alpha"]
        b_true = ref["dgp_beta"]
        a_est = tool_result["alpha"]
        b_est = tool_result["beta"]

        ae = a_est - a_true
        be = b_est - b_true
        alpha_errors.append(ae)
        beta_errors.append(be)

        scoring = task.get("scoring", {})
        if abs(ae) <= scoring.get("alpha_abs_tolerance", 0.12):
            alpha_hits += 1
        if abs(be) <= scoring.get("beta_abs_tolerance", 0.12):
            beta_hits += 1

    def metrics(values):
        if not values:
            return 0, 0
        bias = sum(values) / len(values)
        rmse = (sum(x*x for x in values) / len(values)) ** 0.5
        return bias, rmse

    abias, armse = metrics(alpha_errors)
    bbias, brmse = metrics(beta_errors)

    summaries.append({
        "harness": name,
        "tasks": n,
        "answer_tool_match_rate": answer_matches / answer_checks if answer_checks else 0,
        "answer_tool_checks": answer_checks,
        "alpha_bias": abias,
        "alpha_rmse": armse,
        "beta_bias": bbias,
        "beta_rmse": brmse,
        "alpha_tolerance_rate": alpha_hits / n if n else 0,
        "beta_tolerance_rate": beta_hits / n if n else 0
    })

for s in summaries:
    print("\n", s["harness"])
    for k, v in s.items():
        if k != "harness":
            print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")

with (RESULTS / "deep_audit_summary.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    writer = csv.DictWriter(f, fieldnames=summaries[0].keys())
    writer.writeheader()
    writer.writerows(summaries)

with (RESULTS / "deep_audit_issues.csv").open(
    "w", newline="", encoding="utf-8-sig"
) as f:
    fields = ["harness", "task_id", "issue", "answer_value", "tool_value"]
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(all_errors)

print("\nDeep audit completed.")
print("Deep audit issues:", len(all_errors))
print("Saved:", RESULTS / "deep_audit_summary.csv")
