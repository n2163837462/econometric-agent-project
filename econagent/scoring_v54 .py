"""
V5.4 unified scoring for Direct, Plan-Execute, and Tool Loop.
Reads the existing 100-task benchmark and three JSONL result files.
Does not call any API and does not modify raw experiment files.
"""

import json
import hashlib
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from .benchmark import ROOT, load_tasks
from .scoring_v53 import evaluate_record

RESULTS = ROOT / "results"
INPUTS = {
    "direct": RESULTS / "v5_direct.jsonl",
    "plan_execute": RESULTS / "v5_plan_execute.jsonl",
    "tool_loop": RESULTS / "v5_tool_loop.jsonl",
}

def read_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}, line {line_no}: invalid JSON: {exc}")
    return rows

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def holm_adjust(pvalues):
    p = np.asarray(pvalues, dtype=float)
    if len(p) == 0:
        return np.array([])
    order = np.argsort(p)
    adjusted = np.empty(len(p), dtype=float)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted

def bool_series(s):
    return s.map(lambda x: str(x).strip().lower() in ("true", "1", "yes"))

def main():
    RESULTS.mkdir(exist_ok=True)
    tasks_list = load_tasks()
    tasks = {t["task_id"]: t for t in tasks_list}

    expected = {f"V5-{i:03d}" for i in range(1, 101)}
    if set(tasks) != expected:
        raise RuntimeError(
            f"Benchmark must contain exactly V5-001..V5-100; "
            f"found {len(tasks)} tasks."
        )

    all_rows = []
    raw_by_method = {}
    integrity = []

    # Validate task IDs and score each method with the existing, audited V5.3
    # task-level evaluator. This preserves its diagnostic definitions.
    for method, path in INPUTS.items():
        if not path.exists():
            raise FileNotFoundError(path)

        records = read_jsonl(path)
        by_id = {}
        for record in records:
            task_id = record.get("task_id")
            if task_id in by_id:
                raise RuntimeError(f"{method}: duplicate task_id {task_id}")
            by_id[task_id] = record

        ids = set(by_id)
        if ids != expected:
            raise RuntimeError(
                f"{method}: task-ID mismatch. "
                f"Missing={sorted(expected-ids)}; extra={sorted(ids-expected)}"
            )

        scored = []
        for task_id in sorted(expected):
            record = by_id[task_id]
            if record.get("harness") != method:
                raise RuntimeError(
                    f"{method}/{task_id}: harness field is "
                    f"{record.get('harness')!r}"
                )
            row = evaluate_record(record, tasks[task_id])
            row["method"] = method
            scored.append(row)
            all_rows.append(row)

        raw_by_method[method] = by_id
        integrity.append({
            "method": method,
            "records": len(records),
            "unique_task_ids": len(ids),
            "empty_answers": sum(
                1 for r in records
                if not isinstance(r.get("answer"), (dict, str))
                or (isinstance(r.get("answer"), str) and not r["answer"].strip())
            ),
            "total_tokens": sum(
                (r.get("usage") or {}).get("total_tokens", 0) or 0
                for r in records
            ),
            "mean_runtime_seconds": np.mean([
                r.get("runtime_seconds", np.nan) for r in records
            ]),
            "result_file_sha256": sha256(path),
        })

    scores = pd.DataFrame(all_rows)
    scores.to_csv(RESULTS / "v54_quality_scores.csv", index=False, encoding="utf-8-sig")

    # Overall and scenario summaries; means of boolean fields are rates.
    numeric_cols = [
        c for c in scores.columns
        if c not in ("task_id", "harness", "scenario", "method",
                     "dataset_sha256", "strict_missing_tools",
                     "strict_unnecessary_tools", "executed_tools")
        and pd.api.types.is_numeric_dtype(scores[c])
    ]
    summary_rows = []
    for (method, scenario), group in scores.groupby(["method", "scenario"], dropna=False):
        row = {"method": method, "scenario": scenario, "tasks": len(group)}
        for col in numeric_cols:
            row[f"mean_{col}"] = group[col].mean()
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "v54_scenario_comparison.csv", index=False, encoding="utf-8-sig")

    overall_rows = []
    for method, group in scores.groupby("method"):
        row = {"method": method, "tasks": len(group)}
        for col in numeric_cols:
            row[f"mean_{col}"] = group[col].mean()
        overall_rows.append(row)
    pd.DataFrame(overall_rows).to_csv(
        RESULTS / "v54_quality_summary.csv", index=False, encoding="utf-8-sig"
    )

    # Paired task-level comparison for every method pair.
    pair_rows = []
    method_order = ["direct", "plan_execute", "tool_loop"]
    pivot = scores.pivot(index="task_id", columns="method")
    for a, b in combinations(method_order, 2):
        pair = pd.DataFrame({"task_id": sorted(expected)})
        for col in numeric_cols:
            av = scores[scores.method == a].set_index("task_id")[col]
            bv = scores[scores.method == b].set_index("task_id")[col]
            pair[f"{col}_{a}"] = pair.task_id.map(av)
            pair[f"{col}_{b}"] = pair.task_id.map(bv)
            # Convert boolean outcomes to 0/1 before subtraction.
            # Pandas/NumPy intentionally disallow bool - bool.
            pair[f"{col}_difference_{a}_minus_{b}"] = (
                pd.to_numeric(pair[f"{col}_{a}"], errors="coerce").astype(float)
                - pd.to_numeric(pair[f"{col}_{b}"], errors="coerce").astype(float)
            )
        pair["method_a"] = a
        pair["method_b"] = b
        pair_rows.append(pair)
    pd.concat(pair_rows, ignore_index=True).to_csv(
        RESULTS / "v54_paired_comparison.csv", index=False, encoding="utf-8-sig"
    )

    # Statistical tests: continuous metrics use paired Wilcoxon;
    # binary metrics use exact McNemar (two-sided exact binomial on discordant pairs).
    binary_cols = [
        c for c in (
            "overall_task_success", "diagnostic_complete",
            "strict_diagnostic_success", "coefficient_report_success",
            "hac_decision_alignment",
        ) if c in scores.columns
    ]
    continuous_cols = [
        c for c in (
            "total_tokens", "runtime_seconds", "tool_call_count",
            "decision_count", "controller_interventions",
            "strict_unnecessary_count", "strict_efficiency_score",
            "evidence_coverage", "issue_detection_rate",
            "false_positive_rate",
        ) if c in scores.columns
    ]

    test_rows = []
    for a, b in combinations(method_order, 2):
        ga = scores[scores.method == a].set_index("task_id")
        gb = scores[scores.method == b].set_index("task_id")

        for col in continuous_cols:
            if col not in ga or col not in gb:
                continue
            x = pd.to_numeric(ga.loc[sorted(expected), col], errors="coerce")
            y = pd.to_numeric(gb.loc[sorted(expected), col], errors="coerce")
            mask = x.notna() & y.notna()
            x, y = x[mask], y[mask]
            if len(x) == 0 or np.allclose((x-y).to_numpy(), 0):
                p = 1.0
                statistic = np.nan
            else:
                result = stats.wilcoxon(x, y, alternative="two-sided", zero_method="wilcox")
                p, statistic = float(result.pvalue), float(result.statistic)
            test_rows.append({
                "method_a": a, "method_b": b, "metric": col,
                "test": "Wilcoxon signed-rank", "n_pairs": len(x),
                "mean_a": x.mean(), "mean_b": y.mean(),
                "mean_difference_a_minus_b": (x-y).mean(),
                "statistic": statistic, "raw_p": p,
            })

        for col in binary_cols:
            if col not in ga or col not in gb:
                continue
            x = ga.loc[sorted(expected), col]
            y = gb.loc[sorted(expected), col]
            valid = x.notna() & y.notna()
            x = bool_series(x[valid])
            y = bool_series(y[valid])
            a_only = int((x & ~y).sum())
            b_only = int((~x & y).sum())
            discordant = a_only + b_only
            p = (
                float(stats.binomtest(a_only, discordant, 0.5).pvalue)
                if discordant else 1.0
            )
            test_rows.append({
                "method_a": a, "method_b": b, "metric": col,
                "test": "Exact McNemar (binomial)", "n_pairs": len(x),
                "method_a_only_successes": a_only,
                "method_b_only_successes": b_only,
                "mean_a": x.mean(), "mean_b": y.mean(),
                "mean_difference_a_minus_b": x.mean()-y.mean(),
                "statistic": np.nan, "raw_p": p,
            })

    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        # Holm correction within each method-pair family, across metrics/tests.
        tests["holm_p_within_method_pair"] = np.nan
        for _, idx in tests.groupby(["method_a", "method_b"]).groups.items():
            tests.loc[idx, "holm_p_within_method_pair"] = holm_adjust(
                tests.loc[idx, "raw_p"].to_numpy()
            )
        tests["significant_holm_0_05"] = tests["holm_p_within_method_pair"] < 0.05
    tests.to_csv(RESULTS / "v54_statistical_tests.csv", index=False, encoding="utf-8-sig")

    # Failed / incomplete cases according to the inherited strict success rule.
    failure_cols = [
        c for c in ("method", "task_id", "scenario", "answer_parse_success",
                    "ols_result_valid", "diagnostic_complete",
                    "overall_task_success", "strict_missing_tools",
                    "strict_unnecessary_tools")
        if c in scores.columns
    ]
    failures = scores[
        (~scores["overall_task_success"].fillna(False).astype(bool))
    ][failure_cols]
    failures.to_csv(RESULTS / "v54_failure_cases.csv", index=False, encoding="utf-8-sig")

    # Cross-method dataset hashes must match task by task.
    hash_check = scores.pivot(index="task_id", columns="method", values="dataset_sha256")
    mismatches = hash_check[
        (hash_check.nunique(axis=1) != 1)
    ]
    if len(mismatches):
        raise RuntimeError(
            f"Dataset SHA256 mismatch on tasks: {list(mismatches.index)}"
        )

    integrity_df = pd.DataFrame(integrity)
    integrity_df.to_csv(
        RESULTS / "v54_integrity_summary.csv", index=False, encoding="utf-8-sig"
    )

    report = [
        "V5.4 REPRODUCIBILITY REPORT",
        "===========================",
        f"Benchmark tasks: {len(tasks)}",
        f"Scored records: {len(scores)}",
        f"Dataset SHA256 cross-method mismatches: {len(mismatches)}",
        "",
        integrity_df.to_string(index=False),
        "",
        "Scoring note: task-level outcomes are computed by the existing "
        "scoring_v53.evaluate_record function. Strict diagnostic success "
        "therefore retains the V5.3 policy and should be interpreted alongside "
        "the separate evidence-coverage and scenario results.",
        "Statistical note: Holm adjustment is applied within each method-pair "
        "family across the reported metrics. Results are paired by task_id.",
    ]
    (RESULTS / "v54_reproducibility_report.txt").write_text(
        "\n".join(report), encoding="utf-8"
    )

    print("=" * 72)
    print("V5.4 UNIFIED SCORING COMPLETE")
    print("=" * 72)
    print("Scored records:", len(scores))
    print("Methods:", ", ".join(method_order))
    print("Tasks per method:", 100)
    print("Dataset hash mismatches:", len(mismatches))
    print("\nOverall summary:")
    print(pd.DataFrame(overall_rows).to_string(index=False))
    print("\nGenerated files:")
    for name in (
        "v54_quality_scores.csv",
        "v54_quality_summary.csv",
        "v54_scenario_comparison.csv",
        "v54_paired_comparison.csv",
        "v54_statistical_tests.csv",
        "v54_failure_cases.csv",
        "v54_integrity_summary.csv",
        "v54_reproducibility_report.txt",
    ):
        print(" - results/" + name)

if __name__ == "__main__":
    main()
