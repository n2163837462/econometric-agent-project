from pathlib import Path
from collections import Counter
from itertools import combinations
import json
import hashlib
import platform

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from econagent.benchmark import ROOT
from econagent.scoring_v53 import evaluate_record


# ============================================================
# V5.5 FINAL: LANGGRAPH vs CREWAI
# ============================================================

TASK_FILE = ROOT / "benchmark" / "tasks_v5.jsonl"

METHOD_FILES = {
    "langgraph": ROOT / "external_benchmark" / "results" / "langgraph.jsonl",
    "crewai": ROOT / "external_benchmark" / "results" / "crewai.jsonl",
}

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)

BINARY_METRICS = [
    "answer_parse_success",
    "ols_result_valid",
    "diagnostic_complete",
    "strict_diagnostic_success",
    "coefficient_report_success",
    "overall_task_success",
    "hac_decision_alignment",
]

CONTINUOUS_METRICS = [
    "total_tokens",
    "runtime_seconds",
    "tool_call_count",
    "strict_unnecessary_count",
    "strict_efficiency_score",
    "evidence_coverage",
    "issue_detection_rate",
    "false_positive_rate",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(path)

    records = []
    for number, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"JSON error: {path.name}, line {number}: {exc}"
            ) from exc

        if not isinstance(obj, dict):
            raise ValueError(f"Invalid record: {path.name}, line {number}")

        records.append(obj)

    return records


def load_tasks():
    records = read_jsonl(TASK_FILE)
    tasks = {r["task_id"]: r for r in records}

    if len(tasks) != 100:
        raise RuntimeError(
            f"Expected 100 unique V5 tasks, got {len(tasks)}"
        )

    required = {
        "normal", "heteroskedastic",
        "autocorrelated", "combined"
    }

    scenarios = Counter(
        t["reference"]["scenario"] for t in tasks.values()
    )

    if set(scenarios) != required:
        raise RuntimeError(f"Unexpected scenarios: {scenarios}")

    if any(v != 25 for v in scenarios.values()):
        raise RuntimeError(f"Expected 25 tasks per scenario: {scenarios}")

    return tasks, scenarios


def normalize_record(record, method):
    r = dict(record)
    trace = r.get("trace", [])

    if not isinstance(trace, list):
        raise ValueError(
            f"Invalid trace for {method}/{r.get('task_id')}"
        )

    # Only actual tool_result events count as executed tools.
    executions = [
        e for e in trace
        if isinstance(e, dict)
        and e.get("stage") == "tool_result"
        and e.get("tool")
    ]

    r["harness"] = method
    r["tool_call_count"] = len(executions)

    # LangGraph exposes explicit decisions.
    # CrewAI does not expose a comparable decision trace.
    if method == "langgraph":
        r["decision_count"] = sum(
            1 for e in trace
            if isinstance(e, dict)
            and e.get("stage") == "decision"
        )
    else:
        r["decision_count"] = None

    return r


def load_and_score(tasks):
    expected = set(tasks)
    scored = []
    integrity = []

    for method, path in METHOD_FILES.items():
        records = read_jsonl(path)
        ids = [r.get("task_id") for r in records]

        duplicates = [
            k for k, v in Counter(ids).items() if v > 1
        ]
        actual = set(ids)
        missing = expected - actual
        unexpected = actual - expected

        if duplicates or missing or unexpected or len(records) != 100:
            raise RuntimeError(
                f"{method} integrity failure: "
                f"records={len(records)}, "
                f"duplicates={duplicates}, "
                f"missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        scenario_counts = Counter(
            tasks[r["task_id"]]["reference"]["scenario"]
            for r in records
        )

        if scenario_counts != Counter({
            "normal": 25,
            "heteroskedastic": 25,
            "autocorrelated": 25,
            "combined": 25,
        }):
            raise RuntimeError(
                f"{method} scenario mismatch: {scenario_counts}"
            )

        integrity.append({
            "method": method,
            "records": len(records),
            "unique_tasks": len(actual),
            "duplicates": len(duplicates),
            "missing_tasks": len(missing),
            "unexpected_tasks": len(unexpected),
            "scenario_distribution": json.dumps(
                dict(scenario_counts), ensure_ascii=False
            ),
            "sha256": sha256(path),
            "status": "PASS",
        })

        success_count = 0

        for original in records:
            record = normalize_record(original, method)
            task = tasks[record["task_id"]]

            result = evaluate_record(record, task)
            result["method"] = method
            result["scenario"] = task["reference"]["scenario"]

            scored.append(result)

            if result["overall_task_success"]:
                success_count += 1

        print(
            f"{method.upper():12s}: "
            f"100 records, {success_count} successful"
        )

    return pd.DataFrame(scored), pd.DataFrame(integrity)


def summarize(scores, columns):
    metrics = BINARY_METRICS + CONTINUOUS_METRICS
    rows = []

    for keys, frame in scores.groupby(
        columns, dropna=False, sort=False
    ):
        if not isinstance(keys, tuple):
            keys = (keys,)

        row = dict(zip(columns, keys))
        row["n_tasks"] = len(frame)

        for metric in metrics:
            if metric not in frame:
                continue

            values = pd.to_numeric(
                frame[metric], errors="coerce"
            ).dropna()

            row[metric + "_mean"] = (
                float(values.mean()) if len(values) else np.nan
            )
            row[metric + "_sd"] = (
                float(values.std(ddof=1))
                if len(values) > 1 else np.nan
            )

        rows.append(row)

    return pd.DataFrame(rows)


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    running = 0.0
    n = len(pvalues)

    for rank, idx in enumerate(order):
        running = max(
            running,
            min(1.0, (n - rank) * pvalues[idx])
        )
        adjusted[idx] = running

    return adjusted


def paired_analysis(scores):
    a = scores[scores["method"] == "langgraph"].set_index("task_id")
    b = scores[scores["method"] == "crewai"].set_index("task_id")

    common = sorted(set(a.index) & set(b.index))

    if len(common) != 100:
        raise RuntimeError(
            f"Paired sample must be 100, got {len(common)}"
        )

    tests = []
    task_differences = []

    for metric in CONTINUOUS_METRICS:
        x = pd.to_numeric(
            a.loc[common, metric], errors="coerce"
        )
        y = pd.to_numeric(
            b.loc[common, metric], errors="coerce"
        )

        valid = x.notna() & y.notna()
        x, y = x[valid], y[valid]

        differences = x - y

        if len(x) == 0 or np.allclose(differences, 0):
            statistic, p = np.nan, 1.0
        else:
            test = stats.wilcoxon(
                x, y,
                alternative="two-sided",
                zero_method="wilcox"
            )
            statistic = float(test.statistic)
            p = float(test.pvalue)

        tests.append({
            "metric": metric,
            "test": "Wilcoxon signed-rank",
            "n_pairs": len(x),
            "mean_langgraph": x.mean() if len(x) else np.nan,
            "mean_crewai": y.mean() if len(y) else np.nan,
            "mean_difference_langgraph_minus_crewai": (
                differences.mean() if len(x) else np.nan
            ),
            "statistic": statistic,
            "raw_p": p,
        })

        for task_id, difference in differences.items():
            task_differences.append({
                "task_id": task_id,
                "metric": metric,
                "langgraph_minus_crewai": difference,
            })

    for metric in BINARY_METRICS:
        x = a.loc[common, metric]
        y = b.loc[common, metric]

        valid = x.notna() & y.notna()
        x = x[valid].astype(bool)
        y = y[valid].astype(bool)

        a_only = int((x & ~y).sum())
        b_only = int((~x & y).sum())
        discordant = a_only + b_only

        p = (
            float(stats.binomtest(
                a_only, discordant, 0.5
            ).pvalue)
            if discordant else 1.0
        )

        tests.append({
            "metric": metric,
            "test": "Exact McNemar binomial",
            "n_pairs": len(common),
            "langgraph_only_successes": a_only,
            "crewai_only_successes": b_only,
            "statistic": np.nan,
            "raw_p": p,
        })

    adjusted = holm_adjust([
        row["raw_p"] for row in tests
    ])

    for row, adj in zip(tests, adjusted):
        row["holm_p_within_comparison"] = float(adj)
        row["significant_holm_0_05"] = bool(adj < 0.05)

    return pd.DataFrame(tests), pd.DataFrame(task_differences)


def main():
    print("=" * 55)
    print("V5.5 FINAL: LANGGRAPH VS CREWAI")
    print("=" * 55)

    tasks, scenarios = load_tasks()

    print("Official tasks:", len(tasks))
    print("Scenarios:", dict(scenarios))
    print("\nScoring...")

    scores, integrity = load_and_score(tasks)

    if len(scores) != 200:
        raise RuntimeError(
            f"Expected 200 scores, got {len(scores)}"
        )

    if scores.groupby("method").size().to_dict() != {
        "langgraph": 100,
        "crewai": 100,
    }:
        raise RuntimeError("Unexpected method record counts")

    # 1. Task-level scores
    scores.to_csv(
        OUT / "v55_v5_quality_scores.csv",
        index=False, encoding="utf-8-sig"
    )

    # 2. Overall summary
    overall = summarize(scores, ["method"])
    overall.to_csv(
        OUT / "v55_v5_quality_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    # 3. Four-scenario summary
    scenario = summarize(scores, ["method", "scenario"])
    scenario.to_csv(
        OUT / "v55_v5_scenario_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    # 4. Paired statistical tests
    tests, differences = paired_analysis(scores)

    tests.to_csv(
        OUT / "v55_v5_statistical_tests.csv",
        index=False, encoding="utf-8-sig"
    )

    differences.to_csv(
        OUT / "v55_v5_paired_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    # 5. Failure cases
    failures = scores[
        ~scores["overall_task_success"].astype(bool)
    ]

    failures.to_csv(
        OUT / "v55_v5_failure_cases.csv",
        index=False, encoding="utf-8-sig"
    )

    # 6. Integrity
    integrity.to_csv(
        OUT / "v55_v5_integrity_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    # 7. Reproducibility report
    lines = [
        "V5.5 V5-100 REPRODUCIBILITY REPORT",
        "=" * 55,
        f"Python: {platform.python_version()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
        f"SciPy: {scipy.__version__}",
        f"Official task file SHA256: {sha256(TASK_FILE)}",
        f"Scored records: {len(scores)}",
        "Methods: LangGraph, CrewAI",
        "Tasks per method: 100",
        "Scenarios: 25 normal, 25 heteroskedastic, "
        "25 autocorrelated, 25 combined",
        "",
        "SCORING",
        "-" * 55,
        "Original scoring function: V5.3 evaluate_record",
        "Original scoring policy preserved.",
        "Continuous metrics: paired Wilcoxon signed-rank test.",
        "Binary metrics: exact McNemar binomial test.",
        "Holm correction: within this method-pair test family.",
        "",
        "LIMITATIONS",
        "-" * 55,
        "CrewAI does not expose a comparable decision trace.",
        "Decision counts are not compared.",
        "Token accounting may differ between frameworks.",
        "DW-based autocorrelation detection follows original V5.3 rules.",
        "Statistical significance does not establish equivalence.",
        "",
        "INPUT INTEGRITY",
        "-" * 55,
    ]

    for _, row in integrity.iterrows():
        lines.append(
            f"{row['method']}: {row['records']} records, "
            f"{row['status']}, SHA256={row['sha256']}"
        )

    lines.extend([
        "",
        "SUCCESS RATES",
        "-" * 55,
    ])

    for _, row in overall.iterrows():
        lines.append(
            f"{row['method']}: "
            f"{row['overall_task_success_mean']:.1%}"
        )

    lines.extend([
        "",
        f"Failed records: {len(failures)}",
        "Original experiment files were not modified.",
        "No LLM API calls were made.",
    ])

    (OUT / "v55_v5_reproducibility_report.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\n" + "=" * 55)
    print("FINAL RESULTS")
    print("=" * 55)

    for _, row in overall.iterrows():
        print(
            f"{row['method'].upper():12s} "
            f"Success: {row['overall_task_success_mean']:.1%} | "
            f"Diagnostics: {row['diagnostic_complete_mean']:.1%} | "
            f"Coefficients: {row['coefficient_report_success_mean']:.1%}"
        )

    print("\nScenario comparison:")
    print(scenario[[
        "method", "scenario", "n_tasks",
        "overall_task_success_mean",
        "diagnostic_complete_mean",
    ]].to_string(index=False))

    print("\nGenerated files:")
    for p in sorted(OUT.glob("v55_v5_*")):
        print(p.name, p.stat().st_size, "bytes")

    print("\nV5.5 COMPLETE.")


if __name__ == "__main__":
    main()
