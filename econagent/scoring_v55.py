from pathlib import Path
from itertools import combinations
from collections import Counter
import json
import hashlib
import platform
import sys

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from econagent.benchmark import ROOT, load_tasks
from econagent.scoring_v53 import evaluate_record


# ============================================================
# V5.5: Unified Five-Harness Evaluation
# ============================================================

METHOD_FILES = {
    "direct": ROOT / "results" / "direct.jsonl",
    "plan_execute": ROOT / "results" / "plan_execute.jsonl",
    "tool_loop": ROOT / "results" / "tool_loop.jsonl",
    "langgraph": ROOT / "external_benchmark" / "results" / "langgraph.jsonl",
    "crewai": ROOT / "external_benchmark" / "results" / "crewai.jsonl",
}

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)

BINARY_METRICS = [
    "answer_parse_success",
    "ols_result_valid",
    "diagnostic_complete",
    "strict_diagnostic_success",
    "coefficient_report_success",
    "overall_task_success",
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
    "hac_decision_alignment",
]

METHOD_ORDER = list(METHOD_FILES)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")

    records = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8-sig").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"{path.name}, line {line_no}: {exc}"
            ) from exc

        if not isinstance(obj, dict):
            raise ValueError(f"Invalid record at {path}:{line_no}")

        records.append(obj)

    return records


def normalize_record(record, method):
    """
    Normalize external trace metadata without changing
    the original experiment records or scoring rules.
    """
    r = dict(record)
    trace = r.get("trace", [])

    if method in ("langgraph", "crewai"):
        executed_events = [
            e for e in trace
            if isinstance(e, dict)
            and e.get("stage") == "tool_result"
            and e.get("tool")
        ]

        decision_events = [
            e for e in trace
            if isinstance(e, dict)
            and e.get("stage") == "decision"
        ]

        r["tool_call_count"] = len(executed_events)
        r["decision_count"] = len(decision_events)

    r["harness"] = method
    return r


def load_and_score(tasks):
    expected = set(tasks)
    all_scores = []
    integrity = []

    for method, path in METHOD_FILES.items():
        records = load_jsonl(path)
        ids = [r.get("task_id") for r in records]

        duplicates = [
            task_id for task_id, count in Counter(ids).items()
            if count > 1
        ]

        actual = set(ids)
        missing = expected - actual
        unexpected = actual - expected

        if duplicates or missing or unexpected:
            raise RuntimeError(
                f"{method} integrity failure: "
                f"duplicates={duplicates}, "
                f"missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        if len(records) != len(expected):
            raise RuntimeError(f"{method}: incorrect record count")

        scenarios = Counter(
            tasks[r["task_id"]]["reference"]["scenario"]
            for r in records
        )

        integrity.append({
            "method": method,
            "records": len(records),
            "unique_tasks": len(actual),
            "duplicates": len(duplicates),
            "missing_tasks": len(missing),
            "unexpected_tasks": len(unexpected),
            "scenario_distribution": json.dumps(
                dict(scenarios), ensure_ascii=False
            ),
            "jsonl_sha256": sha256(path),
            "status": "PASS",
        })

        for original in records:
            record = normalize_record(original, method)
            task = tasks[record["task_id"]]

            score = evaluate_record(record, task)
            score["method"] = method
            score["scenario"] = task["reference"]["scenario"]

            all_scores.append(score)

        print(
            f"{method:15s} "
            f"{len(records):3d} records | "
            f"{sum(1 for s in all_scores if s['method'] == method and s['overall_task_success']):3d} successes"
        )

    return pd.DataFrame(all_scores), pd.DataFrame(integrity)


def summarize(scores, group_columns):
    rows = []

    grouped = scores.groupby(
        group_columns, dropna=False, sort=False
    )

    metrics = BINARY_METRICS + CONTINUOUS_METRICS

    for group_key, frame in grouped:
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        base = dict(zip(group_columns, group_key))
        base["n_tasks"] = len(frame)

        for metric in metrics:
            values = pd.to_numeric(
                frame[metric], errors="coerce"
            ).dropna() if metric in frame else pd.Series(dtype=float)

            base[f"{metric}_mean"] = (
                float(values.mean()) if len(values) else np.nan
            )

            base[f"{metric}_sd"] = (
                float(values.std(ddof=1))
                if len(values) > 1 else np.nan
            )

        rows.append(base)

    return pd.DataFrame(rows)


def holm_adjust(pvalues):
    pvalues = np.asarray(pvalues, dtype=float)
    n = len(pvalues)

    if n == 0:
        return np.array([])

    order = np.argsort(pvalues)
    adjusted = np.empty(n)
    running_max = 0.0

    for rank, idx in enumerate(order):
        value = min(1.0, (n - rank) * pvalues[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max

    return adjusted


def paired_statistics(scores):
    rows = []
    paired_rows = []

    indexed = {
        method: scores[scores.method == method].set_index("task_id")
        for method in METHOD_ORDER
    }

    for method_a, method_b in combinations(METHOD_ORDER, 2):
        ga = indexed[method_a]
        gb = indexed[method_b]

        common = sorted(set(ga.index) & set(gb.index))

        pair_tests = []

        for metric in CONTINUOUS_METRICS:
            x = pd.to_numeric(ga.loc[common, metric], errors="coerce")
            y = pd.to_numeric(gb.loc[common, metric], errors="coerce")

            valid = x.notna() & y.notna()
            x, y = x[valid], y[valid]

            if len(x) == 0 or np.allclose(
                (x - y).to_numpy(), 0
            ):
                p, statistic = 1.0, np.nan
            else:
                result = stats.wilcoxon(
                    x, y,
                    alternative="two-sided",
                    zero_method="wilcox"
                )
                p = float(result.pvalue)
                statistic = float(result.statistic)

            pair_tests.append({
                "method_a": method_a,
                "method_b": method_b,
                "metric": metric,
                "test": "Wilcoxon signed-rank",
                "n_pairs": len(x),
                "mean_a": x.mean() if len(x) else np.nan,
                "mean_b": y.mean() if len(y) else np.nan,
                "mean_difference_a_minus_b": (
                    (x - y).mean() if len(x) else np.nan
                ),
                "statistic": statistic,
                "raw_p": p,
            })

            paired_rows.append(pair_tests[-1].copy())

        for metric in BINARY_METRICS:
            x = ga.loc[common, metric]
            y = gb.loc[common, metric]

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

            pair_tests.append({
                "method_a": method_a,
                "method_b": method_b,
                "metric": metric,
                "test": "Exact McNemar (binomial)",
                "n_pairs": len(x),
                "method_a_only_successes": a_only,
                "method_b_only_successes": b_only,
                "statistic": np.nan,
                "raw_p": p,
            })

            paired_rows.append(pair_tests[-1].copy())

        adjusted = holm_adjust([
            row["raw_p"] for row in pair_tests
        ])

        for row, adj_p in zip(pair_tests, adjusted):
            row["holm_p_within_method_pair"] = float(adj_p)
            row["significant_holm_0_05"] = bool(adj_p < 0.05)
            rows.append(row)

    return pd.DataFrame(rows), pd.DataFrame(paired_rows)


def save_outputs(scores, integrity, tasks):
    scores.to_csv(
        OUT / "v55_quality_scores.csv",
        index=False, encoding="utf-8-sig"
    )

    summary = summarize(scores, ["method"])
    summary.to_csv(
        OUT / "v55_quality_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    scenario = summarize(scores, ["method", "scenario"])
    scenario.to_csv(
        OUT / "v55_scenario_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    tests, paired = paired_statistics(scores)

    tests.to_csv(
        OUT / "v55_statistical_tests.csv",
        index=False, encoding="utf-8-sig"
    )

    paired.to_csv(
        OUT / "v55_paired_comparison.csv",
        index=False, encoding="utf-8-sig"
    )

    failures = scores[
        ~scores["overall_task_success"].astype(bool)
    ].copy()

    failures.to_csv(
        OUT / "v55_failure_cases.csv",
        index=False, encoding="utf-8-sig"
    )

    integrity.to_csv(
        OUT / "v55_integrity_summary.csv",
        index=False, encoding="utf-8-sig"
    )

    lines = [
        "V5.5 REPRODUCIBILITY REPORT",
        "=" * 55,
        f"Python: {platform.python_version()}",
        f"NumPy: {np.__version__}",
        f"Pandas: {pd.__version__}",
        f"SciPy: {scipy.__version__}",
        f"Total scored records: {len(scores)}",
        f"Methods: {', '.join(METHOD_ORDER)}",
        f"Expected tasks per method: {len(tasks)}",
        "",
        "INPUT INTEGRITY",
        "-" * 55,
    ]

    for _, row in integrity.iterrows():
        lines.append(
            f"{row['method']}: {row['records']} records, "
            f"{row['status']}, SHA256={row['jsonl_sha256']}"
        )

    lines.extend([
        "",
        "SCORING",
        "-" * 55,
        "Scoring function: econagent.scoring_v53.evaluate_record",
        "Scoring policy: unchanged from V5.3",
        "Continuous comparisons: paired Wilcoxon signed-rank",
        "Binary comparisons: exact McNemar binomial test",
        "Multiple testing: Holm correction within each method pair",
        "",
        "INTERPRETATION LIMITATIONS",
        "-" * 55,
        "CrewAI does not expose decision-stage events in its saved trace.",
        "Decision counts are therefore not directly comparable across all frameworks.",
        "Token accounting may differ across provider/framework implementations.",
        "A non-significant result does not establish equivalence.",
        "Issue detection uses the original V5.3 diagnostic definitions.",
        "",
        "SUCCESS SUMMARY",
        "-" * 55,
    ])

    for _, row in summary.iterrows():
        lines.append(
            f"{row['method']}: "
            f"{row['overall_task_success_mean']:.1%} overall success"
        )

    lines.extend([
        "",
        f"Failure cases: {len(failures)}",
        "Original JSONL files were not modified.",
        "No LLM API calls were made by this scoring script.",
    ])

    (OUT / "v55_reproducibility_report.txt").write_text(
        "\n".join(lines), encoding="utf-8"
    )

    print("\nALL OUTPUTS SAVED TO:", OUT)


def main():
    tasks_list = load_tasks()
    tasks = {t["task_id"]: t for t in tasks_list}

    if len(tasks) != 100:
        raise RuntimeError(
            f"Expected 100 unique tasks, got {len(tasks)}"
        )

    print("V5.5 UNIFIED EVALUATION")
    print("Expected tasks:", len(tasks))
    print("Methods:", len(METHOD_FILES))
    print("\nLoading and scoring...")

    scores, integrity = load_and_score(tasks)

    if len(scores) != 500:
        raise RuntimeError(
            f"Expected 500 scores, got {len(scores)}"
        )

    print("\nGenerating statistical comparisons...")
    save_outputs(scores, integrity, tasks)

    print("\n" + "=" * 55)
    print("FINAL SUCCESS RATES")
    print("=" * 55)

    for _, row in summarize(scores, ["method"]).iterrows():
        print(
            f"{row['method']:15s} "
            f"{row['overall_task_success_mean']:.1%}"
        )

    print("\nV5.5 COMPLETE.")


if __name__ == "__main__":
    main()
