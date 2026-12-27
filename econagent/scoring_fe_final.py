"""
FE final scoring for the three in-house harnesses.
Run from the project root:
    .\.venv\Scripts\python.exe .\econagent\scoring_fe_final.py

Reads existing FE JSONL records and task/data files only.
Writes new fe_* files under results/; does not modify raw records.
"""
import json
import math
import csv
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TASK_FILE = ROOT / "benchmark" / "tasks.jsonl"
METHODS = {
    "direct": RESULTS / "direct.jsonl",
    "plan_execute": RESULTS / "plan_execute.jsonl",
    "tool_loop": RESULTS / "tool_loop.jsonl",
}
NUMERIC_FIELDS = [
    "alpha", "beta", "alpha_se", "beta_se", "alpha_t", "beta_t",
    "alpha_p", "beta_p", "r_squared", "nobs",
]
TOL = 1e-6


def parse_json_answer(raw):
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return None
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else None
    except Exception:
        start, end = raw.find("{"), raw.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(raw[start:end + 1])
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def load_jsonl(path):
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception as exc:
            raise ValueError(f"Invalid JSON: {path}, line {line_no}: {exc}") from exc
    return rows


def finite_number(x):
    return isinstance(x, (int, float, np.integer, np.floating)) and math.isfinite(float(x))


def get_ols_from_trace(trace):
    for event in trace if isinstance(trace, list) else []:
        result = event.get("result")
        if event.get("tool") == "run_ols" and isinstance(result, dict):
            if "alpha" in result and "beta" in result:
                return result
    for event in trace if isinstance(trace, list) else []:
        result = event.get("result")
        if isinstance(result, dict) and "alpha" in result and "beta" in result:
            return result
    return None


def independent_ols(task):
    data_path = ROOT / task["data_file"]
    df = pd.read_csv(data_path)
    required = {"asset_excess_return", "market_factor"}
    if not required.issubset(df.columns):
        raise ValueError(f"{data_path} missing columns {required - set(df.columns)}")
    y = pd.to_numeric(df["asset_excess_return"], errors="raise")
    x = pd.to_numeric(df["market_factor"], errors="raise")
    fit = sm.OLS(y, sm.add_constant(x)).fit()
    return {
        "alpha": float(fit.params.iloc[0]),
        "beta": float(fit.params.iloc[1]),
        "alpha_se": float(fit.bse.iloc[0]),
        "beta_se": float(fit.bse.iloc[1]),
        "alpha_t": float(fit.tvalues.iloc[0]),
        "beta_t": float(fit.tvalues.iloc[1]),
        "alpha_p": float(fit.pvalues.iloc[0]),
        "beta_p": float(fit.pvalues.iloc[1]),
        "r_squared": float(fit.rsquared),
        "nobs": int(fit.nobs),
    }


def safe_usage(record, key):
    usage = record.get("usage") or {}
    value = usage.get(key, 0) if isinstance(usage, dict) else 0
    return float(value) if finite_number(value) else 0.0


def score_record(method, record, task):
    answer = parse_json_answer(record.get("answer"))
    trace = record.get("trace", [])
    ols_trace = get_ols_from_trace(trace)
    reference = independent_ols(task)

    fields_present = {
        key: bool(answer is not None and finite_number(answer.get(key)))
        for key in NUMERIC_FIELDS
    }
    numeric_complete = all(fields_present.values())

    answer_matches_ols = {}
    for key in NUMERIC_FIELDS:
        answer_matches_ols[key] = bool(
            answer is not None
            and finite_number(answer.get(key))
            and abs(float(answer[key]) - reference[key]) <= TOL
        )

    tool_matches_ols = {}
    for key in NUMERIC_FIELDS:
        tool_matches_ols[key] = bool(
            ols_trace is not None
            and finite_number(ols_trace.get(key))
            and abs(float(ols_trace[key]) - reference[key]) <= TOL
        )

    dgp = task.get("reference", {})
    alpha_dgp_error = (
        float(reference["alpha"]) - float(dgp["dgp_alpha"])
        if finite_number(dgp.get("dgp_alpha")) else None
    )
    beta_dgp_error = (
        float(reference["beta"]) - float(dgp["dgp_beta"])
        if finite_number(dgp.get("dgp_beta")) else None
    )
    tolerances = task.get("tolerances", {})
    alpha_dgp_hit = (
        abs(alpha_dgp_error) <= float(tolerances.get("dgp_alpha", 0.12))
        if alpha_dgp_error is not None else None
    )
    beta_dgp_hit = (
        abs(beta_dgp_error) <= float(tolerances.get("dgp_beta", 0.12))
        if beta_dgp_error is not None else None
    )

    interpretation = answer.get("interpretation") if answer else None
    caveats = answer.get("caveats") if answer else None
    interpretation_present = isinstance(interpretation, str) and len(interpretation.strip()) >= 20
    caveats_present = (
        isinstance(caveats, str) and len(caveats.strip()) >= 20
    ) or (
        isinstance(caveats, list) and len(caveats) > 0
    )

    trace_tools = [
        e.get("tool") for e in trace
        if isinstance(e, dict) and e.get("tool")
    ] if isinstance(trace, list) else []

    row = {
        "task_id": task["task_id"],
        "method": method,
        "answer_parse_success": answer is not None,
        "ols_trace_present": ols_trace is not None,
        "numeric_fields_complete": numeric_complete,
        "coefficient_report_success": (
            answer_matches_ols["alpha"] and answer_matches_ols["beta"]
        ),
        "all_numeric_results_match_ols": all(answer_matches_ols.values()),
        "tool_ols_matches_independent_ols": all(tool_matches_ols.values()),
        "interpretation_present": interpretation_present,
        "caveats_present": caveats_present,
        "alpha_dgp_error": alpha_dgp_error,
        "beta_dgp_error": beta_dgp_error,
        "alpha_dgp_within_tolerance": alpha_dgp_hit,
        "beta_dgp_within_tolerance": beta_dgp_hit,
        "tokens": safe_usage(record, "total_tokens"),
        "runtime_seconds": float(record.get("runtime_seconds", 0) or 0),
        "tool_call_count": float(record.get("tool_call_count", len(trace_tools)) or 0),
        "decision_count": float(record.get("decision_count", 0) or 0),
        "trace_length": len(trace) if isinstance(trace, list) else 0,
        "executed_tools": ",".join(trace_tools),
    }
    for key in NUMERIC_FIELDS:
        row[f"reported_{key}"] = (
            float(answer[key]) if answer is not None and finite_number(answer.get(key)) else np.nan
        )
        row[f"reference_{key}"] = reference[key]
        row[f"{key}_matches_ols"] = answer_matches_ols[key]
    return row


def holm_adjust(pvalues):
    """Holm step-down adjusted p-values, preserving input order."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [1.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (m - rank) * pvalues[idx])
        adjusted[idx] = min(1.0, running)
    return adjusted


def paired_statistics(df):
    metrics = [
        "tokens", "runtime_seconds", "tool_call_count", "decision_count",
        "alpha_dgp_error", "beta_dgp_error",
    ]
    binary = [
        "answer_parse_success", "ols_trace_present", "numeric_fields_complete",
        "coefficient_report_success", "all_numeric_results_match_ols",
        "interpretation_present", "caveats_present",
    ]
    tests = []
    pair_rows = []

    wide = df.pivot(index="task_id", columns="method")
    for metric in metrics:
        sub = wide[metric].dropna()
        if len(sub) == 0:
            continue
        arrays = [sub[m].to_numpy(dtype=float) for m in METHODS]
        if len(sub) >= 3:
            # SciPy returns NaN when every task has identical ranks across
            # methods (complete ties). In that case the correct result is
            # no observed between-method difference: statistic=0, p=1.
            stacked = np.column_stack(arrays)
            if np.allclose(stacked, stacked[:, [0]], rtol=0, atol=1e-12):
                stat, p = 0.0, 1.0
            else:
                stat, p = stats.friedmanchisquare(*arrays)
        else:
            stat, p = np.nan, np.nan
        tests.append({
            "metric": metric, "test": "Friedman",
            "n_complete_tasks": len(sub), "statistic": stat, "p_value": p,
        })
        for a, b in combinations(METHODS, 2):
            pair = sub[a] - sub[b]
            nonzero = pair[pair != 0]
            if len(nonzero):
                wstat, wp = stats.wilcoxon(sub[a], sub[b], zero_method="wilcox")
            else:
                wstat, wp = 0.0, 1.0
            pair_rows.append({
                "metric": metric, "method_a": a, "method_b": b,
                "n_pairs": len(sub), "mean_a": sub[a].mean(),
                "mean_b": sub[b].mean(), "mean_difference_a_minus_b": pair.mean(),
                "wilcoxon_statistic": wstat, "p_value": wp,
            })

    # Cochran's Q omnibus test for binary outcomes, implemented directly.
    for metric in binary:
        sub = wide[metric].dropna()
        if len(sub) == 0:
            continue
        matrix = np.column_stack([
            sub[m].astype(int).to_numpy() for m in METHODS
        ])
        n, k = matrix.shape
        col = matrix.sum(axis=0)
        row_sum = matrix.sum(axis=1)
        denom = k * matrix.sum() - np.sum(row_sum ** 2)
        if denom == 0:
            q, p = 0.0, 1.0
        else:
            q = (k - 1) * (k * np.sum(col ** 2) - matrix.sum() ** 2) / denom
            p = float(stats.chi2.sf(q, k - 1))
        tests.append({
            "metric": metric, "test": "Cochran_Q",
            "n_complete_tasks": n, "statistic": q, "p_value": p,
        })
        for a, b in combinations(METHODS, 2):
            x = sub[a].astype(bool).to_numpy()
            y = sub[b].astype(bool).to_numpy()
            table = np.array([
                [np.sum(x & y), np.sum(x & ~y)],
                [np.sum(~x & y), np.sum(~x & ~y)]
            ])
            # statsmodels expects [[both success, A-only], [B-only, both fail]]
            discordant = int(table[0, 1] + table[1, 0])
            if discordant == 0:
                mp = 1.0
                mstat = 0.0
            else:
                result = mcnemar(table, exact=True)
                mp = float(result.pvalue)
                mstat = float(result.statistic)
            pair_rows.append({
                "metric": metric, "method_a": a, "method_b": b,
                "n_pairs": len(sub), "mean_a": float(x.mean()),
                "mean_b": float(y.mean()), "mean_difference_a_minus_b": float(x.mean()-y.mean()),
                "wilcoxon_statistic": mstat, "p_value": mp,
            })

    if tests:
        adj = holm_adjust([float(t["p_value"]) for t in tests])
        for t, p_adj in zip(tests, adj):
            t["holm_adjusted_p_value"] = p_adj
    if pair_rows:
        adj = holm_adjust([float(r["p_value"]) for r in pair_rows])
        for r, p_adj in zip(pair_rows, adj):
            r["holm_adjusted_p_value"] = p_adj
    return pd.DataFrame(tests), pd.DataFrame(pair_rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    tasks_list = load_jsonl(TASK_FILE)
    tasks = {t["task_id"]: t for t in tasks_list}
    if len(tasks) != len(tasks_list):
        raise RuntimeError("Duplicate task IDs in benchmark/tasks.jsonl")

    rows = []
    failures = []
    for method, path in METHODS.items():
        records = load_jsonl(path)
        ids = [r.get("task_id") for r in records]
        if len(ids) != len(set(ids)):
            raise RuntimeError(f"Duplicate task IDs in {path}")
        if set(ids) != set(tasks):
            raise RuntimeError(
                f"Task coverage mismatch for {method}: "
                f"missing={sorted(set(tasks)-set(ids))[:5]}, "
                f"unexpected={sorted(set(ids)-set(tasks))[:5]}"
            )
        for record in records:
            tid = record["task_id"]
            row = score_record(method, record, tasks[tid])
            rows.append(row)
            issues = []
            for field, label in [
                ("answer_parse_success", "answer_parse_failed"),
                ("ols_trace_present", "ols_result_missing_from_trace"),
                ("numeric_fields_complete", "numeric_fields_incomplete"),
                ("coefficient_report_success", "alpha_or_beta_mismatch"),
                ("all_numeric_results_match_ols", "reported_statistics_mismatch"),
                ("interpretation_present", "interpretation_missing_or_short"),
                ("caveats_present", "caveats_missing_or_short"),
            ]:
                if not row[field]:
                    issues.append(label)
            if issues:
                failures.append({
                    "task_id": tid, "method": method,
                    "issues": ";".join(issues),
                })

    df = pd.DataFrame(rows)
    expected = len(tasks) * len(METHODS)
    if len(df) != expected:
        raise RuntimeError(f"Expected {expected} scored rows, got {len(df)}")

    summary = df.groupby("method").agg(
        tasks=("task_id", "nunique"),
        answer_parse_rate=("answer_parse_success", "mean"),
        ols_trace_rate=("ols_trace_present", "mean"),
        numeric_completeness=("numeric_fields_complete", "mean"),
        coefficient_report_accuracy=("coefficient_report_success", "mean"),
        all_numeric_match_rate=("all_numeric_results_match_ols", "mean"),
        interpretation_rate=("interpretation_present", "mean"),
        caveats_rate=("caveats_present", "mean"),
        alpha_dgp_rmse=("alpha_dgp_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        beta_dgp_rmse=("beta_dgp_error", lambda x: float(np.sqrt(np.mean(np.square(x))))),
        mean_tokens=("tokens", "mean"),
        mean_runtime_seconds=("runtime_seconds", "mean"),
        mean_tool_calls=("tool_call_count", "mean"),
        mean_decisions=("decision_count", "mean"),
    ).reset_index()

    tests, pairs = paired_statistics(df)
    report = [
        "FE IN-HOUSE HARNESS FINAL SCORING",
        f"Task count: {len(tasks)}",
        f"Methods: {', '.join(METHODS)}",
        f"Scored records: {len(df)}",
        "Design: paired by identical FE task_id across the three in-house harnesses.",
        "Independent numerical reference: OLS recomputed from each task CSV using statsmodels.",
        "Reported-statistic match tolerance: absolute difference <= 1e-6.",
        "DGP parameter errors are reported separately from sample OLS accuracy.",
        "Continuous omnibus comparison: Friedman test; pairwise: Wilcoxon signed-rank. Complete ties are reported as statistic=0, p=1.",
        "Binary omnibus comparison: Cochran's Q; pairwise: exact McNemar.",
        "Holm adjustment is applied within the omnibus-test family and within the pairwise-test family.",
        "This evaluation does not score the semantic quality of interpretation beyond checking that text is present.",
        "",
        summary.to_string(index=False),
        "",
        "STATISTICAL TESTS",
        tests.to_string(index=False) if not tests.empty else "No tests",
    ]

    outputs = {
        "fe_quality_scores.csv": df,
        "fe_quality_summary.csv": summary,
        "fe_paired_comparison.csv": pairs,
        "fe_statistical_tests.csv": tests,
        "fe_failure_cases.csv": pd.DataFrame(failures, columns=["task_id", "method", "issues"]),
    }
    for filename, frame in outputs.items():
        frame.to_csv(RESULTS / filename, index=False, encoding="utf-8-sig")
    (RESULTS / "fe_reproducibility_report.txt").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )

    print("=" * 60)
    print("FE FINAL SCORING COMPLETE")
    print("Tasks:", len(tasks))
    print("Methods:", len(METHODS))
    print("Records scored:", len(df))
    print("\nSUMMARY")
    print(summary.to_string(index=False))
    print("\nGenerated:")
    for filename in [*outputs.keys(), "fe_reproducibility_report.txt"]:
        print(" -", RESULTS / filename)


if __name__ == "__main__":
    main()
