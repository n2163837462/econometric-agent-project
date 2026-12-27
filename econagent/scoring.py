
import json
import re

import pandas as pd

from .benchmark import ROOT, load_tasks
from .econometrics import analyze_csv


# ============================================================
# 1. Strict policy: preserve the original evaluation standard
# ============================================================

STRICT_POLICY = {
    "normal": {
        "required": set(),
        "unnecessary": {
            "breusch_pagan",
            "white_test",
            "durbin_watson",
            "run_hac"
        }
    },
    "heteroskedastic": {
        "required": {"white_test"},
        "unnecessary": {
            "breusch_pagan",
            "durbin_watson"
        }
    },
    "autocorrelated": {
        "required": {"durbin_watson"},
        "unnecessary": {
            "breusch_pagan",
            "white_test"
        }
    },
    "combined": {
        "required": {"white_test", "durbin_watson"},
        "unnecessary": {"breusch_pagan"}
    }
}


# ============================================================
# 2. Parsing
# ============================================================

def parse_answer(answer):

    if isinstance(answer, dict):
        return answer

    if not isinstance(answer, str):
        return None

    try:
        cleaned = answer.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]

        result = json.loads(cleaned)

        return result if isinstance(result, dict) else None

    except Exception:
        return None


def extract_metric(answer, key):

    if not isinstance(answer, dict):
        return None

    findings = answer.get("findings", {})

    if isinstance(findings, dict):

        value = findings.get(key)

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)

        for item in findings.get("other_results", []):
            if isinstance(item, dict) and item.get("name") == key:
                value = item.get("value")

                if isinstance(value, (int, float)):
                    return float(value)

    if isinstance(answer.get(key), (int, float)):
        return float(answer[key])

    return None


# ============================================================
# 3. Tool trace extraction
# ============================================================

def get_tool_events(record):

    events = []

    for event in record.get("trace", []):

        if event.get("stage") in (
            "fixed_execution",
            "execution",
            "tool_result"
        ):
            events.append(event)

    return events


def get_executed_tools(record):

    return [
        event.get("tool")
        for event in get_tool_events(record)
        if event.get("tool")
    ]


def get_tool_results(record):

    results = {}

    for event in get_tool_events(record):

        name = event.get("tool")

        if not name:
            continue

        result = event.get("result")

        if isinstance(result, dict):
            results[name] = result

    return results


def get_interventions(record):

    return sum(
        1
        for event in record.get("trace", [])
        if event.get("controller_intervention")
        or event.get("fallback")
    )


# ============================================================
# 4. Statistical evidence extraction
# ============================================================

def get_pvalue(result):

    if not isinstance(result, dict):
        return None

    for key in ("lm_pvalue", "f_pvalue", "pvalue"):

        value = result.get(key)

        if isinstance(value, (int, float)):
            return float(value)

    return None


def get_heteroskedasticity_evidence(results):

    evidence = {}

    for name in ("breusch_pagan", "white_test"):

        result = results.get(name)

        if result is None:
            continue

        pvalue = get_pvalue(result)

        if pvalue is not None:
            evidence[name] = {
                "pvalue": pvalue,
                "detected": pvalue < 0.05
            }

    if not evidence:
        return None

    # Either test can provide evidence.
    return any(
        item["detected"]
        for item in evidence.values()
    )


def get_autocorrelation_evidence(results):

    result = results.get("durbin_watson")

    if not isinstance(result, dict):
        return None

    statistic = result.get("statistic")

    if not isinstance(statistic, (int, float)):
        return None

    # Descriptive screening thresholds, not formal significance tests.
    if statistic < 1.5:
        return True

    if statistic > 2.5:
        return True

    return False


# ============================================================
# 5. Numeric comparison
# ============================================================

def numeric_match(value, reference, tolerance=1e-5):

    if not isinstance(value, (int, float)):
        return False

    if not isinstance(reference, (int, float)):
        return False

    return abs(float(value) - float(reference)) <= tolerance


# ============================================================
# 6. Evaluate one record
# ============================================================

def evaluate_record(record, task):

    answer = parse_answer(record.get("answer", ""))

    scenario = task["reference"]["scenario"]

    if scenario not in STRICT_POLICY:
        raise ValueError(f"Unknown scenario: {scenario}")

    policy = STRICT_POLICY[scenario]

    tools = get_executed_tools(record)
    tool_set = set(tools)
    results = get_tool_results(record)

    # ---------- Strict evaluation ----------

    required = policy["required"]
    unnecessary = policy["unnecessary"]

    missing = required - tool_set
    unnecessary_used = unnecessary & tool_set

    strict_success = len(missing) == 0

    strict_coverage = (
        len(required & tool_set) / len(required)
        if required else 1.0
    )

    strict_efficiency = max(
        0.0,
        strict_coverage - 0.25 * len(unnecessary_used)
    )

    # ---------- Evidence-based evaluation ----------

    hetero_expected = scenario in (
        "heteroskedastic",
        "combined"
    )

    autocorr_expected = scenario in (
        "autocorrelated",
        "combined"
    )

    hetero_tested = any(
        x in tool_set
        for x in ("breusch_pagan", "white_test")
    )

    autocorr_tested = "durbin_watson" in tool_set

    hetero_evidence = get_heteroskedasticity_evidence(results)
    autocorr_evidence = get_autocorrelation_evidence(results)

    # Was the relevant diagnostic actually performed?
    evidence_coverage_items = []

    if hetero_expected:
        evidence_coverage_items.append(hetero_tested)

    if autocorr_expected:
        evidence_coverage_items.append(autocorr_tested)

    if evidence_coverage_items:
        evidence_coverage = (
            sum(evidence_coverage_items)
            / len(evidence_coverage_items)
        )
    else:
        evidence_coverage = 1.0

    # Did the selected tests detect the relevant issue?
    evidence_detection_items = []

    if hetero_expected and hetero_tested:
        evidence_detection_items.append(
            hetero_evidence is True
        )

    if autocorr_expected and autocorr_tested:
        evidence_detection_items.append(
            autocorr_evidence is True
        )

    if evidence_detection_items:
        issue_detection_rate = (
            sum(evidence_detection_items)
            / len(evidence_detection_items)
        )
    else:
        issue_detection_rate = None

    # ---------- HAC decision alignment ----------

    detected_issue = (
        hetero_evidence is True
        or autocorr_evidence is True
    )

    hac_used = "run_hac" in tool_set

    # This is an operational heuristic, not a universal rule.
    if hetero_evidence is not None or autocorr_evidence is not None:

        hac_alignment = (
            hac_used == detected_issue
        )

    else:
        hac_alignment = None

    # ---------- Diagnostic overlap ----------

    bp_used = "breusch_pagan" in tool_set
    white_used = "white_test" in tool_set

    overlapping_hetero_tests = bp_used and white_used

    # This records overlap, not automatic statistical error.
    diagnostic_count = sum(
        x in tool_set
        for x in (
            "breusch_pagan",
            "white_test",
            "durbin_watson",
            "run_hac"
        )
    )

    # ---------- Coefficient accuracy ----------

    baseline = analyze_csv(ROOT / task["data_file"])

    alpha_error = abs(
        baseline["alpha"] - task["reference"]["dgp_alpha"]
    )

    beta_error = abs(
        baseline["beta"] - task["reference"]["dgp_beta"]
    )

    reported_alpha = extract_metric(answer, "alpha")
    reported_beta = extract_metric(answer, "beta")

    alpha_match = numeric_match(
        reported_alpha,
        baseline["alpha"]
    )

    beta_match = numeric_match(
        reported_beta,
        baseline["beta"]
    )

    # ---------- Cost ----------

    usage = record.get("usage", {})

    interventions = get_interventions(record)

    return {

        "task_id": task["task_id"],
        "harness": record.get("harness"),
        "scenario": scenario,

        # Parsing and OLS
        "answer_parse_success": answer is not None,
        "ols_executed": "run_ols" in tool_set,

        # Strict policy
        "strict_diagnostic_success": strict_success,
        "strict_required_coverage": strict_coverage,
        "strict_missing_tools": ",".join(sorted(missing)),
        "strict_unnecessary_tools": ",".join(
            sorted(unnecessary_used)
        ),
        "strict_unnecessary_count": len(unnecessary_used),
        "strict_efficiency_score": strict_efficiency,

        # Evidence-based evaluation
        "heteroskedasticity_expected": hetero_expected,
        "heteroskedasticity_tested": hetero_tested,
        "heteroskedasticity_evidence": hetero_evidence,

        "autocorrelation_expected": autocorr_expected,
        "autocorrelation_tested": autocorr_tested,
        "autocorrelation_evidence": autocorr_evidence,

        "evidence_coverage": evidence_coverage,
        "issue_detection_rate": issue_detection_rate,

        # HAC evaluation
        "detected_issue": detected_issue,
        "hac_used": hac_used,
        "hac_decision_alignment": hac_alignment,

        # Overlap
        "bp_used": bp_used,
        "white_used": white_used,
        "overlapping_hetero_tests": overlapping_hetero_tests,
        "diagnostic_tool_count": diagnostic_count,

        # Tools
        "executed_tools": ",".join(tools),
        "tool_call_count": record.get(
            "tool_call_count",
            len(tools)
        ),
        "decision_count": record.get("decision_count", 0),
        "controller_interventions": interventions,

        # Coefficients
        "ols_alpha_estimation_error": alpha_error,
        "ols_beta_estimation_error": beta_error,
        "reported_alpha": reported_alpha,
        "reported_beta": reported_beta,
        "reported_alpha_matches_ols": alpha_match,
        "reported_beta_matches_ols": beta_match,
        "coefficient_report_success": alpha_match and beta_match,

        # Cost
        "total_tokens": usage.get("total_tokens", 0),
        "runtime_seconds": record.get("runtime_seconds", 0)
    }


# ============================================================
# 7. Batch scoring
# ============================================================

def score():

    tasks = {
        task["task_id"]: task
        for task in load_tasks()
    }

    rows = []

    # Only V5 experiment files; preserve all originals.
    result_files = sorted(
        (ROOT / "results").glob("v5_*.jsonl")
    )

    for path in result_files:

        for line in path.read_text(
            encoding="utf-8"
        ).splitlines():

            try:
                record = json.loads(line)

            except Exception:
                continue

            task = tasks.get(record.get("task_id"))

            if task is None:
                continue

            row = evaluate_record(record, task)
            row["source_file"] = path.name

            rows.append(row)

    if not rows:
        return "No V5 experiment results found."

    df = pd.DataFrame(rows)

    results_dir = ROOT / "results"
    results_dir.mkdir(exist_ok=True)

    # New files: do not overwrite old scoring results.
    detail_path = results_dir / "v5_v52_quality_scores.csv"
    summary_path = results_dir / "v5_v52_quality_summary.csv"

    df.to_csv(
        detail_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary = df.groupby(
        ["source_file", "harness", "scenario"],
        dropna=False
    ).agg(

        tasks=("task_id", "count"),

        parse_rate=("answer_parse_success", "mean"),

        ols_execution_rate=("ols_executed", "mean"),

        strict_success_rate=(
            "strict_diagnostic_success", "mean"
        ),

        strict_coverage_rate=(
            "strict_required_coverage", "mean"
        ),

        strict_efficiency=(
            "strict_efficiency_score", "mean"
        ),

        evidence_coverage_rate=(
            "evidence_coverage", "mean"
        ),

        issue_detection_rate=(
            "issue_detection_rate", "mean"
        ),

        hac_alignment_rate=(
            "hac_decision_alignment", "mean"
        ),

        overlapping_test_rate=(
            "overlapping_hetero_tests", "mean"
        ),

        coefficient_accuracy=(
            "coefficient_report_success", "mean"
        ),

        alpha_accuracy=(
            "reported_alpha_matches_ols", "mean"
        ),

        beta_accuracy=(
            "reported_beta_matches_ols", "mean"
        ),

        mean_diagnostic_tools=(
            "diagnostic_tool_count", "mean"
        ),

        mean_tool_calls=("tool_call_count", "mean"),

        mean_decisions=("decision_count", "mean"),

        mean_interventions=(
            "controller_interventions", "mean"
        ),

        mean_tokens=("total_tokens", "mean"),

        mean_runtime=("runtime_seconds", "mean")

    ).reset_index()

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    # Overall V5.1 results, deduplicated by task ID.
    v51 = df[
        df["source_file"].isin([
            "v5_1_pilot_8.jsonl",
            "v5_1_additional_20.jsonl",
            "v5_1_pilot_tool_loop.jsonl"
        ])
    ].drop_duplicates(
        subset=["task_id"],
        keep="last"
    )

    print("\n========== V5.2 EVALUATION ==========")

    print("Total records:", len(df))
    print("Unique V5.1 tasks:", v51["task_id"].nunique())

    if not v51.empty:

        print("\nV5.1 overall:")
        print("Strict diagnostic success:",
              round(v51["strict_diagnostic_success"].mean(), 4))

        print("Evidence coverage:",
              round(v51["evidence_coverage"].mean(), 4))

        print("Coefficient accuracy:",
              round(v51["coefficient_report_success"].mean(), 4))

        print("HAC alignment:",
              round(v51["hac_decision_alignment"].mean(), 4))

        print("Mean tokens:",
              round(v51["total_tokens"].mean(), 2))

        print("Mean tool calls:",
              round(v51["tool_call_count"].mean(), 2))

    print("\nDetailed results:")
    print(detail_path)

    print("\nSummary:")
    print(summary_path)

    print("\n", summary.to_string(index=False))

    return summary.to_string(index=False)
