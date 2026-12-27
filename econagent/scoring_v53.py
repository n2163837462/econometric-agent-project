
import json
import hashlib
from pathlib import Path

import pandas as pd
import numpy as np

from .benchmark import ROOT, load_tasks
from .econometrics import analyze_csv


# ============================================================
# V5.3 Paired Evaluation
# ============================================================

VERSION = "V5.3"
ALPHA_LEVEL = 0.05
COEF_TOLERANCE = 1e-5

AGENT_FILE_TASK_IDS = {
    "v5_1_pilot_8.jsonl": {
        f"V5-{i:03d}" for i in range(1, 9)
    },
    "v5_1_additional_20.jsonl": {
        f"V5-{i:03d}" for i in range(9, 29)
    },
}

AGENT_FILES = list(AGENT_FILE_TASK_IDS)

FIXED_FILE = "v5_fixed_28.jsonl"

EXPECTED_IDS = {
    f"V5-{i:03d}" for i in range(1, 29)
}

STRICT_POLICY = {
    "normal": {
        "required": set(),
        "unnecessary": {
            "breusch_pagan",
            "white_test",
            "durbin_watson",
            "run_hac",
        },
    },
    "heteroskedastic": {
        "required": {"white_test"},
        "unnecessary": {
            "breusch_pagan",
            "durbin_watson",
        },
    },
    "autocorrelated": {
        "required": {"durbin_watson"},
        "unnecessary": {
            "breusch_pagan",
            "white_test",
        },
    },
    "combined": {
        "required": {
            "white_test",
            "durbin_watson",
        },
        "unnecessary": {"breusch_pagan"},
    },
}


# ============================================================
# 1. Answer parsing
# ============================================================

def parse_answer(answer):

    if isinstance(answer, dict):
        return answer

    if not isinstance(answer, str):
        return None

    try:
        cleaned = answer.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1]
            cleaned = cleaned.rsplit("```", 1)[0]

        result = json.loads(cleaned)

        if isinstance(result, dict):
            return result

    except Exception:
        pass

    return None


def extract_metric(answer, key):

    if not isinstance(answer, dict):
        return None

    findings = answer.get("findings", {})

    if isinstance(findings, dict):

        value = findings.get(key)

        if isinstance(value, (int, float)):
            return float(value)

        other = findings.get("other_results", [])

        if isinstance(other, list):

            for item in other:

                if (
                    isinstance(item, dict)
                    and item.get("name") == key
                ):

                    value = item.get("value")

                    if isinstance(value, (int, float)):
                        return float(value)

    value = answer.get(key)

    if isinstance(value, (int, float)):
        return float(value)

    return None


def numeric_match(a, b):

    if a is None or b is None:
        return False

    return abs(float(a) - float(b)) <= COEF_TOLERANCE


# ============================================================
# 2. Trace validation
# ============================================================

def get_tool_events(record):

    valid_stages = {
        "tool_result",
        "fixed_execution",
        "execution",
    }

    trace = record.get("trace", [])
    if not isinstance(trace, list):
        return []

    return [
        event
        for event in trace
        if isinstance(event, dict)
        and event.get("stage") in valid_stages
        and event.get("tool")
    ]


def get_executed_tools(record):

    return [
        event["tool"]
        for event in get_tool_events(record)
    ]


def result_is_valid(result):

    if not isinstance(result, dict):
        return False

    if result.get("error"):
        return False

    if result.get("success") is False:
        return False

    return True


def get_tool_results(record):

    results = {}

    for event in get_tool_events(record):

        name = event.get("tool")
        value = event.get("result")

        if not name:
            continue

        if isinstance(value, str):
            try:
                value = json.loads(value)
            except (json.JSONDecodeError, TypeError):
                continue

        if isinstance(value, dict):
            results[name] = value

    return results



def count_interventions(record):

    return sum(
        1
        for event in record.get("trace", [])
        if isinstance(event, dict)
        and (
            event.get("controller_intervention")
            or event.get("fallback")
        )
    )


# ============================================================
# 3. Statistical evidence
# ============================================================

def get_pvalue(result):

    if not isinstance(result, dict):
        return None

    for key in (
        "lm_pvalue",
        "f_pvalue",
        "pvalue",
    ):

        value = result.get(key)

        if isinstance(value, (int, float)):
            return float(value)

    return None


def get_hetero_evidence(results):

    white = results.get("white_test")
    bp = results.get("breusch_pagan")

    white_p = get_pvalue(white)
    bp_p = get_pvalue(bp)

    # White is the primary diagnostic.
    # BP is retained as supplementary evidence.

    if white_p is not None:
        selected = "white_test"
        pvalue = white_p

    elif bp_p is not None:
        selected = "breusch_pagan"
        pvalue = bp_p

    else:
        return None, None, white_p, bp_p

    return (
        pvalue < ALPHA_LEVEL,
        selected,
        white_p,
        bp_p,
    )


def get_autocorrelation_evidence(results):

    result = results.get("durbin_watson")

    if not isinstance(result, dict):
        return None, None

    statistic = result.get("statistic")

    if not isinstance(statistic, (int, float)):
        return None, None

    # Descriptive screening only.
    # This is not a formal significance test.

    detected = (
        statistic < 1.5
        or statistic > 2.5
    )

    return bool(detected), float(statistic)


# ============================================================
# 4. Dataset integrity
# ============================================================

def file_sha256(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(65536),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


# ============================================================
# 5. Evaluate one record
# ============================================================

def evaluate_record(record, task):

    answer = parse_answer(record.get("answer", ""))

    scenario = task["reference"]["scenario"]
    policy = STRICT_POLICY[scenario]

    tools = get_executed_tools(record)
    tool_set = set(tools)

    results = get_tool_results(record)

    # --------------------------------------------------------
    # Execution
    # --------------------------------------------------------

    ols_result = results.get("run_ols")
    ols_valid = result_is_valid(ols_result)

    required = policy["required"]
    missing = required - tool_set

    required_results_valid = all(
        result_is_valid(results.get(name))
        for name in required
        if name in tool_set
    )

    diagnostic_complete = (
        ols_valid
        and not missing
        and required_results_valid
    )

    unnecessary = policy["unnecessary"] & tool_set

    strict_coverage = (
        len(required & tool_set) / len(required)
        if required else 1.0
    )

    efficiency_score = max(
        0.0,
        strict_coverage - 0.25 * len(unnecessary),
    )

    # --------------------------------------------------------
    # Evidence coverage
    # --------------------------------------------------------

    hetero_expected = scenario in (
        "heteroskedastic",
        "combined",
    )

    autocorr_expected = scenario in (
        "autocorrelated",
        "combined",
    )

    hetero_tested = any(
        name in results
        and result_is_valid(results[name])
        for name in (
            "white_test",
            "breusch_pagan",
        )
    )

    autocorr_tested = (
        "durbin_watson" in results
        and result_is_valid(
            results["durbin_watson"]
        )
    )

    hetero_detected, hetero_method, white_p, bp_p = (
        get_hetero_evidence(results)
    )

    autocorr_detected, dw_stat = (
        get_autocorrelation_evidence(results)
    )

    coverage_items = []

    if hetero_expected:
        coverage_items.append(hetero_tested)

    if autocorr_expected:
        coverage_items.append(autocorr_tested)

    evidence_coverage = (
        sum(coverage_items) / len(coverage_items)
        if coverage_items else None
    )

    # --------------------------------------------------------
    # Issue detection
    # --------------------------------------------------------

    detection_items = []

    if hetero_expected and hetero_tested:

        detection_items.append(
            hetero_detected is True
        )

    if autocorr_expected and autocorr_tested:

        detection_items.append(
            autocorr_detected is True
        )

    issue_detection_rate = (
        sum(detection_items) / len(detection_items)
        if detection_items else None
    )

    # --------------------------------------------------------
    # False positive screening
    # --------------------------------------------------------

    false_positive_items = []

    if scenario == "normal":

        if hetero_detected is not None:
            false_positive_items.append(
                hetero_detected
            )

        if autocorr_detected is not None:
            false_positive_items.append(
                autocorr_detected
            )

    false_positive_rate = (
        sum(false_positive_items)
        / len(false_positive_items)
        if false_positive_items else None
    )

    # --------------------------------------------------------
    # HAC alignment
    # --------------------------------------------------------

    expected_tests_available = (
        (not hetero_expected or hetero_tested)
        and
        (not autocorr_expected or autocorr_tested)
    )

    detected_issue = (
        hetero_detected is True
        or autocorr_detected is True
    )

    hac_used = "run_hac" in tool_set

    if expected_tests_available:

        hac_alignment = (
            hac_used == detected_issue
        )

    else:
        hac_alignment = None

    # --------------------------------------------------------
    # Coefficients and DGP accuracy
    # --------------------------------------------------------

    baseline = analyze_csv(
        ROOT / task["data_file"]
    )

    dgp_alpha = task["reference"]["dgp_alpha"]
    dgp_beta = task["reference"]["dgp_beta"]

    alpha_error = abs(
        baseline["alpha"] - dgp_alpha
    )

    beta_error = abs(
        baseline["beta"] - dgp_beta
    )

    reported_alpha = extract_metric(
        answer,
        "alpha",
    )

    reported_beta = extract_metric(
        answer,
        "beta",
    )

    alpha_match = numeric_match(
        reported_alpha,
        baseline["alpha"],
    )

    beta_match = numeric_match(
        reported_beta,
        baseline["beta"],
    )

    coefficient_report_success = (
        alpha_match and beta_match
    )

    tool_alpha_match = numeric_match(
        ols_result.get("alpha")
        if isinstance(ols_result, dict)
        else None,
        baseline["alpha"],
    )

    tool_beta_match = numeric_match(
        ols_result.get("beta")
        if isinstance(ols_result, dict)
        else None,
        baseline["beta"],
    )

    # --------------------------------------------------------
    # Overall success
    # --------------------------------------------------------

    overall_success = (
        answer is not None
        and diagnostic_complete
        and coefficient_report_success
    )

    # --------------------------------------------------------
    # Cost and integrity
    # --------------------------------------------------------

    usage = record.get("usage", {})

    data_path = ROOT / task["data_file"]

    return {

        "task_id": task["task_id"],
        "harness": record.get("harness"),
        "scenario": scenario,

        "dataset_sha256": file_sha256(
            data_path
        ),

        "answer_parse_success": answer is not None,

        "ols_executed": (
            "run_ols" in tool_set
        ),

        "ols_result_valid": ols_valid,

        "diagnostic_complete": diagnostic_complete,

        "strict_diagnostic_success": diagnostic_complete,

        "overall_task_success": overall_success,

        "strict_required_coverage": strict_coverage,

        "strict_missing_tools": ",".join(
            sorted(missing)
        ),

        "strict_unnecessary_tools": ",".join(
            sorted(unnecessary)
        ),

        "strict_unnecessary_count": len(
            unnecessary
        ),

        "strict_efficiency_score": efficiency_score,

        "heteroskedasticity_expected": hetero_expected,

        "heteroskedasticity_tested": hetero_tested,

        "heteroskedasticity_detected": hetero_detected,

        "heteroskedasticity_method": hetero_method,

        "white_pvalue": white_p,

        "breusch_pagan_pvalue": bp_p,

        "autocorrelation_expected": autocorr_expected,

        "autocorrelation_tested": autocorr_tested,

        "autocorrelation_detected": autocorr_detected,

        "durbin_watson_statistic": dw_stat,

        "evidence_coverage": evidence_coverage,

        "issue_detection_rate": issue_detection_rate,

        "false_positive_rate": false_positive_rate,

        "detected_issue": detected_issue,

        "hac_used": hac_used,

        "hac_decision_alignment": hac_alignment,

        "reported_alpha": reported_alpha,

        "reported_beta": reported_beta,

        "reported_alpha_matches_ols": alpha_match,

        "reported_beta_matches_ols": beta_match,

        "coefficient_report_success": coefficient_report_success,

        "tool_alpha_matches_ols": tool_alpha_match,

        "tool_beta_matches_ols": tool_beta_match,

        "ols_alpha_estimation_error": alpha_error,

        "ols_beta_estimation_error": beta_error,

        "dgp_alpha": dgp_alpha,

        "dgp_beta": dgp_beta,

        "executed_tools": ",".join(tools),

        "tool_call_count": record.get(
            "tool_call_count",
            len(tools),
        ),

        "decision_count": record.get(
            "decision_count",
            0,
        ),

        "controller_interventions": count_interventions(
            record
        ),

        "total_tokens": usage.get(
            "total_tokens",
            0,
        ),

        "runtime_seconds": record.get(
            "runtime_seconds",
            0,
        ),
    }


# ============================================================
# 6. Load only official experiment files
# ============================================================

def load_official_records(filename, expected_ids):
    """
    Load one official JSONL file and validate its assigned task IDs.

    The Agent files are separate partitions:
    - pilot: V5-001 through V5-008
    - additional: V5-009 through V5-028
    - fixed: V5-001 through V5-028
    """
    path = ROOT / "results" / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing experiment file: {path}")

    records = {}

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue

        try:
            record = json.loads(line)
        except Exception as exc:
            raise ValueError(
                f"Invalid JSON in {filename}, line {line_number}: {exc}"
            ) from exc

        if not isinstance(record, dict):
            raise ValueError(
                f"Expected a JSON object in {filename}, line {line_number}."
            )

        task_id = record.get("task_id")

        if task_id not in expected_ids:
            raise ValueError(
                f"Unexpected task ID {task_id!r} in {filename}, "
                f"line {line_number}. This file should contain only "
                f"{len(expected_ids)} assigned tasks."
            )

        if task_id in records:
            raise ValueError(f"Duplicate task {task_id} in {filename}")

        records[task_id] = record

    missing = expected_ids - set(records)
    if missing:
        raise ValueError(
            f"{filename} missing tasks: {sorted(missing)}"
        )

    if len(records) != len(expected_ids):
        raise RuntimeError(
            f"{filename}: expected {len(expected_ids)} records, "
            f"loaded {len(records)}."
        )

    return records


# ============================================================
# 7. Statistical summary
# ============================================================

SUMMARY_METRICS = [

    "answer_parse_success",
    "ols_result_valid",
    "diagnostic_complete",
    "overall_task_success",

    "strict_required_coverage",
    "strict_efficiency_score",

    "evidence_coverage",
    "issue_detection_rate",
    "false_positive_rate",

    "hac_decision_alignment",

    "coefficient_report_success",

    "tool_alpha_matches_ols",
    "tool_beta_matches_ols",

    "ols_alpha_estimation_error",
    "ols_beta_estimation_error",

    "strict_unnecessary_count",
    "tool_call_count",
    "decision_count",
    "controller_interventions",

    "total_tokens",
    "runtime_seconds",
]


def make_summary(df):

    summary = (
        df.groupby(
            [
                "source_file",
                "harness",
                "scenario",
            ],
            dropna=False,
        )[SUMMARY_METRICS]
        .mean()
        .reset_index()
    )

    counts = (
        df.groupby(
            [
                "source_file",
                "harness",
                "scenario",
            ],
            dropna=False,
        )
        .size()
        .reset_index(name="tasks")
    )

    summary = summary.merge(
        counts,
        on=[
            "source_file",
            "harness",
            "scenario",
        ],
    )

    return summary[
        [
            "source_file",
            "harness",
            "scenario",
            "tasks",
        ] + SUMMARY_METRICS
    ]


# ============================================================
# 8. Paired comparison
# ============================================================

def _paired_numeric(series):
    """Convert paired metrics to numeric, including boolean outcomes.

    Boolean success fields are represented as 1/0 so that paired
    differences are well-defined and compatible with Pandas 4.
    Missing values remain NaN.
    """
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("float64")

    def convert(value):
        if isinstance(value, (bool, np.bool_)):
            return int(value)
        return value

    return pd.to_numeric(
        series.map(convert),
        errors="coerce",
    )


def make_paired_comparison(agent, fixed):

    if agent["task_id"].duplicated().any():
        duplicates = agent.loc[
            agent["task_id"].duplicated(),
            "task_id",
        ].tolist()
        raise ValueError(
            f"Duplicate Agent task IDs: {duplicates}"
        )

    if fixed["task_id"].duplicated().any():
        duplicates = fixed.loc[
            fixed["task_id"].duplicated(),
            "task_id",
        ].tolist()
        raise ValueError(
            f"Duplicate Fixed task IDs: {duplicates}"
        )

    agent_ids = set(agent["task_id"])
    fixed_ids = set(fixed["task_id"])

    if agent_ids != fixed_ids:
        raise ValueError(
            "Agent and Fixed task IDs do not match. "
            f"Agent-only: {sorted(agent_ids - fixed_ids)}; "
            f"Fixed-only: {sorted(fixed_ids - agent_ids)}"
        )

    merged = agent.merge(
        fixed,
        on="task_id",
        suffixes=("_agent", "_fixed"),
        how="inner",
        validate="one_to_one",
        sort=True,
    )

    if len(merged) != len(agent_ids):
        raise RuntimeError(
            "Paired comparison did not preserve all matched tasks."
        )

    paired_metrics = [
        "overall_task_success",
        "diagnostic_complete",
        "evidence_coverage",
        "issue_detection_rate",
        "hac_decision_alignment",
        "coefficient_report_success",
        "strict_unnecessary_count",
        "tool_call_count",
        "total_tokens",
        "runtime_seconds",
    ]

    for metric in paired_metrics:

        ac = metric + "_agent"
        fc = metric + "_fixed"

        if ac in merged.columns and fc in merged.columns:
            agent_values = _paired_numeric(merged[ac])
            fixed_values = _paired_numeric(merged[fc])

            merged[metric + "_difference"] = (
                agent_values - fixed_values
            )

    return merged


# ============================================================
# 9. Main scoring function
# ============================================================

def score():

    results_dir = ROOT / "results"

    detail_path = (
        results_dir / "v5_v53_quality_scores.csv"
    )

    summary_path = (
        results_dir / "v5_v53_quality_summary.csv"
    )

    paired_path = (
        results_dir / "v5_v53_paired_comparison.csv"
    )

    output_paths = [
        detail_path,
        summary_path,
        paired_path,
    ]

    existing = [
        path for path in output_paths
        if path.exists()
    ]

    if existing:
        raise FileExistsError(
            "V5.3 output already exists. "
            "Rename existing V5.3 output files "
            "before running again."
        )

    # Load benchmark tasks.

    tasks = {
        task["task_id"]: task
        for task in load_tasks()
        if task["task_id"] in EXPECTED_IDS
    }

    if set(tasks) != EXPECTED_IDS:
        raise RuntimeError(
            "Benchmark does not contain exactly "
            "the expected 28 official tasks."
        )

    # Load official Agent records.
    # Each source file contains only its own task-ID partition.

    agent_records = {}

    for filename in AGENT_FILES:

        file_expected_ids = AGENT_FILE_TASK_IDS[filename]

        part = load_official_records(
            filename,
            file_expected_ids,
        )

        overlap = set(agent_records) & set(part)

        if overlap:
            raise ValueError(
                f"Duplicate Agent task IDs across files: "
                f"{sorted(overlap)}"
            )

        agent_records.update(part)

    if set(agent_records) != EXPECTED_IDS:
        missing = EXPECTED_IDS - set(agent_records)
        extra = set(agent_records) - EXPECTED_IDS
        raise RuntimeError(
            "Agent experiment task-ID mismatch. "
            f"Missing: {sorted(missing)}; "
            f"unexpected: {sorted(extra)}"
        )

    # Load Fixed records.

    fixed_records = load_official_records(
        FIXED_FILE,
        EXPECTED_IDS,
    )

    if set(agent_records) != EXPECTED_IDS:
        raise RuntimeError(
            "Agent experiment does not contain "
            "exactly 28 official tasks."
        )

    if set(fixed_records) != EXPECTED_IDS:
        raise RuntimeError(
            "Fixed experiment does not contain "
            "exactly 28 official tasks."
        )

    # Evaluate Agent.

    agent_rows = []

    for task_id in sorted(EXPECTED_IDS):

        row = evaluate_record(
            agent_records[task_id],
            tasks[task_id],
        )

        row["source_file"] = (
            "V5.1_AGENT_28"
        )

        agent_rows.append(row)

    # Evaluate Fixed.

    fixed_rows = []

    for task_id in sorted(EXPECTED_IDS):

        row = evaluate_record(
            fixed_records[task_id],
            tasks[task_id],
        )

        row["source_file"] = (
            "V5_FIXED_28"
        )

        fixed_rows.append(row)

    agent_df = pd.DataFrame(agent_rows)
    fixed_df = pd.DataFrame(fixed_rows)

    # Verify identical datasets.

    hashes = agent_df[
        ["task_id", "dataset_sha256"]
    ].merge(
        fixed_df[
            ["task_id", "dataset_sha256"]
        ],
        on="task_id",
        suffixes=("_agent", "_fixed"),
        validate="one_to_one",
    )

    hashes["hash_match"] = (
        hashes["dataset_sha256_agent"]
        ==
        hashes["dataset_sha256_fixed"]
    )

    if not hashes["hash_match"].all():
        raise RuntimeError(
            "Dataset fingerprint mismatch. "
            "Agent and Fixed may not have used "
            "identical datasets."
        )

    # Combine detailed results.

    detail = pd.concat(
        [agent_df, fixed_df],
        ignore_index=True,
    )

    # Scenario summary.

    summary = make_summary(detail)

    # Paired comparison.

    paired = make_paired_comparison(
        agent_df,
        fixed_df,
    )

    # Save files.

    detail.to_csv(
        detail_path,
        index=False,
        encoding="utf-8-sig",
    )

    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig",
    )

    paired.to_csv(
        paired_path,
        index=False,
        encoding="utf-8-sig",
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print("\n========== V5.3 OFFICIAL EVALUATION ==========")

    print("Agent tasks:", len(agent_df))
    print("Fixed tasks:", len(fixed_df))
    print("Matched tasks:", len(paired))

    print(
        "Dataset hashes matched:",
        int(hashes["hash_match"].sum()),
        "/",
        len(hashes),
    )

    for name, frame in (
        ("AGENT", agent_df),
        ("FIXED", fixed_df),
    ):

        print("\n==========", name, "==========")

        for metric in (
            "answer_parse_success",
            "ols_result_valid",
            "diagnostic_complete",
            "overall_task_success",
            "strict_required_coverage",
            "evidence_coverage",
            "issue_detection_rate",
            "false_positive_rate",
            "hac_decision_alignment",
            "coefficient_report_success",
        ):

            value = frame[metric].mean()

            if pd.isna(value):
                display = "N/A"
            else:
                display = round(float(value), 4)

            print(metric + ":", display)

        print(
            "Mean unnecessary tools:",
            round(
                frame["strict_unnecessary_count"].mean(),
                3,
            ),
        )

        print(
            "Mean tool calls:",
            round(
                frame["tool_call_count"].mean(),
                3,
            ),
        )

        print(
            "Mean tokens:",
            round(
                frame["total_tokens"].mean(),
                2,
            ),
        )

        print(
            "Mean runtime:",
            round(
                frame["runtime_seconds"].mean(),
                2,
            ),
        )

    print("\n========== SCENARIO SUMMARY ==========")

    print(
        summary[
            [
                "source_file",
                "scenario",
                "tasks",
                "overall_task_success",
                "evidence_coverage",
                "issue_detection_rate",
                "hac_decision_alignment",
                "coefficient_report_success",
                "total_tokens",
                "runtime_seconds",
            ]
        ].to_string(index=False)
    )

    print("\n========== PAIRED COMPARISON ==========")

    for metric in (
        "overall_task_success",
        "diagnostic_complete",
        "coefficient_report_success",
        "strict_unnecessary_count",
        "tool_call_count",
        "total_tokens",
        "runtime_seconds",
    ):

        column = metric + "_difference"

        if column in paired.columns:

            print(
                metric,
                "Agent - Fixed:",
                round(
                    pd.to_numeric(
                        paired[column],
                        errors="coerce",
                    ).mean(),
                    4,
                ),
            )

    print("\n========== OUTPUT FILES ==========")

    print(detail_path)
    print(summary_path)
    print(paired_path)

    print("\nV5.3 evaluation completed.")

    return summary.to_string(index=False)


if __name__ == "__main__":
    score()
