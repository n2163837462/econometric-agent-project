
import json
from pathlib import Path

from econagent.benchmark import ROOT, load_tasks
from econagent.config import BASE_URL, API_KEY, MODEL
from econagent.tools import (
    inspect_data,
    run_ols,
    breusch_pagan,
    white_test_tool,
    durbin_watson,
    run_hac,
)

OUT = ROOT / "external_benchmark" / "results"
OUT.mkdir(parents=True, exist_ok=True)

TOOL_FUNCTIONS = {
    "inspect_data": inspect_data,
    "run_ols": run_ols,
    "breusch_pagan": breusch_pagan,
    "white_test": white_test_tool,
    "durbin_watson": durbin_watson,
    "run_hac": run_hac,
}


def get_task(task_id):
    tasks = {t["task_id"]: t for t in load_tasks()}

    if task_id not in tasks:
        raise ValueError(f"Unknown task: {task_id}")

    return tasks[task_id]


def task_prompt(task):
    return f"""
You are an independent econometrics research agent.

Dataset path: {task['data_file']}

Question:
{task['question']}

Your objectives:

1. Inspect the dataset.
2. Run OLS regression before interpreting results.
3. Examine the actual statistical evidence.
4. Select appropriate diagnostic tests based on evidence.
5. Consider HAC only when diagnostic evidence justifies it.
6. Avoid unnecessary tool calls.
7. Never invent statistical results.

CRITICAL COEFFICIENT RULES:

- alpha MUST be the OLS intercept coefficient.
- beta MUST be the OLS slope coefficient.
- Copy both directly from the run_ols result.
- NEVER confuse alpha with alpha_t.
- NEVER confuse beta with beta_t.
- alpha_t and beta_t are t-statistics, NOT coefficients.
- R-squared must come from the OLS result.
- nobs must come from the OLS result.

STATISTICAL INTERPRETATION:

- White and Breusch-Pagan test heteroskedasticity.
- Durbin-Watson screens for first-order autocorrelation.
- A p-value below 0.05 indicates rejection of the relevant null.
- A Durbin-Watson statistic near 2 indicates no strong first-order autocorrelation signal.
- HAC changes standard errors, not OLS coefficient estimates.

OUTPUT REQUIREMENTS:

Return ONLY valid JSON.
Do not use Markdown fences.
Do not include text outside the JSON object.

Required schema:

{{
    "task_id": "{task['task_id']}",
    "selected_methods": [],
    "findings": {{
        "alpha": 0.0,
        "beta": 0.0,
        "r_squared": 0.0,
        "nobs": 0,
        "other_results": []
    }},
    "interpretation": "Statistical interpretation",
    "caveats": "Limitations"
}}

All numerical fields must contain actual numerical values.
Use the actual tool results.
"""


def save_result(method, task, answer, usage, runtime, trace):
    record = {
        "task_id": task["task_id"],
        "harness": method,
        "scenario": task["task_type"],
        "answer": str(answer),
        "usage": usage or {},
        "runtime_seconds": runtime,
        "trace": trace,
    }

    path = OUT / f"{method}.jsonl"

    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Saved: {path}")
    print(f"Task: {task['task_id']}")
    print(f"Runtime: {runtime:.2f}s")
    print(f"Usage: {usage}")
