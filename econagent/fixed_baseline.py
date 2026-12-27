import json
import time

from .benchmark import ROOT, load_tasks
from .harnesses import (
    _tool_call,
    _synthesize,
    _usage_zero,
    _accumulate,
)

FIXED_TOOLS = [
    "inspect_data",
    "run_ols",
    "breusch_pagan",
    "white_test",
    "durbin_watson",
    "run_hac",
]

def run_fixed(task):
    start = time.time()
    observations = []
    trace = []
    usage = _usage_zero()

    for name in FIXED_TOOLS:
        result = _tool_call(name, task["data_file"])

        observations.append({
            "tool": name,
            "result": result
        })

        trace.append({
            "stage": "fixed_execution",
            "tool": name,
            "controller_selected": True,
            "result": result
        })

    answer, final_usage = _synthesize(task, observations)
    _accumulate(usage, final_usage)

    return {
        "task_id": task["task_id"],
        "harness": "v5_fixed",
        "scenario": task.get("task_type", "unknown"),
        "answer": answer,
        "usage": usage,
        "runtime_seconds": time.time() - start,
        "trace": trace,
        "tool_call_count": len(FIXED_TOOLS),
        "decision_count": 0,
        "controller_intervention_count": 0,
        "executed_tools": FIXED_TOOLS
    }


def run_fixed_28():
    tasks = load_tasks()

    target_ids = {
        f"V5-{i:03d}" for i in range(1, 29)
    }

    selected = [
        task for task in tasks
        if task["task_id"] in target_ids
    ]

    if len(selected) != 28:
        raise RuntimeError(
            f"Expected 28 tasks, found {len(selected)}"
        )

    out = ROOT / "results" / "v5_fixed_28.jsonl"

    if out.exists():
        raise FileExistsError(
            f"{out} already exists. Refusing to overwrite."
        )

    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", encoding="utf-8") as f:
        for index, task in enumerate(selected, 1):
            print(
                f"\nRunning V5 Fixed {index}/28: "
                f"{task['task_id']} ({task['task_type']})"
            )

            record = run_fixed(task)

            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            f.flush()

            print(
                f"Tools: {record['tool_call_count']} | "
                f"Tokens: {record['usage'].get('total_tokens', 0)} | "
                f"Runtime: {record['runtime_seconds']:.2f}s"
            )

    print("\nV5 Fixed experiment completed.")
    print(f"Results: {out}")
    return out


if __name__ == "__main__":
    run_fixed_28()
