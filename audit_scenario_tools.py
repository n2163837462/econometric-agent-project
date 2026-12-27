import json
from pathlib import Path
from collections import defaultdict

methods = {
    "direct": "results/v5_direct.jsonl",
    "plan_execute": "results/v5_plan_execute.jsonl",
    "tool_loop": "results/v5_tool_loop.jsonl",
}

tasks = {
    x["task_id"]: x
    for x in map(
        json.loads,
        Path("benchmark/tasks_v5.jsonl").read_text(encoding="utf-8").splitlines()
    )
}

for method, filename in methods.items():
    groups = defaultdict(lambda: defaultdict(int))

    for line in Path(filename).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue

        record = json.loads(line)
        scenario = tasks[record["task_id"]]["reference"]["scenario"]

        for event in record.get("trace", []):
            tool = event.get("tool")
            stage = event.get("stage")

            if tool and stage in ("execution", "fixed_execution", "tool_result"):
                groups[scenario][tool] += 1

    print("\n" + "=" * 65)
    print(method)

    for scenario in ("normal", "heteroskedastic", "autocorrelated", "combined"):
        print("\n", scenario)
        for tool, count in sorted(groups[scenario].items()):
            print(f"  {tool:20s} {count:3d}")
