import json
from pathlib import Path
from collections import Counter

files = {
    "direct": "results/v5_direct.jsonl",
    "plan_execute": "results/v5_plan_execute.jsonl",
    "tool_loop": "results/v5_tool_loop.jsonl",
}

for method, filename in files.items():
    rows = [
        json.loads(line)
        for line in Path(filename).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    print("\n", "=" * 50)
    print(method)
    print("记录数:", len(rows))
    print("唯一任务:", len({r["task_id"] for r in rows}))
    print("场景分布:")

    scenarios = Counter(
        json.loads(line)["reference"]["scenario"]
        for line in Path("benchmark/tasks_v5.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    )
    print(scenarios)

    stages = Counter()
    tools = Counter()

    for row in rows:
        for event in row.get("trace", []):
            stages[event.get("stage")] += 1
            if event.get("tool"):
                tools[event["tool"]] += 1

    print("Trace阶段:", stages)
    print("工具分布:", tools)
