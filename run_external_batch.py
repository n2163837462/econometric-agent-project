from pathlib import Path
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / "external_benchmark" / ".venv" / "Scripts" / "python.exe"
RESULTS = ROOT / "external_benchmark" / "results"

METHODS = ["langgraph", "crewai"]
TASKS = [f"V5-{i:03d}" for i in range(1, 101)]

def completed_ids(method):
    path = RESULTS / f"{method}.jsonl"
    if not path.exists():
        return set()

    records = []
    for line_no, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"{path.name}, line {line_no}: invalid JSON: {exc}"
            )

    ids = [r["task_id"] for r in records]

    if len(ids) != len(set(ids)):
        raise RuntimeError(f"{method}: duplicate task IDs detected.")

    return set(ids)

def run_method(method):
    print(f"\n{'=' * 55}")
    print("START:", method.upper())
    print("=" * 55)

    done = completed_ids(method)
    print(f"Already completed: {len(done)}/100")

    for task_id in TASKS:
        if task_id in done:
            continue

        success = False

        for attempt in range(1, 3):
            print(f"\n[{method}] {task_id} | Attempt {attempt}/2")

            result = subprocess.run(
                [
                    str(PYTHON),
                    "-m",
                    f"external_benchmark.{method}_agent",
                    task_id,
                ],
                cwd=ROOT,
            )

            # Check file even if process returned an error.
            updated = completed_ids(method)

            if task_id in updated:
                done = updated
                print(f"SUCCESS: {method} {task_id} ({len(done)}/100)")
                success = True
                break

            print(f"FAILED: {task_id}, exit code {result.returncode}")

        if not success:
            print(f"\nSTOPPED at {task_id}. Existing results preserved.")
            return False

    print(f"\nCOMPLETE: {method} 100/100")
    return True

if __name__ == "__main__":
    if not PYTHON.exists():
        raise FileNotFoundError(PYTHON)

    RESULTS.mkdir(parents=True, exist_ok=True)

    for method in METHODS:
        if not run_method(method):
            print("\nBatch stopped. Fix the failure and rerun this script.")
            sys.exit(1)

    print("\nALL EXTERNAL BENCHMARKS COMPLETED.")
