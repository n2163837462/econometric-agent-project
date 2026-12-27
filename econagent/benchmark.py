
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "generated_v5"
TASKS_FILE = ROOT / "benchmark" / "tasks_v5.jsonl"


def generate(n=100, seed=20261228):
    if n < 4 or n % 4 != 0:
        raise ValueError("n must be a positive multiple of 4.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TASKS_FILE.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    rows = []

    scenarios = [
        "normal",
        "heteroskedastic",
        "autocorrelated",
        "combined"
    ]

    for i in range(n):
        scenario = scenarios[i % 4]
        r = np.random.default_rng(seed + 17 * i)

        nobs = int(r.integers(250, 401))
        alpha = float(r.uniform(-0.35, 0.35))
        beta = float(r.uniform(0.5, 1.5))

        x = r.normal(size=nobs)

        if scenario in ("heteroskedastic", "combined"):
            sigma = 0.5 + 0.9 * np.abs(x)
        else:
            sigma = np.full(nobs, 1.0)

        innovations = r.normal(size=nobs) * sigma

        if scenario in ("autocorrelated", "combined"):
            eps = np.zeros(nobs)
            rho = 0.65
            eps[0] = innovations[0]
            for t in range(1, nobs):
                eps[t] = rho * eps[t-1] + innovations[t]
        else:
            rho = 0.0
            eps = innovations

        y = alpha + beta * x + eps

        df = pd.DataFrame({
            "period": np.arange(1, nobs + 1),
            "market_factor": x,
            "asset_excess_return": y
        })

        fname = f"v5_task_{i+1:03d}.csv"
        df.to_csv(DATA_DIR / fname, index=False)

        question = (
            "Analyze the relationship between asset_excess_return "
            "and market_factor. Estimate OLS, inspect the data, "
            "and decide which diagnostic tests and inference methods "
            "are appropriate. Explain the evidence and limitations."
        )

        rows.append({
            "task_id": f"V5-{i+1:03d}",
            "task_type": scenario,
            "question": question,
            "data_file": f"data/generated_v5/{fname}",
            "reference": {
                "dgp_alpha": alpha,
                "dgp_beta": beta,
                "dgp_rho": rho,
                "scenario": scenario
            }
        })

    with TASKS_FILE.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return len(rows)


def load_tasks():
    if not TASKS_FILE.exists():
        raise FileNotFoundError(
            "V5 benchmark not found. Run: "
            "python -m econagent generate --n 100"
        )

    return [
        json.loads(line)
        for line in TASKS_FILE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
