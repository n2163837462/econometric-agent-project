
import pandas as pd

from .econometrics import (
    analyze_csv,
    breusch_pagan_test,
    white_test,
    autocorrelation_test,
    run_hac_ols
)

from .benchmark import ROOT


def inspect_data(relative_path):
    path = ROOT / relative_path
    df = pd.read_csv(path)

    return {
        "columns": list(df.columns),
        "rows": int(len(df)),
        "missing_values": df.isna().sum().to_dict(),
        "means": df.mean(numeric_only=True).to_dict(),
        "std": df.std(numeric_only=True).to_dict()
    }


def run_ols(relative_path):
    return analyze_csv(ROOT / relative_path)


def breusch_pagan(relative_path):
    return breusch_pagan_test(ROOT / relative_path)


def white_test_tool(relative_path):
    return white_test(ROOT / relative_path)


def durbin_watson(relative_path):
    return autocorrelation_test(ROOT / relative_path)


def run_hac(relative_path):
    return run_hac_ols(ROOT / relative_path)


TOOL_REGISTRY = {
    "inspect_data": {
        "description": "Inspect dataset structure and basic statistics.",
        "function": inspect_data
    },
    "run_ols": {
        "description": "Estimate ordinary least squares regression.",
        "function": run_ols
    },
    "breusch_pagan": {
        "description": "Test OLS residuals for heteroskedasticity using Breusch-Pagan.",
        "function": breusch_pagan
    },
    "white_test": {
        "description": "Test OLS residuals for general heteroskedasticity using White test.",
        "function": white_test_tool
    },
    "durbin_watson": {
        "description": "Calculate Durbin-Watson statistic for residual autocorrelation.",
        "function": durbin_watson
    },
    "run_hac": {
        "description": "Calculate OLS inference with Newey-West HAC robust standard errors.",
        "function": run_hac
    }
}
