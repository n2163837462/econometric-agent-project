
import numpy as np
import pandas as pd
import statsmodels.api as sm

from statsmodels.stats.diagnostic import het_breuschpagan, het_white
from statsmodels.stats.stattools import durbin_watson


Y_COL = "asset_excess_return"
X_COL = "market_factor"


def load_regression_data(path):
    df = pd.read_csv(path)

    required = {Y_COL, X_COL}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")

    clean = df[[Y_COL, X_COL]].dropna()

    if len(clean) < 10:
        raise ValueError("Insufficient observations.")

    X = sm.add_constant(clean[X_COL])
    y = clean[Y_COL]

    return clean, X, y


def fit_ols(path):
    clean, X, y = load_regression_data(path)
    return sm.OLS(y, X).fit()


def analyze_csv(path):
    fit = fit_ols(path)

    return {
        "alpha": float(fit.params["const"]),
        "beta": float(fit.params[X_COL]),
        "alpha_se": float(fit.bse["const"]),
        "beta_se": float(fit.bse[X_COL]),
        "alpha_t": float(fit.tvalues["const"]),
        "beta_t": float(fit.tvalues[X_COL]),
        "alpha_p": float(fit.pvalues["const"]),
        "beta_p": float(fit.pvalues[X_COL]),
        "r_squared": float(fit.rsquared),
        "nobs": int(fit.nobs),
        "df_resid": float(fit.df_resid),
        "interpretation": (
            "A one-unit increase in the market factor is associated "
            "with a beta-unit change in asset excess return."
        )
    }


def breusch_pagan_test(path):
    fit = fit_ols(path)
    _, lm_p, f_stat, f_p = het_breuschpagan(
        fit.resid, fit.model.exog
    )

    return {
        "test": "Breusch-Pagan",
        "lm_pvalue": float(lm_p),
        "f_statistic": float(f_stat),
        "f_pvalue": float(f_p),
        "significance_level": 0.05,
        "heteroskedasticity_detected": bool(lm_p < 0.05)
    }


def white_test(path):
    fit = fit_ols(path)
    _, lm_p, f_stat, f_p = het_white(
        fit.resid, fit.model.exog
    )

    return {
        "test": "White",
        "lm_pvalue": float(lm_p),
        "f_statistic": float(f_stat),
        "f_pvalue": float(f_p),
        "significance_level": 0.05,
        "heteroskedasticity_detected": bool(lm_p < 0.05)
    }


def autocorrelation_test(path):
    fit = fit_ols(path)
    statistic = durbin_watson(fit.resid)

    return {
        "test": "Durbin-Watson",
        "statistic": float(statistic),
        "interpretation": (
            "Possible positive autocorrelation"
            if statistic < 1.5 else
            "Possible negative autocorrelation"
            if statistic > 2.5 else
            "No strong first-order autocorrelation signal"
        )
    }


def run_hac_ols(path, maxlags=None):
    fit = fit_ols(path)
    n = int(fit.nobs)

    if maxlags is None:
        maxlags = max(1, int(4 * (n / 100) ** (2 / 9)))

    if maxlags >= n:
        raise ValueError("HAC maxlags must be smaller than sample size.")

    robust = fit.get_robustcov_results(
        cov_type="HAC",
        maxlags=maxlags
    )

    names = list(fit.params.index)

    return {
        "method": "OLS with Newey-West HAC covariance",
        "maxlags": int(maxlags),
        "alpha": float(robust.params[0]),
        "beta": float(robust.params[1]),
        "alpha_se": float(robust.bse[0]),
        "beta_se": float(robust.bse[1]),
        "alpha_t": float(robust.tvalues[0]),
        "beta_t": float(robust.tvalues[1]),
        "alpha_p": float(robust.pvalues[0]),
        "beta_p": float(robust.pvalues[1]),
        "r_squared": float(fit.rsquared),
        "nobs": n
    }
