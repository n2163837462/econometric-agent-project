# -*- coding: utf-8 -*-
"""
计量经济学 Agent 外部平台统一实测任务 REAL-PANEL-001
独立执行：数字普惠金融发展与农村居民实际消费之间的关系
使用真实省级面板数据 (2013-2023)
"""
import json
import time
import traceback
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
import patsy
from numpy.linalg import lstsq, inv
from pathlib import Path

DATA = Path(__file__).parent / "rural_consumption_panel_2013_2023.csv"
OUT = Path(__file__).parent
t0 = time.time()
trace = []
failures = []

def log(stage, **kw):
    trace.append({"stage": stage, "time": round(time.time() - t0, 2), **kw})

# ============================================================
# 1. 数据检查
# ============================================================
log("start", description="读取CSV并检查数据结构")
d = pd.read_csv(DATA, encoding="utf-8-sig")
log("load_csv", rows=len(d), columns=list(d.columns))

inspect = {
    "rows": int(len(d)),
    "columns": list(d.columns),
    "n_variables": int(len(d.columns)),
    "provinces": int(d["prov_key"].nunique()),
    "province_list": sorted(d["prov_key"].unique().tolist()),
    "year_min": int(d["year"].min()),
    "year_max": int(d["year"].max()),
    "year_range": sorted(d["year"].unique().tolist()),
    "duplicate_keys": int(d.duplicated(["prov_key", "year"]).sum()),
    "dtypes": {c: str(t) for c, t in d.dtypes.items()},
    "missing": d.isna().sum().to_dict(),
}

# 描述性统计
num_cols = ["ln_real_cons", "ln_dfi", "ln_real_income", "ln_real_gdp",
            "urban", "service", "coverage_breadth", "usage_depth",
            "digitization_level", "cpi_used"]
desc = d[num_cols].describe().to_dict()
inspect["descriptive_stats"] = desc

# 异常值检查 (IQR法)
outliers = {}
for c in num_cols:
    if d[c].dtype.kind in "fi":
        q1, q3 = d[c].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((d[c] < lo) | (d[c] > hi)).sum())
        if n_out > 0:
            outliers[c] = {"count": n_out, "lower_fence": float(lo), "upper_fence": float(hi)}
inspect["outliers_iqr"] = outliers

log("inspect_done", inspect=inspect)
print("=== 1. 数据检查 ===")
print(f"样本量: {inspect['rows']}, 省份数: {inspect['provinces']}, 年份: {inspect['year_min']}-{inspect['year_max']}")
print(f"重复键: {inspect['duplicate_keys']}")
print(f"缺失值: { {k:v for k,v in inspect['missing'].items() if v>0} }")
print(f"异常值(IQR): {outliers}")

# ============================================================
# 辅助函数：拟合面板模型并返回结果
# ============================================================
def fit_panel(data, specification):
    formulas = {
        "twfe_only":     "ln_real_cons ~ ln_dfi + C(prov_key) + C(year)",
        "macro_controls":"ln_real_cons ~ ln_dfi + ln_real_gdp + urban + service + C(prov_key) + C(year)",
        "full":          "ln_real_cons ~ ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)",
    }
    m = smf.ols(formulas[specification], data).fit(
        cov_type="cluster", cov_kwds={"groups": data["prov_key"]}
    )
    ci = m.conf_int().loc["ln_dfi"]
    return {
        "specification": specification,
        "formula": formulas[specification],
        "nobs": int(m.nobs),
        "provinces": int(data["prov_key"].nunique()),
        "clusters": int(data["prov_key"].nunique()),
        "coefficient_ln_dfi": float(m.params["ln_dfi"]),
        "cluster_se": float(m.bse["ln_dfi"]),
        "t_statistic": float(m.tvalues["ln_dfi"]),
        "p_value": float(m.pvalues["ln_dfi"]),
        "ci95_lower": float(ci.iloc[0]),
        "ci95_upper": float(ci.iloc[1]),
        "r_squared": float(m.rsquared),
        "adj_r_squared": float(m.rsquared_adj),
        "covariance": "province-clustered",
    }

# ============================================================
# 2-3. 基准回归与控制变量模型
# ============================================================
print("\n=== 2-3. 核心回归 ===")
core_results = {}
for spec in ["twfe_only", "macro_controls", "full"]:
    log(f"fit_{spec}")
    r = fit_panel(d, spec)
    core_results[spec] = r
    log(f"fit_{spec}_done", result=r)
    print(f"\n[{spec}] formula: {r['formula']}")
    print(f"  N={r['nobs']}, 系数={r['coefficient_ln_dfi']:.6f}, "
          f"聚类SE={r['cluster_se']:.6f}, t={r['t_statistic']:.4f}, "
          f"p={r['p_value']:.6f}")
    print(f"  95%CI=[{r['ci95_lower']:.6f}, {r['ci95_upper']:.6f}], R²={r['r_squared']:.4f}")

# ============================================================
# 4. 稳健性检验
# ============================================================
print("\n=== 4. 稳健性检验 ===")
ds = d.sort_values(["prov_key", "year"]).copy()
ds["lag_ln_dfi"] = ds.groupby("prov_key")["ln_dfi"].shift(1)

rob_specs = [
    ("lagged_index", "ln_real_cons ~ lag_ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)",
     "lag_ln_dfi", ds.dropna(subset=["lag_ln_dfi"])),
    ("alt_coverage_breadth", "ln_real_cons ~ np.log(coverage_breadth) + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)",
     "np.log(coverage_breadth)", ds),
    ("alt_usage_depth", "ln_real_cons ~ np.log(usage_depth) + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)",
     "np.log(usage_depth)", ds),
    ("alt_digitization_level", "ln_real_cons ~ np.log(digitization_level) + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)",
     "np.log(digitization_level)", ds),
    ("exclude_municipalities", "ln_real_cons ~ ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)",
     "ln_dfi", ds[~ds["province"].isin(["北京", "天津", "上海", "重庆"])]),
    ("winsor_1pct", None, "ln_dfi_w", None),
]

rob_results = []
for name, formula, term, sample in rob_specs:
    try:
        if name == "winsor_1pct":
            w = ds.copy()
            for c in ["ln_real_cons", "ln_dfi", "ln_real_income", "ln_real_gdp", "urban", "service"]:
                lo, hi = w[c].quantile([0.01, 0.99])
                w[c + "_w"] = w[c].clip(lo, hi)
            formula = "ln_real_cons_w ~ ln_dfi_w + ln_real_income_w + ln_real_gdp_w + urban_w + service_w + C(prov_key) + C(year)"
            sample = w
        m = smf.ols(formula, sample).fit(
            cov_type="cluster", cov_kwds={"groups": sample["prov_key"]}
        )
        r = {
            "test": name,
            "formula": formula,
            "nobs": int(m.nobs),
            "term": term,
            "coefficient": float(m.params[term]),
            "cluster_se": float(m.bse[term]),
            "t_statistic": float(m.tvalues[term]),
            "p_value": float(m.pvalues[term]),
        }
        rob_results.append(r)
        log(f"robust_{name}", result=r)
        print(f"[{name}] N={r['nobs']}, 系数={r['coefficient']:.6f}, SE={r['cluster_se']:.6f}, p={r['p_value']:.6f}")
    except Exception as e:
        failures.append({"step": f"robust_{name}", "error": str(e)})
        log(f"robust_{name}_failed", error=str(e))
        print(f"[{name}] 失败: {e}")

# ============================================================
# 5. Wild Cluster Bootstrap-t
# ============================================================
print("\n=== 5. Rademacher Wild Cluster Bootstrap-t ===")
REPS = 1999
SEED = 20261228
try:
    formula_b = "ln_real_cons ~ ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)"
    y, X = patsy.dmatrices(formula_b, d, return_type="dataframe")
    y = y.iloc[:, 0].to_numpy()
    X = X.to_numpy()
    names = list(X.columns) if hasattr(X, "columns") else list(patsy.dmatrices(formula_b, d)[1].design_info.column_names)
    j = names.index("ln_dfi")
    clusters = d["prov_key"].to_numpy()
    groups = np.unique(clusters)
    Xr = np.delete(X, j, axis=1)
    br = lstsq(Xr, y, rcond=None)[0]
    fitted = Xr @ br
    resid = y - fitted

    def estimate(yv):
        b = lstsq(X, yv, rcond=None)[0]
        e = yv - X @ b
        bread = inv(X.T @ X)
        meat = np.zeros((X.shape[1], X.shape[1]))
        for g in groups:
            ix = clusters == g
            score = X[ix].T @ e[ix]
            meat += np.outer(score, score)
        n = len(yv)
        k = X.shape[1]
        G = len(groups)
        cov = (G / (G - 1)) * ((n - 1) / (n - k)) * bread @ meat @ bread
        return float(b[j]), float(np.sqrt(max(cov[j, j], 0)))

    b0, se0 = estimate(y)
    t0_obs = b0 / se0
    rng = np.random.default_rng(SEED)
    ts = []
    for _ in range(REPS):
        signs = dict(zip(groups, rng.choice([-1, 1], size=len(groups))))
        ys = fitted + resid * np.array([signs[g] for g in clusters])
        b, se = estimate(ys)
        if se > 0:
            ts.append(b / se)
    p_boot = (1 + sum(abs(t) >= abs(t0_obs) for t in ts)) / (1 + len(ts))

    boot = {
        "method": "Rademacher wild cluster bootstrap-t",
        "null_hypothesis": "H0: coefficient of ln_dfi = 0 (fully controlled model)",
        "repetitions": len(ts),
        "target_reps": REPS,
        "seed": SEED,
        "clusters": len(groups),
        "observed_coefficient": b0,
        "cluster_se": se0,
        "observed_t": t0_obs,
        "two_sided_p_value": float(p_boot),
    }
    log("bootstrap_done", result=boot)
    print(f"观测系数={b0:.6f}, 观测t={t0_obs:.4f}, Bootstrap p={p_boot:.6f}, 重复={len(ts)}, 种子={SEED}")
except Exception as e:
    boot = {"method": "Rademacher wild cluster bootstrap-t", "status": "FAILED", "error": str(e)}
    failures.append({"step": "wild_cluster_bootstrap", "error": str(e), "traceback": traceback.format_exc()})
    log("bootstrap_failed", error=str(e))
    print(f"Bootstrap 失败: {e}")

runtime = time.time() - t0

# ============================================================
# 6. 保存结果
# ============================================================
final = {
    "task_id": "REAL-PANEL-001",
    "title": "数字普惠金融与农村居民消费：真实省级面板实证",
    "platform": "WorkBuddy + GLM",
    "executed_by": "independent analysis",
    "data_file": str(DATA),
    "runtime_seconds": round(runtime, 2),
    "inspect": inspect,
    "core_regressions": core_results,
    "robustness": rob_results,
    "wild_cluster_bootstrap": boot,
    "trace": trace,
    "failures": failures,
}

# JSON
(OUT / "results.json").write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")

# 核心回归表 CSV
core_df = pd.DataFrame([
    {"model": "模型一(仅ln_dfi)", **core_results["twfe_only"]},
    {"model": "模型二(+宏观控制)", **core_results["macro_controls"]},
    {"model": "模型三(+收入控制)", **core_results["full"]},
])
core_df.to_csv(OUT / "core_regression_table.csv", index=False, encoding="utf-8-sig")

# 稳健性检验表 CSV
pd.DataFrame(rob_results).to_csv(OUT / "robustness_table.csv", index=False, encoding="utf-8-sig")

# 描述性统计 CSV
pd.DataFrame(desc).to_csv(OUT / "descriptive_stats.csv", index=False, encoding="utf-8-sig")

print(f"\n=== 完成，总运行时间 {runtime:.2f} 秒 ===")
print(f"结果已保存: results.json, core_regression_table.csv, robustness_table.csv, descriptive_stats.csv")
print(f"失败步骤: {failures if failures else '无'}")
