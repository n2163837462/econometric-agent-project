import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import patsy
from numpy.linalg import lstsq, inv

def _load(path):
    d=pd.read_csv(path,encoding="utf-8-sig")
    required=["prov_key","year","ln_real_cons","ln_dfi","ln_real_income","ln_real_gdp","urban","service"]
    missing=set(required)-set(d.columns)
    if missing: raise ValueError(f"Missing columns: {sorted(missing)}")
    if d.duplicated(["prov_key","year"]).any(): raise ValueError("Duplicate province-year keys")
    return d

def inspect_panel(path):
    d=_load(path)
    return {"rows":len(d),"provinces":int(d.prov_key.nunique()),"year_min":int(d.year.min()),
            "year_max":int(d.year.max()),"duplicate_keys":int(d.duplicated(["prov_key","year"]).sum()),
            "missing":d[["ln_real_cons","ln_dfi","ln_real_income","ln_real_gdp","urban","service"]].isna().sum().to_dict(),
            "variables":["ln_real_cons","ln_dfi","ln_real_income","ln_real_gdp","urban","service"],
            "cluster_count":int(d.prov_key.nunique())}

def fit_panel(path, specification="full"):
    d=_load(path)
    formulas={
      "twfe_only":"ln_real_cons ~ ln_dfi + C(prov_key) + C(year)",
      "macro_controls":"ln_real_cons ~ ln_dfi + ln_real_gdp + urban + service + C(prov_key) + C(year)",
      "full":"ln_real_cons ~ ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)"
    }
    if specification not in formulas: raise ValueError(f"specification must be one of {list(formulas)}")
    m=smf.ols(formulas[specification],d).fit(cov_type="cluster",cov_kwds={"groups":d.prov_key})
    ci=m.conf_int().loc["ln_dfi"]
    return {"specification":specification,"formula":formulas[specification],"nobs":int(m.nobs),
            "provinces":int(d.prov_key.nunique()),"coefficient":float(m.params["ln_dfi"]),
            "cluster_se":float(m.bse["ln_dfi"]),"statistic":float(m.tvalues["ln_dfi"]),
            "p_value":float(m.pvalues["ln_dfi"]),"ci95":[float(ci.iloc[0]),float(ci.iloc[1])],
            "r_squared":float(m.rsquared),"covariance":"province-clustered"}

def robustness(path):
    d=_load(path).sort_values(["prov_key","year"]).copy()
    out=[]
    # Lagged index
    d["lag_ln_dfi"]=d.groupby("prov_key").ln_dfi.shift(1)
    specs=[
      ("lagged_index","ln_real_cons ~ lag_ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)","lag_ln_dfi",d.dropna(subset=["lag_ln_dfi"])),
      ("breadth","ln_real_cons ~ np.log(coverage_breadth) + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)","np.log(coverage_breadth)",d),
      ("depth","ln_real_cons ~ np.log(usage_depth) + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)","np.log(usage_depth)",d),
      ("digitization","ln_real_cons ~ np.log(digitization_level) + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)","np.log(digitization_level)",d)
    ]
    non=d[~d.province.isin(["北京","天津","上海","重庆"])]
    specs.append(("exclude_municipalities","ln_real_cons ~ ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)","ln_dfi",non))
    w=d.copy()
    for c in ["ln_real_cons","ln_dfi","ln_real_income","ln_real_gdp","urban","service"]:
        lo,hi=w[c].quantile([.01,.99]); w[c+"_w"]=w[c].clip(lo,hi)
    specs.append(("winsor_1pct","ln_real_cons_w ~ ln_dfi_w + ln_real_income_w + ln_real_gdp_w + urban_w + service_w + C(prov_key) + C(year)","ln_dfi_w",w))
    for name,formula,term,sample in specs:
        m=smf.ols(formula,sample).fit(cov_type="cluster",cov_kwds={"groups":sample.prov_key})
        out.append({"test":name,"nobs":int(m.nobs),"coefficient":float(m.params[term]),
                    "cluster_se":float(m.bse[term]),"p_value":float(m.pvalues[term])})
    return out

def wild_cluster_bootstrap(path, reps=1999, seed=20261227):
    d=_load(path)
    formula="ln_real_cons ~ ln_dfi + ln_real_income + ln_real_gdp + urban + service + C(prov_key) + C(year)"
    y,X=patsy.dmatrices(formula,d,return_type="dataframe")
    y=y.iloc[:,0].to_numpy(); X=X.to_numpy(); names=list(patsy.dmatrices(formula,d,return_type="dataframe")[1].columns)
    j=names.index("ln_dfi"); clusters=d.prov_key.to_numpy(); groups=np.unique(clusters)
    Xr=np.delete(X,j,axis=1); br=lstsq(Xr,y,rcond=None)[0]; fitted=Xr@br; resid=y-fitted
    def estimate(yv):
        b=lstsq(X,yv,rcond=None)[0]; e=yv-X@b; bread=inv(X.T@X); meat=np.zeros((X.shape[1],X.shape[1]))
        for g in groups:
            ix=clusters==g; score=X[ix].T@e[ix]; meat+=np.outer(score,score)
        n=len(yv); k=X.shape[1]; G=len(groups)
        cov=(G/(G-1))*((n-1)/(n-k))*bread@meat@bread
        return float(b[j]),float(np.sqrt(max(cov[j,j],0)))
    b0,se0=estimate(y); t0=b0/se0
    rng=np.random.default_rng(seed); ts=[]
    for _ in range(int(reps)):
        signs=dict(zip(groups,rng.choice([-1,1],size=len(groups))))
        ys=fitted+resid*np.array([signs[g] for g in clusters])
        b,se=estimate(ys)
        if se>0: ts.append(b/se)
    p=(1+sum(abs(t)>=abs(t0) for t in ts))/(1+len(ts))
    return {"method":"Rademacher wild cluster bootstrap-t","repetitions":len(ts),
            "clusters":len(groups),"observed_coefficient":b0,"cluster_se":se0,
            "observed_t":t0,"two_sided_p_value":float(p)}
