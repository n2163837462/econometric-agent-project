import argparse, json, time
from pathlib import Path
from .llm import chat
from .panel_tools import inspect_panel, fit_panel, robustness, wild_cluster_bootstrap

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data/real/rural_consumption_panel_2013_2023.csv"
TOOLS={"inspect_panel":lambda:inspect_panel(DATA),
       "fit_twfe_only":lambda:fit_panel(DATA,"twfe_only"),
       "fit_macro_controls":lambda:fit_panel(DATA,"macro_controls"),
       "fit_full_model":lambda:fit_panel(DATA,"full"),
       "robustness":lambda:robustness(DATA),
       "wild_cluster_bootstrap":lambda:wild_cluster_bootstrap(DATA,1999)}
QUESTION="""Analyze whether provincial digital financial inclusion is associated with rural residents' real consumption.
Use the supplied 2013-2023 provincial panel. Select and execute appropriate tools. Distinguish the simple two-way-FE association from the income-conditioned association. Do not claim causality. Report limitations, province-clustered inference, and robustness."""
SYSTEM="""You are an econometrics agent. Available tools: inspect_panel, fit_twfe_only, fit_macro_controls, fit_full_model, robustness, wild_cluster_bootstrap.
Return JSON only: {"tool":"TOOL_NAME or DONE","reason":"..."}.
Choose tools based on evidence, do not invent results, do not repeat tools. Execute all tools necessary for a complete empirical assessment. Never claim causality from observational fixed-effects regressions."""
FINAL="""You are an empirical econometrics analyst. Use only the tool outputs below. Do not invent numbers or claim unexecuted tests. Explain that two-way fixed effects do not establish causality; distinguish total association from income-conditioned association. Return valid JSON with task_id, tools_executed, results, interpretation, limitations."""
def parse(s):
    s=s.strip()
    if s.startswith("```"): s=s.split("\\n",1)[1].rsplit("```",1)[0]
    return json.loads(s)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["direct","plan_execute","tool_loop"],default="tool_loop")
    args=ap.parse_args()
    trace=[]; observations=[]; usage={"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}
    def call(messages):
        a,u=chat(messages)
        for k in usage: usage[k]+=int((u or {}).get(k,0) or 0)
        return a
    start=time.time()
    if args.mode=="direct":
        order=["inspect_panel","fit_twfe_only","fit_macro_controls","fit_full_model","robustness","wild_cluster_bootstrap"]
    elif args.mode=="plan_execute":
        raw=call([{"role":"system","content":SYSTEM+" Return {\\\"steps\\\":[...],\\\"reason\\\":...} instead."},
                  {"role":"user","content":QUESTION+" Available tools: "+", ".join(TOOLS)}])
        try:
            plan=parse(raw); order=plan["steps"]
            if not isinstance(order,list) or not order or len(set(order))!=len(order) or any(x not in TOOLS for x in order): raise ValueError("invalid plan")
            trace.append({"stage":"planning","raw":raw,"steps":order,"fallback":False})
        except Exception:
            order=["inspect_panel","fit_twfe_only","fit_macro_controls","fit_full_model","robustness","wild_cluster_bootstrap"]
            trace.append({"stage":"planning","raw":raw,"steps":order,"fallback":True})
    else:
        order=[]
        for i in range(len(TOOLS)+1):
            raw=call([{"role":"system","content":SYSTEM},
                      {"role":"user","content":json.dumps({"question":QUESTION,"available_tools":list(TOOLS),"executed":order,"observations":observations},ensure_ascii=False)}])
            try: choice=parse(raw); tool=choice.get("tool")
            except Exception: tool=None
            trace.append({"stage":"decision","raw":raw,"choice":tool})
            if tool=="DONE": break
            if tool not in TOOLS or tool in order: break
            order.append(tool)
            result=TOOLS[tool]()
            observations.append({"tool":tool,"result":result})
            trace.append({"stage":"tool_result","tool":tool,"result":result})
        order=None
    if order is not None:
        for tool in order:
            result=TOOLS[tool]()
            observations.append({"tool":tool,"result":result})
            trace.append({"stage":"tool_result","tool":tool,"result":result})
    answer=call([{"role":"system","content":FINAL},
                 {"role":"user","content":json.dumps({"task_id":"REAL-PANEL-001","question":QUESTION,"observations":observations},ensure_ascii=False)}])
    record={"task_id":"REAL-PANEL-001","mode":args.mode,"answer":answer,"observations":observations,
            "trace":trace,"usage":usage,"runtime_seconds":time.time()-start}
    (ROOT/"results").mkdir(exist_ok=True)
    out=ROOT/"results"/f"real_panel_{args.mode}.json"
    out.write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Saved {out}")
if __name__=="__main__": main()
