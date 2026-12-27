import argparse, json
from .benchmark import generate, load_tasks, ROOT
from .econometrics import analyze_csv
from .harnesses import run_all

def demo():
    tasks=load_tasks()
    out=ROOT/"results"/"demo.jsonl"
    with out.open("w",encoding="utf-8") as f:
        for task in tasks[:5]:
            result=analyze_csv(ROOT/task["data_file"])
            f.write(json.dumps({"task_id":task["task_id"],"harness":"deterministic_demo","statistics":result},ensure_ascii=False)+"\n")
    return out

def main():
    parser=argparse.ArgumentParser(prog="econagent")
    sub=parser.add_subparsers(dest="cmd",required=True)
    g=sub.add_parser("generate"); g.add_argument("--n",type=int,default=50)
    r=sub.add_parser("run"); r.add_argument("--harness",choices=["deterministic_demo","direct","plan_execute","tool_loop"],required=True)
    s=sub.add_parser("score")
    args=parser.parse_args()
    if args.cmd=="generate": print(f"Generated {generate(args.n)} tasks.")
    elif args.cmd=="run":
        if args.harness=="deterministic_demo": print(f"Demo pipeline validated: {demo()}")
        else: print(f"Saved results to {run_all(load_tasks(),args.harness)}")
    else:
        from .scoring import score
        print(score())
