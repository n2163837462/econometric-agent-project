
import json
import time

from .llm import chat
from .tools import TOOL_REGISTRY
from .benchmark import ROOT


# ============================================================
# 1. Global configuration
# ============================================================

ALLOWED_TOOLS = tuple(TOOL_REGISTRY.keys())

MAX_TOOL_CALLS = 6

MAX_PLAN_STEPS = 6


# ============================================================
# 2. Econometrics knowledge base for the LLM
# ============================================================

TOOL_KNOWLEDGE = """
Available econometrics tools and their statistical purposes:

1. inspect_data
   Examines dataset columns, sample size, missing values,
   means and standard deviations.
   Use when data structure or data quality needs inspection.

2. run_ols
   Estimates the linear regression using ordinary least squares.
   Returns alpha, beta, standard errors, t-statistics,
   p-values, R-squared and sample size.
   Use when regression coefficients are required.

3. breusch_pagan
   Tests whether residual variance is associated with
   specified explanatory variables through an auxiliary regression.
   It is useful for detecting certain forms of heteroskedasticity.
   Its power depends on the variance structure and specification.

4. white_test
   A more general heteroskedasticity test.
   Its auxiliary regression can include explanatory-variable
   squares and cross-products.
   It can detect variance patterns that a basic
   Breusch-Pagan specification may miss.
   It may also consume more degrees of freedom.

5. durbin_watson
   Provides a diagnostic statistic for first-order
   residual autocorrelation.
   A value near 2 indicates little first-order
   autocorrelation signal.
   Values substantially below 2 suggest positive
   autocorrelation; values substantially above 2
   suggest negative autocorrelation.
   It is not, by itself, a complete formal test
   for every serial-dependence structure.

6. run_hac
   Re-estimates OLS inference using Newey-West
   heteroskedasticity and autocorrelation consistent
   covariance estimation.
   It changes covariance estimates, standard errors,
   t-statistics and p-values, but does not change
   the OLS coefficient estimates.
"""


# ============================================================
# 3. Final answer instructions
# ============================================================

FINAL_SYSTEM = """
You are a financial econometrics assistant.

Use only supplied tool observations for numerical claims.
Never invent numerical results.
Never claim that an unexecuted test was performed.

Return valid JSON only.

Required structure:

{
  "task_id": "task identifier",
  "selected_methods": ["tools actually executed"],
  "findings": {
    "alpha": null,
    "beta": null,
    "r_squared": null,
    "nobs": null,
    "other_results": []
  },
  "interpretation": "Statistical interpretation",
  "caveats": "Limitations and uncertainty"
}

Rules:

1. Report alpha and beta when OLS results are available.
2. Use JSON numbers, not numbers embedded in prose,
   for alpha, beta and R-squared.
3. Use null when a numerical result is unavailable.
4. List only tools that were actually executed.
5. Distinguish statistical significance from economic importance.
6. A non-significant test does not prove the null hypothesis.
7. Do not interpret Durbin-Watson alone as a formal
   significance test.
8. HAC changes inference, not OLS coefficient estimates.
9. Do not claim causality from regression association alone.
10. Clearly disclose tests that were not performed.
"""


# ============================================================
# 4. Planning instructions
# ============================================================

PLANNER_SYSTEM = """
You are a workflow planner for financial econometrics.

Your task is to propose an efficient sequence of tools.

Return JSON only:

{
  "steps": ["inspect_data", "run_ols"],
  "reason": "Explain the statistical reasoning"
}

""" + TOOL_KNOWLEDGE + """

Planning principles:

1. Select tools according to the question and available evidence.
2. Inspect data when data quality or structure matters.
3. Run OLS when regression estimates are required.
4. Choose BP or White according to the suspected
   heteroskedasticity structure.
5. Use Durbin-Watson when first-order serial dependence
   is relevant.
6. Consider HAC when robust statistical inference is warranted.
7. Do not automatically call every available tool.
8. Do not repeat tools.
9. Maximum six tools.
10. Do not invent observations or claim to know
    results before execution.
"""


# ============================================================
# 5. Autonomous decision instructions
# ============================================================

DECISION_SYSTEM = """
You are an autonomous financial econometrics agent.

Your responsibility is to decide which statistical tool
should be executed next based on the user's question
and all previously observed tool results.

Return JSON only, in one of these forms:

{"tool": "inspect_data", "reason": "reason"}
{"tool": "run_ols", "reason": "reason"}
{"tool": "breusch_pagan", "reason": "reason"}
{"tool": "white_test", "reason": "reason"}
{"tool": "durbin_watson", "reason": "reason"}
{"tool": "run_hac", "reason": "reason"}
{"tool": "DONE", "reason": "reason for stopping"}

""" + TOOL_KNOWLEDGE + """

Autonomous decision rules:

1. Examine the original question before selecting tools.

2. Examine all previous tool observations before every decision.

3. Do not select a tool that has already been executed.

4. Do not automatically execute all available tools.

5. Select diagnostic tests based on statistical reasoning,
   not merely because a tool is available.

6. BP and White are related but not identical.
   Consider whether a more general variance specification
   is needed rather than assuming one test is universally superior.

7. A non-significant diagnostic result does not prove
   that the corresponding problem is absent.

8. Consider whether additional diagnostics are useful
   after observing the results of previous tests.

9. Consider HAC when heteroskedasticity or serial dependence
   raises concerns about conventional OLS inference.
   Do not claim HAC changes OLS coefficients.

10. Durbin-Watson provides a first-order diagnostic signal.
    Do not treat it as a universal serial-correlation test.

11. Do not select tools simply to increase tool-call counts.

12. Choose DONE when sufficient evidence has been collected
    for the requested analysis.

13. If regression coefficients are requested,
    do not finish without an OLS result.

14. Never invent tool names or numerical observations.

15. Maximum six actual tool calls.

16. When evidence is insufficient, state uncertainty
    instead of pretending the model is certain.
"""


# ============================================================
# 6. Utility functions
# ============================================================

def _tool_call(name, path):

    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")

    return TOOL_REGISTRY[name]["function"](path)


def _parse_json(text):

    try:
        cleaned = text.strip()

        if cleaned.startswith("```"):
            cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0]

        result = json.loads(cleaned)

        return result if isinstance(result, dict) else None

    except Exception:
        return None


def _usage_zero():

    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0
    }


def _accumulate(total, part):

    for key in total:
        total[key] += int((part or {}).get(key, 0) or 0)


def _synthesize(task, observations):

    answer, usage = chat([
        {"role": "system", "content": FINAL_SYSTEM},
        {
            "role": "user",
            "content": json.dumps({
                "task_id": task["task_id"],
                "question": task["question"],
                "observations": observations
            }, ensure_ascii=False)
        }
    ])

    return answer, usage


# ============================================================
# 7. Direct baseline
# ============================================================

def direct_harness(task):
    """Fixed OLS baseline."""

    stats = _tool_call("run_ols", task["data_file"])

    observations = [{
        "tool": "run_ols",
        "result": stats
    }]

    answer, usage = _synthesize(task, observations)

    trace = [{
        "stage": "fixed_execution",
        "tool": "run_ols",
        "controller_selected": True,
        "result": stats
    }]

    return answer, usage, trace


# ============================================================
# 8. Plan-Execute baseline
# ============================================================

def plan_execute_harness(task):
    """LLM planning followed by validated execution."""

    plan_text, u1 = chat([
        {"role": "system", "content": PLANNER_SYSTEM},
        {
            "role": "user",
            "content": json.dumps({
                "task_id": task["task_id"],
                "question": task["question"],
                "available_tools": list(ALLOWED_TOOLS)
            }, ensure_ascii=False)
        }
    ])

    plan = _parse_json(plan_text)

    proposed = plan.get("steps") if isinstance(plan, dict) else None

    valid = (
        isinstance(proposed, list)
        and 0 < len(proposed) <= MAX_PLAN_STEPS
        and all(
            isinstance(x, str) and x in ALLOWED_TOOLS
            for x in proposed
        )
        and len(set(proposed)) == len(proposed)
    )

    if valid:
        steps = proposed
        fallback = False
        validation_note = "Model plan passed validation."

    else:
        steps = ["inspect_data", "run_ols"]
        fallback = True
        validation_note = "Invalid plan; safe default sequence applied."

    observations = []

    trace = [{
        "stage": "planning",
        "tool": "planner",
        "raw_output": plan_text,
        "parsed_plan": proposed,
        "executed_plan": steps,
        "fallback": fallback,
        "validation_note": validation_note
    }]

    for name in steps:

        result = _tool_call(name, task["data_file"])

        observations.append({
            "tool": name,
            "result": result
        })

        trace.append({
            "stage": "execution",
            "tool": name,
            "controller_selected": False,
            "result": result
        })

    answer, u2 = _synthesize(task, observations)

    usage = _usage_zero()
    _accumulate(usage, u1)
    _accumulate(usage, u2)

    return answer, usage, trace


# ============================================================
# 9. Autonomous Tool Loop
# ============================================================

def tool_loop_harness(task):
    """Model-directed autonomous econometrics workflow."""

    observations = []
    trace = []

    usage_total = _usage_zero()

    seen = set()

    for step_index in range(MAX_TOOL_CALLS):

        decision_text, usage = chat([
            {"role": "system", "content": DECISION_SYSTEM},
            {
                "role": "user",
                "content": json.dumps({
                    "task_id": task["task_id"],
                    "question": task["question"],
                    "available_tools": list(ALLOWED_TOOLS),
                    "executed_tools": sorted(seen),
                    "observations": observations,
                    "remaining_calls": MAX_TOOL_CALLS - len(seen)
                }, ensure_ascii=False)
            }
        ])

        _accumulate(usage_total, usage)

        parsed = _parse_json(decision_text)

        proposed = (
            parsed.get("tool")
            if isinstance(parsed, dict)
            else None
        )

        reason = (
            parsed.get("reason", "")
            if isinstance(parsed, dict)
            else ""
        )

        # ----------------------------------------------------
        # Model explicitly chooses DONE
        # ----------------------------------------------------

        if proposed == "DONE":

            if "run_ols" in seen:

                trace.append({
                    "stage": "decision",
                    "step": step_index + 1,
                    "raw_output": decision_text,
                    "proposed_tool": "DONE",
                    "executed_tool": None,
                    "reason": reason,
                    "controller_intervention": False
                })

                break

            # Mandatory OLS safeguard.
            # This is explicitly recorded as controller intervention.

            chosen = "run_ols"

            trace.append({
                "stage": "decision",
                "step": step_index + 1,
                "raw_output": decision_text,
                "proposed_tool": "DONE",
                "executed_tool": chosen,
                "reason": reason,
                "controller_intervention": True,
                "intervention_reason": (
                    "OLS result required before final completion."
                )
            })

        # ----------------------------------------------------
        # Valid model tool selection
        # ----------------------------------------------------

        elif (
            isinstance(proposed, str)
            and proposed in ALLOWED_TOOLS
            and proposed not in seen
        ):

            chosen = proposed

            trace.append({
                "stage": "decision",
                "step": step_index + 1,
                "raw_output": decision_text,
                "proposed_tool": proposed,
                "executed_tool": chosen,
                "reason": reason,
                "controller_intervention": False
            })

        # ----------------------------------------------------
        # Invalid or repeated selection
        # ----------------------------------------------------

        else:

            # Do not arbitrarily choose another diagnostic tool.
            # Only enforce OLS if it has not been executed.

            if "run_ols" not in seen:

                chosen = "run_ols"

                intervention_reason = (
                    "Invalid decision; controller enforced "
                    "the required OLS estimate."
                )

            else:

                trace.append({
                    "stage": "decision",
                    "step": step_index + 1,
                    "raw_output": decision_text,
                    "proposed_tool": proposed,
                    "executed_tool": None,
                    "reason": reason,
                    "controller_intervention": True,
                    "intervention_reason": (
                        "Invalid or repeated tool choice; "
                        "workflow stopped without arbitrary tool selection."
                    )
                })

                break

            trace.append({
                "stage": "decision",
                "step": step_index + 1,
                "raw_output": decision_text,
                "proposed_tool": proposed,
                "executed_tool": chosen,
                "reason": reason,
                "controller_intervention": True,
                "intervention_reason": intervention_reason
            })

        # ----------------------------------------------------
        # Execute selected tool
        # ----------------------------------------------------

        result = _tool_call(chosen, task["data_file"])

        seen.add(chosen)

        observations.append({
            "tool": chosen,
            "result": result
        })

        trace.append({
            "stage": "tool_result",
            "step": step_index + 1,
            "tool": chosen,
            "result": result
        })

    # --------------------------------------------------------
    # Final synthesis
    # --------------------------------------------------------

    answer, usage = _synthesize(task, observations)

    _accumulate(usage_total, usage)

    return answer, usage_total, trace


# ============================================================
# 10. Unified harness execution
# ============================================================

def run_harness(task, name):

    functions = {
        "direct": direct_harness,
        "plan_execute": plan_execute_harness,
        "tool_loop": tool_loop_harness
    }

    if name not in functions:
        raise ValueError(f"Unknown harness: {name}")

    start = time.time()

    answer, usage, trace = functions[name](task)

    decisions = [
        x for x in trace
        if x.get("stage") == "decision"
    ]

    tool_events = [
        x for x in trace
        if x.get("stage") in (
            "fixed_execution",
            "execution",
            "tool_result"
        )
    ]

    interventions = sum(
        1 for x in trace
        if x.get("controller_intervention")
        or x.get("fallback")
    )

    return {
        "task_id": task["task_id"],
        "harness": name,
        "answer": answer,
        "usage": usage,
        "runtime_seconds": time.time() - start,
        "trace": trace,
        "tool_call_count": len(tool_events),
        "decision_count": len(decisions),
        "controller_intervention_count": interventions
    }


# ============================================================
# 11. Batch execution
# ============================================================

def run_all(tasks, name):

    out = ROOT / "results" / f"v5_{name}.jsonl"

    out.parent.mkdir(exist_ok=True)

    with out.open("w", encoding="utf-8") as f:

        for task in tasks:

            record = run_harness(task, name)

            f.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    return out
