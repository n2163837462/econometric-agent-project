# Independent Project Audit Checklist

Use this checklist after receiving the final ZIP. Treat the current files as the source of truth; do not assume prior chat claims are correct.

## 1. Rebuild
- Create a clean virtual environment.
- Install `requirements.txt`.
- Generate the benchmark with the documented seed and task count.
- Run deterministic demo.

## 2. Data and econometrics
- Confirm each CSV has the expected columns and no unintended missing values.
- Independently fit OLS using Statsmodels.
- Compare alpha, beta, standard errors, t statistics, p values, R-squared and nobs.
- Confirm the DGP parameters are not confused with the sample OLS estimates.

## 3. Harness independence
- Inspect `direct_harness`, `plan_execute_harness`, and `tool_loop_harness`.
- Verify their control flows differ in executable code.
- Verify all receive identical task definitions and tool implementations.
- Verify any planner/controller fallback is visible in trace data.

## 4. Experiment integrity
- Confirm result JSONL files correspond to actual API runs.
- Reconcile model/provider, timestamps, token usage and costs with provider records.
- Confirm no demo output is described as LLM output.
- Check failed/partial tasks are reported, not silently omitted.

## 5. Scoring
- Recompute baseline values independently.
- Inspect numeric extraction and tolerances.
- Distinguish agent-vs-baseline agreement from estimator-vs-DGP error.

## 6. Security and delivery
- Search repository for API keys and secrets.
- Confirm `.env` and generated private files are ignored.
- Confirm README commands work from a clean clone.
- Record unresolved issues and limitations.

## Required audit conclusion
Report PASS / PARTIAL / FAIL for each section, list evidence, and do not infer unobserved API calls or results.


## V4-specific checks
- Inspect Plan–Execute `planning` trace: compare `parsed_plan` with `executed_plan` and check `fallback`.
- Inspect Tool Loop `decision` trace: compare `proposed_tool` and `executed_tool`; count controller interventions.
- Confirm `tool_call_count`, `decision_count`, and intervention counts agree with the trace.
- Do not describe Plan–Execute as fully autonomous: the model proposes a plan, while a deterministic validator and executor enforce the allowlist.
