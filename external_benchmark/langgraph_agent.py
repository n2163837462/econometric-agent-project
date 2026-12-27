
import sys
import json
import time

from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, MessagesState, START
from langgraph.prebuilt import ToolNode, tools_condition

from external_benchmark.common import (
    BASE_URL,
    API_KEY,
    MODEL,
    TOOL_FUNCTIONS,
    get_task,
    task_prompt,
    save_result,
)


# ============================================================
# 1. Tool registration
# ============================================================

def make_tool(name):
    fn = TOOL_FUNCTIONS[name]

    @tool(name)
    def wrapped(relative_path: str) -> str:
        """Execute an econometric analysis tool."""
        result = fn(relative_path)
        return json.dumps(
            result,
            ensure_ascii=False,
            default=str
        )

    return wrapped


tools = [make_tool(name) for name in TOOL_FUNCTIONS]


# ============================================================
# 2. LLM configuration
# ============================================================

llm = ChatOpenAI(
    model=MODEL,
    api_key=API_KEY,
    base_url=BASE_URL,
    temperature=0,
)

model_with_tools = llm.bind_tools(tools)


# ============================================================
# 3. LangGraph architecture
# ============================================================

def agent(state: MessagesState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}


builder = StateGraph(MessagesState)

builder.add_node("agent", agent)
builder.add_node("tools", ToolNode(tools))

builder.add_edge(START, "agent")
builder.add_conditional_edges("agent", tools_condition)
builder.add_edge("tools", "agent")

graph = builder.compile()


# ============================================================
# 4. JSON validation
# ============================================================

def parse_json_answer(answer):

    if not isinstance(answer, str):
        raise ValueError("Final answer is not a string.")

    cleaned = answer.strip()

    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1]
        if cleaned.rstrip().endswith("```"):
            cleaned = cleaned.rstrip()[:-3].strip()

    result = json.loads(cleaned)

    if not isinstance(result, dict):
        raise ValueError("Final answer must be a JSON object.")

    return result


def repair_json(answer, messages):

    evidence = []

    for msg in messages:
        if getattr(msg, "type", "") == "tool":
            evidence.append({
                "tool": getattr(msg, "name", ""),
                "result": msg.content,
            })

    repair_messages = [
        SystemMessage(content="""
You are a strict econometric JSON output repair system.

Convert the original answer into one valid JSON object.

Required top-level fields:
- task_id
- selected_methods
- findings
- interpretation
- caveats

The findings object must contain:
- alpha: numeric OLS intercept
- beta: numeric OLS slope
- r_squared: numeric
- nobs: integer
- other_results: array

Rules:
1. Preserve correct numerical results.
2. Use actual tool outputs as authoritative evidence.
3. Alpha must be the OLS intercept, not its t-statistic.
4. Beta must be the OLS slope, not its t-statistic.
5. Never invent numerical results.
6. Never output placeholders or ellipses as values.
7. Unknown numerical values must be null.
8. Return valid JSON only.
9. No Markdown fences or explanatory text.
"""),
        HumanMessage(content=json.dumps({
            "original_answer": answer,
            "tool_evidence": evidence,
        }, ensure_ascii=False, default=str)),
    ]

    response = llm.invoke(repair_messages)

    repaired = response.content

    parsed = parse_json_answer(repaired)

    return json.dumps(
        parsed,
        ensure_ascii=False,
        allow_nan=False,
    ), response


# ============================================================
# 5. Experiment execution
# ============================================================

def run(task_id):

    task = get_task(task_id)
    start = time.time()

    result = graph.invoke(
        {
            "messages": [
                SystemMessage(content="""
You are a careful econometrics analysis agent.

Use available tools to analyze the dataset.
Base all numerical conclusions on actual tool outputs.

Requirements:
1. Inspect the dataset.
2. Run OLS.
3. Select diagnostic tests according to the evidence.
4. Use HAC when heteroskedasticity or autocorrelation is detected.
5. Do not invent numerical results.
6. Return one valid JSON object only.

Required JSON structure:

{
  "task_id": "V5-001",
  "selected_methods": [],
  "findings": {
    "alpha": 0.0,
    "beta": 0.0,
    "r_squared": 0.0,
    "nobs": 0,
    "other_results": []
  },
  "interpretation": "",
  "caveats": ""
}

Alpha is the OLS intercept.
Beta is the OLS slope.
Do not substitute t-statistics for coefficients.
"""),
                HumanMessage(content=task_prompt(task)),
            ]
        },
        config={"recursion_limit": 30},
    )

    messages = result["messages"]
    answer = messages[-1].content

    # --------------------------------------------------------
    # Token accounting
    # --------------------------------------------------------

    usage = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
    }

    def add_usage(msg):

        metadata = getattr(msg, "usage_metadata", None)

        if not metadata:
            return

        usage["prompt_tokens"] += metadata.get("input_tokens", 0)
        usage["completion_tokens"] += metadata.get("output_tokens", 0)
        usage["total_tokens"] += metadata.get("total_tokens", 0)

    for msg in messages:
        add_usage(msg)

    # --------------------------------------------------------
    # Trace collection
    # --------------------------------------------------------

    trace = []

    for msg in messages:

        if getattr(msg, "tool_calls", None):

            for call in msg.tool_calls:
                trace.append({
                    "stage": "decision",
                    "tool": call["name"],
                    "arguments": call["args"],
                })

        if getattr(msg, "type", "") == "tool":

            trace.append({
                "stage": "tool_result",
                "tool": getattr(msg, "name", ""),
                "result": msg.content,
            })

    # --------------------------------------------------------
    # JSON validation and repair
    # --------------------------------------------------------

    try:

        parsed = parse_json_answer(answer)

        answer = json.dumps(
            parsed,
            ensure_ascii=False,
            allow_nan=False,
        )

        print("JSON validation: PASSED")

    except (ValueError, TypeError, json.JSONDecodeError) as original_error:

        print("JSON validation failed:", original_error)
        print("Attempting automatic repair...")

        answer, repair_response = repair_json(
            answer,
            messages,
        )

        add_usage(repair_response)

        # Final strict validation
        parse_json_answer(answer)

        print("JSON repair: PASSED")

    # --------------------------------------------------------
    # Save experiment result
    # --------------------------------------------------------

    runtime = time.time() - start

    save_result(
        "langgraph",
        task,
        answer,
        usage,
        runtime,
        trace,
    )


if __name__ == "__main__":

    task_id = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "V5-001"
    )

    run(task_id)
