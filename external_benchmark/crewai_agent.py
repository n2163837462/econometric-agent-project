import sys
import json
import time
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool

from external_benchmark.common import (
    BASE_URL, API_KEY, MODEL, TOOL_FUNCTIONS,
    get_task, task_prompt, save_result
)

trace = []

def make_tool(name):
    fn = TOOL_FUNCTIONS[name]

    def execute(relative_path: str) -> str:
        result = fn(relative_path)
        trace.append({
            "stage": "tool_result",
            "tool": name,
            "result": result
        })
        return json.dumps(result, ensure_ascii=False, default=str)

    execute.__name__ = name
    execute.__doc__ = f"Execute {name} on the supplied dataset path."
    return tool(name)(execute)

tools = [make_tool(name) for name in TOOL_FUNCTIONS]

llm = LLM(
    model=MODEL,
    api_key=API_KEY,
    base_url=BASE_URL,
    custom_openai=True,
    temperature=0
)

def run(task_id):
    global trace
    trace = []

    task_data = get_task(task_id)
    start = time.time()

    agent = Agent(
        role="Econometrics Research Analyst",
        goal="Analyze econometric datasets accurately using statistical tools.",
        backstory="You are a careful econometrician who bases conclusions on executed tests.",
        llm=llm,
        tools=tools,
        verbose=False,
        allow_delegation=False,
        max_iter=12
    )

    task = Task(
        description=task_prompt(task_data),
        expected_output=(
            "Return ONLY a valid JSON object matching the exact "
            "schema in the task prompt. No Markdown or code fences."
        ),
        agent=agent
    )

    crew = Crew(
        agents=[agent],
        tasks=[task],
        process=Process.sequential,
        verbose=False
    )

    result = crew.kickoff()
    runtime = time.time() - start

    metrics = getattr(crew, "usage_metrics", None)
    if metrics is None:
        usage = {}
    elif hasattr(metrics, "model_dump"):
        usage = metrics.model_dump()
    elif hasattr(metrics, "__dict__"):
        usage = vars(metrics)
    else:
        usage = {"raw": str(metrics)}

    save_result(
        "crewai", task_data, result.raw,
        usage, runtime, trace
    )

if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "V5-001")
