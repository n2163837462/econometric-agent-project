# 安装与运行（Windows）

1. 将 `econagent/panel_tools.py`、`econagent/real_panel_agent.py` 复制到你原项目的 `econagent/`。
2. 将 `data/real/rural_consumption_panel_2013_2023.csv` 复制到原项目相同路径。
3. 安装依赖（原项目已有 pandas/statsmodels/numpy；新增 `patsy` 通常由 statsmodels 依赖提供）。
4. 确认原项目 `.env` 配置可用；不要把 API Key 发给我或上传 GitHub。
5. 在原项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m econagent.real_panel_agent --mode direct
.\.venv\Scripts\python.exe -m econagent.real_panel_agent --mode plan_execute
.\.venv\Scripts\python.exe -m econagent.real_panel_agent --mode tool_loop
```

每种模式会生成 `results/real_panel_<mode>.json`，包括最终回答、工具输出、决策轨迹、Token 和运行时间。

注意：这是对照原仓库 `econagent.llm.chat` 接口编写的独立真实任务 runner，不修改原 V5.5 的既有 harness，也不覆盖原结果。必须在本地有有效 API 配置后实际运行，才能宣称 Agent 已完成真实任务。若你的 GitHub main 分支与当前可见源码有变化，以本地代码为准。
