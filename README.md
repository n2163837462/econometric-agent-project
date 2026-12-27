# 基于大语言模型的计量经济学 Agent 研究项目（V6）

## V6 完整项目入口

本项目将大语言模型与 Python 计量经济学工具结合，
实现数据检查、回归估计、诊断检验、稳健推断和结果评价。

### 项目成果

- 自研 Agent：Direct、Plan-Execute、Tool-Loop
- 外部框架：LangGraph、CrewAI
- FE：50 项 OLS 任务的三架构对比
- V5.5：100 项金融回归任务的外部框架 Benchmark
- V6：真实省级面板数据实证任务

### 项目目录

| 目录 | 内容 |
|---|---|
| econagent/ | Agent 与计量工具 |
| external_benchmark/ | 外部框架实现 |
| benchmark/ | Benchmark 任务 |
| data/ | 实验数据与真实数据 |
| results/ | 实验运行记录与统计结果 |
| docs/ | 项目说明、实验设计与复现指南 |
| presentation/ | 项目展示 PPT 与演讲稿 |

### 重要文档

- README_GITHUB_SUPPLEMENT.md：完整成果说明
- docs/EXPERIMENTS_AND_RESULTS.md：实验结果
- docs/TASK_DESIGN.md：任务设计
- docs/REPRODUCIBILITY_AND_SUBMISSION.md：复现与安全说明
- docs/计量经济学Agent_完整项目说明书.docx：项目说明书

### 核心结论

FE 实验中，Direct 在当前标准化 OLS 任务集上具有较低的 Token 消耗和运行时间。

V5.5 中 LangGraph 与 CrewAI 的严格成功率均为 99%。

V6 使用真实省级面板数据，展示了三种 Agent 执行模式完成实际实证分析的能力。

以上实验属于不同评价场景，不应合并解释。真实数据回归结果也不构成因果识别。

---

## V5.5 原始项目说明（历史归档）
# 基于大语言模型的计量经济学 Agent 研究项目（V5.5）

## 1. 项目简介

本项目开发并评估了基于大语言模型（LLM）的计量经济学分析 Agent，重点研究不同 Agent 框架在计量经济学任务中的分析能力、工具调用策略、运行效率和计算成本。

项目使用模拟金融数据，要求 Agent 根据数据特征和统计检验结果，自主选择适当的计量经济学工具，完成 OLS 回归、模型诊断、稳健推断和结果解释。

主要研究问题包括：

- 大语言模型能否正确执行计量经济学分析；
- Agent 能否根据统计证据自主选择工具；
- 不同 Agent 框架的任务成功率是否存在差异；
- 不同执行架构在 Token 消耗、运行时间和工具调用方面有何区别。

## 2. 系统架构

项目包含自主开发的计量经济学工具模块，以及基于不同 Agent 框架实现的执行系统。

### 2.1 计量经济学工具

底层工具使用 Python、NumPy、Pandas、SciPy 和 Statsmodels 实现。

| 工具 | 功能 |
|---|---|
| inspect_data | 数据结构、缺失值和描述性统计检查 |
| run_ols | 普通最小二乘回归 |
| breusch_pagan | Breusch-Pagan 异方差检验 |
| white_test | White 异方差检验 |
| durbin_watson | Durbin-Watson 自相关诊断 |
| run_hac | Newey-West HAC 稳健标准误估计 |

### 2.2 自研 Harness

自研系统实现三种执行架构：

- **Direct**：直接执行预设分析流程；
- **Plan-Execute**：先生成分析计划，再执行计划中的工具；
- **Tool-Loop**：通过多轮工具选择、工具反馈和决策完成任务。

### 2.3 外部 Agent 框架

**LangGraph Agent** 使用状态图组织模型决策、工具调用、结果反馈和最终报告生成。

**CrewAI Agent** 使用角色、目标和任务描述组织计量经济学分析，并通过工具接口执行统计分析。

外部框架实验使用相同的 V5 任务数据和底层计量经济学工具，以便进行配对比较。

## 3. 实验数据与任务设计

项目包含两组不同用途的实验，不应将它们混为同一批任务。

### 3.1 FE 自研 Harness 实验

使用 `benchmark/tasks.jsonl` 中的 50 项普通 OLS 市场因子回归任务。

基本模型：

\[
Y_t = \alpha + \beta X_t + \varepsilon_t
\]

其中：

- \(Y_t\)：资产超额收益率；
- \(X_t\)：市场因子；
- \(\alpha\)：截距；
- \(\beta\)：市场因子回归系数；
- \(\varepsilon_t\)：随机误差项。

三种自研 Harness 分别处理相同的 50 项任务，共形成 150 条实验记录。

### 3.2 V5 外部框架实验

使用 `benchmark/tasks_v5.jsonl` 中的 100 组人工生成金融回归数据。每种 Agent 框架完成全部 100 项任务，共获得 200 条实验记录。

四种数据生成场景：

| 场景 | 主要特征 | 任务数量 |
|---|---|---:|
| Normal | 同方差、无自相关 | 25 |
| Heteroskedastic | 存在异方差 | 25 |
| Autocorrelated | 存在序列自相关 | 25 |
| Combined | 同时存在异方差和自相关 | 25 |
| 合计 | | 100 |

## 4. 评价指标

项目评价 Agent 的执行过程、最终输出和计算成本。

主要指标包括：

- 答案解析成功率；
- OLS 结果有效率；
- 诊断完整率；
- 回归系数报告准确率；
- 统计证据覆盖率；
- 异常问题识别率；
- 正常场景误报率；
- HAC 决策一致率；
- 工具调用次数；
- 决策次数；
- Token 消耗；
- 运行时间。

FE 实验使用独立 OLS 计算作为数值参考，将样本 OLS 估计误差与 DGP 参数误差分开评价。V5 外部框架实验则根据不同数据场景使用严格诊断规则评分。

## 5. V5.5 外部框架实验结果

### 5.1 总体表现

| 指标 | LangGraph | CrewAI |
|---|---:|---:|
| 任务成功率 | 99% | 99% |
| 答案解析成功率 | 100% | 99% |
| OLS 有效率 | 100% | 100% |
| 诊断完整率 | 99% | 100% |
| 系数报告成功率 | 100% | 99% |
| HAC 决策一致率 | 98% | 100% |

两种框架均取得较高的任务成功率，整体表现接近。

### 5.2 不同场景的表现

| 场景 | LangGraph | CrewAI |
|---|---:|---:|
| Normal | 100% | 100% |
| Heteroskedastic | 96% | 100% |
| Autocorrelated | 100% | 96% |
| Combined | 100% | 100% |

两种框架在不同场景中表现出一定差异，没有出现某一框架在所有场景下均占优势的情况。

### 5.3 计算成本比较

| 指标 | LangGraph | CrewAI |
|---|---:|---:|
| 平均 Token 消耗 | 9,378.23 | 8,031.19 |
| 平均运行时间（秒） | 8.24 | 7.74 |
| 平均工具调用次数 | 5.74 | 5.75 |
| 平均不必要工具调用次数 | 2.00 | 2.00 |

CrewAI 的平均 Token 消耗低于 LangGraph，平均运行时间也略短。运行时间差异经过多重比较校正后未达到统计显著水平。

### 5.4 配对统计检验

两种框架处理相同的 100 项任务，因此采用配对统计检验。

- 连续型指标：Wilcoxon 符号秩检验；
- 二元指标：精确 McNemar 检验；
- 多重比较：Holm 校正。

主要结果：

| 指标 | Holm 校正后 p 值 | 结论 |
|---|---:|---|
| Token 消耗 | 6.92 × 10⁻¹⁵ | 显著 |
| 运行时间 | 0.0757 | 不显著 |
| 工具调用次数 | 1.000 | 不显著 |
| 不必要工具调用 | 1.000 | 不显著 |
| 总体任务成功率 | 1.000 | 不显著 |
| 系数报告成功率 | 1.000 | 不显著 |

实验表明，两种框架在总体任务成功率方面没有观察到显著差异，而 Token 消耗存在显著差异。

### 5.5 失败案例

实验中共出现两项未通过严格成功标准的任务：

- LangGraph：V5-090，未执行严格评价规则要求的 White 检验，但通过 Breusch-Pagan 检验识别出了异方差。
- CrewAI：V5-067，完成统计诊断，但最终答案未能通过 JSON 解析及系数报告评价。

失败案例保留在正式评分数据中，没有从实验结果中删除。

## 6. FE 自研 Harness 三架构实验结果

### 6.1 实验完整性

FE 实验包含 50 项任务，Direct、Plan-Execute 和 Tool-Loop 各完成全部 50 项，共计 150 条记录。

| 指标 | Direct | Plan-Execute | Tool-Loop |
|---|---:|---:|---:|
| 完成任务数 | 50 | 50 | 50 |
| 答案解析成功率 | 100% | 100% | 100% |
| OLS Trace 存在率 | 100% | 100% | 100% |
| 数值字段完整率 | 100% | 100% | 100% |
| 系数报告准确率 | 100% | 100% | 100% |
| 全部数值匹配独立 OLS | 100% | 100% | 100% |
| 解释文本存在率 | 100% | 100% | 100% |
| 注意事项文本存在率 | 100% | 100% | 100% |

独立评分程序从每项任务对应的 CSV 数据重新计算 OLS，并将 Agent 报告值与独立计算结果比较。数值匹配采用绝对误差不超过 \(10^{-6}\) 的规则。

### 6.2 计算成本比较

| 指标 | Direct | Plan-Execute | Tool-Loop |
|---|---:|---:|---:|
| 平均 Token 消耗 | 825.22 | 1,349.98 | 2,121.74 |
| 平均运行时间（秒） | 3.07 | 4.74 | 7.72 |
| 平均工具调用次数 | 1.00 | 2.00 | 2.00 |
| 平均决策次数 | 0.00 | 0.00 | 3.00 |

在本次 FE 实验中，Direct 的平均 Token 消耗和运行时间最低。Tool-Loop 的决策次数最多。

### 6.3 配对统计检验

三种架构处理相同的 50 项任务，因此采用配对检验。

- 连续型总体比较：Friedman 检验；
- 连续型两两比较：Wilcoxon 符号秩检验；
- 二元总体比较：Cochran's Q 检验；
- 二元两两比较：精确 McNemar 检验；
- 多重比较：Holm 校正。

主要总体检验结果：

| 指标 | Friedman 统计量 | Holm 校正后 p 值 |
|---|---:|---:|
| Token 消耗 | 100.0 | 2.51 × 10⁻²¹ |
| 运行时间 | 100.0 | 2.51 × 10⁻²¹ |
| 工具调用次数 | 100.0 | 2.51 × 10⁻²¹ |
| 决策次数 | 100.0 | 2.51 × 10⁻²¹ |
| Alpha DGP 误差 | 0.0 | 1.000 |
| Beta DGP 误差 | 0.0 | 1.000 |

两两比较结果：

| 指标 | 比较 | 平均差值（前者减后者） | Holm 校正后 p 值 |
|---|---|---:|---:|
| Token | Direct - Plan-Execute | -524.76 | 2.42 × 10⁻⁸ |
| Token | Direct - Tool-Loop | -1,296.52 | 2.42 × 10⁻⁸ |
| Token | Plan-Execute - Tool-Loop | -771.76 | 2.42 × 10⁻⁸ |
| 时间（秒） | Direct - Plan-Execute | -1.67 | 6.93 × 10⁻¹⁴ |
| 时间（秒） | Direct - Tool-Loop | -4.65 | 6.93 × 10⁻¹⁴ |
| 时间（秒） | Plan-Execute - Tool-Loop | -2.98 | 6.93 × 10⁻¹⁴ |

工具调用次数方面，Direct 显著少于另外两种架构；Plan-Execute 与 Tool-Loop 的平均工具调用次数相同，未观察到显著差异。

决策次数方面，Tool-Loop 平均为 3 次，另外两种架构均为 0 次。

### 6.4 FE 实验结论

在这 50 项受控 OLS 任务中，三种架构均完成全部任务，最终报告的数值均与独立 OLS 计算结果一致。

Direct 在 Token 消耗、运行时间和工具调用次数方面具有较低成本。三种架构的样本 OLS 估计结果相同，因此本实验观察到的主要差异是执行策略和计算成本，而不是底层 OLS 数值计算能力。

上述结论仅适用于本次任务、模型配置和实验环境，不应直接推广到其他类型的计量经济学任务。

## 7. 综合研究结论

本项目从两个互补角度评估计量经济学 Agent：

1. FE 实验比较自研 Direct、Plan-Execute 和 Tool-Loop 三种执行架构；
2. V5.5 实验比较 LangGraph 与 CrewAI 两种外部 Agent 框架。

主要发现：

- 三种自研架构在本次 FE 样本任务中均完成全部任务，数值报告与独立 OLS 结果一致；
- 自研架构的执行策略会影响 Token 消耗、运行时间和工具调用行为；
- LangGraph 与 CrewAI 在 V5.5 实验中的总体任务成功率均为 99%；
- CrewAI 的平均 Token 消耗低于 LangGraph，且差异具有统计显著性；
- 不同 Agent 架构的成本和执行方式存在差异，但更复杂的执行流程并不必然带来更高的任务成功率。

因此，Agent 架构选择需要综合考虑任务成功率、统计可靠性、运行成本和具体应用场景。

## 8. 局限性

本项目存在以下局限：

1. 实验使用人工生成的数据，不能直接代表真实金融市场中的复杂数据结构。
2. FE 实验仅包含普通 OLS 市场因子回归任务。
3. V5.5 主要比较两种外部 Agent 框架，结论不宜推广至所有 Agent 系统。
4. 不同框架的 Token 统计口径可能存在差异。
5. CrewAI 无法提供与 LangGraph 完全可比的决策轨迹，因此无法对所有内部决策指标进行公平比较。
6. Durbin-Watson 统计量采用既定阈值进行自相关筛查，并不等同于完整的正式显著性检验。
7. 统计上未发现显著差异不代表已经证明两种方法等价。
8. FE 实验中的解释质量评价主要检查文本是否存在，并未进行完整的语义正确性人工评估。

未来可以扩大任务规模，引入真实金融数据和更多类型的统计模型，并研究 Agent 在更复杂分析任务中的表现。

## 9. 项目文件结构

```text
econometric_agent_project/
│
├── benchmark/
│   ├── tasks.jsonl
│   └── tasks_v5.jsonl
│
├── data/
│   ├── generated/
│   └── generated_v5/
│
├── econagent/
│   ├── benchmark.py
│   ├── econometrics.py
│   ├── tools.py
│   ├── harnesses.py
│   ├── scoring.py
│   ├── scoring_v53.py
│   ├── scoring_v55.py
│   ├── scoring_v55_v5.py
│   └── scoring_fe_final.py
│
├── external_benchmark/
│   ├── common.py
│   ├── langgraph_agent.py
│   ├── crewai_agent.py
│   └── results/
│
├── results/
│   ├── fe_quality_scores.csv
│   ├── fe_quality_summary.csv
│   ├── fe_paired_comparison.csv
│   ├── fe_statistical_tests.csv
│   ├── fe_failure_cases.csv
│   └── fe_reproducibility_report.txt
│
├── docs/
│   ├── AUDIT.md
│   └── PRESENTATION_SCRIPT.md
│
├── requirements.txt
├── .env.example
└── README.md
```

## 10. 实验复现

Python 环境：Python 3.13.14。

项目使用独立虚拟环境管理外部 Agent 框架依赖。

运行自研 Harness 的 FE 评分：

```powershell
.\.venv\Scripts\python.exe .\econagent\scoring_fe_final.py
```

运行 V5.5 统一评分：

```powershell
.\.venv\Scripts\python.exe -m econagent.scoring_v55_v5
```

运行外部框架单项任务示例：

```powershell
.\external_benchmark\.venv\Scripts\python.exe -m external_benchmark.langgraph_agent V5-001

.\external_benchmark\.venv\Scripts\python.exe -m external_benchmark.crewai_agent V5-001
```

实验需要配置兼容 OpenAI Chat Completions API 的模型服务，并在本地 `.env` 文件中填写必要配置。`.env` 不应提交到版本控制系统。

## 11. 研究定位

本项目属于基于大语言模型的计量经济学 Agent 设计与实验评价项目。

研究重点是比较不同 Agent 执行架构和框架在受控统计分析任务中的执行表现，而不是证明某一种架构或框架具有普遍优势。

所有实验结果、失败记录和统计检验结果均应结合对应版本的实验文件进行核验。

## V6 真实数据 Agent 实证测评

### 1. 项目任务

本版本将原有计量经济学 Agent 扩展至真实省级面板数据分析任务，研究数字普惠金融发展与农村居民实际消费之间的关系。

### 2. 数据说明

- 研究范围：中国31个省级地区
- 研究期间：2013—2023年
- 样本量：341个省份—年份观测值
- 被解释变量：农村居民实际消费对数
- 核心解释变量：数字普惠金融指数对数
- 控制变量：实际收入、实际GDP、城镇化率、产业结构
- 模型：省份固定效应与年份固定效应
- 标准误：省级聚类稳健标准误

### 3. Agent 执行架构

本次真实任务测试采用三种执行模式：

- Direct：直接执行预设分析流程。
- Plan-Execute：先制定分析计划，再执行工具调用。
- Tool-Loop：通过多轮决策自主选择工具并完成分析。

### 4. 真实 API 运行结果

| 执行模式 | Token消耗 | 运行时间 |
|---|---:|---:|
| Direct | 3,565 | 12.70秒 |
| Plan-Execute | 4,072 | 13.21秒 |
| Tool-Loop | 10,815 | 29.23秒 |

三种模式均完成了相同的真实数据分析任务，并执行了六项分析工具。

### 5. 主要实证结果

| 模型设定 | 数字普惠金融系数 | P值 |
|---|---:|---:|
| 双向固定效应 | 0.5423 | 0.0079 |
| 加入宏观控制变量 | 0.0113 | 0.9616 |
| 加入收入及其他控制变量 | -0.0158 | 0.9369 |

基准模型显示数字普惠金融与农村居民实际消费之间存在显著正相关。但加入宏观经济和收入控制变量后，该相关性不再显著。

此外，项目进行了1999次 Rademacher Wild Cluster Bootstrap-t 检验。

### 6. 实验结论

真实任务测试表明，三种 Agent 执行架构均能够调用计量经济学工具，完成数据检查、模型估计、稳健性检验和结果解释。

Direct 模式在本次任务中具有较低的 Token 消耗和运行时间；Tool-Loop 模式具有更丰富的决策过程，但资源消耗更高。

### 7. 局限性

本次真实数据测试仅包含一个实证任务，不能据此证明某种 Agent 架构具有普遍优势。后续仍需增加不同类型的真实计量经济学任务。

此外，观察性面板数据的固定效应回归不能单独证明因果关系。

### 8. 实验文件与复现

真实任务运行记录：

- results/real_panel_direct.json
- results/real_panel_plan_execute.json
- results/real_panel_tool_loop.json

新增程序：

- econagent/panel_tools.py
- econagent/real_panel_agent.py

真实面板数据：

- data/real/rural_consumption_panel_2013_2023.csv


