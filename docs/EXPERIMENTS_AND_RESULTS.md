# 实验结果与统计解释

## FE：自研 Harness

FE 比较 Direct、Plan-Execute 和 Tool-Loop 在 50 项普通 OLS 任务上的表现。三种架构在答案解析、OLS Trace、数值字段完整、系数报告及独立 OLS 数值匹配方面均为 100%。

平均成本如下：

| 指标 | Direct | Plan-Execute | Tool-Loop |
|---|---:|---:|---:|
| Token | 825.22 | 1,349.98 | 2,121.74 |
| Runtime (s) | 3.0721 | 4.7392 | 7.7241 |
| Tool calls | 1 | 2 | 2 |
| Decisions | 0 | 0 | 3 |

Token 两两比较的 Holm 校正 p 值约为 2.42×10⁻⁸；运行时间两两比较的 Holm 校正 p 值约为 6.93×10⁻¹⁴。Plan-Execute 与 Tool-Loop 的工具调用均值相同，不能仅因均值相同就推断所有执行行为完全相同。

## V5.5：外部框架

LangGraph 与 CrewAI 各执行 100 项任务，严格成功率均为 99%。分场景结果：

| 场景 | LangGraph | CrewAI |
|---|---:|---:|
| Normal | 100% | 100% |
| Heteroskedastic | 96% | 100% |
| Autocorrelated | 100% | 96% |
| Combined | 100% | 100% |

配对检验结果：Token 消耗差异显著（Holm 校正 p≈6.92×10⁻¹⁵）；运行时间差异不显著（p=0.0757）；工具调用、不必要工具调用和总体成功率差异均未达显著。未发现显著差异不能解释为两种框架等价。

失败案例应保留在展示与分析中：
- LangGraph：V5-090 未执行严格规则要求的 White 检验，但通过 BP 检验识别异方差。
- CrewAI：V5-067 完成诊断，但最终 JSON 解析与系数报告未通过。

## V6：真实数据扩展

面板样本覆盖 31 个省级地区、2013—2023 年、341 条观测。基准双向固定效应模型 DFI 系数为 0.5423（p=0.0079）；加入宏观控制后为 0.0113（p=0.9616）；加入收入及其他控制后为 -0.0158（p=0.9369）。

报告记录还包括 1,999 次 Rademacher Wild Cluster Bootstrap-t 检验（p=0.9495）。应结合具体 Bootstrap 统计量定义、零假设和模型规格解释该结果，不能只凭 p 值推断“没有效应”。

真实 API 运行成本：
- Direct：3,565 Tokens，12.70 秒
- Plan-Execute：4,072 Tokens，13.21 秒
- Tool-Loop：10,815 Tokens，29.23 秒

V6 仅一个真实任务，不构成对三种 Agent 架构的总体统计比较。
