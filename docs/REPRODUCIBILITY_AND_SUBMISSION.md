# 复现、安全与提交检查

## 环境

- 按主仓库 `requirements.txt` 安装依赖。
- 建议使用虚拟环境。
- 外部框架可能需要单独环境；以原仓库的依赖配置为准。
- 项目既有记录使用 Python 3.13.14，但仍需以本地可运行环境核实。

## API 配置

复制 `.env.example` 为 `.env`，填写：
- `ECONAGENT_BASE_URL`
- `ECONAGENT_API_KEY`
- `ECONAGENT_MODEL`

`.env` 不得提交。`.gitignore` 应包含 `.env` 及本地虚拟环境目录。

## 建议复现顺序

1. 检查数据文件、任务定义和依赖版本。
2. 先运行单项任务，确认 API、工具和输出格式正常。
3. 再运行对应评分脚本。
4. 保留原始 JSONL、CSV 汇总和复现报告。
5. 不要覆盖正式实验记录；新运行结果使用新文件名。

## 提交前安全检查

```powershell
git status --short
git check-ignore -v .env
git log --all --full-history --name-only --pretty=format: | Select-String '(^|/)\.env$'
```

检查公开文件和历史提交中是否含 API Key。不要只依赖当前工作区的 `.gitignore` 判断历史是否安全。

## GitHub 合并补充材料

将本补充包中的目录合并复制到现有仓库根目录。不要覆盖原项目的同名文件；如发生冲突，先比较后合并。

建议在 `v6-real-panel` 分支提交：

```powershell
git switch v6-real-panel
git status --short
git add README_GITHUB_SUPPLEMENT.md docs presentation
git add econagent/panel_tools.py econagent/real_panel_agent.py data/real/rural_consumption_panel_2013_2023.csv
git commit -m "Add complete project documentation and presentation materials"
git push
```

注意：上述命令假设 V6 的代码和数据已在该分支存在。如果文件已被跟踪，不必重复复制；若 `git status` 显示未修改，也不需要重复提交。提交前逐项核对 staged 文件，确保没有 `.env`、密钥、临时缓存或个人文件。
