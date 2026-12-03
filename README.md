# TideQuant

基于 [qlib](https://github.com/microsoft/qlib) 的量化研究框架。目标不是一次性策略脚本，而是一条可复现、可留痕、可扩展的研究流水线：

```
数据 → 特征 → 训练 → 信号 → 组合 → 回测 → 评估 → 归档
```

## 环境要求

- Python 3.12（`uv python pin 3.12`）
- [uv](https://docs.astral.sh/uv/)
- 本机 qlib 样例数据：`~/.qlib/qlib_data/cn_data`
  （A 股日频，3875 只，1999-11-10 ~ 2020-09-25，含 `csi100 / csi300 / csi500 / all` 股票池）
  本项目**不包含任何数据下载逻辑**，也不会联网取数。

## 安装

```bash
uv sync
```

构建后端用的是 uv 自带的 `uv_build`，**不需要从 PyPI 下载构建依赖**；依赖版本由
`uv.lock` 锁定。因此在 PyPI 不可达（网络受限/代理故障）的环境下，只要 uv 缓存里
已有对应的 wheel，仍可正常安装：

```bash
uv sync --offline        # 只用本地缓存，不访问网络
uv sync --locked         # 严格按 uv.lock 安装，不重新解析依赖
```

## 快速开始

```bash
uv run tq doctor          # 检查依赖与本地数据是否就绪
uv run tq run configs/baseline_lightgbm.yaml   # 跑一次完整实验
uv run tq list            # 查看历史运行
uv run tq report          # 补生成 HTML 报告并重建索引页
uv run tq sweep           # 扫描策略参数（默认在 valid 段）
uv run tq compare         # 横向对比多次运行
```

跑完实验后直接用浏览器打开 `runs/index.html` 就能看总览，点进某个 run 看详情；
详情页是**单个自包含 HTML 文件**（图已内嵌），可以直接发给别人。

### 参数扫描与实验对比

```yaml
# configs/baseline_lightgbm.yaml
sweep:
  params:
    strategy.kwargs.topk: [20, 50]
    strategy.kwargs.n_drop: [5]
  select_by: information_ratio
  segment: valid
```

```bash
uv run tq sweep                 # 在 valid 段扫描，产出 runs/sweeps/<id>/{summary.json,results.csv,sweep.html}
uv run tq sweep --include-test  # 额外扫 test 段（结果不可作为样本外结论）
uv run tq compare               # 横向对比，产出 runs/compare.html
uv run tq compare --runs <id1>,<id2>
```

**防泄漏纪律**：扫参**默认只在 valid 段**做 —— 用 test 段选参数等于把 test 变成调参集，
之后报出的样本外收益将失去意义。`--include-test` 必须显式开启，页面与输出都会带警告。
`sweep` 页面与 `results.csv` 里始终标注实际扫描区间。

`tq compare` 会在**各 run 的共同日期区间**上重算指标与曲线，保证可比；页面同时列出
各 run 的原始区间与**配置差异项**（只列取值不同的）。

`tq run` 支持：

| 参数 | 说明 |
|---|---|
| `--tag TEXT` | 给本次运行加人工标记 |
| `--override path=value` | 临时覆盖配置项，可重复，如 `--override model.kwargs.num_boost_round=300` |
| `--dry-run` | 只校验配置并打印执行计划，不训练 |

## 产物

每次运行落在 `runs/<run_id>/`：

| 文件 | 内容 |
|---|---|
| `report.html` | **自包含 HTML 报告**：指标卡 + 净值图 + IC 图 + 配置明细 + 持仓摘要，单文件可直接打开或转发 |
| `summary.json` | **唯一权威结果**：组合指标、信号指标、配置快照、运行元信息 |
| `config.yaml` | 解析后的完整配置快照（可直接复现该次运行） |
| `report_normal.csv` | 组合日报（净值、收益、换手、成本、基准） |
| `positions.csv` | 每日持仓明细（datetime / instrument / amount） |
| `equity.png` | 组合净值 vs 基准 |
| `ic.png` | IC 序列与 20 日滚动均值 |

`runs/index.jsonl` 是所有运行的索引，`tq list` 读的就是它；
`runs/index.html` 是同一份数据的可视化总览页，点 run_id 可进入该次运行的详情页。

## 目录结构

```
configs/            实验配置（YAML，唯一配置来源）
src/tidequant/
  cli.py            tq 命令：doctor / run / list
  config.py         配置模型、YAML 加载、点分路径覆盖
  runtime.py        provider 解析、缓存目录、qlib.init、mlflow 会话、环境自检
  dataset.py        Alpha158 特征处理与 train/valid/test 三段 DatasetH
  model.py          qlib 模型实例化
  strategy.py       TopK 组合策略
  backtest.py       qlib 回测执行
  evaluate.py       IC / ICIR / 风险指标（信号层为纯函数，不依赖 qlib）
  report.py         summary.json / CSV / 图表落盘
  html_report.py    自包含 HTML 报告（详情页 / 索引页 / 扫描页 / 对比页），零新增依赖
  sweep.py          策略参数扫描（训练一次，扫描多组组合）
  compare.py        多 run 对比（共同区间对齐、指标重算、参数差异）
  runs.py           run_id、run 目录、运行索引
  pipeline.py       端到端编排
tests/              单测 + 端到端 smoke（slow 标记）
runs/               运行产物（不入库）
```

## 测试与检查

```bash
uv run pytest              # 默认跳过 slow 用例
uv run pytest -m slow      # 跑端到端 smoke（会真实训练并回测）
uv run ruff check .
uv run ruff format --check .
```

## 当前边界（MVP）

- 只做日频 A 股、离线研究，**不含实盘 / 模拟盘 / 下单**
- 模型限定 `LGBModel`（LightGBM）与 `LinearModel`（不装 torch）
- `handler.custom_features`（自定义特征）尚未实现，传入非空会明确报错
- 实验对比台（`tq compare`）、分层回测与 IC 衰减分析留作后续扩展

## 文档

- 设计文档：`docs/superpowers/specs/2026-12-03-tidequant-mvp-design.md`
- 实施计划：`docs/superpowers/plans/2026-12-03-tidequant-mvp.md`
