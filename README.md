# TideQuant

基于 [qlib](https://github.com/microsoft/qlib) 的量化研究框架。目标不是一次性策略脚本，而是一条可复现、可留痕、可扩展的研究流水线：

```
数据 → 特征 → 训练 → 信号 → 组合 → 回测 → 评估 → 归档
```

qlib 提供内核（数据 / 特征 / 模型 / 回测 / 风险指标），本项目提供门面（配置、编排、产物、HTML 报告、参数扫描、实验对比）。

---

## 30 秒上手

```bash
uv sync                                        # 安装依赖（首次）
uv run tq doctor                               # 自检：依赖 + 本地数据
uv run tq run configs/baseline_lightgbm.yaml   # 跑一次完整实验（约 3 分钟）
# 浏览器打开 runs/index.html 看结果
```

---

## 手工运行的完整主线

### 第 0 步：确认环境与数据

```bash
uv run tq doctor
```

输出逐项列出 Python 版本、pyqlib/mlflow 版本、provider 目录、交易日历、股票池、标的数量。
任何一项 `FAIL` 时命令以退出码 1 结束 —— **先修好再往下走**。

数据来自本机 `~/.qlib/qlib_data/cn_data`（A 股日频 3875 只，1999-11-10 ~ 2020-09-25，含 `csi100 / csi300 / csi500 / all` 池）。
本项目**不含任何数据下载逻辑**，也不会联网取数。换机器时需要自行准备这份数据。

### 第 1 步：改配置

所有实验参数集中在 `configs/*.yaml`，**这是唯一的配置来源**。基线配置长这样：

```yaml
experiment: {name, tag, seed}          # 运行名 / 标记 / 随机种子
data:       {provider_uri, region, universe, cache_dir}
handler:    {name, custom_features, label}
segments:   {train, valid, test}        # 三个区间的起止日期
model:      {class, module_path, kwargs} # qlib 模型与超参
strategy:   {class, module_path, kwargs} # 组合策略（TopkDropoutStrategy 等）
backtest:   {benchmark, account, exchange_kwargs}
sweep:      {params, select_by, segment} # 参数扫描网格
```

最常改的三处：

| 想改什么 | 改哪里 |
|---|---|
| 股票池 | `data.universe`（`csi300` / `csi500` / `csi100` / `all`） |
| 训练/验证/测试区间 | `segments.train` / `valid` / `test` |
| 持有多少只、换多少只 | `strategy.kwargs.topk` / `n_drop`（当前 `topk=20`，由 valid 段扫参选出） |
| 模型超参 | `model.kwargs.*`（LightGBM 参数） |
| 交易成本 | `backtest.exchange_kwargs.open_cost` / `close_cost` |

**三段的分工（防泄漏的关键）**

- `train` —— 训练模型
- `valid` —— LightGBM 的 early stopping 用它；**扫参也只用它**
- `test` —— 只在最后跑一次，**所有对外报告的指标都来自这里**

在 test 段上挑参数，等于把 test 变成调参集，之后报出的「样本外收益」将失去意义。

### 第 2 步：先干跑，确认计划无误

```bash
uv run tq run configs/baseline_lightgbm.yaml --dry-run
```

只校验配置和数据位置，打印区间与阶段计划，不训练。改完配置先跑这一条，省得等三分钟才发现写错了。

### 第 3 步：正式跑

```bash
uv run tq run configs/baseline_lightgbm.yaml --tag myexp
```

想临时改一两个参数而不动文件：

```bash
uv run tq run configs/baseline_lightgbm.yaml \
  --override strategy.kwargs.topk=20 \
  --override model.kwargs.num_boost_round=300
```

`--override` 只能改**已存在**的配置项（未知路径会直接报错），且暂不支持改列表元素（如 `segments.test`）—— 那类请直接编辑 YAML。

### 第 4 步：看结果

```bash
# 浏览器打开总览页，点 run_id 进详情
runs/index.html
```

每次运行会产出：

```
runs/<run_id>/
  report.html        自包含 HTML 报告（指标卡 + 净值图 + IC 图 + 配置明细 + 持仓摘要）★ 先看这个
  summary.json       唯一权威结果（机器可读）
  config.yaml        本次运行的完整配置快照（可直接复现）
  report_normal.csv  组合日报（净值/收益/换手/成本/基准）
  positions.csv      每日持仓明细
  equity.png         净值曲线
  ic.png             IC 序列
```

`report.html` 是**单个自包含文件**（图已 base64 内嵌），双击即可打开，也可以直接发给别人。

### 第 5 步：扫参 → 对比

```bash
uv run tq sweep      # 在 valid 段扫策略参数，产出 runs/sweeps/<id>/sweep.html
uv run tq compare    # 横向对比所有 run，产出 runs/compare.html
uv run tq robust     # 多窗口 + 多 seed 的样本外稳健性检验，产出 runs/robust/<id>/robust.html
```

- `sweep` **训练一次、扫描多次**（组合参数回测只要几秒，不必重训），结果按 `sweep.select_by` 排序，最优组合标 🏆。
  想连 test 段一起扫必须显式加 `--include-test`，页面会挂黄色警告条。
- `compare` 在**各 run 的共同日期区间**上重算指标与曲线保证可比，并列出**配置差异项**（只列取值不同的）。

### 稳健性检验（把「一次运气」变成「分布」）

```yaml
# configs/baseline_lightgbm.yaml
robust:
  seeds: [42]
  windows: []
  walk_forward:
    start: "2008-01-01"
    train_years: 5
    valid_years: 1
    test_years: 1
    step_years: 1
    end: "2020-09-25"
```

```bash
uv run tq robust                   # 按 walk-forward 规则逐窗口训练并评估
uv run tq robust --seeds 42,7,2024 # 叠加多个 seed（训练次数 = 窗口数 × seed 数）
```

执行前会打印窗口划分、训练次数与**预计耗时**（每次训练约 3 分钟）。
产物在 `runs/robust/<id>/`：`robust.html`（汇总 + 按窗口柱状图 + 明细）、`summary.json`、`results.csv`。

**三条纪律**：

- 各窗口的 **test 段互不重叠**（同一段行情不会被重复计入）
- 每个窗口内部仍是 train → valid → test 三段，valid 只用于 early stopping
- **跨窗口不做任何参数选择** —— 参数在检验前就定死了

结果要这样读：**均值会骗人，最差情况（最小值）才是你能拿来预期的数字**。页面同时给出
mean / std / min / max / median 与胜率（年化>0、IR>0 的比例）。

**当前基线的实测结果**（6 个 walk-forward 窗口 × 1 seed，2014–2019 逐年，test 段互不重叠）：

| | topk=50（qlib 默认） | topk=20（当前基线） |
|---|---|---|
| 年化 mean / std | 29.3% / 26.5% | **37.6%** / 28.2% |
| 年化 min（最差） | **-9.9%** | **+8.4%** |
| IR mean / min | 1.52 / **-0.43** | **1.85 / +0.37** |
| 回撤 mean / 最差 | -20.7% / -48.5% | -17.7% / **-42.2%** |
| 胜率（年化>0 的窗口） | 5/6 | **6/6** |

`topk=20` 的优势**在 6 个不同市场时期都成立**，不是单一切分的运气；最差情况从亏损翻成盈利，
是这次参数选择最有价值的证据。

**加上 3 个 seed 后（18 次训练）**，波动来源可以分解：

| | 数值 |
|---|---|
| 年化 mean / std | 39.0% / 27.3% |
| 年化 **min（最差）** | **+8.4%** |
| IR mean / min | 1.89 / **+0.37** |
| 回撤 mean / 最差 | -18.7% / -49.2% |
| IC mean / min | 0.055 / **+0.029** |
| **胜率（年化>0）** | **18/18 = 100%** |
| **窗口效应**（窗口间标准差） | **0.288** |
| **种子效应**（窗口内标准差均值） | **0.040** |

**窗口间波动是种子间波动的 7 倍** —— 业绩的不确定性几乎全部来自「市场时期」，
而不是「模型训练的随机性」。换个种子最多影响 4 个百分点，但换个年份能差 70 个百分点。

（`tq robust` 内部按窗口隔离到独立子进程、且同窗口的多个 seed 共用一份特征计算 ——
否则长循环会因 qlib 的全局缓存累积而 OOM。）

### 第 6 步：历史运行

```bash
uv run tq list            # 终端表格
uv run tq report          # 给历史 run 补生成 HTML 报告 + 重建索引页
```

---

## 命令参考

| 命令 | 作用 | 关键参数 |
|---|---|---|
| `tq doctor` | 环境与数据自检 | — |
| `tq run <config>` | 跑一次完整实验 | `--tag` `--override`（可重复） `--dry-run` |
| `tq report` | 补生成 HTML 报告 + 重建索引 | `--all`（强制全量重建） |
| `tq sweep [config]` | 策略参数扫描（默认 valid 段） | `--include-test` |
| `tq compare` | 多 run 横向对比 | `--runs id1,id2` |
| `tq list` | 列出历史运行 | — |

也可以不用 CLI，直接当库用：

```python
from tidequant.config import load_config
from tidequant.pipeline import run_experiment

cfg = load_config("configs/baseline_lightgbm.yaml")
cfg.experiment.tag = "mytry"
res = run_experiment(cfg)
print(res.summary["portfolio"], res.summary["signal"])
print(res.run_dir)  # 产物目录
```

单步拆开调：`build_handler` → `build_dataset` → `build_model` → `model.fit` → `model.predict` → `run_backtest` → `portfolio_metrics` / `signal_metrics` → `write_run_artifacts`。

---

## 环境与安装

- Python 3.12（`uv python pin 3.12`）
- [uv](https://docs.astral.sh/uv/)
- 本机 qlib 样例数据：`~/.qlib/qlib_data/cn_data`

```bash
uv sync
```

构建后端用 uv 自带的 `uv_build`，**不需要从 PyPI 下载构建依赖**；依赖版本由 `uv.lock` 锁定。因此在 PyPI 不可达（网络受限/代理故障）时，只要缓存里有对应 wheel 仍能装上：

```bash
uv sync --offline        # 只用本地缓存，不访问网络
uv sync --locked         # 严格按 uv.lock 安装，不重新解析依赖
```

---

## 目录结构

```
configs/            实验配置（YAML，唯一配置来源）
src/tidequant/
  cli.py            tq 命令：doctor / run / report / sweep / compare / list
  config.py         配置模型、YAML 加载、点分路径覆盖
  runtime.py        provider 解析、缓存目录、qlib.init、mlflow 会话、环境自检
  dataset.py        Alpha158 特征处理与 train/valid/test 三段 DatasetH
  model.py          qlib 模型实例化
  strategy.py       组合策略构造
  backtest.py       qlib 回测执行（区间可参数化）
  evaluate.py       IC / ICIR / 风险指标（信号层为纯函数，不依赖 qlib）
  report.py         summary.json / CSV / PNG 落盘
  html_report.py    HTML 报告（详情页 / 索引页 / 扫描页 / 对比页），零新增依赖
  sweep.py          策略参数扫描（训练一次，扫描多组组合）
  robustness.py     稳健性检验（walk-forward 窗口生成、逐窗口训练、汇总统计）
  compare.py        多 run 对比（共同区间对齐、指标重算、参数差异）
  runs.py           run_id、run 目录、运行索引
  pipeline.py       端到端编排
tests/              单测 + 端到端 smoke（slow 标记）
runs/               运行产物（不入库）
docs/superpowers/   设计文档与实施计划
```

---

## 测试与检查

```bash
uv run pytest              # 单测（默认跳过 slow）
uv run pytest -m slow      # 端到端：真实训练 + 回测 + 落盘（约 3–4 分钟）
uv run ruff check .
uv run ruff format --check .
```

---

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `uv sync` 报 `Failed to fetch https://pypi.org/simple/...` | 网络不通。用 `uv sync --offline`（缓存里通常都有）；加新依赖时才必须联网 |
| `tq doctor` 报 provider 目录缺失 | 需要本机有 `~/.qlib/qlib_data/cn_data`；本项目不提供下载 |
| 跑一次要好几分钟 | Alpha158 特征计算 + LightGBM 训练是大头；特征缓存后约 3 分钟（实测 179 秒） |
| `tq run` 报未知配置路径 | `--override` 只能覆盖已存在的项，且不能改列表元素 —— 改 YAML |
| 组合日报最后一天不在结果里 | 数据最后一个交易日没有次日价格，无法成交，回测区间自动回退一天 |
| 扫描结果不敢用 | 确认扫描区间是 `valid`；`--include-test` 的结果不是样本外结论 |

---

## 当前边界

- 只做**日频 A 股离线研究**，不含实盘 / 模拟盘 / 下单
- 模型限定 `LGBModel`（LightGBM）与 `LinearModel`（不装 torch）
- `handler.custom_features`（自定义特征）未实现，传入非空会明确报错
- 未实现：模型超参扫描（每组需重训）、分层回测与 IC 衰减分析、实盘接口
- 稳健性检验目前只覆盖「时间维度」与「训练随机性」两个维度，尚未做参数敏感性交叉检验

---

## 文档索引

设计文档（`docs/superpowers/specs/`）与实施计划（`docs/superpowers/plans/`）：

| 主题 | 设计 | 计划 |
|---|---|---|
| MVP 框架（数据→回测→归档） | `2026-12-03-tidequant-mvp-design.md` | `2026-12-03-tidequant-mvp.md` |
| HTML 报告（详情页 / 索引页） | `2026-12-03-html-report-design.md` | `2026-12-03-html-report.md` |
| 对比台与参数扫描 | `2026-12-03-compare-and-sweep-design.md` | `2026-12-03-compare-and-sweep.md` |
| 稳健性检验（多窗口/多 seed） | `2026-12-03-robustness-design.md` | `2026-12-03-robustness.md` |
