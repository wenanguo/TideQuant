# TideQuant MVP 设计文档

- 日期：2026-12-03
- 状态：待批准
- 范围：基于 qlib 的量化研究框架 —— 最小可运行闭环（方案 ①）

---

## 1. 意图与动机

TideQuant 是一个**长期演进的量化研究框架**，不是一次性策略脚本。MVP 的目标是把「研究一次策略」这件事变成一条可复现、可留痕、可扩展的流水线：

```
数据 → 特征 → 训练 → 信号 → 组合 → 回测 → 评估 → 归档
```

第一版只求这条链**跑通并留下可查的产物**，策略本身可以是 qlib 出厂默认配置。用户选择 qlib 是因为它提供了数据层、特征表达式、模型与撮合回测的现成件；选择 uv 管理是因为要长期维护，依赖必须可锁定、可复现。

**关键判断**：长期框架的价值不在策略精度，而在「实验能不能被记录、结果能不能被复现、扩展点是不是留好了」。因此 MVP 的重心是**结构与产物规范**，而不是策略调优。

## 2. 目标 / 非目标 / 反目标

### 目标
1. `uv sync` 之后，一条命令能跑完「训练 → 选股 → 回测 → 出报告」全流程。
2. 每次运行在 `runs/<run_id>/` 留下自包含产物：`summary.json`、`config.yaml` 快照、`equity.png`、`ic.png`、组合日报 CSV。
3. 配置单一来源（YAML），模型/特征/策略/回测参数全部可声明式覆盖。
4. 留出三个明确扩展位：自定义特征、mlflow 实验追踪、实验对比台。
5. 有单测保护核心纯逻辑（指标计算、配置解析），有一个 smoke 测试保护端到端链路。

### 非目标（MVP 不做）
- 实盘 / 模拟盘 / 下单 / 券商接口
- 分钟级及更高频数据（数据源本身只有日频）
- 因子挖掘、参数寻优、超参搜索、多策略组合、资金管理优化
- 特征自动生成、因子评估平台、任何 Web UI

### 反目标（做到即视为失败）
- **任何形式的未来函数 / 标签泄漏**（特征窗口与标签定义必须严格错开，评估只在样本外区间进行）
- 为了让回测曲线好看而调整数据切分、挑选区间、手工改指标
- MVP 阶段就引入重型依赖（torch、mlflow 服务端、数据库）

## 3. 约束（已在本机验证的事实）

| 事实 | 影响 |
|---|---|
| Windows，无 WSL 发行版 | 不能依赖 qlib 官方 `scripts/` 里部分 Linux 假设的流程；一切走 Python API |
| `uv 0.12.2` 可用；Python 3.12 | 锁定 `python 3.12`（3.14 过新，qlib 生态未验证） |
| 本机已有 `~/.qlib/qlib_data/cn_data`：3875 只 A 股，日频，1999-11-10 ~ 2020-09-25，含 `csi100/csi300/csi500/all` 池 | **数据零成本**，MVP 不含任何数据下载逻辑，也不依赖 GitHub 可达性（实测 `raw.githubusercontent.com` 连接被重置） |
| `pyqlib 0.9.7` 的 `import qlib` 在 Windows + Python 3.12 正常 | 可用 |
| qlib 0.9.7 **不带 torch** | 模型限定在 `LGBModel`（LightGBM）/ `LinearModel`；`qlib.contrib.model` 会打印「PyTorch models are skipped」告警，属预期 |
| mlflow 3.15.1 已装：其 filesystem backend 进入维护模式，`R.start()` 抛 `MlflowException`；但 **SQLite backend 实测可用**（`R.start(uri="sqlite:///...")` 正常落库） | qlib 的 `LGBModel.fit` 内部**无条件**调用 `R.log_metrics`，因此 mlflow 是**硬依赖**；所有 qlib 调用必须包在 `R.start(experiment_name=..., uri="sqlite:///...")` 内，否则会走 mlflow 默认 file store 而崩溃 |
| qlib 0.9.7 提供现代编程式回测 API `qlib.backtest.backtest(...)` | 不必走 `qrun` + YAML 任务图，直接 Python 编排 |

## 4. 方案对比与选定

| | A. qlib 原生 workflow (YAML + qrun) | B. 纯 Python 自研编排 | **C. 混合：qlib 内核 + 自研门面（选定）** |
|---|---|---|---|
| 编排方式 | qlib YAML 任务图 | 全自研 | 自研 CLI + 配置，qlib 负责数据/模型/回测内核 |
| 实验记录 | qlib Rec + mlflow（Windows 上需绕过 mlflow 3.x） | 自建 | `runs/` 目录为默认后端，mlflow 为可选 extra |
| 现成能力 | 全部（Alpha158、LGBModel、TopkDropout、risk_analysis） | 需自己造 | 全部继承（我们直接调 qlib API，不绕 qrun） |
| 产物规范 | mlflow artifact，散乱 | 自定义 | 自定义，`runs/<run_id>/` 自包含 |
| 长期可维护性 | 受 qrun/YAML 约束 | 最自由但成本最高 | 兼顾：Python 原生工程 + qlib 生态 |
| MVP 成本 | 低 | 高 | 中 |

**选定 C**：qlib 提供内核能力（这正是选它的理由），我们自己只加一层薄封装解决「入口、配置、产物、留痕」四个 qlib workflow 不解决的问题。

## 5. 架构

```
configs/                      声明式实验配置（YAML）
  baseline_lightgbm.yaml      MVP 基线实验
src/tidequant/
  cli.py          typer CLI：doctor / run
  config.py       pydantic 配置模型 + YAML 加载 + 合并覆盖
  runtime.py      qlib.init 封装、缓存目录、provider 解析、路径常量
  dataset.py      DataHandlerLP 装配（Alpha158 + 可插拔自定义特征）
  model.py        模型装配（LGBModel 等 qlib 模型 + 可注册自定义模型）
  strategy.py     信号 → 组合策略（TopkDropoutStrategy 封装）
  backtest.py     调用 qlib.backtest.backtest，取回组合日报与持仓
  evaluate.py     IC / ICIR / 风险指标计算（纯函数，可单测）
  report.py       产物落盘：summary.json / CSV / PNG
  runs.py         run_id 生成、runs/ 目录管理、清单
tests/
  test_config.py
  test_evaluate.py
  test_pipeline_smoke.py       端到端（slow 标记）
runs/                          运行产物（gitignore）
docs/superpowers/specs/        设计文档
```

**依赖方向**：`cli → config/runtime → dataset/model → strategy → backtest → evaluate → report → runs`，单向无环。`evaluate.py` 只依赖 pandas/numpy，不 import qlib，保证可单测。

## 6. 配置模型

`configs/baseline_lightgbm.yaml`（字段清单）：

```yaml
experiment:
  name: baseline_lightgbm        # 必填，参与 run_id
  tag: null                      # 可选，人工标记
  seed: 42

data:
  provider_uri: null             # null → ~/.qlib/qlib_data/cn_data
  region: cn
  universe: csi300               # 对应 instruments/csi300.txt
  cache_dir: .tidequant/cache    # 特征/数据集缓存

handler:
  name: alpha158                 # alpha158 | alpha158_custom
  custom_features: []            # name → 表达式列表；MVP 未实现，非空时报明确错误
  label: "Ref($close, -2)/Ref($close, -1) - 1"

segments:
  train: ["2008-01-01", "2014-12-31"]
  valid: ["2015-01-01", "2016-12-31"]
  test:  ["2017-01-01", "2020-09-25"]

model:
  class: LGBModel                # qlib.contrib.model.gbdt.LGBModel
  module_path: qlib.contrib.model.gbdt
  kwargs:
    loss: mse
    colsample_bytree: 0.8879
    learning_rate: 0.02
    subsample: 0.8789
    num_leaves: 20
    num_boost_round: 200
    early_stopping_rounds: 50

strategy:
  class: TopkDropoutStrategy
  module_path: qlib.contrib.strategy
  kwargs:
    topk: 50
    n_drop: 5
    hold_thresh: 1

backtest:
  benchmark: SH000300
  account: 1000000000
  exchange_kwargs:
    freq: day
    limit_threshold: 0.095
    deal_price: close
    open_cost: 0.0005
    close_cost: 0.0015
    min_cost: 5
```

**规则**：
- pydantic 模型逐段校验，字段缺失/类型错在启动时即报错，不留到运行时。
- `--override key.path=value` 按点分路径覆盖任意叶子值，用于快速试参，不改文件。
- 解析后的完整配置原样快照进 `runs/<run_id>/config.yaml`，保证可复现。

## 7. 流水线阶段

1. **准备**：解析配置 → 校验 → `qlib.init(provider_uri, region, expression_cache, dataset_cache)`。缓存放 `.tidequant/cache`，不入库。
2. **数据集**：构造 `DataHandlerLP`（`CSZAlpha158`），按 segments 生成 `DatasetH`。`custom_features` 非空时抛 `NotImplementedError`，提示该能力属于扩展项（见 §13），不静默忽略。
3. **训练**：按 `model.class/module_path` 实例化 qlib 模型（`init_instance_by_config`），在包含 `train`/`valid`/`test` 三段的 `DatasetH` 上 `fit`。qlib 的 `LGBModel` 在 dataset 含 `valid` 段时会用它做 **early stopping**（标准做法，不构成泄漏：test 段全程不参与任何训练决策）。**所有对外报告的指标只在 test 段计算。**
4. **预测**：在 test 段 `predict`，得到 `MultiIndex(instrument, datetime)` 的预测 Series。
5. **组合**：`TopkDropoutStrategy(signal=pred, topk=50, n_drop=5)`。
6. **回测**：调用 `qlib.backtest.backtest(start_time=segments.test[0], end_time=segments.test[1], strategy_cfg, executor_cfg, benchmark, account, exchange_kwargs)`，executor 为 `SimulatorExecutor(time_per_step="day", generate_portfolio_metrics=True)`；取回 `portfolio_dict["day"]` → `(report_normal: DataFrame, positions: DataFrame)`。回测区间落在 test 段内：qlib 生成最后一个交易步时需要「次日」价格，因此当 test 段最后一天就是数据的最后一个交易日时（本地数据为 2020-09-25），该日无法成交，回测区间回退到倒数第二个交易日。
7. **评估**：
   - 组合层：`qlib.contrib.evaluate.risk_analysis(report_normal, freq="day")` → 年化收益、信息比率、最大回撤等。
   - 信号层：逐日计算预测值与标签的 Pearson 相关系数 → IC 序列；ICIR = IC 均值 / IC 标准差；按 test 段计算。
   - 标签单独取自 handler：`handler.fetch(col_set=["LABEL0"], ...)`，不依赖 infer 段产物；IC 的样本为「当日预测值 vs 当日标签（次日收益）」的横截面相关。
8. **归档**：写 `runs/<run_id>/`（见 §8），并把本次 run 追加到 `runs/index.jsonl`。

**IC 计算必须与 label 对齐**：IC 用 test 段当日预测值与当日标签（下一日收益）逐日横截面相关，实现为纯函数 `spearman/pearson_ic(pred, label)`，放在 `evaluate.py`。

## 8. 产物规范

```
runs/<YYYYMMDD-HHMMSS>-<experiment>[-<tag>]/
  config.yaml        # 解析后的完整配置快照
  summary.json       # 机器可读结果（见下）
  equity.png         # 组合净值 vs 基准
  ic.png             # IC 序列 + 滚动均值
  report_normal.csv  # 组合日报（日期、净值、收益、回撤…）
  positions.csv      # 每日持仓明细
```

`summary.json` 结构：

```json
{
  "run_id": "20261203-131500-baseline_lightgbm",
  "experiment": "baseline_lightgbm",
  "tag": null,
  "created_at": "2026-12-03T13:15:00",
  "qlib_version": "0.9.7",
  "segments": {"train": ["2008-01-01","2014-12-31"], "test": ["2017-01-01","2020-09-25"]},
  "portfolio": {"annualized_return": 0.0, "information_ratio": 0.0, "max_drawdown": 0.0},
  "signal": {"ic_mean": 0.0, "icir": 0.0, "ic_std": 0.0, "n_days": 0},
  "config": { }
}
```

规则：`summary.json` 是唯一权威结果文件；图和 CSV 都是它的派生物，方便以后做对比台时直接读 JSON。

## 9. CLI 契约

| 命令 | 行为 |
|---|---|
| `uv run tq doctor` | 检查：Python 版本、关键依赖是否可 import、`~/.qlib/qlib_data/cn_data` 是否存在且日历/标的齐全、`qlib.init` 是否成功、mlflow 是否可用（并给出启用建议）。输出表格，异常项非零退出码。 |
| `uv run tq run <config.yaml>` | 跑完整流水线并落盘。支持 `--tag`、`--override key.path=value`（可重复）、`--dry-run`（只校验配置并打印将执行的计划，不训练）。结束打印 summary 关键指标表。 |
| `uv run tq list` | 列出 `runs/` 下各次运行（run_id、实验名、时间、关键指标）。 |

CLI 用 typer，入口点 `tq = "tidequant.cli:main"`。

## 10. 依赖与 uv 管理

- `pyproject.toml`：`name = "tidequant"`，`requires-python = ">=3.12,<3.13"`，src layout（`src/tidequant`）。
- 运行时依赖：`pyqlib==0.9.7`、`pandas`、`numpy`、`lightgbm`、`matplotlib`、`pyyaml`、`pydantic>=2`、`typer`、`loguru`、`mlflow>=2.16,<4`（**mlflow 为硬依赖**：qlib 的 `LGBModel.fit` 会调用 `R.log_metrics`；统一使用 SQLite backend，路径 `.tidequant/mlflow.db`）。
- 可选 extra：无（实验追踪已由 mlflow + SQLite 直接提供，不再单独开关）。
- 开发依赖（dependency-group `dev`）：`pytest`、`pytest-markers`、`ruff`。
- 用 `uv lock` 生成 `uv.lock` 并提交，CI/他人用 `uv sync --locked` 复现。
- `.gitignore` 追加：`.venv/`、`runs/`、`.tidequant/`、`__pycache__/`、`*.pyc`。

## 11. 测试策略

| 测试 | 内容 |
|---|---|
| `test_config.py` | YAML 解析、默认值填充、非法值报错、`--override` 覆盖路径正确 |
| `test_evaluate.py` | IC / ICIR / 风险指标为纯函数，用构造数据断言已知结果（含边界：常数序列 → IC 为 NaN 而非崩溃） |
| `test_pipeline_smoke.py` | 用 2019-01-01~2019-06-30、csi300、topk=5 跑完整流水线，断言 `summary.json` 存在且关键字段齐全。标记 `@pytest.mark.slow`，默认不随 `pytest` 运行，`-m slow` 单独跑。 |

`qlib.init` 是全局单例，测试中按顺序只初始化一次；smoke 测试放在独立文件、默认跳过以避免污染其他测试。

## 12. 已知风险与应对

| 风险 | 应对 |
|---|---|
| mlflow 3.x 使 qlib `R.start()` 崩溃（file store 维护模式） | 统一用 **SQLite backend**（`R.start(uri="sqlite:///...")`），并保证所有 qlib 模型 `fit` 都在 `R.start` 上下文内；`tq doctor` 检测 mlflow 可用性 |
| Alpha158 全市场特征计算慢（数分钟级） | 缓存目录 `.tidequant/cache`；`tq doctor` 预热提示 |
| Windows 下 qlib 部分 `scripts/` 不可用 | MVP 不依赖 `scripts/`，全部走 Python API |
| 未来函数风险 | label 与特征定义在配置中显式分离，IC/回测只在 test 段计算；代码评审清单检查此项 |
| `qlib.init` 全局单例导致测试相互干扰 | 单进程单次初始化；smoke 测试独立文件 + slow 标记 |
| qlib 版本升级破坏 API | 依赖 pin `pyqlib==0.9.7`；封装层集中在 `runtime.py`/`backtest.py`，升级只动这两处 |

## 13. 明确留给后续的扩展位（MVP 只留接口，不实现）

- **自定义特征**：`handler.custom_features` 已在配置与 `dataset.py` 中留出入口。
- **实验追踪（方案③）**：`runs/index.jsonl` 是天然的最小索引；后续可加 mlflow 后端，把 summary.json 同时写入 mlflow run。
- **实验对比台**：`tq list` 已能列出历史运行；后续 `tq compare` 直接读各次 `summary.json`。
- **因子/信号研究（方案②）**：`evaluate.py` 已是纯函数模块，分层回测、IC 衰减等作为新函数加进去即可，不动流水线。

## 14. 我的决策（未经确认的部分，评审时可推翻）

1. Python 3.12、src layout、包名 `tidequant`、CLI 名 `tq`。
2. MVP 默认不启用 mlflow，`runs/` 为准。
3. 基线模型 `LGBModel`（LightGBM），特征 `Alpha158`，股票池 `csi300`，标签为次日收益，训练/验证/测试按 2008-2014 / 2015-2016 / 2017-2020 切分。
4. 组合 `TopkDropoutStrategy` topk=50 / n_drop=5，基准 `SH000300`，初始资金 10 亿，双边成本 5bp/15bp。
5. 图表用 matplotlib，中文字体问题暂不处理（标签用英文），避免 MVP 阶段引入字体配置复杂度。

## 15. 留给实现者的事项

- 具体模块内部实现、类与方法拆分由实现者决定，只需满足 §5 的依赖方向与 §6/§8 的外部契约。
- `runtime.py` 需处理 provider_uri 的默认值解析与目录存在性检查。
- `report.py` 的图需遵循项目统一的图规范（如有）。
- 依赖锁定、提交 `.gitignore` 更新、README 使用说明。
