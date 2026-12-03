# TideQuant MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付一个 uv 管理的 `tidequant` 包，一条命令跑通「qlib 数据 → Alpha158 特征 → LightGBM 训练 → TopK 组合 → 回测 → 指标/图表 → `runs/` 归档」的最小闭环。

**Architecture:** qlib 作为内核（数据/特征/模型/回测/风险指标全部调用 qlib API），项目自身只提供一层门面：pydantic 配置模型 → `runtime` 装配 qlib 会话 → `pipeline` 串起 8 个阶段 → `report`/`runs` 落盘产物。分层单向依赖，`evaluate.py` 为纯 pandas 逻辑（不 import qlib）以便单测。

**Tech Stack:** Python 3.12、uv、pyqlib 0.9.7、LightGBM、mlflow（SQLite backend）、pandas/numpy/matplotlib、pydantic v2、typer、pytest、ruff。

**Spec:** `docs/superpowers/specs/2026-12-03-tidequant-mvp-design.md`（本计划实现该文档；两者冲突时以 spec 为准，并回改 spec）

## Global Constraints

- Python：`>=3.12,<3.13`；包名 `tidequant`；CLI 入口 `tq = "tidequant.cli:main"`；src layout（`src/tidequant/`）。
- qlib 依赖钉死 `pyqlib==0.9.7`（wheel 内无 torch，模型限定 `LGBModel` / `LinearModel`）。
- mlflow 是**硬依赖** `mlflow>=2.16,<4`，**必须用 SQLite backend**（`uri="sqlite:///<abs path>"`），禁止使用 mlflow 默认 file store（mlflow 3.x 会抛 `MlflowException`）。所有 qlib 模型 `fit` 必须在 `R.start(...)` 上下文内执行。
- 数据源：本机 `~/.qlib/qlib_data/cn_data`（3875 只 A 股，日频 1999-11-10 ~ 2020-09-25）。**项目内不得有任何下载数据或联网逻辑。**
- 基线配置固定值：`universe=csi300`、`benchmark=SH000300`、`label="Ref($close, -2)/Ref($close, -1) - 1"`、`segments.train=["2008-01-01","2014-12-31"]`、`valid=["2015-01-01","2016-12-31"]`、`test=["2017-01-01","2020-09-25"]`；`topk=50`、`n_drop=5`；`account=1e9`；`open_cost=0.0005`、`close_cost=0.0015`、`min_cost=5`、`limit_threshold=0.095`、`deal_price="close"`。
- LightGBM 参数名必须是 qlib `LGBModel` 的 `num_boost_round` / `early_stopping_rounds`（**不是** `n_estimators`）。
- 训练使用 train 段，valid 段用于 qlib 内建 early stopping；**所有对外报告指标只在 test 段计算**。
- 产物目录 `runs/<run_id>/` 必须包含 `config.yaml`、`summary.json`、`equity.png`、`ic.png`、`report_normal.csv`、`positions.csv`；`summary.json` 是唯一权威结果文件。
- 图表用 matplotlib，强制 `matplotlib.use("Agg")`；图表标签用英文。
- 代码风格：`ruff check` 与 `ruff format --check` 必须通过；所有新增代码通过 `ruff format`。
- 提交粒度：每个 Task 结束一次 commit，提交信息用中文/英文均可但需带类型前缀（`feat:`/`fix:`/`test:`/`docs:`/`chore:`）。
- 不引入 torch、数据库服务、Web 框架、前端构建链。

## Review Focus

以下五类输入/失败模式 spec 隐含要求、但没有任务显式覆盖，是最可能咬人的地方。**每条都必须在对应 Task 中有测试钉住。**

1. **配置文件字段拼错 / 缺字段** → 启动即失败并指出出错字段路径，绝不静默套用默认值（Task 2）。
2. **provider 目录不存在或缺 `calendars/day.txt`** → `run` 快速失败并提示先跑 `tq doctor`；`doctor` 明确报告哪一项缺失（Task 3）。
3. **预测与标签索引顺序不一致**（qlib 预测为 `(instrument, datetime)`，handler.fetch 为 `(datetime, instrument)`）→ IC 必须按 `(instrument, datetime)` 对齐后再逐日横截面相关，不能算出恒 0 或抛异常（Task 4）。
4. **常数预测序列 / 单只股票** → IC 无定义时返回 `NaN` 且 `summary.json` 写 `null`，不得崩溃、不得写 0 冒充结果（Task 4）。
5. **回测区间无持仓或为空**（回测期过短、universe 在该区间无标的）→ 明确报错并终止，不产出空报告冒充成功（Task 6）。

---

## File Structure

| 文件 | 职责 |
|---|---|
| `pyproject.toml` | 项目元数据、依赖、ruff/pytest 配置、CLI 入口点 |
| `.gitignore` | 追加 `.venv/`、`runs/`、`.tidequant/`、`__pycache__/`、`*.pyc`、`.pytest_cache/` |
| `configs/baseline_lightgbm.yaml` | 基线实验配置（§6 的完整默认值） |
| `src/tidequant/__init__.py` | 包元信息（`__version__`） |
| `src/tidequant/config.py` | pydantic 配置模型、YAML 加载、点分路径覆盖 |
| `src/tidequant/runtime.py` | provider 解析、缓存/产物目录、`qlib.init`、`R.start` 上下文、环境自检 |
| `src/tidequant/dataset.py` | 构造 `DataHandlerLP`（Alpha158）与 `DatasetH`（三段） |
| `src/tidequant/model.py` | 构造 qlib 模型实例 |
| `src/tidequant/strategy.py` | 构造 TopK 组合策略配置 |
| `src/tidequant/backtest.py` | 调 `qlib.backtest.backtest`，取回 `report_normal` / `positions` |
| `src/tidequant/evaluate.py` | **纯函数**：IC 序列、ICIR、信号指标、组合指标 |
| `src/tidequant/report.py` | 写 `summary.json` / CSV / PNG |
| `src/tidequant/runs.py` | run_id 生成、run 目录、`runs/index.jsonl` |
| `src/tidequant/pipeline.py` | 串起 8 个阶段，返回 `RunResult` |
| `src/tidequant/cli.py` | typer CLI：`doctor` / `run` / `list` |
| `tests/test_config.py` | 配置解析与校验 |
| `tests/test_runtime.py` | provider 解析、自检、目录 |
| `tests/test_evaluate.py` | IC/ICIR/指标纯函数 |
| `tests/test_dataset.py` | handler/dataset 装配 |
| `tests/test_backtest.py` | 组合与回测 |
| `tests/test_report.py` | 产物落盘 |
| `tests/test_runs.py` | run_id / index |
| `tests/test_pipeline.py` | 端到端 smoke（`@pytest.mark.slow`） |

---

## Task 1: 项目骨架与 uv 环境

**Files:**
- Create: `pyproject.toml`
- Create: `src/tidequant/__init__.py`
- Create: `src/tidequant/cli.py`（本任务只放最小骨架，后续任务替换）
- Create: `tests/test_package.py`
- Modify: `.gitignore`

**Interfaces:**
- Consumes: 无
- Produces: 可导入包 `tidequant`（含 `__version__`）；`tq` 控制台入口 `tidequant.cli:main`；`uv.lock` 已生成并提交。

- [ ] **Step 1: 写包骨架、入口与冒烟测试**

（脚手架任务没有「先失败」环节：测试需要包存在才能被收集。冒烟测试的作用是锁住「包可导入 + CLI 入口存在」。）

`pyproject.toml`：

```toml
[project]
name = "tidequant"
version = "0.1.0"
description = "基于 qlib 的量化研究框架"
readme = "README.md"
requires-python = ">=3.12,<3.13"
dependencies = [
    "pyqlib==0.9.7",
    "mlflow>=2.16,<4",
    "pandas",
    "numpy",
    "lightgbm",
    "matplotlib",
    "pyyaml",
    "pydantic>=2",
    "typer",
    "loguru",
]

[project.scripts]
tq = "tidequant.cli:main"

[dependency-groups]
dev = ["pytest", "pytest-timeout", "ruff"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/tidequant"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = ["slow: 端到端慢测试，默认不运行"]
addopts = "-m 'not slow'"

[tool.ruff]
line-length = 120
target-version = "py312"
src = ["src", "tests"]

[tool.ruff.lint]
select = ["E", "F", "I", "UP", "B"]
```

`src/tidequant/__init__.py`：

```python
__version__ = "0.1.0"
```

`src/tidequant/cli.py`（骨架，后续任务替换为完整实现）：

```python
import typer

app = typer.Typer(no_args_is_help=True)


@app.command()
def doctor() -> None:
    """检查运行环境与数据可用性。"""
    typer.echo("doctor: not implemented yet")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
```

`tests/test_package.py`：

```python
import tidequant


def test_version_is_exposed():
    assert isinstance(tidequant.__version__, str)
    assert tidequant.__version__


def test_cli_entrypoint_exists():
    from tidequant.cli import main

    assert callable(main)
```

- [ ] **Step 2: 建虚拟环境并装依赖**

Run:
```bash
uv python pin 3.12
uv sync
```
Expected: 依赖安装成功，生成 `uv.lock`。若报 `pyqlib==0.9.7` 在 Python 3.12 无 wheel，确认解释器版本（`uv run python -V`）：3.12 有 wheel，3.14 无。

- [ ] **Step 3: 运行冒烟测试确认通过**

Run: `uv run pytest tests/test_package.py -v`
Expected: 2 passed

- [ ] **Step 4: 验证 CLI 可执行**

Run: `uv run tq --help`
Expected: 输出 typer 帮助，含 `doctor` 子命令，退出码 0。

- [ ] **Step 5: 追加 `.gitignore`**

在 `.gitignore` 末尾追加（不存在则创建）：

```
.venv/
runs/
.tidequant/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
```

- [ ] **Step 6: 提交**

```bash
git add pyproject.toml uv.lock src/tidequant/__init__.py src/tidequant/cli.py tests/test_package.py .gitignore
git commit -m "chore: 初始化 uv 项目骨架与依赖锁定"
```

---

## Task 2: 配置模型与加载

**Files:**
- Create: `src/tidequant/config.py`
- Create: `configs/baseline_lightgbm.yaml`
- Create: `tests/test_config.py`

**Interfaces:**
- Consumes: Task 1 的包骨架
- Produces:
  - `class DataConfig(BaseModel)`: `provider_uri: str | None`, `region: str = "cn"`, `universe: str = "csi300"`, `cache_dir: str = ".tidequant/cache"`
  - `class HandlerConfig(BaseModel)`: `name: str = "alpha158"`, `custom_features: list[str] = []`, `label: str = "Ref($close, -2)/Ref($close, -1) - 1"`
  - `class ModelConfig(BaseModel)`: `class_: str = Field(alias="class")`, `module_path: str = "qlib.contrib.model.gbdt"`, `kwargs: dict = {}`
  - `class StrategyConfig(BaseModel)`: `class_: str = Field(alias="class")`, `module_path: str = "qlib.contrib.strategy"`, `kwargs: dict = {}`
  - `class BacktestConfig(BaseModel)`: `benchmark: str = "SH000300"`, `account: float = 1e9`, `exchange_kwargs: dict = {}`
  - `class SegmentConfig(BaseModel)`: `train: list[str]`, `valid: list[str]`, `test: list[str]`（每段恰好 2 个日期字符串）
  - `class ExperimentConfig(BaseModel)`: `experiment: ExperimentMeta`（`name: str` 必填、`tag: str | None`、`seed: int = 42`）、`data: DataConfig`、`handler: HandlerConfig`、`segments: SegmentConfig`、`model: ModelConfig`、`strategy: StrategyConfig`、`backtest: BacktestConfig`
  - `def load_config(path: str | Path, overrides: list[str] | None = None) -> ExperimentConfig`
  - `def apply_overrides(cfg: ExperimentConfig, overrides: list[str]) -> ExperimentConfig`（每项形如 `model.kwargs.num_boost_round=300`；值按 YAML 语义解析为 int/float/bool/str；路径不存在或赋值失败抛 `ValueError`）
  - `def config_to_dict(cfg: ExperimentConfig) -> dict`（供快照落盘；`class_` 还原为键 `class`）

- [ ] **Step 1: 写失败测试**

`tests/test_config.py`（写全下列用例）：

```python
import pytest
from pydantic import ValidationError

from tidequant.config import apply_overrides, config_to_dict, load_config


def test_load_baseline_config():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    assert cfg.experiment.name == "baseline_lightgbm"
    assert cfg.data.universe == "csi300"
    assert cfg.model.class_ == "LGBModel"
    assert cfg.strategy.kwargs["topk"] == 50
    assert cfg.segments.test == ["2017-01-01", "2020-09-25"]
    assert cfg.backtest.exchange_kwargs["open_cost"] == 0.0005


def test_missing_required_field_raises_with_field_path(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("experiment:\n  tag: x\n", encoding="utf-8")
    with pytest.raises(ValidationError) as exc:
        load_config(p)
    assert "experiment.name" in str(exc.value)


def test_unknown_field_raises(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("experiment:\n  name: x\nnonsense:\n  a: 1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(p)


def test_segment_must_have_two_dates(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text(
        "experiment:\n  name: x\nsegments:\n  train: ['2010-01-01']\n"
        "  valid: ['2015-01-01', '2016-12-31']\n"
        "  test: ['2017-01-01', '2020-09-25']\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_config(p)


def test_override_changes_nested_value():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    out = apply_overrides(cfg, ["model.kwargs.num_boost_round=300"])
    assert out.model.kwargs["num_boost_round"] == 300


def test_override_parses_int_and_bool():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    out = apply_overrides(cfg, ["strategy.kwargs.n_drop=10", "experiment.seed=7"])
    assert out.strategy.kwargs["n_drop"] == 10
    assert out.experiment.seed == 7


def test_override_unknown_path_raises():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["model.kwargs.no_such_field=1"])


def test_config_to_dict_restores_class_key():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    d = config_to_dict(cfg)
    assert d["model"]["class"] == "LGBModel"
    assert "class_" not in d["model"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_config.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.config'`

- [ ] **Step 3: 实现 `src/tidequant/config.py`**

要点（实现者自行写出完整代码）：
- 所有模型 `model_config = ConfigDict(extra="forbid", populate_by_name=True)`，保证未知字段报错（Review Focus #1）。
- `class_` 字段用 `Field(alias="class")`，`populate_by_name=True` 以便 `ModelConfig(class_=...)` 与 `ModelConfig(**{"class": ...})` 都能构造。
- `SegmentConfig` 用 `@field_validator("train", "valid", "test")` 校验每段长度为 2，且两个元素能 `datetime.strptime(s, "%Y-%m-%d")`。
- `apply_overrides` 用点分路径逐层 `getattr`/`__getitem__` 下钻；末段若是 dict 则设 key，否则 `setattr`；每一步失败抛 `ValueError(f"cannot apply override {ov!r}: ...")`。
- 值解析顺序：`true/false` → bool；`int` → int；`float` → float；否则 str。
- `config_to_dict` 用 `cfg.model_dump(by_alias=True)`，再把 `class_` 的别名保持为 `class`（因为 `by_alias=True` 会输出 `class`；需额外确认 `class_` 不以 `class_` 出现，若出现则手动替换键名）。

- [ ] **Step 4: 写 `configs/baseline_lightgbm.yaml`**

内容按 spec §6 的完整字段写入，`model.kwargs` 使用 `num_boost_round: 200` 与 `early_stopping_rounds: 50`（**不是** `n_estimators`）。

- [ ] **Step 5: 运行测试确认通过**

Run: `uv run pytest tests/test_config.py -v`
Expected: 8 passed

- [ ] **Step 6: 提交**

```bash
git add src/tidequant/config.py configs/baseline_lightgbm.yaml tests/test_config.py
git commit -m "feat: 配置模型与 YAML 加载、点分路径覆盖"
```

---

## Task 3: 运行时装配与环境自检

**Files:**
- Create: `src/tidequant/runtime.py`
- Create: `tests/test_runtime.py`

**Interfaces:**
- Consumes: Task 2 的 `ExperimentConfig`、`DataConfig`
- Produces:
  - `DEFAULT_PROVIDER_URI: Path`（`Path.home() / ".qlib" / "qlib_data" / "cn_data"`）
  - `def resolve_provider_uri(data: DataConfig) -> Path` —— `data.provider_uri` 为 None 时返回 `DEFAULT_PROVIDER_URI`；否则 `Path(data.provider_uri).expanduser().resolve()`；目录不存在或缺 `calendars/day.txt` 时抛 `FileNotFoundError`，消息含缺失的具体路径（Review Focus #2）
  - `def ensure_dirs(root: Path) -> dict[str, Path]` —— 建 `root/.tidequant/cache`、`root/.tidequant/mlruns`（mlflow sqlite 文件所在目录），返回 `{"root": root, "cache": ..., "tidequant": ...}`
  - `def init_qlib(provider_uri: Path, cache_dir: Path) -> None` —— 幂等；内部调用 `qlib.init(provider_uri=str(provider_uri), region=REG_CN, expression_cache=str(cache_dir), dataset_cache=str(cache_dir))`
  - `@contextmanager def experiment_recorder(experiment_name: str, mlflow_uri: str) -> Iterator[Recorder]` —— `R.start(experiment_name=experiment_name, uri=mlflow_uri)`；**必须用 sqlite URI**，禁止留空
  - `def check_environment(provider_uri: Path) -> list[CheckResult]` —— `CheckResult` 是 dataclass：字段 `name: str`, `ok: bool`, `detail: str`；逐项检查「python 版本」「pyqlib 可导入」「mlflow 可导入」「provider 目录」「calendars/day.txt」「instruments/csi300.txt」「universe 数量」

- [ ] **Step 1: 写失败测试**

`tests/test_runtime.py`：

```python
from pathlib import Path

import pytest

from tidequant.config import DataConfig
from tidequant.runtime import (
    DEFAULT_PROVIDER_URI,
    CheckResult,
    ensure_dirs,
    resolve_provider_uri,
)


def test_default_provider_uri_points_to_local_qlib_data():
    assert DEFAULT_PROVIDER_URI == Path.home() / ".qlib" / "qlib_data" / "cn_data"


def test_resolve_provider_uri_returns_default_when_none():
    data = DataConfig(provider_uri=None)
    assert resolve_provider_uri(data) == DEFAULT_PROVIDER_URI


def test_resolve_provider_uri_raises_with_missing_path(tmp_path):
    missing = tmp_path / "no_such_data"
    data = DataConfig(provider_uri=str(missing))
    with pytest.raises(FileNotFoundError) as exc:
        resolve_provider_uri(data)
    assert "no_such_data" in str(exc.value)


def test_resolve_provider_uri_accepts_existing_dir(tmp_path):
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars" / "day.txt").write_text("2020-01-01\n", encoding="utf-8")
    data = DataConfig(provider_uri=str(tmp_path))
    assert resolve_provider_uri(data) == tmp_path.resolve()


def test_ensure_dirs_creates_cache(tmp_path):
    dirs = ensure_dirs(tmp_path)
    assert dirs["cache"].is_dir()
    assert dirs["tidequant"].is_dir()


def test_check_environment_reports_missing_provider(tmp_path):
    from tidequant.runtime import check_environment

    results = check_environment(tmp_path / "missing")
    assert any(isinstance(r, CheckResult) and not r.ok for r in results)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_runtime.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.runtime'`

- [ ] **Step 3: 实现 `src/tidequant/runtime.py`**

要点：
- `init_qlib` 用模块级布尔 `_INITIALIZED` 防重复 `qlib.init`（qlib.init 是全局单例，重复调用会重置状态）。
- `experiment_recorder` 的 `mlflow_uri` 形如 `sqlite:///<abs path>/.tidequant/mlflow.db`（Windows 下用 `Path.as_posix()` 再拼 `sqlite:///` 前缀，避免反斜杠）。
- `check_environment` 不抛异常，只收集 `CheckResult` 列表；`provider` 相关检查即使目录缺失也要继续跑完其余项。
- qlib 导入放在函数内（`import qlib` 放在 `init_qlib` / `check_environment` 内部），避免 import 包时就要求 qlib 就绪。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_runtime.py -v`
Expected: 6 passed

- [ ] **Step 5: 手工验证 mlflow SQLite 会话可用（不是测试，是探针）**

Run: `uv run python -c "from tidequant.runtime import experiment_recorder; import pathlib; p=pathlib.Path('.tidequant/mlflow.db').resolve().as_posix(); ctx=experiment_recorder('probe', 'sqlite:///'+p); r=ctx.__enter__(); print('recorder ok'); ctx.__exit__(None,None,None)"`
Expected: 打印 `recorder ok`，且 `.tidequant/mlflow.db` 存在。**这一步失败必须先修好再继续**——它是 Task 5 训练能跑通的前提。

- [ ] **Step 6: 提交**

```bash
git add src/tidequant/runtime.py tests/test_runtime.py
git commit -m "feat: 运行时装配、provider 解析与 mlflow SQLite 会话"
```

---

## Task 4: 评估纯函数（IC / ICIR / 组合指标）

**Files:**
- Create: `src/tidequant/evaluate.py`
- Create: `tests/test_evaluate.py`

**Interfaces:**
- Consumes: 无（仅 pandas/numpy，**不得 import qlib**）
- Produces:
  - `def align_pred_label(pred: pd.Series, label: pd.Series) -> pd.DataFrame` —— 返回两列 `["pred", "label"]` 的 DataFrame，索引统一为 `MultiIndex(names=["instrument", "datetime"])`：把 `(datetime, instrument)` 形式的索引 `swaplevel` 过来，按索引内连接取交集，排序后返回（Review Focus #3）
  - `def ic_series(pred: pd.Series, label: pd.Series) -> pd.Series` —— 按 date 分组求 Pearson 相关，返回 `Series`，索引名为 `datetime`；某日样本数 < 2 或方差为 0 时该日值为 `NaN`
  - `def signal_metrics(pred: pd.Series, label: pd.Series) -> dict` —— 返回 `{"ic_mean": float|None, "ic_std": float|None, "icir": float|None, "n_days": int}`；全部 IC 为 NaN 时三个浮点项均为 `None`（Review Focus #4）
  - `def portfolio_metrics(report_normal: pd.DataFrame) -> dict` —— 内部调用 `qlib.contrib.evaluate.risk_analysis(report_normal, freq="day")`（**此函数允许 import qlib**，但 `ic_series`/`signal_metrics` 不得），返回 `{"annualized_return": float, "information_ratio": float, "max_drawdown": float}`
  - `def summarize_risk(risk: dict) -> dict` —— 从 `risk_analysis` 原始输出里挑出上表三个键

- [ ] **Step 1: 写失败测试**

`tests/test_evaluate.py`：

```python
import numpy as np
import pandas as pd

from tidequant.evaluate import align_pred_label, ic_series, signal_metrics


def _frames(n_days=20, n_inst=5, seed=0):
    rng = np.random.default_rng(seed)
    insts = [f"SH{600000 + i}" for i in range(n_inst)]
    rows = []
    for d in range(n_days):
        day = pd.Timestamp("2020-01-01") + pd.Timedelta(days=d)
        for i in insts:
            rows.append((i, day, rng.normal(), rng.normal()))
    df = pd.DataFrame(rows, columns=["instrument", "datetime", "pred", "label"])
    df = df.set_index(["instrument", "datetime"])
    return df["pred"], df["label"]


def test_align_accepts_datetime_first_index():
    pred, label = _frames()
    label_rev = label.copy()
    label_rev.index = label_rev.index.swaplevel(0, 1)
    out = align_pred_label(pred, label_rev)
    assert len(out) == len(pred)
    assert list(out.index.names) == ["instrument", "datetime"]


def test_ic_series_is_perfectly_correlated_for_linear_relation():
    pred, label = _frames()
    ic = ic_series(pred, label * 2 + 1)
    assert len(ic) == 20
    assert np.allclose(ic.dropna().values, 1.0)


def test_ic_series_constant_prediction_gives_nan():
    pred, label = _frames()
    ic = ic_series(pd.Series(1.0, index=pred.index), label)
    assert ic.isna().all()


def test_signal_metrics_none_when_no_valid_ic():
    pred, label = _frames()
    metrics = signal_metrics(pd.Series(1.0, index=pred.index), label)
    assert metrics["ic_mean"] is None
    assert metrics["icir"] is None
    assert metrics["n_days"] == 20


def test_signal_metrics_computes_icir():
    pred, label = _frames()
    metrics = signal_metrics(pred, label)
    assert metrics["n_days"] == 20
    assert -1.0 <= metrics["ic_mean"] <= 1.0
    assert metrics["icir"] is not None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.evaluate'`

- [ ] **Step 3: 实现 `src/tidequant/evaluate.py`**

要点：
- `align_pred_label` 必须先判断索引是否已是 `(instrument, datetime)`：若是则不动，否则 `swaplevel(0, 1)`；随后 `pd.concat([pred.rename("pred"), label.rename("label")], axis=1, join="inner")`。
- `ic_series` 用 `groupby(level="datetime").apply(...)` 或循环分组；对每组用 `np.corrcoef`（长度 < 2 或任一侧方差为 0 时置 NaN）。
- `signal_metrics` 用 `ic.dropna()`；为空时返回 `None` 值；`icir = ic_mean / ic_std`，`ic_std` 为 0 或 NaN 时 `icir=None`。
- `portfolio_metrics` 里 `risk_analysis(report_normal, freq="day")` 的返回是 dict，键含 `"mean"`、`"std"`、`"annualized_return"`、`"information_ratio"`、`"max_drawdown"`；用 `summarize_risk` 提取，缺失键用 `float("nan")` 兜底。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_evaluate.py -v`
Expected: 5 passed

- [ ] **Step 5: 提交**

```bash
git add src/tidequant/evaluate.py tests/test_evaluate.py
git commit -m "feat: IC/ICIR 与组合风险指标纯函数"
```

---

## Task 5: 数据集与模型装配

**Files:**
- Create: `src/tidequant/dataset.py`
- Create: `src/tidequant/model.py`
- Create: `tests/test_dataset.py`

**Interfaces:**
- Consumes: Task 2 的 `ExperimentConfig`；Task 3 的 `init_qlib`
- Produces:
  - `def build_handler(cfg: ExperimentConfig) -> DataHandlerLP` —— `Alpha158DL` 的 `config={"label": (cfg.handler.label,), "instruments": cfg.data.universe}`；`handler_kwargs = {"instruments": cfg.data.universe, "start_time": cfg.segments.train[0], "end_time": cfg.segments.test[1], "data_loader": Alpha158DL(config=...) }`；`cfg.handler.custom_features` 非空时抛 `NotImplementedError`（spec §7 第 2 步）
  - `def build_dataset(cfg: ExperimentConfig, handler: DataHandlerLP) -> DatasetH` —— `DatasetH(handler, segments={"train": (train[0], train[1]), "valid": (...), "test": (...)})`
  - `def build_model(cfg: ExperimentConfig) -> Model` —— `init_instance_by_config({"class": cfg.model.class_, "module_path": cfg.model.module_path, "kwargs": cfg.model.kwargs})`
  - `def fetch_label(handler: DataHandlerLP, cfg: ExperimentConfig) -> pd.Series` —— `handler.fetch(col_set=["LABEL0"], start_time=cfg.segments.test[0], end_time=cfg.segments.test[1])["LABEL0"]`

- [ ] **Step 1: 写失败测试**

`tests/test_dataset.py`：

```python
import pytest

from tidequant.config import load_config
from tidequant.dataset import build_dataset, build_handler
from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib


def test_build_handler_and_dataset_for_csi300(tmp_path):
    if not (DEFAULT_PROVIDER_URI / "instruments" / "csi300.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    cfg = load_config("configs/baseline_lightgbm.yaml")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")
    handler = build_handler(cfg)
    ds = build_dataset(cfg, handler)
    assert set(ds.segments) == {"train", "valid", "test"}
    assert ds.segments["test"] == ("2017-01-01", "2020-09-25")


def test_custom_features_not_implemented_raises():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.handler.custom_features = ["my_feat"]
    with pytest.raises(NotImplementedError):
        build_handler(cfg)
```

（`init_qlib` 幂等，同一进程内只需调用一次；第二个参数是特征/数据集缓存目录，这里用 `tmp_path` 避免污染工作区。）

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.dataset'`

- [ ] **Step 3: 实现 `src/tidequant/dataset.py` 与 `src/tidequant/model.py`**

要点：
- `Alpha158DL` 的 config 里 `label` 用单元素元组：`{"label": (cfg.handler.label,), "instruments": cfg.data.universe}`。
- `DataHandlerLP` 的 `start_time`/`end_time` 覆盖 train 起点到 test 终点。
- `build_model` 用 `qlib.utils.init_instance_by_config`；若实例化失败（类名/参数错）让异常冒泡，不要吞掉。
- `fetch_label` 用 handler 的 `fetch(col_set=["LABEL0"], ...)`。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: 2 passed（若本机无 cn_data，第二个用例仍需 passed，第一个 skip）

- [ ] **Step 5: 提交**

```bash
git add src/tidequant/dataset.py src/tidequant/model.py tests/test_dataset.py
git commit -m "feat: Alpha158 数据集与 qlib 模型装配"
```

---

## Task 6: 组合策略与回测

**Files:**
- Create: `src/tidequant/strategy.py`
- Create: `src/tidequant/backtest.py`
- Create: `tests/test_backtest.py`

**Interfaces:**
- Consumes: Task 5 的 `build_handler`/`build_dataset`/`build_model`；Task 2 的 `ExperimentConfig`
- Produces:
  - `def build_strategy_config(cfg: ExperimentConfig, pred: pd.Series) -> dict` —— `{"class": cfg.strategy.class_, "module_path": cfg.strategy.module_path, "kwargs": {**cfg.strategy.kwargs, "signal": pred}}`
  - `class BacktestResult(BaseModel)` —— 字段 `report_normal: pd.DataFrame`, `positions: pd.DataFrame`
  - `def run_backtest(cfg: ExperimentConfig, pred: pd.Series) -> BacktestResult` —— 调 `qlib.backtest.backtest(start_time=cfg.segments.test[0], end_time=cfg.segments.test[1], strategy=build_strategy_config(cfg, pred), executor={"class": "SimulatorExecutor", "module_path": "qlib.backtest.executor", "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True}}, benchmark=cfg.backtest.benchmark, account=cfg.backtest.account, exchange_kwargs=cfg.backtest.exchange_kwargs)`；从返回值 `portfolio_dict["day"]` 取 `(report_normal, positions)`；若 `report_normal` 为空或无持仓行，抛 `RuntimeError`（Review Focus #5）

- [ ] **Step 1: 写失败测试**

`tests/test_backtest.py`：

```python
import numpy as np
import pandas as pd
import pytest

from tidequant.backtest import build_strategy_config, run_backtest
from tidequant.config import load_config


def _fake_pred(dates, insts):
    rows = [(i, d, float(rng)) for d in dates for i, rng in zip(insts, np.random.default_rng(1).random(len(insts)))]
    s = pd.Series(
        [r[2] for r in rows],
        index=pd.MultiIndex.from_tuples([(r[0], r[1]) for r in rows], names=["instrument", "datetime"]),
    )
    return s


def test_strategy_config_contains_signal():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    pred = _fake_pred([pd.Timestamp("2020-01-02")], ["SH600000", "SH600004"])
    out = build_strategy_config(cfg, pred)
    assert out["class"] == "TopkDropoutStrategy"
    assert out["kwargs"]["topk"] == 50
    assert out["kwargs"]["signal"] is pred


def test_run_backtest_raises_on_empty_result(monkeypatch):
    import tidequant.backtest as bt

    cfg = load_config("configs/baseline_lightgbm.yaml")
    pred = _fake_pred([pd.Timestamp("2020-01-02")], ["SH600000"])
    monkeypatch.setattr(bt, "_qlib_backtest", lambda **kwargs: ({}, {}))
    with pytest.raises(RuntimeError):
        bt.run_backtest(cfg, pred)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_backtest.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.backtest'`

- [ ] **Step 3: 实现 `src/tidequant/strategy.py` 与 `src/tidequant/backtest.py`**

要点：
- `backtest.py` 里把 qlib 的调用包一层模块级函数 `_qlib_backtest(**kwargs)`（内部 `from qlib.backtest import backtest`），便于测试 monkeypatch。
- `run_backtest` 对返回值做防御：`portfolio_dict` 为空、或 `"day"` 键缺失、或 `report_normal` 为空 DataFrame → 抛 `RuntimeError("backtest produced no result ...")`。
- 导入 `qlib.backtest` 放在函数内，避免 import 期触发 qlib 全局初始化。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_backtest.py -v`
Expected: 2 passed

- [ ] **Step 5: 真实回测探针（确认 API 调用形态正确）**

Run: `uv run python -c "..."` —— 在 `2019-01-01 ~ 2019-03-31`、`csi300`、`topk=10` 的小配置下，用 qlib 现成 `Alpha158` handler + `LGBModel` 造一段随机预测，调用 `run_backtest` 并打印 `report_normal.shape`。Expected: 非空 DataFrame 且能取到 `return`、`account` 等列。**若报错，按错误信息修正 API 调用形态后重跑**，不要跳过。

- [ ] **Step 6: 提交**

```bash
git add src/tidequant/strategy.py src/tidequant/backtest.py tests/test_backtest.py
git commit -m "feat: TopK 组合策略与 qlib 回测执行"
```

---

## Task 7: 产物落盘（summary / CSV / PNG）

**Files:**
- Create: `src/tidequant/runs.py`
- Create: `src/tidequant/report.py`
- Create: `tests/test_runs.py`
- Create: `tests/test_report.py`

**Interfaces:**
- Consumes: Task 2 的 `ExperimentConfig`；Task 4 的指标字典
- Produces:
  - `def new_run_id(experiment: str, tag: str | None, now: datetime | None = None) -> str` —— 格式 `YYYYMMDD-HHMMSS-<experiment>`，带 tag 时追加 `-<tag>`；experiment 中的非 `[A-Za-z0-9_-]` 字符替换为 `_`
  - `def run_root(root: Path | None = None) -> Path` —— 默认 `<repo>/runs`
  - `def run_dir(run_id: str, root: Path | None = None) -> Path`
  - `def append_index(summary: dict, root: Path | None = None) -> None` —— 追加一行 JSON 到 `runs/index.jsonl`
  - `def list_runs(root: Path | None = None) -> list[dict]` —— 读 `runs/index.jsonl`，按时间倒序
  - `def build_summary(cfg: ExperimentConfig, run_id: str, portfolio: dict, signal: dict, extra: dict | None = None) -> dict` —— 结构见 spec §8 `summary.json`
  - `def write_run_artifacts(run_dir_path: Path, summary: dict, cfg: ExperimentConfig, report_normal: pd.DataFrame, positions: pd.DataFrame, ic: pd.Series) -> None` —— 写 `config.yaml`（`yaml.safe_dump(config_to_dict(cfg))`）、`summary.json`（`ensure_ascii=False, indent=2`）、`report_normal.csv`、`positions.csv`、`equity.png`、`ic.png`

- [ ] **Step 1: 写失败测试**

`tests/test_runs.py`：

```python
from datetime import datetime

from tidequant.runs import append_index, list_runs, new_run_id, run_dir


def test_new_run_id_format():
    rid = new_run_id("baseline_lightgbm", None, datetime(2026, 12, 3, 13, 15, 0))
    assert rid == "20261203-131500-baseline_lightgbm"


def test_new_run_id_with_tag():
    rid = new_run_id("exp", "t1", datetime(2026, 12, 3, 13, 15, 0))
    assert rid == "20261203-131500-exp-t1"


def test_new_run_id_sanitizes_experiment():
    rid = new_run_id("my exp/v1", None, datetime(2026, 12, 3, 13, 15, 0))
    assert "/" not in rid and " " not in rid


def test_append_and_list_runs(tmp_path):
    append_index({"run_id": "a", "experiment": "x"}, tmp_path)
    append_index({"run_id": "b", "experiment": "y"}, tmp_path)
    rows = list_runs(tmp_path)
    assert {r["run_id"] for r in rows} == {"a", "b"}


def test_run_dir_is_under_root(tmp_path):
    assert run_dir("rid", tmp_path) == tmp_path / "rid"
```

`tests/test_report.py`：

```python
import json

import numpy as np
import pandas as pd

from tidequant.config import load_config
from tidequant.report import build_summary, write_run_artifacts


def _report():
    idx = pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"])
    return pd.DataFrame(
        {"account": [1e9, 1.01e9, 1.02e9], "return": [0.0, 0.01, 0.0099], "value": [1e9, 1.01e9, 1.02e9]},
        index=idx,
    )


def test_build_summary_has_required_keys():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    s = build_summary(
        cfg,
        "rid",
        {"annualized_return": 0.1, "information_ratio": 0.5, "max_drawdown": -0.2},
        {"ic_mean": 0.03, "ic_std": 0.1, "icir": 0.3, "n_days": 100},
    )
    for key in ["run_id", "experiment", "created_at", "qlib_version", "segments", "portfolio", "signal", "config"]:
        assert key in s


def test_write_run_artifacts_creates_all_files(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    summary = build_summary(cfg, "rid", {}, {})
    ic = pd.Series([0.01, -0.02, 0.03], index=pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-06"]))
    write_run_artifacts(tmp_path, summary, cfg, _report(), pd.DataFrame({"stock": ["SH600000"]}), ic)
    for name in ["config.yaml", "summary.json", "report_normal.csv", "positions.csv", "equity.png", "ic.png"]:
        assert (tmp_path / name).exists(), name
    data = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert data["run_id"] == "rid"
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_runs.py tests/test_report.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.runs'`

- [ ] **Step 3: 实现 `src/tidequant/runs.py` 与 `src/tidequant/report.py`**

要点：
- `report.py` 顶部必须 `import matplotlib; matplotlib.use("Agg")` 再 `from matplotlib import pyplot as plt`。
- `equity.png`：`report_normal` 的 `account`（或 `value`）列累计成净值，与 benchmark 列对比；横轴为日期，纵轴为净值，标题 `Equity Curve`，图例 `Strategy` / `Benchmark`；标签全英文。
- `ic.png`：IC 序列折线 + 20 日滚动均值线；标题 `Information Coefficient`；滚动窗口不足时滚动均值为 NaN。
- `config.yaml` 用 `yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False)`。
- `summary.json` 用 `json.dumps(summary, ensure_ascii=False, indent=2, default=str)`；`None` 值保留为 `null`（不得转成 0）。
- `create_at` 用 `datetime.now().isoformat(timespec="seconds")`。
- `qlib_version` 用 `importlib.metadata.version("pyqlib")`。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_runs.py tests/test_report.py -v`
Expected: 7 passed

- [ ] **Step 5: 提交**

```bash
git add src/tidequant/runs.py src/tidequant/report.py tests/test_runs.py tests/test_report.py
git commit -m "feat: run 归档、summary.json 与图表产物"
```

---

## Task 8: 流水线编排

**Files:**
- Create: `src/tidequant/pipeline.py`
- Create: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: Task 3 `init_qlib`/`experiment_recorder`/`ensure_dirs`/`resolve_provider_uri`；Task 5 `build_handler`/`build_dataset`/`build_model`/`fetch_label`；Task 6 `run_backtest`；Task 4 `signal_metrics`/`portfolio_metrics`；Task 7 `build_summary`/`write_run_artifacts`/`new_run_id`/`run_dir`/`append_index`
- Produces:
  - `class RunResult(BaseModel)` —— 字段 `run_id: str`, `run_dir: Path`, `summary: dict`
  - `def run_experiment(cfg: ExperimentConfig, root: Path | None = None) -> RunResult` —— 依次执行：解析 provider → 建目录 → `init_qlib` → 在 `experiment_recorder` 上下文中构造 handler/dataset/model → `model.fit(dataset)` → `pred = model.predict(dataset, segment="test")` → `fetch_label` → `signal_metrics(pred, label)` → `run_backtest(cfg, pred)` → `portfolio_metrics(report_normal)` → `build_summary` → `write_run_artifacts` → `append_index` → 返回 `RunResult`
  - `def run_pipeline_dry(cfg: ExperimentConfig) -> dict` —— 只做配置校验与 provider 检查，返回将要执行的计划：`{"stages": ["init", "dataset", "train", "predict", "evaluate", "backtest", "report"], "train": (start, end), "valid": (start, end), "test": (start, end), "backtest": (start, end)}`（供 `tq run --dry-run` 用）

- [ ] **Step 1: 写失败测试**

`tests/test_pipeline.py`：

```python
import pytest

from tidequant.config import load_config
from tidequant.pipeline import run_pipeline_dry


def test_dry_run_reports_stages():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    plan = run_pipeline_dry(cfg)
    assert "train" in plan and "backtest" in plan


def test_dry_run_fails_when_provider_missing(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.data.provider_uri = str(tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        run_pipeline_dry(cfg)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.pipeline'`

- [ ] **Step 3: 实现 `src/tidequant/pipeline.py`**

要点：
- `model.fit` **必须在** `experiment_recorder` 上下文内调用（qlib 的 `LGBModel.fit` 会走 `R.log_metrics`，没有 active recorder 会退化成 mlflow 默认 file store 而崩溃）。
- `model.predict(dataset, segment="test")` —— qlib 默认就用 `test` 段，显式传参更清楚。
- 训练与回测的日期区间都取自 `cfg.segments`：`fit` 用 train（valid 供 qlib early stopping），`predict`/`run_backtest` 用 test。
- `run_experiment` 结束后在 `RunResult` 里带上 `run_dir`。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_pipeline.py -v`
Expected: 2 passed

- [ ] **Step 5: 端到端探针（小配置真跑一次）**

Run:
```bash
uv run python -c "
from tidequant.config import load_config
from tidequant.pipeline import run_experiment
cfg = load_config('configs/baseline_lightgbm.yaml')
cfg.segments.train = ['2018-01-01', '2018-12-31']
cfg.segments.valid = ['2019-01-01', '2019-06-30']
cfg.segments.test  = ['2019-07-01', '2019-12-31']
cfg.strategy.kwargs['topk'] = 10
res = run_experiment(cfg)
print(res.run_id, res.summary['portfolio'], res.summary['signal'])
"
```
Expected: 打印 run_id 与非空指标字典；`runs/<run_id>/` 下六个产物文件齐全。**若失败，按报错定位修复后重跑**，不得跳过。

- [ ] **Step 6: 提交**

```bash
git add src/tidequant/pipeline.py tests/test_pipeline.py
git commit -m "feat: 训练到归档的端到端流水线编排"
```

---

## Task 9: CLI

**Files:**
- Modify: `src/tidequant/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: Task 2 `load_config`；Task 3 `check_environment`/`resolve_provider_uri`；Task 7 `list_runs`；Task 8 `run_experiment`/`run_pipeline_dry`
- Produces: `tq` 命令
  - `tq doctor` —— 打印自检表格（name / ok / detail），存在失败项时退出码 1
  - `tq run <config>` —— 参数 `--tag TEXT`、`--override TEXT`（可重复）、`--dry-run`；跑完打印 run_id 与 portfolio/signal 指标
  - `tq list` —— 打印历史 run 表格（run_id、experiment、created_at、annualized_return、ic_mean）

- [ ] **Step 1: 写失败测试**

`tests/test_cli.py`：

```python
from typer.testing import CliRunner

from tidequant.cli import app

runner = CliRunner()


def test_doctor_command_runs():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code in (0, 1)
    assert "provider" in result.stdout.lower()


def test_list_command_runs():
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0


def test_run_dry_run_flag():
    result = runner.invoke(app, ["run", "configs/baseline_lightgbm.yaml", "--dry-run"])
    assert result.exit_code == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL —— `run`/`list` 子命令不存在（typer 报 "No such command"）

- [ ] **Step 3: 实现 `src/tidequant/cli.py`**

要点：
- 用 `typer.Typer(no_args_is_help=True)`，三个 `@app.command()`：`doctor`、`run`、`list`。
- `run` 的 `config` 参数用 `typer.Argument(..., exists=True)`。
- `--override` 用 `list[str] = typer.Option(None, "--override")` 支持重复传入。
- `doctor` 用 `typer.table` 输出；失败项以退出码 1 结束（`raise typer.Exit(1)`）。
- `run` 成功后用 `typer.echo` 打印 run_id 与指标。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_cli.py -v`
Expected: 3 passed

- [ ] **Step 5: 手工验证**

Run: `uv run tq doctor`
Expected: 打印表格；本机数据齐全时 provider 相关项全为 ok。

Run: `uv run tq list`
Expected: 打印已有 run 表格（Task 8 探针产生的 run 会出现）。

- [ ] **Step 6: 提交**

```bash
git add src/tidequant/cli.py tests/test_cli.py
git commit -m "feat: tq CLI 的 doctor/run/list 子命令"
```

---

## Task 10: 端到端 smoke、README 与收尾

**Files:**
- Create: `tests/test_smoke.py`
- Modify: `README.md`
- Modify: `pyproject.toml`（补 `[tool.ruff.lint.per-file-ignores]` 如需要）

**Interfaces:**
- Consumes: Task 8 `run_experiment`；Task 9 CLI
- Produces: `tests/test_smoke.py::test_end_to_end_small_window`（`@pytest.mark.slow`）

- [ ] **Step 1: 写 smoke 测试**

`tests/test_smoke.py`：

```python
import pytest

from tidequant.config import load_config
from tidequant.pipeline import run_experiment


@pytest.mark.slow
def test_end_to_end_small_window(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.segments.train = ["2018-01-01", "2018-12-31"]
    cfg.segments.valid = ["2019-01-01", "2019-06-30"]
    cfg.segments.test = ["2019-07-01", "2019-12-31"]
    cfg.strategy.kwargs["topk"] = 10
    cfg.model.kwargs["num_boost_round"] = 20
    res = run_experiment(cfg, root=tmp_path)
    assert res.summary["portfolio"]
    assert (res.run_dir / "summary.json").exists()
    assert (res.run_dir / "equity.png").exists()
```

- [ ] **Step 2: 运行 smoke 测试**

Run: `uv run pytest tests/test_smoke.py -m slow -v`
Expected: 1 passed

- [ ] **Step 3: 跑全量测试 + lint**

Run:
```bash
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
```
Expected: 全部测试通过（slow 默认被 `-m 'not slow'` 排除）；ruff 无输出即通过。若 ruff 报格式问题，跑 `uv run ruff format .` 后重跑。

- [ ] **Step 4: 写 README 使用说明**

`README.md` 内容：
- 项目一句话定位（基于 qlib 的量化研究框架）。
- 环境要求：Python 3.12、uv、本机 `~/.qlib/qlib_data/cn_data` 数据。
- 安装：`uv sync`。
- 快速开始：`uv run tq doctor` → `uv run tq run configs/baseline_lightgbm.yaml` → `uv run tq list`。
- 产物说明：`runs/<run_id>/` 六个文件各是什么。
- 目录结构简表。
- 指向 spec 与 plan 文档路径。

- [ ] **Step 5: 提交**

```bash
git add README.md tests/test_smoke.py pyproject.toml
git commit -m "docs: README 与端到端 smoke 测试"
```

- [ ] **Step 6: 全量基线实验（真实数据、完整区间）**

Run: `uv run tq run configs/baseline_lightgbm.yaml --tag baseline`
Expected: 成功产出 `runs/<run_id>/` 六个文件；CLI 打印非空指标。**记录实际年化/IR/ICIR 与 run_id，附在最终汇报里。**

- [ ] **Step 7: 提交基线产物索引（不含 runs 目录本身）**

`runs/` 已在 `.gitignore` 中，因此只提交代码与文档；确认 `git status` 干净：

```bash
git status --short
git log --oneline -12
```

---

## 完成标准

- `uv sync && uv run pytest` 全绿；`uv run ruff check .` 与 `uv run ruff format --check .` 无输出。
- `uv run tq doctor` 报告本机数据与依赖全部 ok。
- `uv run tq run configs/baseline_lightgbm.yaml` 产出完整 `runs/<run_id>/`（六件套），`summary.json` 含非空 portfolio 与 signal 指标。
- `uv run tq list` 能列出历史运行。
- spec 中 §6 配置模型、§7 流水线 8 阶段、§8 产物规范、§9 CLI 契约四项逐条对应到已提交的代码。
- 未实现项（自定义特征、mlflow 实验对比台、分层回测/IC 衰减、实盘）**未**被悄悄实现；`handler.custom_features` 非空时明确报错。
