# TideQuant 对比台与参数扫描 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付 `tq compare`（多 run 横向对比台）与 `tq sweep`（策略参数敏感性扫描），零新增依赖。

**Architecture:** 先把「跑哪个区间」参数化（`fetch_label` / `backtest_time_range` / `run_backtest`），再在其上建两个能力：`sweep.py` 训练一次、复用同一份预测值跑多组组合参数；`compare.py` 读取多个 run 的产物、按共同区间对齐重算指标。页面渲染仍走 `html_report.py`（标准库 + matplotlib，产出 base64 内嵌的 PNG）。

**Tech Stack:** Python 3.12、pandas、matplotlib、typer、pytest（无新增依赖）。

**Spec:** `docs/superpowers/specs/2026-12-03-compare-and-sweep-design.md`

## Global Constraints

- 零新增依赖；不得引入前端图表库（曲线一律 matplotlib 画 PNG 后 base64 内嵌）。
- 现有行为不得改变：`fetch_label(cfg)` / `run_backtest(cfg, pred)` / `backtest_time_range(cfg)` 的默认区间仍是 `test`。
- **扫描默认只在 valid 段**；`--include-test` 必须显式开启，且页面/输出都要标注区间与警告。
- 共同区间为空时报错并列出各 run 原始区间，不静默产出空图。
- sweep 网格上限 64 组，超出直接报错。
- 所有 HTML 插值经 `html.escape`；缺失文件降级不崩。
- 每个 Task 结束一次 commit；测试先写先失败。

---

## Task 1: 区间参数化 + sweep 配置模型

**Files:**
- Modify: `src/tidequant/dataset.py`、`src/tidequant/backtest.py`、`src/tidequant/config.py`
- Modify: `tests/test_backtest.py`、`tests/test_dataset.py`、`tests/test_config.py`

**Interfaces:**
- `dataset.fetch_label(cfg: ExperimentConfig, segment: str = "test") -> pd.Series`
- `backtest.backtest_time_range(cfg: ExperimentConfig, segment: str = "test") -> tuple[str, str]`
- `backtest.run_backtest(cfg: ExperimentConfig, pred: pd.Series, segment: str = "test") -> BacktestResult`
- `config.SweepConfig(BaseModel)`: `params: dict[str, list[Any]] = {}`, `select_by: str = "information_ratio"`, `segment: str = "valid"`
- `config.ExperimentConfig.sweep: SweepConfig = SweepConfig()`

- [ ] **Step 1: 写失败测试**

`tests/test_config.py` 追加：

```python
def test_sweep_config_defaults_and_parsing(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    assert cfg.sweep.params == {}
    assert cfg.sweep.select_by == "information_ratio"
    assert cfg.sweep.segment == "valid"

    p = tmp_path / "sweep.yaml"
    p.write_text(
        "experiment:\n  name: x\nsweep:\n  params:\n    strategy.kwargs.topk: [20, 50]\n",
        encoding="utf-8",
    )
    cfg2 = load_config(p)
    assert cfg2.sweep.params == {"strategy.kwargs.topk": [20, 50]}
```

`tests/test_backtest.py` 追加：

```python
def test_backtest_time_range_supports_valid_segment(tmp_path):
    from tidequant.backtest import backtest_time_range
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    start, end = backtest_time_range(cfg, "valid")
    assert start == "2015-01-01"
    assert end < "2016-12-31"
```

`tests/test_dataset.py` 追加：

```python
def test_fetch_label_supports_valid_segment(tmp_path):
    from tidequant.dataset import fetch_label
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    label = fetch_label(cfg, "valid")
    assert not label.empty
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_config.py tests/test_backtest.py tests/test_dataset.py -v`
Expected: FAIL —— `ExperimentConfig` 没有 `sweep` 字段 / `backtest_time_range` 不接受第二个参数

- [ ] **Step 3: 实现**

- `config.py`：新增 `SweepConfig`，`ExperimentConfig` 加 `sweep: SweepConfig = Field(default_factory=SweepConfig)`。
- `dataset.py`：`fetch_label(cfg, segment="test")` —— 用 `getattr(cfg.segments, segment)` 取区间；segment 非法时抛 `ValueError`。
- `backtest.py`：`backtest_time_range(cfg, segment="test")` 与 `run_backtest(cfg, pred, segment="test")` 透传 segment；沿用 test 段「末日回退一个交易日」规则，其他段直接取该段末日（其次日必在数据内）。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_config.py tests/test_backtest.py tests/test_dataset.py -v`
Expected: 全部通过

- [ ] **Step 5: 提交**

```bash
git add src tests
git commit -m "feat: 回测区间参数化，新增 sweep 配置模型"
```

---

## Task 2: `tq sweep` 扫描器

**Files:**
- Create: `src/tidequant/sweep.py`
- Modify: `src/tidequant/html_report.py`（新增扫描页渲染）
- Modify: `src/tidequant/cli.py`（新增 `tq sweep`）
- Create: `tests/test_sweep.py`
- Modify: `tests/test_html_report.py`

**Interfaces:**
- `sweep.expand_grid(params: dict[str, list[Any]]) -> list[dict[str, Any]]` —— 笛卡尔积展开；总组数 > 64 抛 `ValueError`
- `sweep.sort_results(results: list[dict], select_by: str) -> list[dict]` —— 按指标排序；`max_drawdown` 按绝对值升序，其余降序；缺失指标排最后
- `sweep.run_sweep(cfg: ExperimentConfig, root: Path | None = None, include_test: bool = False) -> SweepResult`
  - `SweepResult` dataclass：`sweep_id: str`, `results: list[dict]`, `best: dict`, `sweep_dir: Path`
  - 步骤：解析网格 → 训练一次（handler/dataset/model）→ 对 `cfg.sweep.segment` 段预测一次 → 每组参数回测 + 指标 → 可选再跑 test 段 → 排序 → 落盘 `runs/sweeps/<sweep_id>/{summary.json,results.csv,sweep.html}`
- `html_report.render_sweep_report(summary: dict, curves: dict[str, str] | None = None) -> str` —— 扫描页；必须显示扫描区间与「是否包含 test 段」，`include_test` 时带警告条
- `html_report.write_sweep_report(sweep_dir: Path, summary: dict, curves: dict[str, str] | None = None) -> Path`
- `cli.sweep_command(config, include_test)` —— `tq sweep [--include-test] [--config PATH]`

- [ ] **Step 1: 写失败测试**

`tests/test_sweep.py`：

```python
import pytest

from tidequant.sweep import expand_grid, sort_results


def test_expand_grid_cartesian_product():
    grid = expand_grid({"strategy.kwargs.topk": [20, 50], "strategy.kwargs.n_drop": [1, 5]})
    assert len(grid) == 4
    assert {"strategy.kwargs.topk": 20, "strategy.kwargs.n_drop": 1} in grid
    assert {"strategy.kwargs.topk": 50, "strategy.kwargs.n_drop": 5} in grid


def test_expand_grid_rejects_empty_param():
    with pytest.raises(ValueError):
        expand_grid({"strategy.kwargs.topk": []})


def test_expand_grid_rejects_too_many_combinations():
    with pytest.raises(ValueError):
        expand_grid({f"p{i}": list(range(9)) for i in range(9)})  # 9^9 > 64


def test_sort_results_by_information_ratio_desc():
    results = [
        {"params": {"a": 1}, "portfolio": {"information_ratio": 0.5}},
        {"params": {"a": 2}, "portfolio": {"information_ratio": 1.5}},
    ]
    ordered = sort_results(results, "information_ratio")
    assert ordered[0]["params"]["a"] == 2


def test_sort_results_drawdown_smaller_is_better():
    results = [
        {"params": {"a": 1}, "portfolio": {"max_drawdown": -0.30}},
        {"params": {"a": 2}, "portfolio": {"max_drawdown": -0.10}},
    ]
    ordered = sort_results(results, "max_drawdown")
    assert ordered[0]["params"]["a"] == 2


def test_sort_results_missing_metric_goes_last():
    results = [
        {"params": {"a": 1}, "portfolio": {}},
        {"params": {"a": 2}, "portfolio": {"information_ratio": 0.1}},
    ]
    ordered = sort_results(results, "information_ratio")
    assert ordered[-1]["params"]["a"] == 1
```

`tests/test_html_report.py` 追加：

```python
def test_render_sweep_report_shows_segment_and_test_warning():
    from tidequant.html_report import render_sweep_report

    summary = {
        "sweep_id": "s1",
        "experiment": "exp",
        "segment": "valid",
        "include_test": True,
        "select_by": "information_ratio",
        "grid": {"strategy.kwargs.topk": [20, 50]},
        "results": [
            {"params": {"strategy.kwargs.topk": 20}, "portfolio": {"information_ratio": 0.4}},
            {"params": {"strategy.kwargs.topk": 50}, "portfolio": {"information_ratio": 0.9}},
        ],
    }
    html = render_sweep_report(summary)
    assert "valid" in html
    assert "test" in html  # 警告必须提到 test 段
    assert "0.9" in html
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_sweep.py tests/test_html_report.py -v`
Expected: FAIL —— `No module named 'tidequant.sweep'`

- [ ] **Step 3: 实现 `src/tidequant/sweep.py`**

要点：
- `expand_grid`：`itertools.product`；任一候选列表为空 → `ValueError`；组合数 > 64 → `ValueError`（消息含上限与实际组数）。
- `sort_results`：以 `portfolio` 段的 `select_by` 为准；`max_drawdown` 用 `abs` 升序；缺失/非数值的排最后；稳定排序。
- `run_sweep`：
  1. `grid = expand_grid(cfg.sweep.params)`；空网格 → `ValueError`
  2. `handler = build_handler(cfg)`；`dataset = build_dataset(cfg, handler)`；`model = build_model(cfg)`；`model.fit(dataset)`
  3. 对每个段（`cfg.sweep.segment`，若 `include_test` 再加 `"test"`）：`pred = model.predict(dataset, segment=seg)`；`label = fetch_label(cfg, seg)`
  4. 每组参数：`cfg2 = apply_overrides(cfg, [f"{k}={v}" for k, v in combo.items()])` → `run_backtest(cfg2, pred, segment=seg)` → `portfolio_metrics(...)` → `signal_metrics(pred, label)`
  5. 结果条目：`{"params": combo, "segment": seg, "portfolio": {...}, "signal": {...}}`
  6. 排序（主段结果在前；include_test 的结果标注 segment）
  7. 落盘：`runs/sweeps/<sweep_id>/summary.json`、`results.csv`（列：segment + 各参数列 + 各指标列）、`sweep.html`
- 训练与回测必须在 `experiment_recorder` 上下文内（qlib `fit` 会调 `R.log_metrics`）。

- [ ] **Step 4: 实现扫描页渲染 + CLI**

- `html_report.render_sweep_report(summary, curves=None)`：头部显示实验名、sweep_id、**扫描区间**、`include_test` 警告条（红底）；排序表（参数列 + 指标列，最优值高亮）；`curves` 提供的每组净值曲线以图内嵌。
- `html_report.write_sweep_report(sweep_dir, summary, curves=None)`。
- `cli.py`：

```python
@app.command(name="sweep")
def sweep_command(
    config: Path = typer.Argument(Path("configs/baseline_lightgbm.yaml"), exists=True, readable=True),
    include_test: bool = typer.Option(False, "--include-test", help="额外在 test 段扫描（结果不可作为样本外结论）"),
) -> None:
    """在 valid 段扫描策略参数。"""
```

- [ ] **Step 5: 运行测试确认通过**

Run: `uv run pytest tests/test_sweep.py tests/test_html_report.py -v`
Expected: 全部通过

- [ ] **Step 6: 提交**

```bash
git add src tests
git commit -m "feat: tq sweep 参数扫描器与扫描页"
```

---

## Task 3: `tq compare` 对比台

**Files:**
- Create: `src/tidequant/compare.py`
- Modify: `src/tidequant/html_report.py`（对比页渲染）
- Modify: `src/tidequant/cli.py`（新增 `tq compare`）
- Create: `tests/test_compare.py`

**Interfaces:**
- `compare.load_run_payloads(run_ids: list[str], root: Path | None = None) -> list[dict]` —— 读每个 run 的 `summary.json` + `report_normal.csv`；缺失的文件在该条目里标记 `errors`
- `compare.common_window(payloads: list[dict]) -> tuple[pd.Timestamp, pd.Timestamp]` —— 日期交集；为空抛 `ValueError`（消息含各 run 原始区间）
- `compare.align_frames(payloads, start, end) -> dict[str, pd.DataFrame]` —— 各 run 在共同区间内的组合日报
- `compare.recompute_metrics(frames: dict[str, pd.DataFrame]) -> dict[str, dict]` —— 用 `evaluate.portfolio_metrics` 重算
- `compare.parameter_differences(payloads: list[dict]) -> list[dict]` —— 深比较 config，只返回有差异的键：`{"key": ..., "values": {run_id: value}}`
- `compare.build_compare(run_ids, root=None) -> dict` —— 组装对比页所需数据
- `html_report.render_compare(data: dict, curves: dict[str, str] | None = None) -> str`
- `html_report.write_compare(root: Path | None = None, run_ids: list[str] | None = None) -> Path` —— 写 `runs/compare.html`
- `cli.compare_command(runs: str | None)` —— `tq compare [--runs id1,id2]`

- [ ] **Step 1: 写失败测试**

`tests/test_compare.py`：

```python
import json

import pandas as pd
import pytest

from tidequant.compare import (
    build_compare,
    common_window,
    parameter_differences,
    recompute_metrics,
)


def _make_run(tmp_path, run_id, dates, config=None, account=None):
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "experiment": "exp",
        "created_at": "2026-01-01",
        "portfolio": {"annualized_return": 0.1},
        "signal": {"ic_mean": 0.02},
        "config": config or {"strategy": {"kwargs": {"topk": 50}}},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    values = account or [1e9 * (1 + 0.01 * i) for i in range(len(dates))]
    pd.DataFrame(
        {
            "account": values,
            "return": [0.01] * len(dates),
            "turnover": [0.2] * len(dates),
            "bench": [0.005] * len(dates),
        },
        index=pd.to_datetime(dates),
    ).to_csv(run_dir / "report_normal.csv", encoding="utf-8")
    return run_dir


def test_common_window_is_intersection(tmp_path):
    d1 = ["2020-01-02", "2020-01-03", "2020-01-06"]
    d2 = ["2020-01-03", "2020-01-06", "2020-01-07"]
    _make_run(tmp_path, "r1", d1)
    _make_run(tmp_path, "r2", d2)
    data = build_compare(["r1", "r2"], root=tmp_path)
    start, end = data["window"]
    assert str(start.date()) == "2020-01-03"
    assert str(end.date()) == "2020-01-06"


def test_common_window_raises_when_disjoint(tmp_path):
    _make_run(tmp_path, "r1", ["2020-01-02"])
    _make_run(tmp_path, "r2", ["2021-01-04"])
    with pytest.raises(ValueError):
        build_compare(["r1", "r2"], root=tmp_path)


def test_parameter_differences_only_lists_changed_keys(tmp_path):
    _make_run(tmp_path, "r1", ["2020-01-02"], config={"a": 1, "b": 2})
    _make_run(tmp_path, "r2", ["2020-01-02"], config={"a": 1, "b": 3})
    diffs = parameter_differences(
        [
            {"run_id": "r1", "config": {"a": 1, "b": 2}},
            {"run_id": "r2", "config": {"a": 1, "b": 3}},
        ]
    )
    keys = [d["key"] for d in diffs]
    assert "b" in keys
    assert "a" not in keys


def test_recompute_metrics_returns_per_run(tmp_path):
    from tidequant.compare import align_frames

    _make_run(tmp_path, "r1", ["2020-01-02", "2020-01-03"])
    payload = [
        {
            "run_id": "r1",
            "frame": pd.read_csv(tmp_path / "runs" / "r1" / "report_normal.csv", index_col=0, parse_dates=True),
        }
    ]
    frames = align_frames(payload, pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"))
    metrics = recompute_metrics(frames)
    assert "r1" in metrics
    assert "annualized_return" in metrics["r1"]
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_compare.py -v`
Expected: FAIL —— `No module named 'tidequant.compare'`

- [ ] **Step 3: 实现 `src/tidequant/compare.py`**

要点：
- `load_run_payloads`：逐个读 `runs/<run_id>/summary.json` 与 `report_normal.csv`；缺文件 → 该 payload 记 `errors` 并跳过。
- `common_window`：所有 frame 的索引交集的 min/max；为空 → `ValueError`，消息列出各 run 的原始起止。
- `align_frames`：按共同区间切片。
- `recompute_metrics`：对每个 frame 调 `evaluate.portfolio_metrics`。
- `parameter_differences`：递归深比较两份以上的 config 字典，收集值不同的路径。
- `build_compare`：组装 `{"window": (start, end), "runs": [...], "metrics": {...}, "differences": [...], "warnings": [...]}`。

- [ ] **Step 4: 实现对比页渲染 + CLI**

- `html_report.render_compare(data, curves=None)`：标题 + 对比区间说明 + 曲线叠加图 + 指标表（最优高亮）+ 参数差异表 + 缺失数据警告。
- 曲线：matplotlib 画多 run 归一化净值（各 run 在共同区间内 `account/account[0]`），图例用 run_id，PNG 转 base64 内嵌。
- `html_report.write_compare(root, run_ids)` → `runs/compare.html`。
- `cli.py`：`tq compare [--runs id1,id2]`（默认全部 run）。

- [ ] **Step 5: 运行测试确认通过**

Run: `uv run pytest tests/test_compare.py -v`
Expected: 全部通过

- [ ] **Step 6: 提交**

```bash
git add src tests
git commit -m "feat: tq compare 对比台"
```

---

## Task 4: 端到端验证、文档与 PR

**Files:**
- Modify: `README.md`、`configs/baseline_lightgbm.yaml`（加 `sweep` 配置示例）
- Modify: `docs/superpowers/specs/2026-12-03-compare-and-sweep-design.md`（状态）

- [ ] **Step 1: 真实跑一次 sweep**

```bash
uv run tq sweep --config configs/baseline_lightgbm.yaml
```
（先在 YAML 里放小网格：`strategy.kwargs.topk: [20, 50]`、`strategy.kwargs.n_drop: [5]`，并把 sweep 段设为 valid）

Expected: 生成 `runs/sweeps/<id>/{summary.json,results.csv,sweep.html}`；CLI 输出标注扫描区间为 valid。

- [ ] **Step 2: 真实跑一次 compare**

```bash
uv run tq compare
```
Expected: 生成 `runs/compare.html`，含曲线叠加、指标表、参数差异表。

- [ ] **Step 3: 浏览器检查两页**

用本地 HTTP 服务 + 浏览器打开 `runs/sweeps/<id>/sweep.html` 与 `runs/compare.html`，确认：表格有数据、图正常显示、扫描页有区间标注与警告条、对比页有共同区间说明。

- [ ] **Step 4: 全量测试 + lint**

```bash
uv run pytest -q
uv run pytest -q -m slow
uv run ruff check .
uv run ruff format --check .
```

- [ ] **Step 5: 文档与提交**

README 增加 `tq sweep` / `tq compare` 用法与「扫描区间纪律」的说明；YAML 增加 `sweep` 段示例。

```bash
git add -A
git commit -m "docs: README 补充 sweep/compare 用法与防泄漏说明"
git push -u origin feature/compare-and-sweep
gh pr create --base main --head feature/compare-and-sweep --title "feat: tq sweep 参数扫描与 tq compare 对比台" --body-file <body>
```

---

## 完成标准

- `uv run tq sweep` 可跑：训练一次、扫描多组策略参数、产出 CSV/JSON/HTML，页面明确标注扫描区间。
- `uv run tq compare` 可跑：共同区间对齐、指标重算、参数差异表、曲线叠加图。
- 零新增依赖；默认行为不变（不传 `--include-test` 时绝不碰 test 段）。
- 全量 + slow 测试 + ruff 全绿。
