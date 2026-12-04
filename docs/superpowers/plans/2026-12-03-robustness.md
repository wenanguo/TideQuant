# TideQuant 稳健性检验 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付 `tq robust`：多窗口 walk-forward + 多 seed 的样本外稳健性检验，产出含最差情况与胜率的统计与 HTML 报告。

**Architecture:** 新增 `robustness.py`（窗口生成为纯函数、汇总统计为纯函数、执行编排），复用 `pipeline.train_and_evaluate`（训练一次 → test 段评估 → 返回指标，不落盘产物），页面渲染走 `html_report.py`。

**Tech Stack:** Python 3.12、pandas、matplotlib、typer、pytest（无新增依赖）。

**Spec:** `docs/superpowers/specs/2026-12-03-robustness-design.md`

## Global Constraints

- 零新增依赖；不得引入前端图表库。
- **各窗口的 test 段必须互不重叠**，否则统计失真（生成时校验）。
- 每个窗口内部仍是 train→valid→test 三段；**跨窗口不做任何参数选择**。
- seed 只作用 LightGBM（`model.kwargs.seed`）。
- 稳健性产物写在 `runs/robust/<id>/`，**不得写入 `runs/index.jsonl`**。
- 页面与 CLI 输出必须写明「样本外分布，最差情况才是预期」。
- `tq robust` 执行前必须打印训练次数与预计耗时。
- 每个 Task 结束一次 commit；测试先写先失败。

---

## Task 1: 配置模型与窗口生成

**Files:**
- Modify: `src/tidequant/config.py`
- Create: `src/tidequant/robustness.py`
- Create: `tests/test_robustness.py`
- Modify: `tests/test_config.py`

**Interfaces:**
- `config.WalkForwardConfig(BaseModel)`: `start: str`, `train_years: int = 5`, `valid_years: int = 1`, `test_years: int = 1`, `step_years: int = 1`, `end: str | None = None`
- `config.RobustConfig(BaseModel)`: `seeds: list[int] = []`, `windows: list[dict] = []`, `walk_forward: WalkForwardConfig | None = None`
- `config.ExperimentConfig.robust: RobustConfig = RobustConfig()`
- `robustness.generate_windows(wf: WalkForwardConfig) -> list[dict]` —— 返回 `[{"train": [s,e], "valid": [s,e], "test": [s,e]}]`；test 段互不重叠；越界不生成
- `robustness.resolve_windows(cfg: ExperimentConfig) -> list[dict]` —— 显式 `windows` 优先，否则用 `walk_forward` 生成；两者都没有 → `ValueError`

- [ ] **Step 1: 写失败测试**

`tests/test_robustness.py`：

```python
import pytest

from tidequant.config import WalkForwardConfig
from tidequant.robustness import generate_windows, resolve_windows


def test_generate_windows_walks_forward():
    wf = WalkForwardConfig(
        start="2008-01-01", train_years=5, valid_years=1, test_years=1, step_years=1, end="2013-12-31"
    )
    windows = generate_windows(wf)
    assert windows[0]["train"] == ["2008-01-01", "2012-12-31"]
    assert windows[0]["test"] == ["2013-01-01", "2013-12-31"]
    assert len(windows) == 1


def test_generate_windows_multiple_and_non_overlapping():
    wf = WalkForwardConfig(
        start="2008-01-01", train_years=3, valid_years=1, test_years=1, step_years=1, end="2012-12-31"
    )
    windows = generate_windows(wf)
    assert len(windows) > 1
    tests = [w["test"] for w in windows]
    for earlier, later in zip(tests, tests[1:], strict=False):
        assert earlier[1] < later[0]


def test_generate_windows_stops_at_end():
    wf = WalkForwardConfig(
        start="2008-01-01", train_years=3, valid_years=1, test_years=1, step_years=1, end="2012-12-31"
    )
    for w in generate_windows(wf):
        assert w["test"][1] <= "2012-12-31"


def test_resolve_windows_prefers_explicit_list(tmp_path):
    from tidequant.config import load_config

    p = tmp_path / "r.yaml"
    p.write_text(
        "experiment:\n  name: x\nrobust:\n  windows:\n"
        "    - train: ['2010-01-01', '2014-12-31']\n"
        "      valid: ['2015-01-01', '2015-12-31']\n"
        "      test: ['2016-01-01', '2016-12-31']\n",
        encoding="utf-8",
    )
    cfg = load_config(p)
    windows = resolve_windows(cfg)
    assert len(windows) == 1
    assert windows[0]["test"] == ["2016-01-01", "2016-12-31"]


def test_resolve_windows_requires_config():
    from tidequant.config import ExperimentConfig

    cfg = ExperimentConfig(experiment={"name": "x"})
    with pytest.raises(ValueError):
        resolve_windows(cfg)
```

`tests/test_config.py` 追加：

```python
def test_robust_config_defaults(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("experiment:\n  name: x\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.robust.seeds == []
    assert cfg.robust.windows == []
    assert cfg.robust.walk_forward is None
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_robustness.py tests/test_config.py -v`
Expected: FAIL —— `No module named 'tidequant.robustness'`

- [ ] **Step 3: 实现**

- `config.py`：新增 `WalkForwardConfig`、`RobustConfig`，`ExperimentConfig` 加 `robust: RobustConfig = Field(default_factory=RobustConfig)`。
- `robustness.py`：

```python
def generate_windows(wf) -> list[dict]:
    """按 walk-forward 规则生成窗口；test 段互不重叠，越界不生成。"""
```

用 `pandas.Timestamp` + `DateOffset(years=n)` 推算；每个窗口 train/valid/test 各为 `[起始日, 结束日]`（结束日 = 起始日 + years - 1 天，用 `DateOffset(years=n) - Timedelta(days=1)` 推算，保证首尾边界与测试期望一致）。推进游标：`next_start = test_start + DateOffset(years=step_years)`；当 test 结束日 > `end` 时停止。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_robustness.py tests/test_config.py -v`
Expected: 全部通过

- [ ] **Step 5: 提交**

```bash
git add src tests
git commit -m "feat: 稳健性检验配置模型与 walk-forward 窗口生成"
```

---

## Task 2: 执行与汇总统计

**Files:**
- Modify: `src/tidequant/pipeline.py`
- Modify: `src/tidequant/robustness.py`
- Modify: `tests/test_robustness.py`

**Interfaces:**
- `pipeline.train_and_evaluate(cfg: ExperimentConfig) -> dict` —— 训练一次并在 `cfg.segments.test` 上评估，返回 `{"portfolio": {...}, "signal": {...}}`；不落盘任何产物
- `robustness.aggregate_metrics(rows: list[dict]) -> dict` —— 每行含 `portfolio` / `signal`；对每个指标输出 `{"mean","std","min","max","median"}`；另给出 `win_rate_annualized`（年化>0 的比例）与 `win_rate_ir`（IR>0 的比例）
- `robustness.run_robustness(cfg: ExperimentConfig, root: Path | None = None) -> RobustResult`
  - `RobustResult` dataclass：`robust_id: str`, `rows: list[dict]`, `summary: dict`, `robust_dir: Path`
  - 步骤：解析窗口 → 打印/记录训练次数 → 逐（窗口, seed）执行 `train_and_evaluate` → 汇总 → 落盘 `runs/robust/<id>/{summary.json,results.csv,robust.html}`

- [ ] **Step 1: 写失败测试**

`tests/test_robustness.py` 追加：

```python
def test_aggregate_metrics_computes_stats():
    from tidequant.robustness import aggregate_metrics

    rows = [
        {"portfolio": {"annualized_return": 0.10, "information_ratio": 0.8}, "signal": {"ic_mean": 0.02}},
        {"portfolio": {"annualized_return": 0.20, "information_ratio": 1.2}, "signal": {"ic_mean": 0.04}},
        {"portfolio": {"annualized_return": -0.05, "information_ratio": -0.2}, "signal": {"ic_mean": 0.01}},
    ]
    stats = aggregate_metrics(rows)
    assert stats["annualized_return"]["mean"] == pytest.approx((0.10 + 0.20 - 0.05) / 3)
    assert stats["annualized_return"]["min"] == pytest.approx(-0.05)
    assert stats["annualized_return"]["max"] == pytest.approx(0.20)
    assert stats["annualized_return"]["median"] == pytest.approx(0.10)
    assert stats["win_rate_annualized"] == pytest.approx(2 / 3)


def test_aggregate_metrics_empty_rows():
    from tidequant.robustness import aggregate_metrics

    stats = aggregate_metrics([])
    assert stats == {} or "annualized_return" not in stats
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_robustness.py -v`
Expected: FAIL —— `ImportError: cannot import name 'aggregate_metrics'`

- [ ] **Step 3: 实现**

- `pipeline.train_and_evaluate(cfg)`：
  1. `resolve_provider_uri` → `ensure_dirs` → `init_qlib`
  2. `handler = build_handler(cfg)`；`dataset = build_dataset(cfg, handler)`；`model = build_model(cfg)`
  3. `model.fit(dataset)`；`pred = model.predict(dataset, segment="test")`；`label = fetch_label(cfg, "test")`
  4. `run_backtest(cfg, pred, "test")` → `portfolio_metrics` / `signal_metrics`
  5. 返回 `{"portfolio": ..., "signal": ...}`
  训练必须在 `experiment_recorder` 上下文内。
- `robustness.aggregate_metrics(rows)`：对 `portfolio` 与 `signal` 合并后的所有数值指标算 mean/std(ddof=1)/min/max/median；`win_rate_annualized` = 年化>0 的比例；`win_rate_ir` = IR>0 的比例。
- `robustness.run_robustness(cfg, root)`：
  - `windows = resolve_windows(cfg)`；`seeds = cfg.robust.seeds or [cfg.experiment.seed]`
  - 训练次数 = `len(windows) * len(seeds)`；开始前用 `print`/回调打印计划（CLI 负责展示）
  - 每个（窗口, seed）：复制 cfg → 设 `segments`（train/valid/test）与 `experiment.seed` → `train_and_evaluate` → 记录 `{"window_index", "train", "valid", "test", "seed", "portfolio", "signal"}`
  - 汇总 → 落盘 `runs/robust/<robust_id>/`

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_robustness.py -v`
Expected: 全部通过

- [ ] **Step 5: 提交**

```bash
git add src tests
git commit -m "feat: 稳健性检验执行与汇总统计"
```

---

## Task 3: 报告页与 CLI

**Files:**
- Modify: `src/tidequant/html_report.py`
- Modify: `src/tidequant/cli.py`
- Modify: `tests/test_html_report.py`
- Modify: `tests/test_cli.py`

**Interfaces:**
- `html_report.render_robust_report(summary: dict, charts: dict[str, str] | None = None) -> str` —— 必须包含「最差情况才是预期」的提示、各窗口区间、汇总卡（mean/std/min/max + 胜率）、明细表
- `html_report.write_robust_report(robust_dir: Path, summary: dict, charts: dict[str, str] | None = None) -> Path`
- `cli.robust_command(config, seeds)` —— `tq robust [config] [--seeds 42,7]`；执行前打印训练次数与预计耗时

- [ ] **Step 1: 写失败测试**

`tests/test_html_report.py` 追加：

```python
def test_render_robust_report_contains_warning_and_windows():
    from tidequant.html_report import render_robust_report

    summary = {
        "robust_id": "r1",
        "experiment": "exp",
        "created_at": "2026-01-01",
        "seeds": [42],
        "trainings": 2,
        "windows": [
            {
                "index": 0,
                "train": ["2008-01-01", "2012-12-31"],
                "valid": ["2013-01-01", "2013-12-31"],
                "test": ["2014-01-01", "2014-12-31"],
            },
            {
                "index": 1,
                "train": ["2009-01-01", "2013-12-31"],
                "valid": ["2014-01-01", "2014-12-31"],
                "test": ["2015-01-01", "2015-12-31"],
            },
        ],
        "rows": [
            {"window_index": 0, "seed": 42, "portfolio": {"annualized_return": 0.1}, "signal": {"ic_mean": 0.02}},
            {"window_index": 1, "seed": 42, "portfolio": {"annualized_return": -0.05}, "signal": {"ic_mean": 0.01}},
        ],
        "stats": {"annualized_return": {"mean": 0.025, "std": 0.1, "min": -0.05, "max": 0.1, "median": 0.025}},
        "win_rate_annualized": 0.5,
        "win_rate_ir": 0.5,
    }
    html = render_robust_report(summary)
    assert "最差" in html or "worst" in html.lower()  # 必须提示最差情况
    assert "2014-01-01" in html  # 各窗口区间
    assert "0.5" in html
```

`tests/test_cli.py` 追加：

```python
def test_robust_command_help_exists():
    result = runner.invoke(app, ["robust", "--help"])
    assert result.exit_code == 0
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_html_report.py tests/test_cli.py -v`
Expected: FAIL —— `render_robust_report` 不存在 / `robust` 命令不存在

- [ ] **Step 3: 实现**

- `html_report.render_robust_report(summary, charts=None)`：
  - 顶部醒目提示条：「这是样本外分布，**最差情况**才是预期；参数在检验前已定死」
  - 汇总卡：年化 / IR / 回撤 / IC 的 mean、std、min、max + 胜率
  - 图表：`charts` 提供的 base64 PNG（按窗口的年化柱状图、多 seed 箱线图）
  - 明细表：每个（窗口, seed）一行，含窗口区间与全部指标
- `cli.py`：

```python
@app.command(name="robust")
def robust_command(
    config: Path = typer.Argument(Path("configs/baseline_lightgbm.yaml"), exists=True, readable=True),
    seeds: Optional[str] = typer.Option(None, "--seeds", help="覆盖 robust.seeds，逗号分隔"),
) -> None:
    """多窗口 + 多 seed 的样本外稳健性检验。"""
```

  - 执行前打印：窗口数、seed 数、训练次数、预计耗时（每次训练按 180 秒估算）
  - `--seeds` 覆盖配置里的 `robust.seeds`

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_html_report.py tests/test_cli.py -v`
Expected: 全部通过

- [ ] **Step 5: 提交**

```bash
git add src tests
git commit -m "feat: 稳健性检验报告页与 tq robust 命令"
```

---

## Task 4: 真实跑一次、文档与 PR

**Files:**
- Modify: `configs/baseline_lightgbm.yaml`（加 `robust` 配置示例）
- Modify: `README.md`
- Modify: `docs/superpowers/specs/2026-12-03-robustness-design.md`（状态）

- [ ] **Step 1: 配置示例**

```yaml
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

- [ ] **Step 2: 真实跑一次（小规模）**

用 2 个窗口、1 个 seed 跑通链路（改 `walk_forward.end` 临时收窄），确认 `runs/robust/<id>/` 三个产物齐全且行数正确。

- [ ] **Step 3: 浏览器检查**

本地 HTTP 服务 + 浏览器打开 `robust.html`，确认提示条、汇总卡、柱状图、明细表正常。

- [ ] **Step 4: 全量测试 + lint**

```bash
uv run pytest -q
uv run pytest -q -m slow
uv run ruff check .
uv run ruff format --check .
```

- [ ] **Step 5: 文档与 PR**

README 增加「稳健性检验」小节（用法、耗时估算、防泄漏纪律、最差情况才是预期）。

```bash
git add -A
git commit -m "docs: README 补充稳健性检验用法"
git push -u origin feature/robustness
gh pr create --base main --head feature/robustness --title "feat: tq robust 多窗口/多 seed 样本外稳健性检验" --body-file <body>
```

---

## 完成标准

- `tq robust` 能按 walk-forward 规则生成窗口、逐（窗口, seed）训练评估、产出统计与 HTML 报告。
- 各窗口 test 段互不重叠；页面明确写「最差情况才是预期」。
- 产物在 `runs/robust/<id>/`，不进 `index.jsonl`。
- 执行前打印训练次数与预计耗时。
- 零新增依赖；全量 + slow 测试 + ruff 全绿。
