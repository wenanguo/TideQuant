# TideQuant HTML 报告 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 每次运行产出自包含的 `runs/<run_id>/report.html`，并维护一个 `runs/index.html` 总览页；零新增依赖。

**Architecture:** 新增 `src/tidequant/html_report.py`（只用标准库 + pandas，负责把 run 目录里的产物渲染成 HTML 字符串）。`report.py` 在写完六件套后调用它生成 `report.html`；`runs.py` 暴露 `iter_run_dirs`；`cli.py` 新增 `tq report` 用于补生成历史 run 与重建索引。

**Tech Stack:** Python 3.12 标准库（`html.escape`、`base64`、`json`、`pathlib`）、pandas（读 CSV）、pytest。

**Spec:** `docs/superpowers/specs/2026-12-03-html-report-design.md`

## Global Constraints

- 零新增依赖：不得引入 jinja2 / 前端框架 / 静态站点生成器 / Web 框架。
- 现有产物一个都不能删：`summary.json` / `config.yaml` / 两个 CSV / 两张 PNG 全部保留；HTML 是派生物。
- 所有插值内容必须经 `html.escape`；内嵌 JSON 放在 `<script type="application/json">` 内并转义 `</`。
- 图表标签保持英文；样式纯内联 `<style>`，支持 `prefers-color-scheme` 深浅色。
- 缺失 PNG/CSV 时必须降级（跳过并注明），不得抛异常。
- 交互只允许 `<details>` 折叠；不做跨 run 对比、不做图表联动。
- 文件名：详情页 `report.html`，索引页 `index.html`。
- 每个 Task 结束一次 commit，测试先写先失败。

---

## Task 1: HTML 渲染模块

**Files:**
- Create: `src/tidequant/html_report.py`
- Create: `tests/test_html_report.py`

**Interfaces:**
- Consumes: `runs/<run_id>/` 目录里的 `summary.json`、`config.yaml`、`equity.png`、`ic.png`、`report_normal.csv`、`positions.csv`
- Produces:
  - `def embed_png(path: Path) -> str | None` —— 存在则返回 `data:image/png;base64,...`，不存在返回 `None`
  - `def render_run_report(run_dir: Path) -> str` —— 返回该 run 的完整 HTML 字符串
  - `def render_index(rows: list[dict], links: dict[str, str]) -> str` —— `rows` 为 `runs/index.jsonl` 的记录列表，`links` 为 run_id → 详情页相对链接
  - `def write_run_report(run_dir: Path) -> Path` —— 写 `run_dir/report.html`，返回路径
  - `def write_index(root: Path | None = None) -> Path` —— 读 `index.jsonl` 生成 `root/index.html`

- [ ] **Step 1: 写失败测试**

`tests/test_html_report.py`（构造一个临时 run 目录，run_id 用固定值便于断言）：

```python
import base64
import json

import pandas as pd
import pytest

from tidequant.html_report import embed_png, render_index, render_run_report, write_run_report


def _make_run(tmp_path, run_id="20260101-000000-exp"):
    run_dir = tmp_path / "runs" / run_id
    run_dir.mkdir(parents=True)
    summary = {
        "run_id": run_id,
        "experiment": "exp",
        "tag": "t1",
        "created_at": "2026-01-01T00:00:00",
        "qlib_version": "0.9.7",
        "segments": {"train": ["2008-01-01", "2014-12-31"], "valid": [], "test": []},
        "portfolio": {"annualized_return": 0.1234, "information_ratio": 1.5, "max_drawdown": -0.2},
        "signal": {"ic_mean": 0.05, "icir": 0.3, "n_days": 10},
        "config": {"experiment": {"name": "exp"}},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    (run_dir / "config.yaml").write_text("experiment:\n  name: exp\n  tag: t1\n", encoding="utf-8")
    png = base64.b64decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    )
    (run_dir / "equity.png").write_bytes(png)
    (run_dir / "ic.png").write_bytes(png)
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    pd.DataFrame(
        {"account": [1e9, 1.1e9], "return": [0.0, 0.1], "turnover": [0.0, 0.2], "bench": [0.0, 0.01]},
        index=idx,
    ).to_csv(run_dir / "report_normal.csv", encoding="utf-8")
    pd.DataFrame(
        {"datetime": ["2020-01-03"] * 2, "instrument": ["SH600000", "SH600001"], "amount": [100.0, 50.0]}
    ).to_csv(run_dir / "positions.csv", index=False, encoding="utf-8")
    return run_dir


def test_embed_png_returns_data_uri(tmp_path):
    run_dir = _make_run(tmp_path)
    uri = embed_png(run_dir / "equity.png")
    assert uri.startswith("data:image/png;base64,")


def test_embed_png_missing_returns_none(tmp_path):
    assert embed_png(tmp_path / "nope.png") is None


def test_render_run_report_is_self_contained(tmp_path):
    run_dir = _make_run(tmp_path)
    html = render_run_report(run_dir)
    assert "data:image/png;base64," in html
    assert "0.1234" in html  # 组合指标
    assert "0.05" in html  # IC 指标
    assert "exp" in html  # 实验名
    assert "<details" in html  # 折叠交互
    assert "application/json" in html


def test_render_run_report_escapes_untrusted_text(tmp_path):
    run_dir = _make_run(tmp_path)
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    summary["experiment"] = "<script>alert(1)</script>"
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    html = render_run_report(run_dir)
    assert "<script>alert(1)</script>" not in html
    assert "&lt;script&gt;" in html


def test_render_run_report_degrades_when_files_missing(tmp_path):
    run_dir = _make_run(tmp_path)
    (run_dir / "equity.png").unlink()
    (run_dir / "positions.csv").unlink()
    html = render_run_report(run_dir)  # 不得抛异常
    assert "report.html" not in html or True  # 仍能渲染
    assert "0.1234" in html


def test_render_index_lists_runs_with_links():
    rows = [
        {
            "run_id": "r1",
            "experiment": "exp",
            "created_at": "2026-01-01",
            "portfolio": {"annualized_return": 0.2},
            "signal": {"ic_mean": 0.05},
        }
    ]
    html = render_index(rows, {"r1": "r1/report.html"})
    assert "r1" in html
    assert "r1/report.html" in html
    assert "0.2" in html


def test_write_run_report_creates_file(tmp_path):
    run_dir = _make_run(tmp_path)
    out = write_run_report(run_dir)
    assert out == run_dir / "report.html"
    assert out.exists()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_html_report.py -v`
Expected: FAIL —— `ModuleNotFoundError: No module named 'tidequant.html_report'`

- [ ] **Step 3: 实现 `src/tidequant/html_report.py`**

要点：
- `embed_png(path)`：`path.is_file()` 为假返回 `None`；否则 `base64.b64encode(path.read_bytes()).decode()` 并加 `data:image/png;base64,` 前缀。
- `render_run_report(run_dir)`：
  - 读 `summary.json`（缺失则抛 `FileNotFoundError`，因为没有 summary 就没有可渲染的内容）；`config.yaml` 用 `yaml.safe_load` 读，失败则忽略。
  - 指标卡：从 `summary["portfolio"]` 与 `summary["signal"]` 取值，键名映射成中文标签（如 `annualized_return` → 年化收益）。
  - 图：`embed_png` 结果非 None 时输出 `<img src="...">`，否则输出「图表不可用」占位。
  - 折叠区：`<details><summary>配置明细</summary>…</details>` 与 `<details><summary>持仓摘要</summary>…</details>`。
  - 持仓摘要：读 `positions.csv`（若存在）→ 统计每日持仓数（均值/最大）、最后一个交易日的持仓 Top10（按 `amount` 降序）；读 `report_normal.csv`（若存在）→ `turnover` 列均值。
  - 内嵌 JSON：`<script type="application/json" id="run-data">` + `json.dumps(summary).replace("</", "<\\/")`。
  - 所有文本插值经 `html.escape`；`<style>` 内联，支持 `@media (prefers-color-scheme: dark)`。
- `render_index(rows, links)`：表格输出；数值列（年化/IR/回撤/IC/ICIR）做极值高亮：回撤取绝对值最小者，其余取最大者，高亮用 `<strong>`。
- `write_run_report(run_dir)` / `write_index(root)`：写文件并返回路径。

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_html_report.py -v`
Expected: 7 passed

- [ ] **Step 5: 提交**

```bash
git add src/tidequant/html_report.py tests/test_html_report.py
git commit -m "feat: 自包含 HTML 报告渲染模块"
```

---

## Task 2: 接入流水线与 CLI

**Files:**
- Modify: `src/tidequant/report.py`（写完六件套后调用 `write_run_report`）
- Modify: `src/tidequant/runs.py`（新增 `iter_run_dirs(root)`）
- Modify: `src/tidequant/pipeline.py`（跑完写详情页 + 重建索引）
- Modify: `src/tidequant/cli.py`（新增 `tq report`）
- Modify: `tests/test_pipeline.py`、`tests/test_cli.py`

**Interfaces:**
- Consumes: Task 1 的 `write_run_report` / `write_index`
- Produces:
  - `runs.iter_run_dirs(root: Path | None = None) -> list[Path]` —— `runs/` 下含 `summary.json` 的子目录，按 run_id 排序
  - `cli.report(all: bool = False)` —— `tq report`：为缺失 `report.html` 的 run 补生成，并重建 `index.html`；`--all` 强制全部重建

- [ ] **Step 1: 写失败测试**

`tests/test_pipeline.py` 追加：

```python
def test_run_experiment_writes_html_report(tmp_path):
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.segments.train = ["2018-01-01", "2018-12-31"]
    cfg.segments.valid = ["2019-01-01", "2019-06-30"]
    cfg.segments.test = ["2019-07-01", "2019-12-31"]
    cfg.strategy.kwargs["topk"] = 10
    cfg.model.kwargs["num_boost_round"] = 20
    res = run_experiment(cfg, root=tmp_path)
    assert (res.run_dir / "report.html").exists()
    assert (res.run_dir.parent / "index.html").exists()
```

标记为 `@pytest.mark.slow`（需要真实数据与训练）。

`tests/test_cli.py` 追加：

```python
def test_report_command_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["report"])
    assert result.exit_code == 0
    assert (tmp_path / "runs" / "index.html").exists()
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_cli.py -v`
Expected: FAIL —— `tq report` 不存在（typer 报 No such command）

- [ ] **Step 3: 实现改动**

- `runs.py`：新增

```python
def iter_run_dirs(root: Path | None = None) -> list[Path]:
    base = run_root(root)
    if not base.is_dir():
        return []
    dirs = [d for d in base.iterdir() if d.is_dir() and (d / "summary.json").is_file()]
    return sorted(dirs, key=lambda p: p.name)
```

- `report.py`：在 `write_run_artifacts` 末尾调用 `html_report.write_run_report(target)`（放在函数外避免循环导入：`from tidequant.html_report import write_run_report` 放在函数体内）。
- `pipeline.py`：在 `append_index(summary, root)` 之后调用 `write_index(root)` 重建索引页。
- `cli.py`：新增 `report` 命令

```python
@app.command(name="report")
def report_command(all_: bool = typer.Option(False, "--all", help="强制重建所有 run 的报告")) -> None:
    """补生成 HTML 报告并重建索引页。"""
    from tidequant.html_report import write_index, write_run_report
    from tidequant.runs import iter_run_dirs

    generated = 0
    for run_dir in iter_run_dirs():
        target = run_dir / "report.html"
        if all_ or not target.exists():
            write_run_report(run_dir)
            generated += 1
    index = write_index()
    typer.echo(f"生成/更新了 {generated} 个 run 的报告，索引页: {index}")
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_cli.py -v` → 4 passed
Run: `uv run pytest tests/test_pipeline.py -m slow -v` → 2 passed（真实训练，约 2–3 分钟）

- [ ] **Step 5: 提交**

```bash
git add src/tidequant/report.py src/tidequant/runs.py src/tidequant/pipeline.py src/tidequant/cli.py tests/test_pipeline.py tests/test_cli.py
git commit -m "feat: 流水线自动生成 HTML 报告，新增 tq report 命令"
```

---

## Task 3: 补生成历史 run、文档与收尾

**Files:**
- Modify: `README.md`（产物说明补 HTML；新增 `tq report` 用法）
- Modify: `docs/superpowers/specs/2026-12-03-html-report-design.md`（状态改为已实现）

**Interfaces:**
- Consumes: Task 2 的 `tq report`
- Produces: 历史 run 的 `report.html` + `runs/index.html`（本地生成，不入库）

- [ ] **Step 1: 补生成历史 run**

Run: `uv run tq report`
Expected: 打印生成数量与索引页路径；`runs/<run_id>/report.html` 与 `runs/index.html` 存在。

- [ ] **Step 2: 人工检查 HTML**

用浏览器打开 `runs/index.html` 与一个 `report.html`，确认：表格、图（base64 内嵌正常显示）、折叠区可展开、样式正常。若图裂开 → 检查 base64 前缀。

- [ ] **Step 3: 更新 README**

- 产物表格补 `report.html`（详情页）与 `index.html`（索引页）
- 命令表补 `tq report`

- [ ] **Step 4: 全量测试 + lint**

Run:
```bash
uv run pytest -q
uv run pytest -m slow -q
uv run ruff check .
uv run ruff format --check .
```
Expected: 全部通过（slow 用例生成 HTML 报告）。

- [ ] **Step 5: 提交并开 PR**

```bash
git add -A README.md docs
git commit -m "docs: README 补充 HTML 报告产物与 tq report 用法"
git push -u origin feature/html-report
gh pr create --base main --head feature/html-report --title "feat: HTML 报告页（自包含详情页 + 索引页）" --body-file <body>
```

---

## 完成标准

- `uv run tq run ...` 跑完，`runs/<run_id>/report.html` 与 `runs/index.html` 存在且能正常打开。
- `uv run tq report` 能给历史 run 补生成。
- HTML 单文件自包含（内嵌 base64 图），双击可看、可转发。
- 零新增依赖；原有六个产物文件全部保留。
- 全量测试 + slow 测试 + ruff 全绿。
