import base64
import json

import pandas as pd

from tidequant.html_report import embed_png, render_index, render_run_report, write_run_report

TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)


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
    (run_dir / "equity.png").write_bytes(TINY_PNG)
    (run_dir / "ic.png").write_bytes(TINY_PNG)
    idx = pd.to_datetime(["2020-01-02", "2020-01-03"])
    pd.DataFrame(
        {"account": [1e9, 1.1e9], "return": [0.0, 0.1], "turnover": [0.0, 0.2], "bench": [0.0, 0.01]},
        index=idx,
    ).to_csv(run_dir / "report_normal.csv", encoding="utf-8")
    pd.DataFrame(
        {
            "datetime": ["2020-01-03"] * 2,
            "instrument": ["SH600000", "SH600001"],
            "amount": [100.0, 50.0],
        }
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
    assert "0.1234" in html
    # 只剩 ic.png 一张图，缺失的净值图降级为提示
    assert html.count("data:image/png;base64,") == 1
    assert "图表不可用" in html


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
            {"params": {"strategy.kwargs.topk": 20}, "segment": "valid", "portfolio": {"information_ratio": 0.4}},
            {"params": {"strategy.kwargs.topk": 50}, "segment": "valid", "portfolio": {"information_ratio": 0.9}},
        ],
    }
    html = render_sweep_report(summary)
    assert "valid" in html
    assert "test" in html  # 警告必须提到 test 段
    assert "0.9" in html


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
        "stats": {
            "annualized_return": {"mean": 0.025, "std": 0.1, "min": -0.05, "max": 0.1, "median": 0.025},
        },
        "win_rate_annualized": 0.5,
        "win_rate_ir": 0.5,
    }
    html = render_robust_report(summary)
    assert "最差" in html or "worst" in html.lower()  # 必须提示最差情况
    assert "2014-01-01" in html  # 各窗口区间
    assert "0.5" in html


def test_render_robust_report_with_multiple_seeds_renders_boxplot():
    """多 seed 时会画按窗口分组的箱线图 —— 参数名在各 matplotlib 版本间不同，需回归。"""
    from tidequant.html_report import render_robust_report

    summary = {
        "robust_id": "r2",
        "experiment": "exp",
        "seeds": [42, 7],
        "trainings": 4,
        "windows": [
            {"index": 0, "train": ["2008-01-01", "2012-12-31"], "valid": [], "test": ["2014-01-01", "2014-12-31"]},
            {"index": 1, "train": ["2009-01-01", "2013-12-31"], "valid": [], "test": ["2015-01-01", "2015-12-31"]},
        ],
        "rows": [
            {"window_index": 0, "seed": 42, "portfolio": {"annualized_return": 0.10}, "signal": {}},
            {"window_index": 0, "seed": 7, "portfolio": {"annualized_return": 0.14}, "signal": {}},
            {"window_index": 1, "seed": 42, "portfolio": {"annualized_return": -0.03}, "signal": {}},
            {"window_index": 1, "seed": 7, "portfolio": {"annualized_return": -0.01}, "signal": {}},
        ],
        "stats": {"annualized_return": {"mean": 0.05, "std": 0.08, "min": -0.03, "max": 0.14, "median": 0.05}},
        "win_rate_annualized": 0.5,
        "win_rate_ir": 0.5,
        "variation": {
            "annualized_return": {"seed_std_mean": 0.028, "window_std": 0.09, "seeds_per_window": 2, "windows": 2}
        },
    }
    html = render_robust_report(summary)
    assert "data:image/png;base64," in html  # 箱线图已渲染
    assert "波动来源分解" in html
    assert "种子效应" in html
