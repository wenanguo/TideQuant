from pathlib import Path

import pytest

from tidequant.config import WalkForwardConfig
from tidequant.robustness import generate_windows, resolve_windows


def test_generate_windows_walks_forward():
    wf = WalkForwardConfig(
        start="2008-01-01",
        train_years=5,
        valid_years=1,
        test_years=1,
        step_years=1,
        end="2014-12-31",
    )
    windows = generate_windows(wf)
    assert windows[0]["train"] == ["2008-01-01", "2012-12-31"]
    assert windows[0]["valid"] == ["2013-01-01", "2013-12-31"]
    assert windows[0]["test"] == ["2014-01-01", "2014-12-31"]
    assert len(windows) == 1


def test_generate_windows_multiple_and_non_overlapping():
    wf = WalkForwardConfig(
        start="2008-01-01",
        train_years=3,
        valid_years=1,
        test_years=1,
        step_years=1,
        end="2016-12-31",
    )
    windows = generate_windows(wf)
    assert len(windows) > 1
    tests = [w["test"] for w in windows]
    for earlier, later in zip(tests, tests[1:], strict=False):
        assert earlier[1] < later[0]


def test_generate_windows_stops_at_end():
    wf = WalkForwardConfig(
        start="2008-01-01",
        train_years=3,
        valid_years=1,
        test_years=1,
        step_years=1,
        end="2012-12-31",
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
    assert "annualized_return" not in stats


def test_seed_variation_separates_window_and_seed_effects():
    from tidequant.robustness import seed_variation

    rows = [
        {"window_index": 0, "portfolio": {"annualized_return": 0.10}},
        {"window_index": 0, "portfolio": {"annualized_return": 0.12}},
        {"window_index": 1, "portfolio": {"annualized_return": -0.05}},
        {"window_index": 1, "portfolio": {"annualized_return": -0.07}},
    ]
    stats = seed_variation(rows, "annualized_return")
    # 窗口内换种子引起的波动：每窗口 2 个 seed，std(ddof=1) = 0.02/√2
    assert stats["seed_std_mean"] == pytest.approx(0.02 / 2**0.5, rel=1e-6)
    # 窗口之间的差异远大于种子差异
    assert stats["window_std"] > stats["seed_std_mean"]
    assert stats["windows"] == 2
    assert stats["seeds_per_window"] == 2


def test_worker_module_exists():
    import importlib

    module = importlib.import_module("tidequant._worker")
    assert callable(module.main)


def test_worker_command_includes_overrides(monkeypatch):
    """子进程必须拿到 --override，否则父进程的覆盖会丢失（曾导致对照实验跑出相同数字）。"""
    from tidequant.config import ExperimentConfig
    from tidequant.robustness import _evaluate_window_in_subprocess

    captured = {}

    class FakeProc:
        returncode = 0
        stdout = '__TQ_RESULT__[{"seed": 42, "portfolio": {}, "signal": {}}]'
        stderr = ""

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        return FakeProc()

    monkeypatch.setattr("subprocess.run", fake_run)
    cfg = ExperimentConfig(experiment={"name": "x"})
    _evaluate_window_in_subprocess(cfg, Path("configs/x.yaml"), [42], ["strategy.kwargs.topk=50"])
    cmd = captured["cmd"]
    assert "--override" in cmd
    assert "strategy.kwargs.topk=50" in cmd


def test_robust_summary_records_provider_uri(tmp_path, monkeypatch):
    """summary.json 必须记下数据集标识，否则跨数据集的运行无法区分。"""
    import json

    from tidequant.config import ExperimentConfig
    from tidequant.robustness import run_robustness

    def fake_eval(cfg, config_path, seeds, overrides):
        return [
            {
                "window_index": 0,
                "train": ["2010-01-01", "2014-12-31"],
                "valid": ["2015-01-01", "2015-12-31"],
                "test": ["2016-01-01", "2016-12-31"],
                "seed": seed,
                "portfolio": {"annualized_return": 0.1, "information_ratio": 1.0, "max_drawdown": -0.1},
                "signal": {"ic_mean": 0.05},
                "layers": {},
            }
            for seed in seeds
        ]

    monkeypatch.setattr("tidequant.robustness._evaluate_window_in_subprocess", fake_eval)
    cfg = ExperimentConfig(experiment={"name": "x"})
    cfg.data.provider_uri = "/tmp/fake-provider"
    cfg.robust.seeds = [42]
    cfg.robust.windows = [
        {
            "train": ["2010-01-01", "2014-12-31"],
            "valid": ["2015-01-01", "2015-12-31"],
            "test": ["2016-01-01", "2016-12-31"],
        }
    ]
    result = run_robustness(cfg, root=tmp_path, config_path=tmp_path / "cfg.yaml")
    summary = json.loads((result.robust_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["provider_uri"] == "/tmp/fake-provider"
    assert summary["universe"] == cfg.data.universe
