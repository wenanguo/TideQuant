"""Web 统一实验适配层的测试。"""

from __future__ import annotations

import json
from pathlib import Path

from tidequant.web.experiments import get_experiment, list_experiments


def _write(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_runs(root: Path) -> None:
    # run：provider_uri 在 config.data 里；带 cost_sensitivity
    _write(
        root / "20260101-000000-expA" / "summary.json",
        {
            "run_id": "20260101-000000-expA",
            "experiment": "expA",
            "created_at": "2026-01-01T00:00:00",
            "config": {"data": {"provider_uri": "~/.qlib/qlib_data/cn_data_pit", "universe": "csi300"}},
            "portfolio": {
                "annualized_return": 0.32,
                "information_ratio": 1.4,
                "max_drawdown": -0.25,
                "avg_turnover": 0.21,
            },
            "cost_sensitivity": {"rows": [{"multiplier": 0.0, "annualized_return": 0.37}]},
        },
    )
    # 旧 run：没有 cost_sensitivity
    _write(
        root / "20260102-000000-expB" / "summary.json",
        {
            "run_id": "20260102-000000-expB",
            "experiment": "expB",
            "config": {"data": {"provider_uri": None, "universe": "csi300"}},
            "portfolio": {"annualized_return": 0.10},
        },
    )
    # robust：provider_uri 在顶层
    _write(
        root / "robust" / "20260103-000000-expC-robust" / "summary.json",
        {
            "robust_id": "20260103-000000-expC-robust",
            "experiment": "expC",
            "provider_uri": "~/.qlib/qlib_data/cn_data_pit",
            "universe": "csi300",
            "config_path": "configs/robust_pit_hold5_rd08.yaml",
            "stats": {
                "annualized_return": {"mean": 0.39, "min": -0.13},
                "information_ratio": {"mean": 1.75},
            },
            "win_rate_annualized": 0.861,
        },
    )
    # 悬空索引条目：index.jsonl 有、目录没有
    with (root / "index.jsonl").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"run_id": "20260104-000000-gone"}) + "\n")


def test_lists_all_kinds_and_skips_missing_dirs(tmp_path):
    _make_runs(tmp_path)
    entries = list_experiments(tmp_path)
    ids = {e.id for e in entries}
    assert ids == {
        "20260101-000000-expA",
        "20260102-000000-expB",
        "20260103-000000-expC-robust",
    }
    assert all(e.id != "20260104-000000-gone" for e in entries)


def test_run_provider_uri_read_from_config(tmp_path):
    _make_runs(tmp_path)
    entry = get_experiment("run", "20260101-000000-expA", tmp_path)
    assert entry.provider_uri == "~/.qlib/qlib_data/cn_data_pit"
    assert entry.universe == "csi300"
    assert entry.scope == "single"


def test_robust_provider_uri_read_from_top_level(tmp_path):
    _make_runs(tmp_path)
    entry = get_experiment("robust", "20260103-000000-expC-robust", tmp_path)
    assert entry.provider_uri == "~/.qlib/qlib_data/cn_data_pit"
    assert entry.scope == "multi-window"
    assert entry.win_rate == 0.861
    assert entry.worst["annualized_return"] == -0.13
    assert entry.metrics["annualized_return"] == 0.39


def test_missing_cost_sensitivity_is_none_not_zero(tmp_path):
    _make_runs(tmp_path)
    entry = get_experiment("run", "20260102-000000-expB", tmp_path)
    assert entry.cost_sensitivity is None
    assert entry.provider_uri is None


def test_subdirs_are_not_treated_as_runs(tmp_path):
    _make_runs(tmp_path)
    (tmp_path / "sweeps").mkdir(exist_ok=True)
    kinds = {e.kind for e in list_experiments(tmp_path)}
    assert kinds == {"run", "robust"}


def test_get_experiment_unknown_returns_none(tmp_path):
    _make_runs(tmp_path)
    assert get_experiment("run", "nope", tmp_path) is None
