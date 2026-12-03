import json

import pandas as pd
import pytest

from tidequant.compare import (
    build_compare,
    parameter_differences,
    recompute_metrics,
)


def _make_run(tmp_path, run_id, dates, config=None, account=None):
    # 约定：root 参数指的就是 runs 目录本身
    run_dir = tmp_path / run_id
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


def test_parameter_differences_only_lists_changed_keys():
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
    frame = pd.read_csv(tmp_path / "r1" / "report_normal.csv", index_col=0, parse_dates=True)
    payload = [{"run_id": "r1", "frame": frame}]
    frames = align_frames(payload, pd.Timestamp("2020-01-02"), pd.Timestamp("2020-01-03"))
    metrics = recompute_metrics(frames)
    assert "r1" in metrics
    assert "annualized_return" in metrics["r1"]


def test_build_compare_reports_parameter_differences(tmp_path):
    _make_run(tmp_path, "r1", ["2020-01-02", "2020-01-03"], config={"topk": 50})
    _make_run(tmp_path, "r2", ["2020-01-02", "2020-01-03"], config={"topk": 20})
    data = build_compare(["r1", "r2"], root=tmp_path)
    assert any(d["key"] == "topk" for d in data["differences"])
