import pytest

from tidequant.nested import aggregate_selection, select_best_combo


def _rows():
    """每个窗口里，每个参数组合在 valid 段与 test 段的指标。"""
    return [
        {
            "window_index": 0,
            "results": [
                {"params": {"n_drop": 2}, "valid": {"information_ratio": 0.6}, "test": {"information_ratio": 0.4}},
                {"params": {"n_drop": 5}, "valid": {"information_ratio": 0.5}, "test": {"information_ratio": 0.9}},
            ],
        },
        {
            "window_index": 1,
            "results": [
                {"params": {"n_drop": 2}, "valid": {"information_ratio": 0.3}, "test": {"information_ratio": 0.1}},
                {"params": {"n_drop": 5}, "valid": {"information_ratio": 0.4}, "test": {"information_ratio": 0.8}},
            ],
        },
    ]


def test_select_best_combo_uses_valid_segment():
    """选择必须只看 valid 段的指标（test 段是答案，不能用来选）。"""
    rows = _rows()
    best = select_best_combo(rows[0]["results"], "information_ratio")
    assert best["params"] == {"n_drop": 2}


def test_select_best_combo_handles_missing_metric():
    rows = [
        {"params": {"a": 1}, "valid": {}, "test": {}},
        {"params": {"a": 2}, "valid": {"information_ratio": 0.3}, "test": {}},
    ]
    best = select_best_combo(rows, "information_ratio")
    assert best["params"] == {"a": 2}


def test_aggregate_selection_reports_performance_and_stability():
    out = aggregate_selection(_rows(), metric="information_ratio")
    # 两个窗口分别选了 n_drop=2（test IR 0.4）与 n_drop=5（test IR 0.8）
    assert out["selected_test_mean"] == pytest.approx(0.6)
    assert out["selected_test_min"] == pytest.approx(0.4)
    assert out["selected_test_max"] == pytest.approx(0.8)
    assert out["n_windows"] == 2
    # 选择稳定性：两个窗口选了不同组合 → 最高频占比 0.5
    assert out["top_choice_frequency"] == pytest.approx(0.5)
    assert out["top_choice"] in ({"n_drop": 2}, {"n_drop": 5})
