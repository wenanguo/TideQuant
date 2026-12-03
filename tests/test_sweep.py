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
