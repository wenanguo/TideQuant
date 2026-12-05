import pytest
from pydantic import ValidationError

from tidequant.config import apply_overrides, config_to_dict, load_config


def test_load_baseline_config():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    assert cfg.experiment.name == "baseline_lightgbm"
    assert cfg.data.universe == "csi300"
    assert cfg.model.class_ == "LGBModel"
    # 基线配置的 topk（当前为 valid 段扫参选出的 20）
    assert cfg.strategy.kwargs["topk"] == 20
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


def test_sweep_config_defaults_and_parsing(tmp_path):
    empty = tmp_path / "plain.yaml"
    empty.write_text("experiment:\n  name: x\n", encoding="utf-8")
    cfg = load_config(empty)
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


def test_robust_config_defaults(tmp_path):
    p = tmp_path / "p.yaml"
    p.write_text("experiment:\n  name: x\n", encoding="utf-8")
    cfg = load_config(p)
    assert cfg.robust.seeds == []
    assert cfg.robust.windows == []
    assert cfg.robust.walk_forward is None


def test_override_accepts_alias_and_attribute_name():
    """``strategy.class`` 与 ``strategy.class_`` 都应可用（配置里 class 是 class_ 的别名）。"""
    cfg = load_config("configs/baseline_lightgbm.yaml")
    out = apply_overrides(cfg, ["strategy.class=PeriodicTopkStrategy"])
    assert out.strategy.class_ == "PeriodicTopkStrategy"
    out2 = apply_overrides(cfg, ["strategy.class_=PeriodicTopkStrategy"])
    assert out2.strategy.class_ == "PeriodicTopkStrategy"
