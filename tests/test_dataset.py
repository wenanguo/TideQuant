import pytest

from tidequant.config import load_config
from tidequant.dataset import build_dataset, build_handler
from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib


def test_build_handler_and_dataset_for_csi300(tmp_path):
    """用短区间构建 handler —— 全区间会把特征全算出来，内存占用大且容易在
    整套测试并行时不稳定（机器上偶尔出现 OOM）。"""
    if not (DEFAULT_PROVIDER_URI / "instruments" / "csi300.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.segments.train = ["2020-01-01", "2020-03-31"]
    cfg.segments.valid = ["2020-04-01", "2020-04-30"]
    cfg.segments.test = ["2020-05-01", "2020-06-30"]
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")
    handler = build_handler(cfg)
    ds = build_dataset(cfg, handler)
    assert set(ds.segments) == {"train", "valid", "test"}
    assert ds.segments["test"] == ("2020-05-01", "2020-06-30")


def test_custom_features_not_implemented_raises():
    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.handler.custom_features = ["my_feat"]
    with pytest.raises(NotImplementedError):
        build_handler(cfg)


def test_build_model_passes_seed_from_experiment():
    from tidequant.model import build_model

    cfg = load_config("configs/baseline_lightgbm.yaml")
    cfg.experiment.seed = 7
    model = build_model(cfg)
    assert model.params["seed"] == 7


def test_fetch_label_supports_valid_segment(tmp_path):
    from tidequant.dataset import fetch_label
    from tidequant.runtime import DEFAULT_PROVIDER_URI, init_qlib

    if not (DEFAULT_PROVIDER_URI / "calendars" / "day.txt").exists():
        pytest.skip("本机无 qlib cn_data")
    init_qlib(DEFAULT_PROVIDER_URI, tmp_path / "cache")

    cfg = load_config("configs/baseline_lightgbm.yaml")
    label = fetch_label(cfg, "valid")
    assert not label.empty


def test_rewrite_to_raw_price_replaces_price_fields():
    """复权口径改写：价格字段换成 $xxx/$factor（原始交易价），消除前视偏差。"""
    from tidequant.dataset import rewrite_to_raw_price

    node = {
        "feature": [["$close", "$open"], ["Mean($high,20)", "$low/$close"]],
        "label": ("Ref($close,-2)/Ref($close,-1)-1",),
        "n": 3,
    }
    out = rewrite_to_raw_price(node)
    assert out["feature"][0] == ["$close/$factor", "$open/$factor"]
    assert out["feature"][1] == ["Mean($high/$factor,20)", "$low/$factor/$close/$factor"]
    assert out["label"] == ("Ref($close/$factor,-2)/Ref($close/$factor,-1)-1",)
    assert out["n"] == 3


def test_rewrite_fields_keeps_column_names():
    """改写只能动表达式，列名必须原样保留。"""
    from tidequant.dataset import rewrite_fields_to_raw_price

    fields = {"feature": (["$close", "Mean($high,20)"], ["KMID", "KHIGH"])}
    out = rewrite_fields_to_raw_price(fields)
    assert out["feature"][0] == ["$close/$factor", "Mean($high/$factor,20)"]
    assert out["feature"][1] == ["KMID", "KHIGH"]
