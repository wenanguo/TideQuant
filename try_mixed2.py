from pathlib import Path

from tidequant.config import load_config
from tidequant.pipeline import train_and_evaluate

cfg = load_config(Path("configs/robust_mixed2.yaml"))
cfg.segments.train = ["2008-01-01", "2014-12-31"]
cfg.segments.valid = ["2015-01-01", "2016-12-31"]
cfg.segments.test = ["2017-01-01", "2018-12-31"]
try:
    result = train_and_evaluate(cfg)
    print("OK", result.metrics.get("annualized_return"))
except Exception as exc:  # noqa: BLE001
    print("失败:", type(exc).__name__, exc)
