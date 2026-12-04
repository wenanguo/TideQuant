"""在独立子进程中评估一个窗口（可含多个 seed），供稳健性检验批量调用。

为什么用子进程：qlib 的 joblib 后端会把每个 worker 算出的整个特征 DataFrame
序列化回父进程，长循环里 qlib 的全局缓存与模型对象还会持续累积，内存峰值很容易
把机器压垮。每个**窗口**放在独立进程里，跑完整个进程退出，内存立刻归还系统。

为什么一个窗口一个进程、而不是每个 (窗口, seed) 一个：同一窗口内多个 seed 共用
**同一份特征与数据集**，只有模型训练不同 —— 特征计算是最贵的一步，按窗口复用能省下
(seed 数 - 1) 倍的特征计算。

用法（由 robustness.py 调用，也可手工调试）::

    python -m tidequant._worker --config configs/x.yaml \
        --train 2008-01-01 2012-12-31 --valid 2013-01-01 2013-12-31 \
        --test 2014-01-01 2014-12-31 --seeds 42,7,2024
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评估一个窗口（多个 seed）并输出 JSON 指标")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--valid", nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--test", nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--seeds", required=True, help="逗号分隔的种子列表")
    parser.add_argument("--override", action="append", default=[], help="覆盖配置项，可重复")
    args = parser.parse_args(argv)

    from tidequant.backtest import run_backtest
    from tidequant.config import load_config
    from tidequant.dataset import build_dataset, build_handler, fetch_label
    from tidequant.evaluate import portfolio_metrics, signal_metrics
    from tidequant.model import build_model
    from tidequant.pipeline import _prepare_runtime
    from tidequant.runtime import experiment_recorder, sqlite_uri

    seeds = [int(item.strip()) for item in args.seeds.split(",") if item.strip()]

    cfg = load_config(args.config, list(args.override))
    cfg.segments.train = list(args.train)
    cfg.segments.valid = list(args.valid)
    cfg.segments.test = list(args.test)

    _prepare_runtime(cfg, None)
    results = []
    with experiment_recorder(cfg.experiment.name, sqlite_uri(Path.cwd() / ".tidequant" / "mlflow.db")):
        handler = build_handler(cfg)
        dataset = build_dataset(cfg, handler)
        for seed in seeds:
            variant = cfg.model_copy(deep=True)
            variant.experiment.seed = seed
            model = build_model(variant)
            model.fit(dataset)
            pred = model.predict(dataset, segment="test")
            label = fetch_label(cfg, "test")
            result = run_backtest(variant, pred, segment="test")
            results.append(
                {
                    "seed": seed,
                    "portfolio": portfolio_metrics(result.report_normal),
                    "signal": signal_metrics(pred, label),
                }
            )
    sys.stdout.write("\n__TQ_RESULT__" + json.dumps(results, ensure_ascii=False, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
