"""在独立子进程中评估一次配置（供稳健性检验 / 嵌套搜索批量调用）。

两种模式：

``--mode single``（默认）
    每个 seed 训练一次 → 在 test 段预测 → 回测 → 输出组合与信号指标。

``--mode nested``
    训练**一个**模型 → 在 valid 与 test 两段各预测一次 → 对每个参数组合分别在这两段回测，
    输出每个组合的 valid / test 指标（供「窗口内选参 → test 评估」的嵌套搜索）。
    参数只影响回测、不影响训练，所以所有组合共用同一份模型与预测值。

用法（由 robustness.py / nested.py 调用，也可手工调试）::

    python -m tidequant._worker --config configs/x.yaml \
        --train 2008-01-01 2012-12-31 --valid 2013-01-01 2013-12-31 \
        --test 2014-01-01 2014-12-31 --seeds 42,7
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="评估一次配置并输出 JSON 指标")
    parser.add_argument("--mode", default="single", choices=["single", "nested"])
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--valid", nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--test", nargs=2, required=True, metavar=("START", "END"))
    parser.add_argument("--seeds", help="逗号分隔的种子列表（single 模式）")
    parser.add_argument("--override", action="append", default=[], help="覆盖配置项，可重复")
    parser.add_argument("--grid", help="JSON：参数组合列表（nested 模式）")
    args = parser.parse_args(argv)

    from tidequant.analysis import layered_returns, quantile_group_stats
    from tidequant.backtest import run_backtest
    from tidequant.config import apply_overrides, load_config
    from tidequant.dataset import build_dataset, build_handler, fetch_label
    from tidequant.evaluate import portfolio_metrics, signal_metrics
    from tidequant.model import build_model
    from tidequant.pipeline import _prepare_runtime
    from tidequant.runtime import experiment_recorder, sqlite_uri

    cfg = load_config(args.config, list(args.override))
    cfg.segments.train = list(args.train)
    cfg.segments.valid = list(args.valid)
    cfg.segments.test = list(args.test)

    _prepare_runtime(cfg, None)
    payload: object

    with experiment_recorder(cfg.experiment.name, sqlite_uri(Path.cwd() / ".tidequant" / "mlflow.db")):
        handler = build_handler(cfg)
        dataset = build_dataset(cfg, handler)

        if args.mode == "nested":
            grid = json.loads(args.grid or "[]")
            model = build_model(cfg)
            model.fit(dataset)
            pred_valid = model.predict(dataset, segment="valid")
            pred_test = model.predict(dataset, segment="test")
            results = []
            for combo in grid:
                variant = apply_overrides(cfg, [f"{k}={v}" for k, v in combo.items()])
                item: dict = {"params": combo}
                for segment, pred in (("valid", pred_valid), ("test", pred_test)):
                    result = run_backtest(variant, pred, segment=segment)
                    item[segment] = portfolio_metrics(result.report_normal)
                results.append(item)
            payload = results
        else:
            seeds = [int(item.strip()) for item in (args.seeds or "").split(",") if item.strip()]
            seeds = seeds or [cfg.experiment.seed]
            results = []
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
                        "layers": quantile_group_stats(layered_returns(pred, label, n_quantiles=5)),
                    }
                )
            payload = results

    sys.stdout.write("\n__TQ_RESULT__" + json.dumps(payload, ensure_ascii=False, default=str) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
