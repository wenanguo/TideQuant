"""产物落盘：summary.json、CSV 与图表。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import pandas as pd
import yaml

from tidequant.config import ExperimentConfig, config_to_dict


def _qlib_version() -> str:
    try:
        from importlib.metadata import version

        return version("pyqlib")
    except Exception:  # noqa: BLE001 - 版本信息缺失不应让整次运行失败
        return "unknown"


def build_summary(
    cfg: ExperimentConfig,
    run_id: str,
    portfolio: dict[str, Any],
    signal: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """组装 summary.json 的内容（唯一权威结果文件）。"""
    summary: dict[str, Any] = {
        "run_id": run_id,
        "experiment": cfg.experiment.name,
        "tag": cfg.experiment.tag,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "qlib_version": _qlib_version(),
        "segments": {
            "train": list(cfg.segments.train),
            "valid": list(cfg.segments.valid),
            "test": list(cfg.segments.test),
        },
        "portfolio": dict(portfolio or {}),
        "signal": dict(signal or {}),
        "config": config_to_dict(cfg),
    }
    if extra:
        summary.update(extra)
    return summary


def equity_frame(report_normal: pd.DataFrame) -> pd.DataFrame:
    """从组合日报里抽出归一化的策略净值与基准净值。

    qlib 的组合日报里：
    - ``account`` 是总资产（持仓市值 + 现金），用它归一化成策略净值；
    - ``bench`` 是基准的**日收益**，需要累乘才得到基准净值；
    - ``value`` 只是持仓市值（不含现金），不能用来画净值曲线。
    """
    frame = pd.DataFrame(index=report_normal.index)
    if "account" in report_normal.columns:
        account = report_normal["account"].astype(float)
        base = account.iloc[0]
        frame["strategy"] = account / base if base else account
    if "bench" in report_normal.columns:
        frame["benchmark"] = (1.0 + report_normal["bench"].astype(float)).cumprod()
    return frame


def _plot_equity(report_normal: pd.DataFrame, path: Path) -> None:
    from matplotlib import pyplot as plt

    frame = equity_frame(report_normal)
    fig, ax = plt.subplots(figsize=(10, 5))
    if "strategy" in frame.columns:
        ax.plot(frame.index, frame["strategy"], label="Strategy", linewidth=1.4)
    if "benchmark" in frame.columns:
        ax.plot(frame.index, frame["benchmark"], label="Benchmark", linewidth=1.0, alpha=0.8)
    ax.set_title("Equity Curve")
    ax.set_xlabel("Date")
    ax.set_ylabel("Normalized Value")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_ic(ic: pd.Series, path: Path) -> None:
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 4))
    if ic is not None and len(ic):
        ax.plot(ic.index, ic.values, linewidth=0.9, label="IC", alpha=0.8)
        rolling = ic.rolling(window=20, min_periods=5).mean()
        ax.plot(rolling.index, rolling.values, linewidth=1.4, label="IC MA20")
    ax.axhline(0.0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_title("Information Coefficient")
    ax.set_xlabel("Date")
    ax.set_ylabel("IC")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def recompute_summary(summary: dict, report_normal: pd.DataFrame) -> dict:
    """用当前指标口径重算 summary 里的组合指标。

    指标定义变了（例如从毛口径改成净口径）时，不必重跑训练 —— 组合日报里
    就有账户净值曲线，直接重算即可。
    """
    from tidequant.evaluate import portfolio_metrics

    updated = dict(summary)
    updated["portfolio"] = portfolio_metrics(report_normal)
    return updated


def write_predictions(run_dir_path: Path, predictions: pd.Series) -> Path:
    """落盘预测值（datetime, instrument, pred）。

    有了它就能在**不重训**的前提下做分层分析、中性化检验等二次分析。
    """
    target = Path(run_dir_path) / "predictions.csv.gz"
    frame = predictions.rename("pred").reset_index()
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame.to_csv(target, index=False, encoding="utf-8", compression="gzip")
    return target


def load_predictions(run_dir_path: Path) -> pd.Series:
    """读取落盘的预测值（datetime 需还原为时间类型，否则无法与行情数据对齐）。"""
    frame = pd.read_csv(Path(run_dir_path) / "predictions.csv.gz")
    frame["datetime"] = pd.to_datetime(frame["datetime"])
    frame = frame.set_index(["instrument", "datetime"]).sort_index()
    return frame["pred"]


def write_run_artifacts(
    run_dir_path: Path,
    summary: dict[str, Any],
    cfg: ExperimentConfig,
    report_normal: pd.DataFrame,
    positions: pd.DataFrame,
    ic: pd.Series,
    predictions: pd.Series | None = None,
) -> None:
    """把一次运行的全部产物写入 run 目录。"""
    target = Path(run_dir_path)
    target.mkdir(parents=True, exist_ok=True)

    (target / "config.yaml").write_text(
        yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    (target / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    report_normal.to_csv(target / "report_normal.csv", encoding="utf-8")
    positions.to_csv(target / "positions.csv", index=False, encoding="utf-8")
    _plot_equity(report_normal, target / "equity.png")
    _plot_ic(ic, target / "ic.png")

    if predictions is not None:
        write_predictions(target, predictions)

    # 派生产物：自包含的 HTML 报告（summary.json 仍是权威结果）
    from tidequant.html_report import write_run_report

    write_run_report(target)
