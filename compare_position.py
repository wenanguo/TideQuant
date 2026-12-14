"""仓位 / 持仓数 敏感度对比（统一用 seed 子集，保证组间可比）。

对照实验全部使用同一批 12 个 walk-forward 窗口、同一数据集（cn_data_pit）。
早期实验用了 3 个 seed，新实验只跑 2 个 —— 因此这里**只取 seed ∈ {42, 7}** 重算，
保证所有组在同一口径上可比。
"""

import json
import pathlib
from pathlib import Path

import pandas as pd

RUNS = Path("runs/robust")
SEEDS = {42, 7}

# 实验组 → 运行目录（显式指定，避免靠时间戳猜）
PICKS = {
    "base(n_drop=5)": "20261209-183930-baseline_lightgbm-robust",
    "hold5": "20261210-104149-baseline_lightgbm-robust",
    "hold5+rd0.8": "20261210-164852-baseline_lightgbm-robust",
    "hold5+rd0.7": None,
    "hold5+rd0.6": None,
    "hold5+topk10": None,
}


def find_run(config_stem: str) -> str | None:
    """按 config_path 找最近的一次运行。"""
    best = None
    for path in sorted(RUNS.glob("*/summary.json"), key=lambda p: p.parent.name):
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data.get("windows", [])) != 12:
            continue
        cfg = str(data.get("config_path", "")).replace("\\", "/")
        if not cfg:
            continue
        if pathlib.Path(cfg).stem == config_stem:
            best = path.parent.name
    return best


def load_rows(run_id: str) -> pd.DataFrame:
    data = json.loads((RUNS / run_id / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for row in data["rows"]:
        if row["seed"] not in SEEDS:
            continue
        port = row["portfolio"]
        rows.append(
            {
                "window": row["window_index"],
                "year": row["test"][0][:4],
                "seed": row["seed"],
                "gross": port["gross_annualized_return"],
                "net": port["annualized_return"],
                "excess": port.get("excess_annualized_return"),
                "ir": port["information_ratio"],
                "mdd": port["max_drawdown"],
                "turnover": port.get("avg_turnover"),
            }
        )
    frame = pd.DataFrame(rows)
    frame["cost"] = frame["gross"] - frame["net"]
    return frame


def main() -> None:
    picks = dict(PICKS)
    for label, stem in (
        ("hold5+rd0.7", "robust_pit_rd07"),
        ("hold5+rd0.6", "robust_pit_rd06"),
        ("hold5+topk10", "robust_pit_topk10"),
        ("hold5+rd0.8+topk30", "robust_pit_topk30"),
        ("topk10+rd0.8", "robust_pit_topk10_rd08"),
    ):
        found = find_run(stem)
        if found:
            picks[label] = found

    frames: dict[str, pd.DataFrame] = {}
    for label, run_id in picks.items():
        if not run_id or not (RUNS / run_id / "summary.json").is_file():
            print(f"[跳过] {label}")
            continue
        frames[label] = load_rows(run_id)

    if not frames:
        return
    print(f"（统一 seed 子集 {sorted(SEEDS)}，12 窗口）\n")
    summary = pd.DataFrame(
        {
            label: {
                "年化 mean": f["net"].mean(),
                "年化 min": f["net"].min(),
                "超额 mean": f["excess"].mean(),
                "IR mean": f["ir"].mean(),
                "回撤 min": f["mdd"].min(),
                "换手": f["turnover"].mean(),
                "成本拖累": f["cost"].mean(),
                "胜率": (f["net"] > 0).mean(),
            }
            for label, f in frames.items()
        }
    ).T
    print(summary.to_string(float_format=lambda v: f"{v:+.4f}"))

    for title, col in (("逐年净收益", "net"), ("逐年超额", "excess"), ("逐年换手", "turnover")):
        print(f"\n=== {title} ===")
        table = pd.concat([f.groupby("year")[col].mean() for f in frames.values()], axis=1, join="inner")
        table.columns = list(frames)
        print(table.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
