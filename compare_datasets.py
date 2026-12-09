"""对比多套数据集上的样本外检验结果（**同窗口**对比才有意义）。

按窗口号对齐后逐窗口比较：同一条 walk-forward 窗口在不同数据集上的表现，
才是「换数据源会不会改变结论」的直接证据。
"""

import json
from pathlib import Path

import pandas as pd

RUNS = Path("runs/robust")
# 本次三组运行的目录名（按创建时间挑选）
PICKS = {
    "yahooonly(→2020)": "20261209-183946-baseline_lightgbm-robust",
    "pit(→2026)": "20261209-183930-baseline_lightgbm-robust",
    "mixed2(→2026)": "20261209-190459-baseline_lightgbm-robust",
}


def per_window(data: dict) -> pd.DataFrame:
    """把逐次训练的结果按窗口聚合成均值。"""
    rows = []
    for row in data["rows"]:
        port = row.get("portfolio", {})
        rows.append(
            {
                "window": row.get("window_index"),
                "seed": row.get("seed"),
                "ann": port.get("annualized_return"),
                "ir": port.get("information_ratio"),
                "mdd": port.get("max_drawdown"),
            }
        )
    frame = pd.DataFrame(rows)
    return frame.groupby("window", as_index=True)[["ann", "ir", "mdd"]].mean()


def main() -> None:
    frames: dict[str, pd.DataFrame] = {}
    for label, run_id in PICKS.items():
        if not run_id:
            continue
        path = RUNS / run_id / "summary.json"
        if not path.is_file():
            print(f"[跳过] {label}: {run_id} 不存在")
            continue
        frames[label] = per_window(json.loads(path.read_text(encoding="utf-8")))

    if not frames:
        return
    print("各数据集汇总（窗口内先对 seed 求均值）：\n")
    for label, frame in frames.items():
        ann = frame["ann"]
        ir = frame["ir"]
        print(
            f"{label:20s} 年化 mean={ann.mean():+.4f} min={ann.min():+.4f} max={ann.max():+.4f}"
            f" | IR mean={ir.mean():.3f} | 胜率(年化>0)={(ann > 0).mean():.1%}"
        )

    if len(frames) > 1:
        print("\n逐窗口年化收益：")
        merged = pd.concat([frame["ann"] for frame in frames.values()], axis=1, join="inner")
        merged.columns = list(frames)
        print(merged.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
