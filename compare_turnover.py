"""换手敏感度对比：基线 vs n_drop / hold_thresh / 标签 变体。

按 ``summary.json`` 里的 ``config_path`` 精确匹配实验组（按创建时间自动配对）。
同一批 walk-forward 窗口、同一数据集（cn_data_pit）、同一批 seed ⇒ 可逐窗口对比。
"""

import json
from pathlib import Path

import pandas as pd

RUNS = Path("runs/robust")
BASE_RUN = "20261209-183930-baseline_lightgbm-robust"  # n_drop=5, hold_thresh=1, 1日标签


def load_rows(run_id: str) -> pd.DataFrame:
    data = json.loads((RUNS / run_id / "summary.json").read_text(encoding="utf-8"))
    rows = []
    for row in data["rows"]:
        port = row["portfolio"]
        rows.append(
            {
                "year": row["test"][0][:4],
                "gross": port["gross_annualized_return"],
                "net": port["annualized_return"],
                "excess": port.get("excess_annualized_return"),
                "ir": port["information_ratio"],
                "mdd": port["max_drawdown"],
                "turnover": port.get("avg_turnover"),
                "ic_rank": row["signal"].get("ic_rank_mean"),
            }
        )
    frame = pd.DataFrame(rows)
    frame["cost"] = frame["gross"] - frame["net"]
    return frame


def collect() -> dict[str, pd.DataFrame]:
    """按 config_path 归类实验组（config_path 缺失的按运行目录名归类）。"""
    frames: dict[str, pd.DataFrame] = {"base(n_drop=5,1日)": load_rows(BASE_RUN)}
    for path in sorted(RUNS.glob("*/summary.json"), key=lambda p: p.parent.name):
        data = json.loads(path.read_text(encoding="utf-8"))
        if len(data.get("windows", [])) != 12:
            continue
        config = str(data.get("config_path", ""))
        if not config:
            continue
        name = Path(config.replace("\\", "/")).stem
        if name == "robust_pit":
            continue
        frames[name.replace("robust_pit_", "")] = load_rows(path.parent.name)
    return frames


def main() -> None:
    frames = collect()
    order = [
        "base(n_drop=5,1日)",
        "ndrop10",
        "hold5",
        "ndrop20",
        "label3",
        "hold5_rd08",
        "hold5_rd06",
        "beta08",
    ]
    frames = {k: frames[k] for k in order if k in frames}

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
                "IC(R)": f["ic_rank"].mean(),
            }
            for label, f in frames.items()
        }
    ).T
    print("=== 汇总（12 窗口 × 3 seed）===")
    print(summary.to_string(float_format=lambda v: f"{v:+.4f}"))

    for title, col in (
        ("逐年净收益", "net"),
        ("逐年换手", "turnover"),
        ("逐年超额", "excess"),
        ("逐年成本拖累", "cost"),
    ):
        print(f"\n=== {title} ===")
        table = pd.concat([f.groupby("year")[col].mean() for f in frames.values()], axis=1, join="inner")
        table.columns = list(frames)
        print(table.to_string(float_format=lambda v: f"{v:+.4f}"))


if __name__ == "__main__":
    main()
