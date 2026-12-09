"""对比三组数据集上的样本外检验结果（同一套配置、同一批窗口）。

- yahooonly : qlib 官方数据（1999/2002–2020-09），单一来源
- pit       : AKShare point-in-time 口径重建（1999/2002–2026），单一来源
- mixed2    : 修复后的混合口径（Yahoo 历史 + 正确对齐的 AKShare 增量）
"""

import json
from pathlib import Path

import pandas as pd

runs = Path("runs/robust")


def latest(tag: str) -> tuple[Path, dict]:
    """找最新一个包含指定数据集名的运行。"""
    best = None
    for path in sorted(runs.glob("*/summary.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        text = json.dumps(data, ensure_ascii=False)
        if tag in text:
            if best is None or path.parent.name > best.parent.name:
                best = (path, data)
    return best


def main() -> None:
    rows = []
    for label, tag in (("yahooonly", 'cn_data"'), ("pit", "cn_data_pit"), ("mixed2", "cn_data_mixed2")):
        found = latest(tag)
        if not found:
            print(f"[{label}] 未找到运行")
            continue
        path, data = found
        stats = data.get("stats", {})
        rows.append(
            {
                "dataset": label,
                "run": path.parent.name,
                "windows": len(data.get("windows", [])),
                "annual_mean": stats.get("annualized_return_mean"),
                "annual_min": stats.get("annualized_return_min"),
                "annual_max": stats.get("annualized_return_max"),
                "ir_mean": stats.get("information_ratio_mean"),
                "sharpe_mean": stats.get("sharpe_mean"),
                "win_rate": data.get("win_rate_annualized"),
            }
        )
    frame = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
