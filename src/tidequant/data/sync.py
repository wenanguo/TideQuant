"""把原始层同步进 qlib 二进制格式（增量追加）。

## 口径（这里是整个模块最容易错的地方）

qlib 的 ``$close`` 是**复权价、以标的上市首日为锚点归一化**（首日 = 1），
``$factor`` 是复权因子、同样归一化（首日 = 1），且 **原始价 = $close / $factor**。

我们从 provider 拿到的是：**后复权价 A**（= 原始价 P × 复权因子 f）与**复权因子 f**
（后复权的定义：历史价格不随新数据改变，只有未来的价格会被新的分红调整）。

要把新的一段数据接到已有历史上，需要把它换算到**已有历史用的同一个锚点**。
在两段数据重叠的某一天 d 上：

.. code-block:: text

    已有: qlib_close[d] = A[d] / A[0]        qlib_factor[d] = f[d] / f[0]
    新段: A_new[d] = A[d]（后复权口径一致）    f_new[d] = f[d]

    ⇒ 收盘价比例   k_close  = A_new[d] / qlib_close[d]
    ⇒ 因子比例     k_factor = qlib_factor[d] / f_new[d]

新段的 qlib 值 = 新段原值 × 对应比例。新标的（没有已有历史）则用它自己首日做锚点。

## 日历只能追加

qlib 的 bin 文件以「日历行索引」定位，日历中间插入日期会让**所有后续 bin 错位**。
因此：只在日历末尾追加日期；落在日历中间、且不在日历里的日期一律跳过并告警
（要收进去只能走全量重建 ``tq data rebase --full``）。
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from tidequant.data.qlib_bin import QLIB_FIELDS, field_path, read_header, read_values, write_field
from tidequant.data.raw_store import list_symbols, read_bars

CALENDAR_NAME = "day.txt"


@dataclass
class SyncResult:
    """一次同步的结果。"""

    provider_dir: Path
    symbols: int = 0
    synced_symbols: list[str] = field(default_factory=list)
    rows_written: int = 0
    calendar_added: int = 0
    backed_up: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def read_calendar(provider_dir: Path) -> list[str]:
    """读现有日历（``YYYY-MM-DD`` 列表）。"""
    path = Path(provider_dir) / "calendars" / CALENDAR_NAME
    if not path.is_file():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_calendar(provider_dir: Path, days: list[str]) -> Path:
    """写日历文件（升序去重）。"""
    path = Path(provider_dir) / "calendars" / CALENDAR_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    unique = sorted(set(days))
    path.write_text("\n".join(unique) + "\n", encoding="utf-8")
    return path


def read_instruments(provider_dir: Path, name: str = "all.txt") -> dict[str, tuple[str, str]]:
    """读现有标的表：``{symbol: (start, end)}``。

    ``name`` 可以是 ``all.txt``（全量表）或 ``csi300.txt`` 等指数成分文件。
    """
    path = Path(provider_dir) / "instruments" / name
    if not path.is_file():
        return {}
    out: dict[str, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 3:
            out[parts[0].upper()] = (parts[1], parts[2])
    return out


def write_instruments(
    provider_dir: Path,
    instruments: dict[str, tuple[str, str]],
    name: str = "all.txt",
) -> Path:
    """写标的表（``name`` 默认写 all.txt，可写 csi300.txt 等指数成分文件）。"""
    path = Path(provider_dir) / "instruments" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{symbol}\t{start}\t{end}" for symbol, (start, end) in sorted(instruments.items())]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    return path


def _backup(path: Path, stamp: str) -> str:
    """备份一个将被改写的文件。"""
    if not path.is_file():
        return ""
    backup = path.with_suffix(path.suffix + f".bak-{stamp}")
    shutil.copy2(path, backup)
    return str(backup)


def _anchor_scales(
    dates: list[str],
    close: np.ndarray,
    factor: np.ndarray,
    existing_close: np.ndarray,
    existing_factor: np.ndarray,
    existing_dates: list[str],
    replace_covered: bool = False,
) -> tuple[float, float]:
    """算出把新段换算到已有历史口径所需的比例。

    优先在**重叠日期**上求比例（最可靠）；没有重叠则用新段自己的首日做锚点
    （仅适用于该标的是全新的）。
    """
    index = {day: i for i, day in enumerate(existing_dates)}

    # 「完全覆盖」：新数据涵盖了旧数据的全部区间 → 直接用**新数据自己的锚点**，
    # 这样该标的的历史就完全来自新数据源（数据统一的关键）。
    if replace_covered and existing_dates and existing_close.size:
        new_start, new_end = dates[0], dates[-1]
        old_start_day = existing_dates[0]
        old_end_day = existing_dates[-1]
        adjusted_first = float(close[0]) * float(factor[0]) if close[0] and factor[0] else 0.0
        if new_start <= old_start_day and new_end >= old_end_day and adjusted_first:
            return 1.0 / adjusted_first, (1.0 / float(factor[0]) if factor[0] else 1.0)

    for day, close_value, factor_value in zip(dates, close, factor, strict=True):
        position = index.get(day)
        if position is None:
            continue
        old_close = existing_close[position]
        old_factor = existing_factor[position] if len(existing_factor) > position else np.nan
        adjusted_new = float(close_value) * float(factor_value) if factor_value else float(close_value)
        if old_close and np.isfinite(old_close) and old_close != 0:
            # 已有: qlib_close[d] = A[d] / A[0]（A = 原始价 × 复权因子）
            #      ⇒ 新段的 A[t] 要除以同一个 A[0]：k_close = qlib_close[d] / A_new[d]
            k_close = float(old_close) / adjusted_new if adjusted_new else 1.0
            if np.isfinite(old_factor) and old_factor != 0 and factor_value:
                k_factor = float(old_factor) / float(factor_value)
            else:
                k_factor = 1.0
            return k_close, k_factor
    # 没有重叠日
    # ⚠ 若该标的**已有历史**，两者锚点不同，直接写会产生价格断层 —— 拒绝写入。
    #   只有「该标的历史数据本来就从新段开始」时才能用新段自己的首日做锚点。
    if existing_close.size:
        raise ValueError(
            "新数据与已有历史没有重叠日期，无法确定同一锚点；请用更早的 --start 重新抓取（含重叠期）后再同步"
        )
    adjusted_first = float(close[0]) * float(factor[0]) if close[0] and factor[0] else 0.0
    if adjusted_first:
        return 1.0 / adjusted_first, (1.0 / float(factor[0]) if factor[0] else 1.0)
    return 1.0, 1.0


def sync_provider(
    provider: str,
    provider_dir: Path,
    base: Path | None = None,
    dry_run: bool = False,
    replace_covered: bool = False,
) -> SyncResult:
    """把原始层同步进 qlib 目录。

    参数
    ----
    provider : 渠道名（原始层子目录）
    provider_dir : qlib 数据目录（如 ``~/.qlib/qlib_data/cn_data``）
    dry_run : 只统计不写
    """
    provider_dir = Path(provider_dir)
    result = SyncResult(provider_dir=provider_dir)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")

    symbols = list_symbols(provider, base)
    if not symbols:
        result.errors.append(f"原始层为空：{provider}")
        return result

    calendar = read_calendar(provider_dir)
    calendar_set = set(calendar)

    # 1) 收集原始层数据
    frames: dict[str, pd.DataFrame] = {}
    for symbol in symbols:
        frame = read_bars(provider, symbol, base)
        if frame.empty:
            continue
        frame = frame.copy()
        frame["date"] = frame["date"].astype(str)
        frames[symbol] = frame
    if not frames:
        result.errors.append("原始层没有可用数据")
        return result

    # 2) 日历：只能在末尾追加
    all_dates = sorted({d for frame in frames.values() for d in frame["date"].tolist()})
    new_dates = [d for d in all_dates if d not in calendar_set]
    appendable = [d for d in new_dates if not calendar or d > calendar[-1]]
    middle = [d for d in new_dates if d not in appendable]
    if middle:
        result.warnings.append(
            f"{len(middle)} 个日期落在日历中段但不在日历里（已跳过；要收进去请走 tq data rebase --full）"
        )
    merged_calendar = sorted(calendar_set | set(appendable))
    calendar_index = {day: index for index, day in enumerate(merged_calendar)}

    # 3) 逐标的写入
    instruments = read_instruments(provider_dir)
    for symbol, frame in frames.items():
        frame = frame.sort_values("date")
        frame = frame[frame["date"].isin(calendar_index)]
        if frame.empty:
            result.skipped.append(symbol)
            continue
        frame = frame.sort_values("date")
        dates = frame["date"].tolist()

        # ⚠ qlib 的 bin 是**按日历位置**存储的（日历上每个交易日都占一行，没交易则填 NaN）。
        #   若按该标的的**实际交易日**逐行写入，一旦它某天停牌/缺数据，后续就全部**错位**。
        #   因此这里按日历位置对齐，缺数据的日子填 NaN。
        positions = [calendar_index[day] for day in dates]
        start_pos = min(positions)
        end_pos = max(positions)
        length = end_pos - start_pos + 1

        def _aligned(
            values: np.ndarray, _length: int = length, _positions=positions, _start: int = start_pos
        ) -> np.ndarray:
            out = np.full(_length, np.nan, dtype="float64")
            offsets = np.asarray(_positions, dtype=int) - _start
            out[offsets] = values
            return out

        # 日期也按日历位置对齐（无数据的日子为空串）
        dates_aligned = [""] * length
        for day, pos in zip(dates, positions, strict=True):
            dates_aligned[pos - start_pos] = day

        close = _aligned(frame["close"].astype(float).to_numpy())
        factor = _aligned(frame["factor"].astype(float).to_numpy())
        factor = np.where(np.isfinite(factor) & (factor != 0), factor, np.nan)
        if np.isnan(factor).all():
            factor = np.ones_like(close)
        open_ = _aligned(frame["open"].astype(float).to_numpy())
        high_ = _aligned(frame["high"].astype(float).to_numpy())
        low_ = _aligned(frame["low"].astype(float).to_numpy())
        volume_ = _aligned(frame["volume"].astype(float).to_numpy())

        # 已有历史（用于求锚点比例）
        existing_close_path = field_path(provider_dir, symbol, "close")
        existing_factor_path = field_path(provider_dir, symbol, "factor")
        existing_close = read_values(existing_close_path)
        existing_factor = read_values(existing_factor_path)
        existing_start = read_header(existing_close_path)
        existing_dates: list[str] = []
        if existing_start is not None and len(existing_close):
            existing_dates = [
                merged_calendar[i]
                for i in range(existing_start, min(existing_start + len(existing_close), len(merged_calendar)))
            ]

        k_close, k_factor = _anchor_scales(
            dates_aligned,
            close,
            factor,
            existing_close,
            existing_factor,
            existing_dates,
            replace_covered=replace_covered,
        )

        # provider 给的是**原始价** P[t] 与 **point-in-time 因子** f(t)；复权价 A = P×f。
        # qlib 口径：
        #   qlib_close[t]  = A[t] × k_close   （k_close 把新段对齐到**已有历史的锚点**）
        #   qlib_factor[t] = f[t] × k_factor   （k_factor 同理）
        #   原始价 = $close / $factor 严格成立
        price = close
        adjusted = price * factor
        values = {
            "open": open_ * factor * k_close,
            "high": high_ * factor * k_close,
            "low": low_ * factor * k_close,
            "close": adjusted * k_close,
            "volume": volume_,
            "factor": factor * k_factor,
        }
        change = np.zeros_like(price)
        if len(adjusted) > 1:
            change[1:] = adjusted[1:] / adjusted[:-1] - 1.0
        values["change"] = change

        start_index = start_pos
        for field_name in QLIB_FIELDS:
            path = field_path(provider_dir, symbol, field_name)
            if not dry_run and path.is_file():
                old_start = read_header(path)
                old_len = len(read_values(path))
                if old_start is not None and start_index <= old_start + old_len:
                    backup = _backup(path, stamp)
                    if backup:
                        result.backed_up.append(backup)
            if not dry_run:
                write_field(path, start_index, values[field_name])
        result.symbols += 1
        result.synced_symbols.append(symbol)
        result.rows_written += len(dates)

        start_day, end_day = next(d for d in dates_aligned if d), next(d for d in reversed(dates_aligned) if d)
        old = instruments.get(symbol)
        if old:
            instruments[symbol] = (min(old[0], start_day), max(old[1], end_day))
        else:
            instruments[symbol] = (start_day, end_day)

    # 4) 写日历与标的表
    if not dry_run:
        write_calendar(provider_dir, merged_calendar)
        write_instruments(provider_dir, instruments)
        _update_universe_files(provider_dir, instruments, provider, base)
    result.calendar_added = len(appendable)
    return result


def verify_provider(provider_dir: Path, sample: int = 5) -> dict:
    """校验 qlib 数据目录的健康度。

    检查项：日历是否单调递增、每只标的的行数是否与日历对齐、factor 是否非零。
    """
    provider_dir = Path(provider_dir)
    calendar = read_calendar(provider_dir)
    issues: list[str] = []
    if not calendar:
        return {"ok": False, "issues": ["日历文件缺失或为空"], "n_calendar": 0, "n_symbols": 0}

    if calendar != sorted(calendar):
        issues.append("日历未按日期升序")
    if len(set(calendar)) != len(calendar):
        issues.append("日历存在重复日期")

    index = {day: i for i, day in enumerate(calendar)}
    instruments = read_instruments(provider_dir)
    checked = 0
    bad_rows = 0
    zero_factor = 0
    for symbol, (start, end) in list(instruments.items())[: max(sample, 1) * 20]:
        path = field_path(provider_dir, symbol, "close")
        if not path.is_file():
            issues.append(f"{symbol}: close.day.bin 缺失")
            continue
        head = read_header(path)
        values = read_values(path)
        if head is None:
            issues.append(f"{symbol}: 文件头异常")
            continue
        # 行数**不能超过**日历区间内的交易日数（停牌会让它更少，不是错）
        if start in index and end in index:
            span = index[end] - index[start] + 1
            if len(values) > span:
                bad_rows += 1
        # 末行不能越过日历末尾
        if head + len(values) - 1 > len(calendar) - 1:
            bad_rows += 1
        factor_path = field_path(provider_dir, symbol, "factor")
        if factor_path.is_file():
            factors = read_values(factor_path)
            if np.any(factors == 0):
                zero_factor += 1
        checked += 1
    if bad_rows:
        issues.append(f"{bad_rows} 只标的的行数与日历区间不一致")
    if zero_factor:
        issues.append(f"{zero_factor} 只标的的 factor 存在 0 值")

    return {
        "ok": not issues,
        "issues": issues,
        "n_calendar": len(calendar),
        "n_symbols": len(instruments),
        "checked": checked,
    }


def dump_manifest(path: Path, payload: dict) -> Path:
    """写一份同步清单（可追溯）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    return path


UNIVERSE_INDEX_MAP = {
    "csi300": "000300",
    "csi500": "000905",
    "csi100": "000903",
}


def _update_universe_files(
    provider_dir: Path,
    instruments: dict[str, tuple[str, str]],
    provider: str,
    base: Path | None = None,
) -> list[str]:
    """更新指数成分文件（csi300.txt 等）。

    两件事：
    1. 已有成分的**结束日期**延长到该标的数据的最后一天（否则 qlib 不会把新日期
       算进该指数的区间）；
    2. 把当前成分股里**尚未收录**的标的补进去（起始日期 = 它在 all.txt 里的起点）。

    成分股清单来自原始层的 ``constituents/<index>.txt``（由 fetch 阶段写入）。
    """
    from tidequant.data.raw_store import read_constituents

    updated: list[str] = []
    for universe, index_code in UNIVERSE_INDEX_MAP.items():
        path = Path(provider_dir) / "instruments" / f"{universe}.txt"
        if not path.is_file():
            continue
        entries = read_instruments(provider_dir, f"{universe}.txt")
        for symbol, (start, end) in list(entries.items()):
            if symbol in instruments:
                new_end = max(end, instruments[symbol][1])
                if new_end != end:
                    entries[symbol] = (start, new_end)
        for symbol in read_constituents(provider, index_code, base):
            if symbol in instruments and symbol not in entries:
                entries[symbol] = instruments[symbol]
        write_instruments(provider_dir, entries, name=f"{universe}.txt")
        updated.append(str(path))
    return updated
