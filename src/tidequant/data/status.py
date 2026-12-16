"""数据体检：现有 qlib 数据覆盖到哪、缺多少、能不能用。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from tidequant.data.sync import read_calendar, read_instruments


@dataclass
class DataStatus:
    """一次体检的结果。"""

    provider_dir: Path
    calendar: list[str] = field(default_factory=list)
    instruments: dict[str, tuple[str, str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    n_data_symbols: int | None = None
    stale_symbols: list[str] = field(default_factory=list)

    @property
    def start(self) -> str:
        return self.calendar[0] if self.calendar else "—"

    @property
    def end(self) -> str:
        return self.calendar[-1] if self.calendar else "—"

    @property
    def n_days(self) -> int:
        return len(self.calendar)

    @property
    def n_symbols(self) -> int:
        return len(self.instruments)

    @property
    def actual_n_symbols(self) -> int | None:
        """**实际有特征文件**的标的数（None = 没查）。"""
        return self.n_data_symbols

    def stale_days(self, today: datetime | None = None) -> int:
        """距今多少个自然日没有新数据。"""
        if not self.calendar:
            return -1
        last = datetime.strptime(self.calendar[-1], "%Y-%m-%d")
        return (today or datetime.now()) - last

    def missing_calendar_days(self, since: str | None = None) -> list[str]:
        """从 ``since``（默认最后一天）到今天之间的缺失交易日（粗略：按工作日估计）。"""
        if not self.calendar:
            return []
        last = datetime.strptime(self.calendar[-1], "%Y-%m-%d")
        begin = datetime.strptime(since, "%Y-%m-%d") if since else last
        end = datetime.now()
        missing = []
        day = begin + timedelta(days=1)
        while day <= end:
            if day.weekday() < 5:  # 只粗略排除周末
                missing.append(day.strftime("%Y-%m-%d"))
            day += timedelta(days=1)
        return missing


def check_provider(provider_dir: Path) -> DataStatus:
    """体检一个 qlib 数据目录。"""
    provider_dir = Path(provider_dir)
    status = DataStatus(provider_dir=provider_dir)
    if not provider_dir.is_dir():
        status.warnings.append(f"目录不存在: {provider_dir}")
        return status
    status.calendar = read_calendar(provider_dir)
    status.instruments = read_instruments(provider_dir)
    if not status.calendar:
        status.warnings.append("缺少日历文件 calendars/day.txt")
    if not status.instruments:
        status.warnings.append("缺少标的文件 instruments/all.txt")
    if status.calendar and status.calendar != sorted(status.calendar):
        status.warnings.append("日历未按日期升序")

    # ⚠ instruments 声明的标的数 vs **实际有特征文件**的标的数
    #   （常见于从旧数据集复制目录后同步：all.txt 留着旧的清单，
    #    csi100/csi500 变成 0 字节，但 features/ 里只有真正同步过的那批）
    features = provider_dir / "features"
    if features.is_dir():
        actual = len([p for p in features.iterdir() if p.is_dir() and any(p.iterdir())])
        status.n_data_symbols = actual
        if status.instruments and actual and abs(actual - status.n_symbols) > max(5, actual * 0.05):
            status.warnings.append(
                f"instruments 声明 {status.n_symbols} 只，实际有数据 {actual} 只 —— "
                "股票池清单与数据不一致（可能是从旧数据集复制目录后同步的残留）"
            )

    # ⚠ **非本次口径的残留数据**：features/ 里存在但不在同步清单里的标的
    #   （从旧数据集复制目录时最常见 ⇒ 目录里混着两种口径的数据）
    symbol_list = provider_dir / "tidequant_synced_symbols.txt"
    if features.is_dir() and symbol_list.is_file():
        synced = {line.strip().lower() for line in symbol_list.read_text(encoding="utf-8").splitlines() if line.strip()}
        stale = sorted(
            p.name.lower()
            for p in features.iterdir()
            if p.is_dir() and any(p.iterdir()) and p.name.lower() not in synced
        )
        status.stale_symbols = stale
        if stale:
            status.warnings.append(
                f"有 {len(stale)} 只标的不是本次同步的口径（features/ 里有但不在同步清单里）"
                f"—— 目录里混着旧数据，用 universe=all 跑就会拿到混合口径"
            )
    return status


def default_provider_dir() -> Path:
    """默认的 qlib A 股数据目录（旧的混合来源数据集，仅作兼容）。"""
    return Path.home() / ".qlib" / "qlib_data" / "cn_data"


def canonical_provider_dir() -> Path:
    """规范数据集目录：单一来源 + point-in-time 因子。

    这是**当前所有结论的依据**（见 docs/METHODOLOGY.md §14）。
    旧的 ``cn_data`` 混合来源且有日历错位，其结论已作废。
    """
    return Path.home() / ".qlib" / "qlib_data" / "cn_data_pit"


def summarize(status: DataStatus) -> str:
    """把体检结果整理成可读文本。"""
    lines = [
        f"数据目录: {status.provider_dir}",
        f"覆盖区间: {status.start} ~ {status.end}（{status.n_days} 个交易日）",
        f"标的数量: {status.n_symbols}",
    ]
    if status.actual_n_symbols is not None:
        lines.append(f"实际有数据的标的: {status.actual_n_symbols}")
    if status.stale_symbols:
        preview = ", ".join(status.stale_symbols[:5])
        lines.append(f"非本次口径的残留: {len(status.stale_symbols)} 只（例: {preview}）")
    stale = status.stale_days()
    if stale.days >= 0:
        lines.append(f"距今: {stale.days} 个自然日没有新数据")
    missing = status.missing_calendar_days()
    if missing:
        lines.append(f"疑似缺失的工作日: {len(missing)} 个（最近: {missing[-1]}）")
    for warning in status.warnings:
        lines.append(f"⚠ {warning}")
    return "\n".join(lines)
