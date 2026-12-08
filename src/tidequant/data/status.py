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
    return status


def default_provider_dir() -> Path:
    """默认的 qlib A 股数据目录。"""
    return Path.home() / ".qlib" / "qlib_data" / "cn_data"


def summarize(status: DataStatus) -> str:
    """把体检结果整理成可读文本。"""
    lines = [
        f"数据目录: {status.provider_dir}",
        f"覆盖区间: {status.start} ~ {status.end}（{status.n_days} 个交易日）",
        f"标的数量: {status.n_symbols}",
    ]
    stale = status.stale_days()
    if stale.days >= 0:
        lines.append(f"距今: {stale.days} 个自然日没有新数据")
    missing = status.missing_calendar_days()
    if missing:
        lines.append(f"疑似缺失的工作日: {len(missing)} 个（最近: {missing[-1]}）")
    for warning in status.warnings:
        lines.append(f"⚠ {warning}")
    return "\n".join(lines)
