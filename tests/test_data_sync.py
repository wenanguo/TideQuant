"""数据同步的契约测试：假 provider → 原始层 → qlib 目录 → 校验。

重点验证**拼接处没有价格断层**（增量追加必须用与历史相同的锚点）。
"""

import numpy as np
import pandas as pd
import pytest

from tidequant.data.qlib_bin import field_path, read_values, write_field
from tidequant.data.raw_store import write_bars
from tidequant.data.sync import read_calendar, read_instruments, sync_provider, verify_provider

SYMBOL = "SH600000"


def _make_qlib_dir(tmp_path, days, close_values, factor_values):
    """造一个已存在的 qlib 数据目录（首日锚点归一化：qlib_close[0]=1, qlib_factor[0]=1）。"""
    provider_dir = tmp_path / "cn_data"
    (provider_dir / "calendars").mkdir(parents=True)
    (provider_dir / "instruments").mkdir(parents=True)
    (provider_dir / "calendars" / "day.txt").write_text("\n".join(days) + "\n", encoding="utf-8")
    (provider_dir / "instruments" / "all.txt").write_text(f"{SYMBOL}\t{days[0]}\t{days[-1]}\n", encoding="utf-8")
    # qlib 口径：qlib_close[t] = P[t]×f[t] / (P[0]×f[0])，qlib_factor[t] = f[t]/f[0]
    price = np.asarray(close_values, dtype=float)
    factor = np.asarray(factor_values, dtype=float)
    base = price[0] * factor[0]
    q_close = price * factor / base
    q_factor = factor / factor[0]
    for name, values in (
        ("open", q_close),
        ("high", q_close),
        ("low", q_close),
        ("close", q_close),
        ("volume", np.full(len(days), 1000.0)),
        ("factor", q_factor),
    ):
        write_field(field_path(provider_dir, SYMBOL, name), 0, values)
    return provider_dir


def test_sync_appends_new_rows_without_price_jump(tmp_path):
    """增量追加后，历史与新段之间不能出现价格断层（锚点必须一致）。

    provider 契约：**原始价 P[t]** + **point-in-time 因子 f(t)**；
    qlib 口径：qlib_close = P×f（首日归一化为 1），qlib_factor = f（首日为 1）。
    """
    days = ["2020-01-02", "2020-01-03", "2020-01-06"]
    close = [10.0, 10.5, 11.0]
    factor = [1.0, 1.0, 1.0]
    provider_dir = _make_qlib_dir(tmp_path, days, close, factor)

    # 新抓的两天（含与历史重叠的 01-06，以及新的一天 01-07）
    raw_dir = tmp_path / "raw"
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": ["2020-01-06", "2020-01-07"],
                "open": [11.0, 11.5],
                "high": [11.2, 11.7],
                "low": [10.9, 11.3],
                "close": [11.0, 11.5],
                "volume": [1200.0, 1300.0],
                "factor": [1.0, 1.0],
            }
        ),
        base=raw_dir,
    )

    result = sync_provider("test", provider_dir, base=raw_dir)
    assert result.symbols == 1
    assert result.calendar_added == 1  # 只追加了 01-07

    values = read_values(field_path(provider_dir, SYMBOL, "close"))
    assert len(values) == 4
    # 历史三天的值不变
    assert values[0] == pytest.approx(1.0, rel=1e-5)
    assert values[1] == pytest.approx(1.05, rel=1e-5)
    # 拼接处：01-06 的值应与历史一致（重叠日以新数据为准，且口径相同 → 不变）
    assert values[2] == pytest.approx(1.10, rel=1e-5)
    # 新的一天应接在后面，且连续（不是跳到 1/11 那种断层）
    assert values[3] == pytest.approx(1.15, rel=1e-5)


def test_sync_rescales_when_provider_anchor_differs(tmp_path):
    """provider 的后复权锚点与历史不同时，必须按重叠日比例换算，否则断层。"""
    days = ["2020-01-02", "2020-01-03"]
    close = [10.0, 10.5]
    factor = [1.0, 1.0]
    provider_dir = _make_qlib_dir(tmp_path, days, close, factor)

    # 新数据用的是**另一个锚点**（整体差 2 倍）→ 模拟 provider 复权基准变化
    raw_dir = tmp_path / "raw"
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": ["2020-01-03", "2020-01-06"],
                "open": [21.0, 22.0],
                "high": [21.2, 22.2],
                "low": [20.9, 21.8],
                "close": [21.0, 22.0],
                "volume": [1200.0, 1300.0],
                "factor": [2.0, 2.0],
            }
        ),
        base=raw_dir,
    )
    sync_provider("test", provider_dir, base=raw_dir)
    values = read_values(field_path(provider_dir, SYMBOL, "close"))
    # 01-03 重叠日：换算后应与历史一致（≈1.05），而不是 2.1
    assert values[1] == pytest.approx(1.05, rel=1e-4)
    # 新的一天接在后面，连续
    assert values[2] == pytest.approx(1.10, rel=1e-4)


def test_sync_skips_dates_missing_from_calendar_middle(tmp_path):
    """落在日历中段、且不在日历里的日期要跳过（否则会让所有 bin 错位）。"""
    days = ["2020-01-02", "2020-01-06"]
    provider_dir = _make_qlib_dir(tmp_path, days, [10.0, 10.5], [1.0, 1.0])
    raw_dir = tmp_path / "raw"
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": ["2020-01-03"],  # 不在日历、又在日历中段
                "open": [10.1],
                "high": [10.3],
                "low": [10.0],
                "close": [10.2],
                "volume": [1200.0],
                "factor": [1.0],
            }
        ),
        base=raw_dir,
    )
    result = sync_provider("test", provider_dir, base=raw_dir)
    assert result.calendar_added == 0
    assert any("中段" in w for w in result.warnings)
    assert read_calendar(provider_dir) == days


def test_sync_updates_instruments_range(tmp_path):
    days = ["2020-01-02"]
    provider_dir = _make_qlib_dir(tmp_path, days, [10.0], [1.0])
    raw_dir = tmp_path / "raw"
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-07"],
                "open": [10.0, 10.4],
                "high": [10.2, 10.6],
                "low": [9.9, 10.3],
                "close": [10.0, 10.5],
                "volume": [1000.0, 1100.0],
                "factor": [1.0, 1.0],
            }
        ),
        base=raw_dir,
    )
    sync_provider("test", provider_dir, base=raw_dir)
    instruments = read_instruments(provider_dir)
    assert instruments[SYMBOL] == ("2020-01-02", "2020-01-07")


def test_verify_detects_missing_calendar(tmp_path):
    provider_dir = _make_qlib_dir(tmp_path, ["2020-01-02"], [10.0], [1.0])
    result = verify_provider(provider_dir)
    assert result["ok"] is True
    (provider_dir / "calendars" / "day.txt").unlink()
    result = verify_provider(provider_dir)
    assert result["ok"] is False


def test_sync_replace_covered_uses_new_anchor(tmp_path):
    """新数据完全覆盖旧数据时，用新数据自己的锚点重写（数据统一的关键）。"""
    from tidequant.data.sync import sync_provider

    provider_dir = tmp_path / "cn_data"
    (provider_dir / "calendars").mkdir(parents=True)
    (provider_dir / "instruments").mkdir(parents=True)
    calendar = ["2019-01-02", "2019-01-03", "2020-01-02", "2020-01-03"]
    (provider_dir / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    (provider_dir / "instruments" / "all.txt").write_text(f"{SYMBOL}\t2019-01-02\t2020-01-03\n", encoding="utf-8")
    # 旧数据只覆盖后两天（Yahoo 段）
    old_close = np.array([10.0, 10.5], dtype="float32")
    for name, values in (
        ("open", old_close),
        ("high", old_close),
        ("low", old_close),
        ("close", old_close),
        ("volume", np.full(2, 100.0, dtype="float32")),
        ("factor", np.ones(2, dtype="float32")),
    ):
        write_field(field_path(provider_dir, SYMBOL, name), 2, values)

    raw_dir = tmp_path / "raw"
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": calendar,
                "open": [9.0, 9.5, 10.0, 10.5],
                "high": [9.0, 9.5, 10.0, 10.5],
                "low": [9.0, 9.5, 10.0, 10.5],
                "close": [9.0, 9.5, 10.0, 10.5],
                "volume": [100.0] * 4,
                "factor": [1.0] * 4,
            }
        ),
        base=raw_dir,
    )
    sync_provider("test", provider_dir, base=raw_dir, replace_covered=True)
    values = read_values(field_path(provider_dir, SYMBOL, "close"))
    # 用新数据自己的锚点：首日为 1
    assert len(values) == 4
    assert values[0] == pytest.approx(1.0, rel=1e-5)
    assert values[-1] == pytest.approx(10.5 / 9.0, rel=1e-5)


def test_sync_aligns_to_calendar_positions_not_trading_days(tmp_path):
    """qlib 的 bin 按**日历位置**存储 —— 标的某天无数据时必须填 NaN，不能整体错位。

    回归：曾经按「标的实际交易日」逐行写入，遇到停牌日后所有后续日期都错位一天。
    """
    from tidequant.data.sync import sync_provider

    provider_dir = tmp_path / "cn_data"
    (provider_dir / "calendars").mkdir(parents=True)
    (provider_dir / "instruments").mkdir(parents=True)
    calendar = ["2020-01-02", "2020-01-03", "2020-01-06", "2020-01-07"]
    (provider_dir / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    (provider_dir / "instruments" / "all.txt").write_text(f"{SYMBOL}\t2020-01-02\t2020-01-07\n", encoding="utf-8")

    raw_dir = tmp_path / "raw"
    # 标的在 01-03 停牌（无数据）
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-06", "2020-01-07"],
                "open": [10.0, 11.0, 12.0],
                "high": [10.0, 11.0, 12.0],
                "low": [10.0, 11.0, 12.0],
                "close": [10.0, 11.0, 12.0],
                "volume": [100.0, 110.0, 120.0],
                "factor": [1.0, 1.0, 1.0],
            }
        ),
        base=raw_dir,
    )
    sync_provider("test", provider_dir, base=raw_dir)
    values = read_values(field_path(provider_dir, SYMBOL, "close"))
    assert len(values) == 4
    assert values[0] == pytest.approx(1.0, rel=1e-5)
    assert np.isnan(values[1])  # 01-03 停牌 → NaN
    assert values[2] == pytest.approx(1.1, rel=1e-5)  # 01-06 仍在正确位置
    assert values[3] == pytest.approx(1.2, rel=1e-5)


def test_sync_preserves_universe_files(tmp_path):
    """回归：sync 不得清空指数成分文件。

    曾因 ``read_instruments`` 硬编码读 all.txt、忽略传入路径，导致每次 sync 都把
    csi300.txt 写成空文件 —— 数据集随即失去 universe，训练报 "Empty data from dataset"。
    """
    from tidequant.data.sync import sync_provider

    provider_dir = tmp_path / "cn_data"
    (provider_dir / "calendars").mkdir(parents=True)
    (provider_dir / "instruments").mkdir(parents=True)
    calendar = ["2020-01-02", "2020-01-03", "2020-01-06"]
    (provider_dir / "calendars" / "day.txt").write_text("\n".join(calendar) + "\n", encoding="utf-8")
    (provider_dir / "instruments" / "all.txt").write_text(f"{SYMBOL}\t2020-01-02\t2020-01-06\n", encoding="utf-8")
    universe = provider_dir / "instruments" / "csi300.txt"
    universe.write_text(f"{SYMBOL}\t2020-01-02\t2020-01-06\n", encoding="utf-8")

    raw_dir = tmp_path / "raw"
    write_bars(
        "test",
        SYMBOL,
        pd.DataFrame(
            {
                "date": ["2020-01-02", "2020-01-03", "2020-01-06"],
                "open": [10.0, 10.5, 11.0],
                "high": [10.0, 10.5, 11.0],
                "low": [10.0, 10.5, 11.0],
                "close": [10.0, 10.5, 11.0],
                "volume": [100.0, 110.0, 120.0],
                "factor": [1.0, 1.0, 1.0],
            }
        ),
        base=raw_dir,
    )
    sync_provider("test", provider_dir, base=raw_dir)
    assert universe.is_file()
    assert SYMBOL in universe.read_text(encoding="utf-8")
