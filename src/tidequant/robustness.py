"""多窗口 + 多 seed 的样本外稳健性检验。

纪律：每个窗口内部仍是 train -> valid -> test 三段（valid 只用于 early stopping，
test 只用于评估）；各窗口的 test 段互不重叠；跨窗口不做任何参数选择。
"""

from __future__ import annotations

import pandas as pd

from tidequant.config import ExperimentConfig, WalkForwardConfig


def _span(start: pd.Timestamp, years: int) -> list[str]:
    """从 start 起算 years 年的闭区间 [start, start+years-1day]。"""
    if years <= 0:
        return [start.strftime("%Y-%m-%d"), start.strftime("%Y-%m-%d")]
    end = start + pd.DateOffset(years=years) - pd.Timedelta(days=1)
    return [start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")]


def generate_windows(wf: WalkForwardConfig) -> list[dict]:
    """按 walk-forward 规则生成窗口。

    从 ``wf.start`` 开始，train -> valid -> test 依次占用指定年数，然后整体前进
    ``wf.step_years``；test 段超出 ``wf.end`` 时停止。
    """
    if wf.step_years <= 0:
        raise ValueError("walk_forward.step_years 必须为正数")
    cursor = pd.Timestamp(wf.start)
    end_limit = pd.Timestamp(wf.end) if wf.end else None
    windows: list[dict] = []
    while True:
        train = _span(cursor, wf.train_years)
        valid_start = pd.Timestamp(train[1]) + pd.Timedelta(days=1)
        valid = _span(valid_start, wf.valid_years)
        test_start = (
            pd.Timestamp(valid[1]) + pd.Timedelta(days=1) if wf.valid_years > 0 else valid_start
        )
        test = _span(test_start, wf.test_years)
        if end_limit is not None and pd.Timestamp(test[1]) > end_limit:
            break
        windows.append({"train": train, "valid": valid, "test": test})
        cursor = cursor + pd.DateOffset(years=wf.step_years)
    return windows


def resolve_windows(cfg: ExperimentConfig) -> list[dict]:
    """显式 ``windows`` 优先，否则按 ``walk_forward`` 规则生成。"""
    if cfg.robust.windows:
        windows = [dict(w) for w in cfg.robust.windows]
    elif cfg.robust.walk_forward is not None:
        windows = generate_windows(cfg.robust.walk_forward)
    else:
        raise ValueError("没有可用的检验窗口：请配置 robust.windows 或 robust.walk_forward")
    _assert_disjoint(windows)
    return windows


def _assert_disjoint(windows: list[dict]) -> None:
    """校验各窗口的 test 段互不重叠。"""
    spans = sorted((w["test"][0], w["test"][1]) for w in windows)
    for (_, earlier_end), (later_start, _) in zip(spans, spans[1:], strict=False):
        if later_start <= earlier_end:
            raise ValueError(f"各窗口的 test 段必须互不重叠，但 {later_start} 与 {earlier_end} 重叠")
