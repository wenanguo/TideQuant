"""具体的数据渠道实现。

- **Baostock**（默认）：免注册免 token；``query_daily_history_k_AStock`` 可按日取全市场，
  天然适合增量；``query_history_k_data_plus`` 取单只长历史。
- **AKShare**（备选）：``stock_zh_a_hist_sina`` 取单只日线（新浪源比东财线稳）。
- **Tushare**（需 token）：只做可用性检测与申请指引，抓取需 2000 积分拿复权因子。

抓取一律**串行 + 小延迟**：上游（尤其东财）对并发敏感，批量并发会被限流封禁。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from tidequant.data.base import BAR_COLUMNS, Provider, ProviderError


class BaostockProvider(Provider):
    """Baostock 渠道（默认）。"""

    name = "baostock"
    description = "免费、免注册；按日可取全市场，适合增量更新"
    requires = ["pip:baostock"]

    def __init__(self, delay: float = 0.3) -> None:
        super().__init__(delay)
        self._logged_in = False

    # -- 登录 -------------------------------------------------------------
    def _login(self) -> None:
        if self._logged_in:
            return
        try:
            import baostock as bs
        except ImportError as exc:  # pragma: no cover - 取决于环境
            raise ProviderError("缺少 baostock（pip install baostock）") from exc
        result = bs.login()
        if result.error_code != "0":
            raise ProviderError(f"baostock 登录失败: {result.error_msg}")
        self._logged_in = True

    # -- 数据 -------------------------------------------------------------
    def trading_calendar(self, start: str, end: str) -> list[str]:
        self._login()
        import baostock as bs

        self._sleep()
        rs = bs.query_trade_dates(start_date=start, end_date=end)
        if rs.error_code != "0":
            raise ProviderError(f"baostock 日历查询失败: {rs.error_msg}")
        days = []
        while rs.next():
            row = rs.get_row_data()
            if row[1] == "1":  # is_trading_day
                days.append(row[0])
        return days

    def instruments(self) -> list[str]:
        self._login()
        import baostock as bs

        self._sleep()
        rs = bs.query_all_stock(day="2020-01-02")
        if rs.error_code != "0":
            raise ProviderError(f"baostock 标的查询失败: {rs.error_msg}")
        symbols = []
        while rs.next():
            row = rs.get_row_data()
            code = row[1]
            if code.startswith(("sh.", "sz.")):
                symbols.append(self._normalize_symbol(code[3:]))
        return sorted(set(symbols))

    def index_constituents(self, index_code: str) -> list[str]:
        self._login()
        import baostock as bs

        self._sleep()
        rs = bs.query_hs300_stocks()
        if rs.error_code != "0":
            return []
        out = []
        while rs.next():
            row = rs.get_row_data()
            if row[1]:
                out.append(self._normalize_symbol(row[1]))
        return sorted(set(out))

    def daily_bars(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        """取单只标的的**后复权**日线（后复权的历史价格不随新数据改变）。"""
        self._login()
        import baostock as bs

        code = symbol.lower().replace("sh", "sh.").replace("sz", "sz.").replace("bj", "bj.")
        fields = "date,open,high,low,close,volume"
        self._sleep()
        rs = bs.query_history_k_data_plus(
            code,
            fields,
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            frequency="d",
            adjustflag="1",  # 1 = 后复权
        )
        if rs.error_code != "0":
            raise ProviderError(f"baostock 行情查询失败({symbol}): {rs.error_msg}")
        rows = []
        while rs.next():
            row = rs.get_row_data()
            if not row[0]:
                continue
            rows.append(
                {
                    "date": row[0],
                    "open": self._to_float(row[1]),
                    "high": self._to_float(row[2]),
                    "low": self._to_float(row[3]),
                    "close": self._to_float(row[4]),
                    "volume": self._to_float(row[5]),
                }
            )
        frame = pd.DataFrame(rows, columns=["date", "open", "high", "low", "close", "volume"])
        if frame.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)

        # 复权因子 = 后复权价 / 不复权价（用 baostock 的复权因子接口）
        factors = self._adjust_factors(code, start, end)
        frame["factor"] = frame["date"].map(factors)
        frame["factor"] = frame["factor"].fillna(1.0)
        return frame[BAR_COLUMNS]

    def _adjust_factors(self, code: str, start: str, end: str) -> dict[str, float]:
        """复权因子（后复权价 / 不复权价）。"""
        import baostock as bs

        self._sleep()
        rs = bs.query_adjust_factor(
            code=code,
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
        )
        if rs.error_code != "0":
            return {}
        out: dict[str, float] = {}
        while rs.next():
            row = rs.get_row_data()
            try:
                fore = float(row[4])
                back = float(row[5])
            except (TypeError, ValueError, IndexError):
                continue
            if back:
                out[row[0]] = fore / back
        return out

    def daily_market(self, date: str) -> pd.DataFrame:
        """取**某一天全市场**的日线（增量更新的主力接口）。"""
        self._login()
        import baostock as bs

        self._sleep()
        rs = bs.query_daily_history_k_AStock(code=date)  # noqa: F841 - 兼容不同版本签名
        if rs is None:
            return pd.DataFrame(columns=BAR_COLUMNS)
        rows = []
        while rs.next():
            row = rs.get_row_data()
            if not row[0]:
                continue
            rows.append(
                {
                    "symbol": self._normalize_symbol(str(row[1])[2:]),
                    "date": row[0],
                    "open": self._to_float(row[2]),
                    "high": self._to_float(row[3]),
                    "low": self._to_float(row[4]),
                    "close": self._to_float(row[5]),
                    "volume": self._to_float(row[6]),
                }
            )
        return pd.DataFrame(rows)


class AkshareProvider(Provider):
    """AKShare 渠道（备选）：覆盖广，但抓网页、易被上游限流。"""

    name = "akshare"
    description = "免费、免 token；覆盖最广（行业/财务/宏观），但并发批量会被限流"
    requires = ["pip:akshare"]

    def trading_calendar(self, start: str, end: str) -> list[str]:
        try:
            import akshare as ak
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("缺少 akshare（pip install akshare）") from exc
        # 1.20.45 起 tool_trade_date_hist_sina 改名为 calendar_trade_date_hist_sina
        getter = getattr(ak, "calendar_trade_date_hist_sina", None) or getattr(ak, "tool_trade_date_hist_sina", None)
        if getter is None:
            raise ProviderError("akshare 未提供交易日历接口")
        frame = getter()
        if frame is None or frame.empty:
            raise ProviderError("akshare 交易日历为空")
        column = "trade_date" if "trade_date" in frame.columns else frame.columns[0]
        days = [str(d) for d in frame[column].astype(str)]
        return [d for d in days if start <= d <= end]

    def instruments(self) -> list[str]:
        try:
            import akshare as ak
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("缺少 akshare（pip install akshare）") from exc
        frame = ak.stock_info_a_code_name()
        return sorted({self._normalize_symbol(str(code)) for code in frame["code"]})

    def index_constituents(self, index_code: str) -> list[str]:
        try:
            import akshare as ak
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("缺少 akshare（pip install akshare）") from exc
        self._sleep()
        frame = ak.index_stock_cons_csindex(symbol=index_code)
        if frame is None or frame.empty:
            return []
        column = next((c for c in ("成分券代码", "股票代码", "code") if c in frame.columns), None)
        if column is None:
            return []
        return sorted({self._normalize_symbol(str(code)) for code in frame[column]})

    def daily_bars(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        try:
            import akshare as ak
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("缺少 akshare（pip install akshare）") from exc
        self._sleep()
        raw = symbol.lower()
        # 1.20+ 的新浪接口要求带交易所前缀（sh600000 / sz000001 / bj920000）
        if not raw.startswith(("sh", "sz", "bj")):
            raw = ("sh" if symbol.upper().startswith("SH") else "sz") + raw[2:]

        if _is_index(symbol):
            # 指数没有复权，走指数专用接口
            frame = ak.index_zh_daily_sina(symbol=raw)
            if frame is None or frame.empty:
                return pd.DataFrame(columns=BAR_COLUMNS)
            out = pd.DataFrame(
                {
                    "date": frame["date"].astype(str),
                    "open": frame["open"].astype(float),
                    "high": frame["high"].astype(float),
                    "low": frame["low"].astype(float),
                    "close": frame["close"].astype(float),
                    "volume": frame["volume"].astype(float),
                    "factor": 1.0,
                }
            )
            out = out[(out["date"] >= start) & (out["date"] <= end)]
            return out[BAR_COLUMNS]

        frame = ak.stock_zh_a_hist_sina(
            symbol=raw,
            period="daily",
            start_date=start.replace("-", ""),
            end_date=end.replace("-", ""),
            adjust="",
        )
        if frame is None or frame.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)
        out = pd.DataFrame(
            {
                "date": frame["date"].astype(str),
                "open": frame["open"].astype(float),
                "high": frame["high"].astype(float),
                "low": frame["low"].astype(float),
                "close": frame["close"].astype(float),
                "volume": frame["volume"].astype(float),
            }
        )
        # point-in-time 因子（只累计该日之前的分红）—— 不用 AKShare 的 hfq：
        # 后复权价含**未来**分红信息，其水平在未来会变；由 hfq/不复权 反推的因子
        # 也不是真因子（两个序列口径不一致）。
        out["factor"] = point_in_time_factors(ak, raw, out["date"].tolist())
        return out[BAR_COLUMNS]


class TushareProvider(Provider):
    """Tushare Pro 渠道（需 token + 积分）。"""

    name = "tushare"
    description = "需注册 token；复权因子需 2000 积分，批量按交易日切片最省心"
    requires = ["pip:tushare", "env:TUSHARE_TOKEN"]

    def trading_calendar(self, start: str, end: str) -> list[str]:
        frame = self._pro().trade_cal(exchange="SSE", start_date=start.replace("-", ""), end_date=end.replace("-", ""))
        return [str(d) for d in frame["cal_date"][frame["is_open"] == 1]]

    def instruments(self) -> list[str]:
        frame = self._pro().stock_basic(exchange="", list_status="L", fields="ts_code")
        return sorted(self._normalize_symbol(str(code)) for code in frame["ts_code"])

    def daily_bars(self, symbol: str, start: str, end: str) -> pd.DataFrame:
        pro = self._pro()
        code = symbol.lower()
        daily = pro.daily(ts_code=code, start_date=start.replace("-", ""), end_date=end.replace("-", ""))
        if daily is None or daily.empty:
            return pd.DataFrame(columns=BAR_COLUMNS)
        adj = pro.adj_factor(ts_code=code, start_date=start.replace("-", ""), end_date=end.replace("-", ""))
        factors = (
            dict(zip(adj["trade_date"].astype(str), adj["adj_factor"].astype(float), strict=True))
            if adj is not None
            else {}
        )
        daily = daily.sort_values("trade_date")
        out = pd.DataFrame(
            {
                "date": daily["trade_date"].astype(str),
                "open": daily["open"].astype(float),
                "high": daily["high"].astype(float),
                "low": daily["low"].astype(float),
                "close": daily["close"].astype(float),
                "volume": daily["vol"].astype(float),
                "factor": daily["trade_date"].astype(str).map(factors).fillna(1.0),
            }
        )
        return out[BAR_COLUMNS]

    def _pro(self) -> Any:
        import os

        try:
            import tushare as ts
        except ImportError as exc:  # pragma: no cover
            raise ProviderError("缺少 tushare（pip install tushare）") from exc
        token = os.environ.get("TUSHARE_TOKEN")
        if not token:
            raise ProviderError("缺少环境变量 TUSHARE_TOKEN")
        ts.set_token(token)
        return ts.pro_api()


PROVIDERS = {
    "baostock": BaostockProvider,
    "akshare": AkshareProvider,
    "akshare_pit": AkshareProvider,  # 同一实现，独立的原始层目录（便于重建数据集）
    "tushare": TushareProvider,
}

DEFAULT_PROVIDER = "baostock"


def get_provider(name: str, **kwargs: Any) -> Provider:
    """按名字取 provider 实例。"""
    if name not in PROVIDERS:
        raise ProviderError(f"未知渠道: {name}（可用: {', '.join(PROVIDERS)}）")
    return PROVIDERS[name](**kwargs)


def list_providers() -> list[Provider]:
    """列出所有 provider 实例（用于 `tq data sources`）。"""
    return [cls() for cls in PROVIDERS.values()]


def point_in_time_factors(ak, symbol: str, dates: list[str]) -> list[float]:
    """构造 **point-in-time** 复权因子：只累计**该日之前**已发生的分红/送转。

    AKShare 的 ``hfq-factor`` 接口给的是「以最新为基准」的累计因子 —— 用它做回测
    特征会引入**前视偏差**（今天的分红信息会改写 2014 年的价格水平）。

    这里从分红事件自己累乘：factor(t) = Π{该事件乘子 : 事件日 ≤ t}，
    于是 ``原始价 = $close / $factor`` 严格成立，且任一时点只用到当时已知的信息。
    """
    try:
        events = ak.stock_zh_a_hist_sina(
            symbol=symbol, period="daily", start_date="19900101", end_date="20991231", adjust="hfq-factor"
        )
    except Exception:  # noqa: BLE001 - 拿不到分红事件就退化为不复权
        return [1.0] * len(dates)
    if events is None or events.empty or "hfq_factor" not in events.columns:
        return [1.0] * len(dates)

    events = events.copy()
    events["date"] = events["date"].astype(str)
    events["factor"] = events["hfq_factor"].astype(float)
    # 接口给的是累计因子（以最新为基准），每个事件的乘子 = 该事件因子 / 后一事件因子
    events = events.sort_values("date").reset_index(drop=True)
    factors = events["factor"].tolist()
    event_dates = events["date"].tolist()
    ratios = []
    for index, factor in enumerate(factors):
        nxt = factors[index + 1] if index + 1 < len(factors) else 1.0
        ratios.append(factor / nxt if nxt else factor)

    out = []
    for day in dates:
        cumulative = 1.0
        for event_day, ratio in zip(event_dates, ratios, strict=True):
            if event_day <= day and ratio and ratio > 0:
                cumulative *= ratio
        out.append(cumulative)
    return out


def _is_index(symbol: str) -> bool:
    """判断是否为指数代码（沪深 000xxx / 399xxx / 中证 950xxx 等）。"""
    code = symbol.upper().replace("SH", "").replace("SZ", "").replace("BJ", "")
    return code.startswith(("000", "399", "395", "950"))
