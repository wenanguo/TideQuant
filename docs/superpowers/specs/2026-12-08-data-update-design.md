# TideQuant 数据更新模块 设计文档

- 日期：2026-12-08
- 状态：待批准
- 范围：本地 qlib 数据止于 2020-09-25，需要能拿到更新的 A 股数据并增量写回 qlib 格式

---

## 1. 现状与目标

**现状**：`~/.qlib/qlib_data/cn_data` 覆盖 1999-11-10 ~ 2020-09-25、3875 只、284MB，是 qlib 官方 2020 年的快照。qlib 的 wheel **不含 `scripts/`**，因此 `get_data.py` / `dump_bin.py` 都要从 GitHub 拉（而本机到 GitHub 的连接经常超时）。

**目标**：一个 `tq data` 命令组，能
①体检现有数据、②列出可用渠道并实测连通性、③抓取新数据到本地原始层、④把原始层增量写回 qlib 二进制格式、⑤校验写回结果。

## 2. 渠道调研（2026 现状）

| 渠道 | 前置条件 | 能拿到 | 限制 |
|---|---|---|---|
| **Baostock** | pip，免注册免 token | 日线（不复权/前/后复权）、复权因子、指数、**按日取全市场** | 需 `login()`；返回字符串需转换 |
| **AKShare** | pip，免 token | 日线（东财线/新浪线）、财务、行业、指数 | 抓网页；东财线并发批量会被限流封禁 |
| **Tushare Pro** | 注册 + token + 积分 | 非复权日线（120 分）、复权与复权因子（2000 分）、财务、行业 | 积分门槛 |
| qlib 官方 collector | 需从 GitHub 拉 scripts | 直接产 qlib .bin，支持增量 | 依赖 GitHub；Yahoo 后端境内被封 |

本机连通性实测：baostock / 新浪 / 东财 / tushare API / PyPI **均可达**。

## 3. 模块设计

### 3.1 命令

```
tq data status      体检：覆盖区间、最新交易日、标的数、各字段缺口
tq data sources     渠道清单 + 前置条件；--probe 实测连通性
tq data fetch       抓取 → 本地原始层（不动 qlib 目录，零风险）
tq data sync        原始层 → qlib .bin 增量写回（写前需 --yes）
tq data verify      校验：日历连续性、每标行数与日历对齐、factor 非零、无重复日期
tq data rebase --full   全量重建（重抓全部历史 + 全量重写 .bin）
```

### 3.2 分层原则

**原始层与写入层分离**：`fetch` 只写 `~/.qlib/tidequant_raw/<provider>/bars/<symbol>.csv`（含 date/open/high/low/close/volume/factor）；`sync` 才动 `~/.qlib/qlib_data/cn_data`，且先备份、需 `--yes` 确认。这样「抓错了」最多丢掉原始层，不会污染已有数据。

### 3.3 Provider 抽象

```python
class Provider(ABC):
    name: str
    requires: list[str]            # 前置条件（pip 包 / token / 网络）

    def available(self) -> tuple[bool, str]      # (可用?, 原因)
    def trading_calendar(self, start, end) -> list[str]
    def instruments(self) -> list[str]
    def daily_bars(self, symbol, start, end) -> pd.DataFrame
        # 列：date, open, high, low, close, volume, factor（factor = 复权因子）
```

实现：

- **Baostock**（默认）：`query_daily_history_k_AStock(code, date)` 按日取全市场 —— 天然适合增量；单只长历史用 `query_history_k_data_plus`。复权用**后复权**（adjustflag=1）—— 后复权的历史价格不随新数据改变，**增量追加不会造成历史口径漂移**。
- **AKShare**（备选）：`stock_zh_a_hist_sina` 单只取长历史（新浪源比东财线稳）；`stock_zh_a_hist`（东财）会被限流，仅串行少量调用。
- **Tushare**（需 token）：检测可用性并给出申请指引；抓取走 `pro.daily` + `pro.adj_factor`。

### 3.4 qlib 二进制格式（已由 qlib 源码 `FileFeatureStorage` 实证确认）

每个字段文件（如 `features/sh600000/close.day.bin`）：

```
[起始 calendar 索引 float32][每个交易日一个 float32 值 ...]
```

- 首行 4 字节是**起始行索引**（不是数据）；
- 其后每个交易日一个 float32，**单列**；
- 写入规则（照搬 qlib 的 `write`）：
  - 文件不存在 → 写 `[start_index] + values`
  - 新数据起始索引 > 现有末尾 → 追加 `[nan × (start - end - 1)] + values`
  - 区间重叠 → 合并重写（新数据优先）

配套文件：`calendars/day.txt`（一行一个 `YYYY-MM-DD`）、`instruments/all.txt`（`SYMBOL\tstart\tend`）。

### 3.5 复权口径

qlib 的 `$close` 是**复权并以首日归一化为 1** 的价格，原始价 = `$close / $factor`。写入时：

```
factor_norm = factor / factor[0]          # 首日为 1
qlib_close  = 后复权close / 后复权close[0]
qlib_factor = factor_norm
qlib_open/high/low = 后复权 OHLC / 后复权close[0]
qlib_volume = 原始成交量
qlib_change = 复权后日涨跌幅
```

因为用**后复权**，新增数据不会改写历史价格 → 增量追加是安全的。若用户坚持用前复权（口径更常见但历史会变），必须走 `tq data rebase --full` 全量重建。

### 3.6 防泄漏提示

新数据进来**不改变**已有结论（我们的 test 区间是 2017–2020）。但若要用新数据验证策略，需把 `segments.test` 延到新数据之后**重跑全部检验**（结论可能变）。

## 4. 测试

| 测试 | 内容 |
|---|---|
| `tests/test_data_bin.py` | bin 写入：新建/追加/中间补 nan/重叠重写；**用 qlib 的读取器反向验证**（`D.features` 读出来与我们写的一致） |
| `tests/test_data_raw_store.py` | 原始层读写、按标的合并去重、增量追加不重复日期 |
| `tests/test_data_providers.py` | Provider 抽象：`available()` 的失败原因清晰；Baostock/AKShare 未安装时优雅降级；`expand_grid` 式的分片合并逻辑 |
| `tests/test_data_status.py` | 体检输出：区间、标的数、缺口识别；verify 的各类问题都能被检出 |

网络相关的抓取逻辑不写单测（不稳定），改为**契约测试**：用假 provider 跑通「fetch → sync → verify」全链路。

## 5. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 写入污染已有数据 | 原始层与写入层分离；`sync` 前自动备份；需 `--yes` |
| 复权口径漂移 | 默认后复权（历史不变）；前复权走 `rebase --full`；`status` 显示口径 |
| 上游限流 / 改版 | 串行 + 延迟；失败重试与断点续传（已抓日期跳过）；渠道可切换 |
| 网络不稳 | 抓取分片、可中断续跑；`fetch` 不影响已有数据 |
| 数据质量（停牌/退市/异常价） | `verify` 检查：factor 非零、无重复日期、行数与日历对齐；异常标红 |

## 6. 我的决策（可推翻）

1. 默认 provider = Baostock；AKShare 备选；Tushare 需 token 才启用。
2. 默认用**后复权**（增量安全）；前复权需 `rebase --full`。
3. `fetch` 与 `sync` 分离，`sync` 需 `--yes` 且自动备份。
4. 原始层落 CSV（可读、可人工检查），不引 parquet 依赖。
5. 抓取串行 + 小延迟，不做并发（上游限流）。
