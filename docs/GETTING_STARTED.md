# TideQuant 新人上手指南

面向第一次接触这个项目的人。目标：**10 分钟内跑通一次完整实验，并知道每个数字该怎么看。**

---

## 0. 这是什么

一个基于 [qlib](https://github.com/microsoft/qlib) 的量化研究框架。它不是「一个策略脚本」，而是一条可复现的研究流水线：

```
数据 → 特征 → 训练 → 信号 → 组合 → 回测 → 评估 → 归档
```

qlib 提供内核（数据、特征表达式、模型、撮合回测、风险指标），本项目提供门面：配置、编排、产物、HTML 报告、参数扫描、样本外检验。

**先读这一句**：本项目里所有「好看的数字」都必须先问一句 **「这是净口径吗？是样本外吗？」** —— 详见 [METHODOLOGY.md](METHODOLOGY.md)。

---

## 1. 环境准备

需要三样东西：

| 东西 | 检查方式 | 缺了怎么办 |
|---|---|---|
| Python 3.12 | `uv python pin 3.12` | uv 会自动下载 |
| uv | `uv --version` | 见 uv 官网 |
| qlib 数据集 | 目录 `~/.qlib/qlib_data/cn_data_pit` 存在且有 `calendars/day.txt` | `scripts/reproduce.sh data` 可从 AKShare 构建（需网络） |

安装依赖：

```bash
uv sync
```

**网络不通时**（PyPI 不可达很常见）：

```bash
uv sync --offline     # 只用本地缓存
uv sync --locked      # 严格按 uv.lock 安装，不重新解析
```

自检：

```bash
uv run tq doctor --config configs/baseline_lightgbm.yaml
```

输出逐项列出 Python 版本、pyqlib/mlflow 版本、provider 目录、交易日历、股票池、标的数量。
**任何一项 FAIL 就先别往下跑** —— 后面所有数字都会是错的。

> ⚠ 数据集必须是 **`cn_data_pit`**（单一来源 + point-in-time 因子）。
> 旧的 `cn_data`（混合来源、有日历错位）**结论已作废**，详见 METHODOLOGY §14。
> 没有它就跑 `scripts/reproduce.sh data` 建一个。

---

## 2. 五分钟跑通

```bash
# ① 干跑：只校验配置与区间，不训练（几秒）
uv run tq run configs/baseline_lightgbm.yaml --dry-run

# ② 正式跑：训练 + 回测 + 出报告（约 3 分钟）
uv run tq run configs/baseline_lightgbm.yaml --tag myfirst

# ③ 看结果：浏览器打开总览页，点 run_id 进详情
runs/index.html
```

第一次跑之前，特征计算会慢一些（Alpha158 全市场量价特征）；之后有缓存会快。

---

## 3. 目录里有什么

```
configs/            实验配置（YAML，唯一配置来源）
src/tidequant/      代码
tests/              单测 + 端到端 smoke
runs/               运行产物（不入库）
docs/               方法论文档、设计文档、实施计划
```

产物目录里：

| 文件 | 用途 |
|---|---|
| `report.html` | **先看这个** —— 自包含单文件报告，可直接转发 |
| `summary.json` | 唯一权威结果（机器可读） |
| `config.yaml` | 本次运行的配置快照（可直接复现） |
| `report_normal.csv` | 组合日报（净值/收益/换手/成本/基准） |
| `positions.csv` | 每日持仓明细 |
| `predictions.csv.gz` | 预测值存档 —— 二次分析不用重训 |
| `equity.png` / `ic.png` | 净值曲线 / IC 序列 |

---

## 3.5 数据更新（把数据补到最新）

数据在 `~/.qlib/qlib_data/cn_data_pit`（单一来源 + point-in-time 因子）。
要补到最新、或从零重建：

```bash
uv sync --extra data           # 安装 baostock / akshare
uv run tq data status          # 体检：落后多少天
uv run tq data sources --probe # 渠道 + 连通性实测

# 增量补（已有原始层）
uv run tq data fetch --provider akshare_pit --universe csi300 --start <上次截止日>
uv run tq data sync --provider akshare_pit --provider-dir ~/.qlib/qlib_data/cn_data_pit --yes
uv run tq data verify --provider-dir ~/.qlib/qlib_data/cn_data_pit

# 从零重建（慢，需网络）
scripts/reproduce.sh data
```

`fetch` 只写原始层（`~/.qlib/tidequant_raw/`），不动 qlib 目录；`sync` 才写且需 `--yes`。
⚠ 因子是 **point-in-time** 的（只累计该日之前的分红）—— **不要用 AKShare 的 `hfq` 直接当复权价**，
它的价格水平含未来分红信息。
⚠ 数据变了之后旧缓存会返回过期数据，`sync` 会自动清空缓存。

## 4. 命令速查

| 命令 | 干什么 | 什么时候用 |
|---|---|---|
| `tq doctor` | 环境与数据自检（`--config` 按配置检查） | 每次换机器/换数据后 |
| `tq run <config>` | 跑一次完整实验 | 得到一个可复现的结果 |
| `tq report` | 补生成 HTML 报告 + 重建索引 | 指标口径变更后重算历史结果 |
| `tq list` | 历史运行列表（终端表格） | 想快速比一比 |
| `tq compare` | 多 run 横向对比 → `runs/compare.html` | 两次实验差在哪 |
| `tq sweep <config>` | 参数扫描（**valid 段**） | 找参数 |
| `tq robust <config>` | 多窗口 × 多 seed 样本外检验 | 验证参数稳不稳 |
| `tq decay <config>` | IC 衰减（信号该拿多久） | 决定换手节奏 |
| `tq layer <run_id>` | 分层检验（信号是否单调可分层） | 检查信号质量 |
| `tq style <run_id>` | 中性化检验（是否只是风格代理） | 排查 alpha 来源 |
| `tq attribute <run_id>` | 换手归因（收益拆成 市场/alpha/成本） | 搞清楚在赚什么钱 |
| `tq data ...` | 数据体检 / 抓取 / 增量同步 / 审计 | 数据落后了或换源了 |
| `tq cost-sensitivity <run_id>` | 成本假设敏感性（不重训） | 想知道结论有多脆弱 |
| `tq nested <config>` | 嵌套参数搜索（窗口内选参 → test 评估） | 检验选参是否真的有用 |
| `tq cache` | 查看/清理 qlib 特征缓存 | 磁盘吃满时 |

带 `<run_id>` 的命令读存档的产物，**不重训**（秒级）。

---

## 5. 怎么改配置

只有一处要改：`configs/*.yaml`。常用字段：

```yaml
data:
  universe: csi300          # 股票池
  kernels: 4                # qlib 并行进程数；内存紧张就调小
segments:
  train: [...]              # 训练
  valid: [...]              # early stopping + 扫参只用这段
  test:  [...]              # 只在最后跑一次
model:
  kwargs: {num_boost_round: 200, learning_rate: 0.02}
strategy:
  class: TopkDropoutStrategy
  kwargs: {topk: 20, n_drop: 5}
backtest:
  exchange_kwargs: {open_cost: 0.0005, close_cost: 0.0015}
```

临时改一两个值用 `--override`（不改文件）：

```bash
uv run tq run configs/baseline_lightgbm.yaml \
  --override strategy.kwargs.topk=50 \
  --override backtest.exchange_kwargs.open_cost=0.001
```

限制：`--override` 只能改**已存在**的配置项（防止拼写错误静默失效），也不能改列表元素（如 `segments.test`）—— 那类请直接编辑 YAML。

---

## 6. 结果怎么读（最重要的一节）

**先分清「净」和「毛」**：qlib 的 `report_normal['return']` 是**成本前**口径，本项目的组合指标默认是**净口径**（含交易成本）。报告页上「净」和「毛」都标出来了。

**再看是不是样本外**：train 训练、valid 做 early stopping **和扫参**、test 只在最后跑一次。
在 test 段上挑参数 = 把样本外变成调参集，结论作废。

**最后看最差情况，不是均值**：稳健性页顶部写着「最差情况（最小值）才是你可以拿来预期的数字」。

一个典型的阅读顺序：

```
tq run        →  组合指标（净/毛）、IC、IC 衰减、分层、中性化、换手归因
tq robust     →  年化 mean / min、胜率、波动来源分解
tq sweep      →  参数敏感性（在 valid 段）
tq compare    →  两次实验的差异（指标 + 配置差异项）
```

---

## 7. 开发

```bash
uv run pytest              # 单测（默认跳过 slow）
uv run pytest -m slow      # 端到端（真实训练 + 回测，约 4 分钟）
uv run ruff check .
uv run ruff format --check .
```

改代码前先读 [METHODOLOGY.md](METHODOLOGY.md) 的「口径与纪律」一节 —— 那几条规则会直接影响你的改动是否正确。

---

## 8. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `uv sync` 报 pypi 超时 | `uv sync --offline`（缓存里通常都有） |
| `tq doctor` 报 provider 缺失 | 需要 `~/.qlib/qlib_data/cn_data_pit`；跑 `scripts/reproduce.sh data` 构建 |
| 数字和文档对不上 | 检查 `summary.json` 的 `provider_uri` —— 旧数据集的结论已作废 |
| 磁盘被 `.tidequant/` 吃满 | 别给每个实验配独立 `cache_dir`；`tq cache --clean` |
| 跑一次很久 | Alpha158 特征计算是大头；有缓存后约 3 分钟 |
| `tq robust` 跑着跑着 OOM | 已按窗口隔离子进程；别把 `data.kernels` 调回默认核数 |
| 组合日报最后一天不在结果里 | 数据末日没有次日价格，无法成交，回测自动回退一天 |
| `--override` 报「未知配置路径」 | 该项不存在；字段名与 YAML 键名都可以试（`strategy.class` / `strategy.class_`） |
| 报告里的数字和之前不一样 | 指标口径改过（毛→净）；用 `tq report --recompute` 重算历史结果 |
| 想在 Windows 上跑通但网络不稳 | 见 §1 的离线安装 |

---

## 9. 下一步

- 想看**日常怎么操作**（任务手册 / 故障排查 / 目录说明）→ [OPERATIONS.md](OPERATIONS.md)
- 想理解每个检验的原理与纪律 → [METHODOLOGY.md](METHODOLOGY.md)
- 想复现具体结论 → [REPRODUCE.md](REPRODUCE.md)
- 想看设计与取舍 → `docs/superpowers/specs/`
- 已知边界：只做日频 A 股离线研究，无实盘；自定义特征未实现；风格代理是价量近似
