# TideQuant 操作手册

这份文档是**日常使用手册**：遇到具体任务该敲哪条命令、产物在哪、结果不对怎么查、能做什么不能做什么。

它不解释方法论（那在 [METHODOLOGY.md](METHODOLOGY.md)），也不给期望数值（那在 [REPRODUCE.md](REPRODUCE.md)）。

---

## 0. 文档地图

| 文档 | 什么时候看 |
|---|---|
| [GETTING_STARTED.md](GETTING_STARTED.md) | 第一次用，5 分钟跑通 |
| **OPERATIONS.md（本文）** | **日常操作**：做任务、排障、维护 |
| [METHODOLOGY.md](METHODOLOGY.md) | 想知道某个检验的原理、口径与纪律 |
| [REPRODUCE.md](REPRODUCE.md) | 想复现某条具体结论、核对期望数字 |
| `docs/superpowers/specs/` | 历史设计与取舍的原始记录 |

---

## 1. 目录地图

### 项目内

```
D:/project/TideQuant/
├── configs/          实验配置（唯一的参数来源）
├── src/tidequant/    代码
│   ├── cli.py        tq 命令行入口
│   ├── pipeline.py   单次实验：训练 → 回测 → 指标 → 落盘
│   ├── robustness.py 多窗口 × 多 seed
│   ├── nested.py     窗口内选参 → test 评估
│   ├── sweep.py      参数扫描（valid 段）
│   ├── analysis.py   归因 / 分层 / 风格 / 成本敏感度
│   ├── beta.py       point-in-time beta 与权重求解
│   ├── strategy.py   自定义策略
│   └── data/         数据获取 / 同步 / 审计 / 缓存管理
├── runs/             实验产物（每次运行的全部文件）
├── .tidequant/       本地状态
│   ├── cache/        qlib 特征缓存（可重建，~2.9 GB）
│   └── mlflow.db     实验记录
├── scripts/reproduce.sh   一键复现
└── run_queue.sh      串行队列（内存紧张时跑多个配置）
```

### 机器上（本项目之外）

| 路径 | 内容 | 能否删 |
|---|---|---|
| `~/.qlib/qlib_data/cn_data_pit` | **规范数据集**（单一来源 + PIT 因子，717 只，531 MB） | ❌ 删了要重抓 40–60 分钟 |
| `~/.qlib/tidequant_raw/akshare_pit` | 原始层（不复权价 + 因子） | ⚠ 删了要重抓 |
| `~/.qlib/qlib_data/cn_data` | 旧数据集（**结论已作废**） | ✅ 可删 |
| `~/.qlib/qlib_data/cn_data_mixed2` | 对照用混合数据集 | ✅ 可删 |
| `~/.tidequant/cache` | 特征缓存 | ✅ 可删（会重建） |

---

## 2. 任务手册

### 任务 A：跑一次实验，得到一个可复现的结果

```bash
uv run tq run configs/baseline_lightgbm.yaml --tag mytag
# 产物：runs/<timestamp>-baseline_lightgbm-mytag/
```

**先干跑确认区间**（秒级，不训练）：

```bash
uv run tq run configs/baseline_lightgbm.yaml --dry-run
```

### 任务 B：换一组参数做对比

**优先改 YAML**（可读、可复现）：

```bash
cp configs/baseline_lightgbm.yaml configs/exp_mystuff.yaml
# 编辑 configs/exp_mystuff.yaml
uv run tq run configs/exp_mystuff.yaml --tag compare
```

**临时覆盖**（不落盘，适合试参数）：

```bash
uv run tq run configs/baseline_lightgbm.yaml --override strategy.kwargs.topk=30
```

⚠ `--override` 只能覆盖**已存在**的项，且不能改列表元素。

### 任务 C：检验参数稳不稳（样本外）

```bash
uv run tq robust configs/robust_pit_hold5_rd08.yaml
```

⚠ **必须串行**：本机只有约 3 GB 可用内存，并行跑多套会触发 LightGBM 内存错误。
要跑多套就用 `run_queue.sh` 排队。

### 任务 D：检验「valid 选参」到底值不值

```bash
uv run tq nested configs/nested_pit.yaml
```

⚠ 当前结论：valid 逐窗口选参**没有**可辨识优势，固定稳健默认值更简单 ⇒ 别过度调参。

### 任务 E：更新数据到最新

```bash
uv run tq data status                              # 先看落后多少（默认查规范数据集）
uv run tq data fetch --provider akshare_pit --universe csi300 --start <截止日>
uv run tq data sync --provider akshare_pit \
    --provider-dir ~/.qlib/qlib_data/cn_data_pit --yes
uv run tq data verify --provider-dir ~/.qlib/qlib_data/cn_data_pit
uv run tq data audit --baseline ~/.qlib/qlib_data/cn_data --other ~/.qlib/qlib_data/cn_data_pit
```

⚠ **每次动数据后必须 `tq data audit`** —— 数据 bug 会直接推翻结论。

⚠ `tq data status` 会报两项：**「标的数量」**（instruments 声明的）与
**「实际有数据的标的」**（features 目录里真有的）—— 两者对不上就说明目录里有残留。

### 任务 F：从零重建数据集

```bash
scripts/reproduce.sh data
```

### 任务 G：清理目录里的**旧口径残留数据** ⚠

从旧数据集复制目录来重建时，`features/` 里会留着几千只**旧口径**的股票
（实验只用 csi300 时不影响，但 `universe=all` 就会拿到混合口径）。

```bash
uv run tq data status                                     # 先看「非本次口径的残留」有多少
uv run python scripts/prune_dataset.py \
    --provider-dir ~/.qlib/qlib_data/cn_data_pit --dry-run
uv run python scripts/prune_dataset.py \
    --provider-dir ~/.qlib/qlib_data/cn_data_pit          # 真删 + 重建 all.txt
```

实测：清理掉 3158 只残留后，基线结果**逐位不变**
（0× +37.28% / 1× +32.34% / 3× +22.45%）⇒ 证明实验用的 csi300 本来就是干净口径。

### 任务 H：复现别人的结论

```bash
scripts/reproduce.sh          # 全流程
scripts/reproduce.sh final    # 只跑最终稳健性检验
```
期望数值见 [REPRODUCE.md](REPRODUCE.md)。

### 任务 I：清理磁盘

```bash
uv run tq cache            # 看各缓存目录体积
uv run tq cache --clean    # 只保留最大的一个
```

⚠ **别给每个实验配独立 `cache_dir`** —— 那会把同一份特征缓存复制 N 份（实测 17 份 ≈ 47 GB）。

### 任务 J：用 Web 界面操作（操作台 + 看板）

```bash
uv sync --extra web            # 装 fastapi / uvicorn
cd web && npm install          # 装前端依赖（首次）
cd web && npm run build        # 构建静态前端（web/out）
uv run tq web                  # 单命令起完整界面 → http://127.0.0.1:8000
```

**开发模式**（前端热更新）：

```bash
uv run tq web --dev            # 终端 1：只起后端 :8000
cd web && npm run dev          # 终端 2：前端 :3000（/api 自动代理到后端）
```

两个标签页：

| 标签页 | 能做什么 |
|---|---|
| **操作台** | 环境体检 · 新建任务（run/robust/sweep/nested/decay + 覆盖参数）· 任务队列 · 实时日志 · 取消 · 看报告 |
| **看板** | 全部实验列表（筛选/排序）· 关键指标卡 · 并排对比 · 净值曲线 / 各窗口年化 / 成本敏感度三类图 |

**三个必须知道的规则**：

1. ⚠ **任务串行** —— 同一时刻只跑一个（并发上限固定为 1，不可配置）。
   本机只有约 3 GB 可用内存，并发跑会触发 LightGBM 内存错误。
2. ⚠ **每行都带数据集与范围** —— `~/.qlib/qlib_data/cn_data_pit` + `单窗口`/`多窗口` 徽标。
   单窗口数字**不是**稳健性结论；数据集必须显式可见（防止拿错数据集做对比）。
3. ⚠ **缺失值显示「—」，不是 0** —— 包括成本敏感度（robust/sweep/nested 不产出该字段）。

**已知限制**：只做单步任务（无流水线编排）；任务日志不轮转；前端只有
`tsc --noEmit` + eslint 校验（核心逻辑都在后端并被 pytest 覆盖）。

---

## 3. 产物怎么读

每次运行的目录 `runs/<run_id>/`：

| 文件 | 内容 | 什么时候看 |
|---|---|---|
| `report.html` | **主报告**（净值/IC 图 + 全部指标 + 成本敏感度） | 先看这个 |
| `summary.json` | 机器可读的全部指标 | 对比、脚本、二次分析 |
| `config.yaml` | 本次运行的**完整配置快照** | 想知道「到底跑的是什么」 |
| `report_normal.csv` | 日频组合日报（收益、换手、成本） | 归因、成本重算 |
| `positions.csv` | 每日持仓 | 查具体买了什么 |
| `predictions.csv.gz` | 模型逐日预测 | 分层 / 中性化 / 衰减分析 |
| `equity.png` / `ic.png` | 净值曲线 / IC 曲线 | 快速目测 |

总览页：`runs/index.html`（`tq report --all` 可重建）。

### 读数规则（最容易出错的地方）

1. **先看净口径**：`portfolio.annualized_return`；`gross_*` 只作对照。
2. **年化因子是 238**（与 qlib `risk_analysis` 一致），不是 252。
3. **单个窗口的数字不是结论** —— 结论必须来自 `tq robust` 的多窗口 × 多 seed。
4. **必须同时看**：年化收益、最差窗口、最大回撤、IR、胜率、换手、交易成本。
5. **每个收益数字都要带成本假设** —— 现在每次 run 会自动输出成本敏感度（0×/1×/2×/3×）。

---

## 4. 故障排查

| 症状 | 原因 | 处理 |
|---|---|---|
| `Empty data from dataset` | 缓存目录被删过（`init_qlib` 不会自动创建它） | 重建 `~/.tidequant/cache` 目录后重跑 |
| `LightGBMError: Load model failed` | 内存不足被中断 | 关掉其他程序；串行跑；调小 `data.kernels` |
| `AttributeError: Can only use .str accessor...` | 某个字段是 datetime 而不是字符串 | 检查自定义表达式 |
| `KeyError: "['date'] not in index"` | CSV 列名不对 | 检查 `raw_store` 的列约定 |
| `OSError: Cannot save file into a non-existent directory: qlib_cache` | 同上，缓存目录不存在 | 建目录 |
| `tq doctor` FAIL provider 目录 | 数据集缺失 | `scripts/reproduce.sh data` |
| 数字与文档对不上 | 用了旧数据集（`provider_uri` 不对） | 查 `summary.json` 的 `provider_uri` |
| robustness 中途崩 | 内存不足 | 串行；`run_queue.sh` |
| 磁盘吃满 | 每个实验独立 cache_dir | `tq cache --clean`；统一用 `.tidequant/cache` |
| `tq data status` 报「清单与数据不一致」 | 目录里有旧口径残留 | `scripts/prune_dataset.py` 清理 |
| 收益好得离谱（如年化 300%） | **先查记账**，不是先调策略 | `tq attribute` 看换手/成本/beta 是否合理 |

> 最后一条是踩过的坑：beta 策略曾出现 -278% 的毛收益，根因是**现金快照复用导致隐藏杠杆**。
> 极端数值 ⇒ 先审计记账。

---

## 5. 维护

### 日常

| 频率 | 事项 |
|---|---|
| 每次 | 结束跑 `tq cache` 看一眼磁盘 |
| 每周 | `git fetch && git status`；必要时 `tq cache --clean` |
| 换数据后 | **必做** `tq data audit` + 重跑关键实验 |

### 版本升级

```bash
git pull
uv sync --offline       # 或 uv sync
uv run pytest -q
uv run ruff check .
```

⚠ 升级前先确认 `configs/` 与 `docs/METHODOLOGY.md` 的结论是否仍然成立
（模型/特征口径变了，旧结论可能不再适用）。

### 换机器迁移清单

1. Python 3.12 + uv
2. `uv sync`（+ `uv sync --extra data`）
3. 拷贝 `~/.qlib/qlib_data/cn_data_pit` 与 `~/.qlib/tidequant_raw/akshare_pit`（或重建）
4. `uv run tq doctor --config configs/baseline_lightgbm.yaml`
5. `uv run tq run configs/baseline_lightgbm.yaml` 验证能出报告
6. `scripts/reproduce.sh final` 核对关键数字

---

## 6. 纪律与禁忌

这些是**方法论层面的硬规则**，违反会让结论失效（多数已写成回归测试）：

| 规则 | 为什么 |
|---|---|
| `train` 训练、`valid` 选参、`test` 只做最终评估 | 否则就是样本外污染 |
| 结论必须**多窗口 × 多 seed** | 单个 split/单个 seed 说明不了任何事 |
| 收益必须是**净口径**，并附成本假设 | 「年化 38%」离开成本假设是句空话 |
| 参数是**取舍**不是调优，要报曲线 | 年化差 1pp 时，最差年份能差 8pp |
| 数据变更后**先 audit 再实验** | 两个数据 bug 曾推翻全部结论 |
| qlib 写入必须**对齐日历位置**（缺失填 NaN） | 否则日期整体错位（SH600036 2002-06-04 起） |
| 同步不得**清空股票池文件** | 曾导致 csi100/csi300/csi500 变成 0 字节 |
| 新数据与旧数据**无重叠**必须拒绝 | 否则会悄悄改锚点 |
| 不要用 AKShare `hfq` 当复权价 | 含未来分红信息，非 point-in-time |
| 不要给每个实验独立 `cache_dir` | 会复制 N 份缓存（47 GB） |
| 因子用 **point-in-time** 构造 | `qlib_factor[t] = f[t]/f[0]`，`qlib_close[t] = P[t]·f[t]/(P[0]·f[0])` |
| 极端回测数值先**审计记账** | 现金/杠杆/成本 bug 比策略 bug 更常见 |

---

## 7. 命令速查

| 命令 | 作用 | 重训？ |
|---|---|---|
| `tq doctor [--config]` | 环境与数据自检 | — |
| `tq run <config>` | 一次完整实验 | 是 |
| `tq report [--all] [--recompute]` | 补生成 HTML 报告 / 按新口径重算 | 否 |
| `tq list` | 历史运行列表 | 否 |
| `tq compare --runs a,b` | 多 run 横向对比 | 否 |
| `tq sweep <config>` | 参数扫描（valid 段） | 一次 |
| `tq robust <config>` | 多窗口 × 多 seed | 多次 |
| `tq nested <config>` | 窗口内选参 → test 评估 | 多次 |
| `tq decay [config]` | IC 衰减 | 是 |
| `tq layer <run_id>` | 分层检验 | 否 |
| `tq style <run_id>` | 中性化检验 | 否 |
| `tq attribute <run_id>` | 换手归因 | 否 |
| `tq cost-sensitivity <run_id>` | 成本敏感性 | 否 |
| `tq cache [--clean]` | 查看/清理缓存 | — |
| `tq web [--dev] [--port]` | 启动 Web 界面（操作台 + 看板） | 启动前端（一次） |
| `tq data status/sources/fetch/sync/verify/audit/rebase` | 数据全生命周期 | — |

---

## 8. 关键数字速查（当前基线）

> 数据集 `cn_data_pit` · csi300 · 推荐配置 `topk=20 / n_drop=5 / hold_thresh=5 / risk_degree=0.8`
> 12 窗口 × 3 seed（`tq robust configs/robust_pit_hold5_rd08.yaml`）

| 指标 | 值 |
|---|---|
| 年化收益 mean | +39.2% |
| 年化收益 min | -12.9% |
| IR mean | 1.749 |
| 胜率 | 86.1% |
| 最差回撤 | -29.9% |
| 日均换手 | 20.8% |
| 成本 ×3 后年化 | +29.3%（胜率 83.3%） |

⚠ **单 seed / 单窗口的数字不能引用。**
