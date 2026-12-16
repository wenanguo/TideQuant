# 复现指南：怎么自己跑出这些结论

这份文档回答两个问题：**怎么跑完整条流程**，以及**每个结论对应哪条命令、应该看到什么数字**。

> ⚠ **数据集变了**。当前所有结论都基于 **`cn_data_pit`**（单一来源 + point-in-time 因子）。
> 旧文档里的 `cn_data`（混合来源、且有日历错位 bug）**结论已作废** ——
> 详见 `docs/METHODOLOGY.md` §14。所以本文的期望数字与旧版不同，请以本文为准。

所有数字都来自本机实测（`~/.qlib/qlib_data/cn_data_pit`，csi300，Alpha158 + LightGBM，日频）。
重跑应得到相同的数字；BLAS 线程数会影响浮点求和顺序，末位可能有极小差异。

---

## 0. 一键脚本

```bash
scripts/reproduce.sh                    # 全部阶段（约 80 分钟，不含建数据）
scripts/reproduce.sh doctor baseline    # 只跑前两个
scripts/reproduce.sh data               # 只建规范数据集（需要网络，约 40-60 分钟）
scripts/reproduce.sh --help             # 阶段说明
```

| 阶段 | 内容 | 耗时 | 产物 |
|---|---|---|---|
| `doctor` | 环境与数据自检 | 秒 | — |
| `data` | 构建规范数据集 `cn_data_pit`（**需要网络，第一次跑必做**） | 40–60 分钟 | `~/.qlib/qlib_data/cn_data_pit` |
| `baseline` | 跑一次基线实验 | ~3 分钟 | `runs/<id>/report.html` |
| `signal` | IC 衰减 / 分层 / 中性化 / 换手归因 / 成本敏感度 | ~4 分钟 | 同上（读存档，不重训） |
| `cost` | 交易成本敏感性扫描 | ~5 分钟 | `runs/sweeps/<id>/sweep.html` |
| `robust` | 多窗口 × 3 seed 样本外检验 | ~25 分钟 | `runs/robust/<id>/robust.html` |
| `nested` | 嵌套参数搜索 | ~15 分钟 | `runs/nested/<id>/nested.html` |
| `final` | **推荐配置的最终稳健性检验** | ~25 分钟 | `runs/robust/<id>/robust.html` |

**前提**：Python 3.12、uv。首次准备：

```bash
uv sync                       # 网络不通时 uv sync --offline
uv sync --extra data          # 需要抓数据时（AKShare）
uv run tq doctor --config configs/baseline_lightgbm.yaml
```

`doctor --config` 会**按配置里的数据目录**检查（而不是固定的 `cn_data`），
并检查**可用内存**（低于 2GB 会 FAIL —— qlib 算特征时会 OOM）。

---

## 1. 结论速查表：每条结论从哪来

| # | 结论 | 命令 | 期望输出 |
|---|---|---|---|
| 1 | **推荐配置的核心数字** | `tq robust configs/robust_pit_hold5_rd08.yaml` | 12 窗口 × 3 seed：年化 mean **+39.2%**、**min -12.9%**、IR mean **1.749**、胜率 **86.1%**、最差回撤 -29.9% |
| 2 | **净 vs 毛**：成本吃掉一块 | 任意 `tq run` 的 `summary.json` | 基线单窗口：净 **+32.34%** vs 毛 **+37.24%**；成本拖累 -4.94% |
| 3 | **收益来源** | `tq attribute <run_id>` | 毛 +37.28% / 成本 -4.94% / 净 +32.34%；市场暴露 +10.78%（beta 1.08）；选股 alpha +21.55%；换手 20.8%；**额外成本余量 0.0044** |
| 4 | **信号有效** | `tq run` 的 `signal.ic_mean` | 0.0952（test 段 911 天）；rank IC 0.0424 |
| 5 | **alpha 不是风格暴露的伪装** | `tq style <run_id>` | 原始 IC +0.0404 → 中性化 +0.0331（**保留 81.8%**）；信号被风格解释 **20.2%**；风格对收益 R² 11.2% |
| 6 | **成本敏感度已进每次 run** | `tq run` 输出末尾 | 0× +37.28% / 1× +32.34% / 2× +27.40% / 3× +22.45% |
| 7 | **成本 ×3 仍可接受**（跨窗口） | `tq robust` + `summary.json` | 年化 mean +29.3%、胜率 83.3%（推荐配置） |
| 8 | **换手是有效杠杆** | `tq robust` 对比 hold_thresh | 换手 45.9% → 20.8%，成本拖累 10.72% → 4.75%，最差年份 -16.0% → -14.3% |
| 9 | **IR 选参会偏好高换手** | `tq sweep`（按 IR 排序） | 扫描页**主动警示**：选中组合换手明显高于中位数 ⇒ 改用 `sweep.select_by=annualized_return` |
| 10 | **valid 选参没有优势** | `tq nested configs/nested_pit.yaml` | valid-IR 选参 test 年化 +40.95%、min -7.58%、IR 1.93；固定 hold5+rd0.8：+39.15% / -10.01% / 1.75 ⇒ **差异在单 seed 噪声内** |
| 11 | **不确定性来自市场而非训练随机性** | `tq robust` 的 `summary.json` | 窗口效应 0.287 vs 种子效应 0.046（**6.3 倍**） |

---

## 2. 逐阶段细节

### 阶段 0 —— 自检

```bash
uv run tq doctor --config configs/baseline_lightgbm.yaml
```

期望：python 3.12 ✓、pyqlib 0.9.7 ✓、mlflow ✓、provider 目录 ✓（**cn_data_pit**）、
交易日历 ✓、股票池 csi300 ✓、**可用内存 ≥ 2GB** ✓、标的 3875 只 ✓。

### 阶段 0.5 —— 构建规范数据集（只需一次）

```bash
scripts/reproduce.sh data
# 等价于：
uv run tq data fetch --provider akshare_pit --universe csi300 \
    --constituents 000300,000905,000903 --start 1999-01-01 --end 2026-12-08
uv run tq data sync  --provider akshare_pit \
    --provider-dir ~/.qlib/qlib_data/cn_data_pit --yes
uv run tq data verify --provider-dir ~/.qlib/qlib_data/cn_data_pit
uv run tq data audit --baseline ~/.qlib/qlib_data/cn_data --other ~/.qlib/qlib_data/cn_data_pit
```

- 原始层：`~/.qlib/tidequant_raw/akshare_pit`（不复权价 + **point-in-time 因子**）
- 数据集：`~/.qlib/qlib_data/cn_data_pit`（260 只 csi300 成分股，1999-11 ~ 2026-12）
- `audit` 会报告与旧数据集的相关性分布；**修复日历对齐后**应为
  相关性中位数 ~0.73、负相关 0%（修复前是 0.037 / 8.3%）。

⚠ **不要用 AKShare 的 `hfq` 直接当 qlib 复权价** —— 它的价格水平含未来分红信息。

### 阶段 1 —— 基线实验

```bash
uv run tq run configs/baseline_lightgbm.yaml --tag repro
```

配置（`configs/baseline_lightgbm.yaml`）：**cn_data_pit**、csi300、Alpha158、LightGBM（200 轮，seed 42）、
TopkDropoutStrategy **topk=20 / n_drop=5 / hold_thresh=5 / risk_degree=0.8**、
基准 SH000300、成本买 5bp / 卖 15bp、train 2008–2014 / valid 2015–2016 / test 2017–2020-09-25。

期望（净口径，单窗口）：

```
portfolio.annualized_return        0.3234
portfolio.information_ratio        1.2489
portfolio.max_drawdown            -0.2537
portfolio.gross_annualized_return  0.3724
portfolio.excess_annualized_return 0.2236
portfolio.avg_turnover             0.2077
signal.ic_mean                     0.0952
signal.ic_rank_mean                0.0424
```

⚠ **这是单个窗口的数字，不等于最终结论**。最终结论来自阶段 4（12 窗口 × 3 seed）。

产物：`runs/<run_id>/` 下 `report.html`（先看这个）、`summary.json`、`config.yaml`、
`report_normal.csv`、`positions.csv`、`predictions.csv.gz`、`equity.png`、`ic.png`。

### 阶段 2 —— 信号层检验

```bash
RID=$(ls -dt runs/*-repro/ | head -1 | xargs basename)
uv run tq decay              # IC 衰减（会重新训练一次，约 3 分钟）
uv run tq layer   "$RID"    # 分层（读存档，秒级）
uv run tq style   "$RID"    # 中性化（秒级）
uv run tq attribute "$RID"   # 换手归因（秒级）
uv run tq cost-sensitivity "$RID"   # 成本敏感度（秒级）
```

> `tq decay` 需要预测值，所以会重训一次模型；其余命令读存档的 `predictions.csv.gz`，秒级返回。

### 阶段 3 —— 成本敏感性扫描

```bash
uv run tq sweep configs/cost_sensitivity.yaml
```

扫 9 组成本假设（买 {5,10,20}bp × 卖 {15,30,60}bp），**valid 段、净口径**。
产物 `runs/sweeps/<id>/sweep.html`（排序表 + 净值曲线）。
⚠ 扫描页在「按 IR 排序且选中组合换手偏高」时会主动给出警示（见结论 #9）。

### 阶段 4 —— 样本外稳健性（基线配置）

```bash
uv run tq robust configs/baseline_lightgbm.yaml --seeds 42,7,2024
```

### 阶段 5 —— 推荐配置的最终稳健性 ⭐

```bash
uv run tq robust configs/robust_pit_hold5_rd08.yaml
```

12 个 walk-forward 窗口 × 3 个 seed = 36 次训练。**这是当前最可信的一组数字**：

| 指标 | 期望值 |
|---|---|
| 年化收益 mean | **+39.2%** |
| 年化收益 min | **-12.9%** |
| IR mean | **1.749** |
| 胜率（年化 > 0） | **86.1%** |
| 最差回撤 | -29.9% |
| 日均换手 | 20.8% |
| 窗口效应 / 种子效应 | 0.287 / 0.046（**6.3 倍**） |

⚠ 本机只有约 3 GB 可用内存 ⇒ **务必串行跑**（`tq robust` 本身就是逐窗口串行的子进程）。
若要跑多个配置，用 `run_queue.sh` 排队，别并发。

### 阶段 6 —— 嵌套参数搜索

```bash
uv run tq nested configs/nested_pit.yaml
```

每个窗口内部用 valid 选参、test 只评一次。期望（零成本后处理口径）：

| 选参方式 | test 年化 mean | 年化 min | IR mean | 胜率 | 选 hold5 的窗口数 |
|---|---|---|---|---|---|
| 按 valid **IR**（默认） | +40.95% | -7.58% | **1.93** | 91.7% | 3/12 |
| 按 valid **净收益** | +40.01% | -7.58% | 1.83 | 91.7% | **8/12** |
| *固定 hold5+rd0.8（不选参）* | *+39.15%* | *-10.01%* | *1.75* | *91.7%* | *—* |

⇒ **逐窗口选参相对固定默认值没有可辨识优势**（差异在单 seed 噪声内），
但固定默认值更简单、可解释 ⇒ **倾向用默认值**。
⚠ 局限：本实验只有 seed 42，结论应表述为「单 seed 噪声范围内」。

### 阶段 7 —— 缓存与磁盘

```bash
uv run tq cache              # 看缓存体积
uv run tq cache --clean      # 只保留最大的一个目录
```

特征缓存可随时重建（慢一点，结果相同）。⚠ **不要给每个实验配独立的 `cache_dir`**
—— 那样同一份缓存会被复制 N 份（实测 17 份 ≈ 47 GB）。

---

## 3. 常见问题

| 现象 | 原因与处理 |
|---|---|
| `tq run` 报 provider 目录不存在 | 先跑 `scripts/reproduce.sh data` 建规范数据集 |
| `doctor` 报可用内存不足 | qlib 算特征时 OOM：把 `data.kernels` 调小，或关掉其他程序 |
| robustness 跑到一半崩（LightGBM 报错） | 内存不足 ⇒ 串行跑，别并发多个配置 |
| 数字和本文对不上 | 检查 `summary.json` 里的 `provider_uri` —— **旧数据集的结论已作废** |
| 想重算某次运行而不重训 | `tq report --recompute` |

---

## 4. 相关文档

- `docs/METHODOLOGY.md` —— 方法论与全部结论（含数据质量调查、归因、参数取舍）
- `docs/GETTING_STARTED.md` —— 上手
- `README.md` —— 项目总览与命令表
