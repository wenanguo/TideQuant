# 复现指南：怎么自己跑出这些结论

这份文档回答两个问题：**怎么跑完整条流程**，以及**每个结论对应哪条命令、应该看到什么数字**。

所有数字都来自本机实测（`~/.qlib/qlib_data/cn_data`，csi300，Alpha158 + LightGBM，日频）。
重跑应得到相同的数字；BLAS 线程数会影响浮点求和顺序，末位可能有极小差异。

---

## 0. 一键脚本

```bash
scripts/reproduce.sh                    # 全部阶段（约 55 分钟）
scripts/reproduce.sh doctor baseline    # 只跑前两个
scripts/reproduce.sh --help             # 阶段说明
```

| 阶段 | 内容 | 耗时 | 产物 |
|---|---|---|---|
| `doctor` | 环境与数据自检 | 秒 | — |
| `baseline` | 跑一次基线实验 | ~3 分钟 | `runs/<id>/report.html` |
| `signal` | IC 衰减 / 分层 / 中性化 / 换手归因 | ~4 分钟 | 同上（读存档，不重训） |
| `cost` | 交易成本敏感性扫描 | ~5 分钟 | `runs/sweeps/<id>/sweep.html` |
| `robust` | 多窗口 × 3 seed 样本外检验 | ~25 分钟 | `runs/robust/<id>/robust.html` |
| `nested` | 嵌套参数搜索 | ~15 分钟 | `runs/nested/<id>/nested.html` |

**前提**：Python 3.12、uv、qlib 样例数据在 `~/.qlib/qlib_data/cn_data`。
先跑 `uv sync`（网络不通时 `uv sync --offline`），再 `uv run tq doctor` —— 它会检查依赖、数据、
以及**可用内存**（低于 2GB 会 FAIL 并提示：qlib 算特征时会 OOM）。

---

## 1. 结论速查表：每条结论从哪来

| # | 结论 | 命令 | 期望输出 |
|---|---|---|---|
| 1 | **净 vs 毛**：成本吃掉大量收益 | `tq run` 后看 `summary.json` 的 `portfolio` | `annualized_return` 0.1413（净）vs `gross_annualized_return` 0.2508（毛） |
| 2 | 收益来源：**市场 10.4pp、alpha 3.7pp、成本 -11.0pp** | `tq attribute <run_id>` | 毛 +25.11% / 成本 -10.98% / 净 +14.13%；市场暴露 +10.44%（beta 1.05）；选股 alpha +3.70%；换手 46.1%；成本占毛收益 43.7% |
| 3 | **信号有效且稳定**：IC 全为正 | `tq run` 的 `signal.ic_mean` | 0.0478（test 段 906 天） |
| 4 | **IC 在 3–4 天达峰** | `tq decay` | h=1: 0.0478 / **h=3: 0.0547** / h=5: 0.0500 / h=10: 0.0339 / h=20: 0.0293 |
| 5 | **横截面排序真实、但逐日噪声大** | `tq layer <run_id>` | 各组均值 Q1 -0.00080 → Q5 +0.00136（严格单调）；多空价差 IR 4.38；**逐日完全单调仅 6.7%** |
| 6 | **不是风格因子的代理** | `tq style <run_id>` | 原始 IC +0.0434 → 中性化后 +0.0329，**保留 75.9%**；信号被风格解释 15.6% |
| 7 | **成本是最大的单一变量** | `tq sweep configs/cost_sensitivity.yaml` | 5bp/15bp: 净 IR 0.57 → 20bp/60bp: **净 IR -0.24（年化 -8.0%）** |
| 8 | **样本外**：6 窗口 × 3 seed | `tq robust configs/baseline_lightgbm.yaml --seeds 42,7,2024` | 年化 mean 29.2%、**min -3.1%**、**胜率 16/18 = 89%**、最差回撤 -41.9% |
| 9 | **不确定性来自市场而非训练随机性** | 同上，看 `summary.json` 的 `variation` | 窗口效应 0.295 vs 种子效应 0.039（**7.5 倍**） |
| 10 | **valid 段选参不可信（5 次落败）** | `tq sweep` + `tq robust` 对照 | 见 METHODOLOGY §7.5 |
| 11 | **唯一可信的参数评估：窗口内选参** | `tq nested configs/ndrop_sweep.yaml` | **6/6 窗口盈利**，最差年化 +1.28%；n_drop=5 占 4/6 窗口 |

---

## 2. 逐阶段细节

### 阶段 0 —— 自检

```bash
uv run tq doctor
```

期望：python 3.12 ✓、pyqlib 0.9.7 ✓、mlflow ✓、provider 目录 ✓、交易日历 ✓、
股票池 csi300 ✓、**可用内存 ≥ 2GB** ✓、标的 3875 只 ✓。

### 阶段 1 —— 基线实验

```bash
uv run tq run configs/baseline_lightgbm.yaml --tag repro
```

配置（`configs/baseline_lightgbm.yaml`）：csi300、Alpha158、LightGBM（200 轮，seed 42）、
**TopkDropoutStrategy topk=20 / n_drop=5**、基准 SH000300、成本买 5bp / 卖 15bp、
train 2008–2014 / valid 2015–2016 / test 2017–2020。

期望（净口径）：

```
portfolio.annualized_return        0.1413
portfolio.information_ratio        0.5894
portfolio.max_drawdown            -0.2692
portfolio.gross_annualized_return  0.2508
portfolio.excess_annualized_return 0.0419
portfolio.avg_turnover             0.4610
signal.ic_mean                     0.0478
```

产物：`runs/<run_id>/` 下 `report.html`（先看这个）、`summary.json`、`config.yaml`、
`report_normal.csv`、`positions.csv`、`predictions.csv.gz`、`equity.png`、`ic.png`。

### 阶段 2 —— 信号层检验

```bash
RID=$(ls -dt runs/*-repro/ | head -1 | xargs basename)
uv run tq decay              # IC 衰减（会重新训练一次，约 3 分钟）
uv run tq layer   "$RID"    # 分层（读存档，秒级）
uv run tq style   "$RID"    # 中性化（秒级）
uv run tq attribute "$RID"   # 换手归因（秒级）
```

> `tq decay` 需要预测值，所以会重训一次模型；其余三个命令读存档的 `predictions.csv.gz`，秒级返回。

### 阶段 3 —— 成本敏感性

```bash
uv run tq sweep configs/cost_sensitivity.yaml
```

扫 9 组成本假设（买 {5,10,20}bp × 卖 {15,30,60}bp），**valid 段、净口径**。
产物 `runs/sweeps/<id>/sweep.html`（排序表 + 净值曲线）。

### 阶段 4 —— 样本外稳健性

```bash
uv run tq robust configs/baseline_lightgbm.yaml --seeds 42,7,2024
```

6 个 walk-forward 窗口 × 3 个 seed = 18 次训练（每窗口一个子进程，内存隔离）。
期望：年化 mean 29.2%、std 27.9%、**min -3.1%**、IR mean 1.32、**胜率 16/18 = 89%**、
最差回撤 -41.9%、窗口效应/种子效应 = 0.295/0.039。

### 阶段 5 —— 嵌套参数搜索

```bash
uv run tq nested configs/ndrop_sweep.yaml
```

每个窗口内部用 valid 选参、test 评估。期望（净口径）：

| 窗口 | test 区间 | 选中 | test 年化 | test IR |
|---|---|---|---|---|
| W0 | 2014 | n_drop=5 | +63.93% | 2.89 |
| W1 | 2015 | n_drop=5 | +61.23% | 1.30 |
| W2 | 2016 | n_drop=5 | +1.28% | 0.07 |
| W3 | 2017 | n_drop=5 | +16.57% | 2.35 |
| W4 | 2018 | n_drop=3 | +2.52% | 0.10 |
| W5 | 2019 | n_drop=3 | +39.28% | 1.68 |

**6/6 窗口盈利**，最差年化 +1.28%；选择稳定性：n_drop=5 占 4/6。

---

## 3. 手工逐条核对（不用脚本）

```bash
# ① 基线 → 组合与信号指标
uv run tq run configs/baseline_lightgbm.yaml --tag check
#    看 runs/<id>/summary.json 的 portfolio / signal / layers / style / attribution

# ② 收益来源
uv run tq attribute <run_id>

# ③ 信号期限、分层、中性化
uv run tq decay
uv run tq layer  <run_id>
uv run tq style  <run_id>

# ④ 成本敏感性
uv run tq sweep configs/cost_sensitivity.yaml
#    看 runs/sweeps/<id>/sweep.html

# ⑤ 样本外
uv run tq robust configs/baseline_lightgbm.yaml --seeds 42,7,2024
#    看 runs/robust/<id>/robust.html

# ⑥ 嵌套选参
uv run tq nested configs/ndrop_sweep.yaml
#    看 runs/nested/<id>/nested.html

# ⑦ 横向对比两次实验
uv run tq compare
#    看 runs/compare.html（共同区间上重算的指标 + 参数差异表）
```

---

## 4. 复现时的注意事项

1. **指标口径**：默认**净**（含交易成本）。报告页上「净」和「毛」都标出来了。
   年化按 **238 个交易日**折算（与 qlib `risk_analysis` 一致）。
2. **别在 test 段选参**：valid 段才是选参的地方（`tq sweep` 默认如此）。
3. **内存**：机器可用内存低于 2GB 时 qlib 算特征会 OOM。`tq doctor` 会提前告诉你；
   也可以调小 `data.kernels`。
4. **数据末尾**：数据最后一个交易日（2020-09-25）没有次日价格，无法成交，
   回测区间自动回退到 2020-09-24。
5. **历史 run 的指标重算**：`uv run tq report --recompute`（口径变更后不必重训）。
6. **数字会有末位差异**：BLAS 线程数影响浮点求和顺序；结论不受影响。

---

## 5. 复现之后可以自己改什么

| 想改 | 改哪里 |
|---|---|
| 股票池 / 区间 / 模型 / 策略 / 成本 | `configs/*.yaml`（唯一配置来源） |
| 扫什么参数 | 配置的 `sweep.params` |
| 检验多少窗口 | 配置的 `robust.walk_forward` |
| 换策略 | 配置的 `strategy.class` + `module_path`（`BufferedTopkStrategy` / `PeriodicTopkStrategy` / qlib 自带） |
| 一次性跑全套 | `scripts/reproduce.sh` |

改完记得：`tq sweep`（valid 段找参数）→ `tq robust`（样本外验证）→ `tq nested`（窗口内选参）。
**只看 valid 段的结果就下结论，在这个策略上已经错了五次。**
