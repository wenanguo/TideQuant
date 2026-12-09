# TideQuant

基于 [qlib](https://github.com/microsoft/qlib) 的量化研究框架。目标不是一次性策略脚本，而是一条可复现、可留痕、可扩展的研究流水线：

```
数据 → 特征 → 训练 → 信号 → 组合 → 回测 → 评估 → 归档
```

qlib 提供内核（数据 / 特征 / 模型 / 回测 / 风险指标），本项目提供门面（配置、编排、产物、HTML 报告、参数扫描、实验对比）。

---

## 30 秒上手

```bash
uv sync                                        # 安装依赖（首次）
uv run tq doctor                               # 自检：依赖 + 本地数据 + 可用内存
uv run tq run configs/baseline_lightgbm.yaml   # 跑一次完整实验（约 3 分钟）
# 浏览器打开 runs/index.html 看结果
```

想一次跑完整条流程、并逐条核对所有结论：

```bash
scripts/reproduce.sh        # 6 个阶段，约 55 分钟
```

每个结论对应哪条命令、应该看到什么数字，见 [docs/REPRODUCE.md](docs/REPRODUCE.md)。

---

## 手工运行的完整主线

### 第 0 步：确认环境与数据

```bash
uv run tq doctor
```

输出逐项列出 Python 版本、pyqlib/mlflow 版本、provider 目录、交易日历、股票池、标的数量。
任何一项 `FAIL` 时命令以退出码 1 结束 —— **先修好再往下走**。

数据来自本机 `~/.qlib/qlib_data/cn_data`（A 股日频 3875 只，1999-11-10 ~ 2020-09-25，含 `csi100 / csi300 / csi500 / all` 池）。
本项目**不含任何数据下载逻辑**，也不会联网取数。换机器时需要自行准备这份数据。

### 第 1 步：改配置

所有实验参数集中在 `configs/*.yaml`，**这是唯一的配置来源**。基线配置长这样：

```yaml
experiment: {name, tag, seed}          # 运行名 / 标记 / 随机种子
data:       {provider_uri, region, universe, cache_dir}
handler:    {name, custom_features, label}
segments:   {train, valid, test}        # 三个区间的起止日期
model:      {class, module_path, kwargs} # qlib 模型与超参
strategy:   {class, module_path, kwargs} # 组合策略（TopkDropoutStrategy 等）
backtest:   {benchmark, account, exchange_kwargs}
sweep:      {params, select_by, segment} # 参数扫描网格
```

最常改的三处：

| 想改什么 | 改哪里 |
|---|---|
| 股票池 | `data.universe`（`csi300` / `csi500` / `csi100` / `all`） |
| 训练/验证/测试区间 | `segments.train` / `valid` / `test` |
| 持有多少只、换多少只 | `strategy.kwargs.topk` / `n_drop`（当前 `topk=20`，由 valid 段扫参选出） |
| 模型超参 | `model.kwargs.*`（LightGBM 参数） |
| 交易成本 | `backtest.exchange_kwargs.open_cost` / `close_cost` |

**三段的分工（防泄漏的关键）**

- `train` —— 训练模型
- `valid` —— LightGBM 的 early stopping 用它；**扫参也只用它**
- `test` —— 只在最后跑一次，**所有对外报告的指标都来自这里**

在 test 段上挑参数，等于把 test 变成调参集，之后报出的「样本外收益」将失去意义。

### 第 2 步：先干跑，确认计划无误

```bash
uv run tq run configs/baseline_lightgbm.yaml --dry-run
```

只校验配置和数据位置，打印区间与阶段计划，不训练。改完配置先跑这一条，省得等三分钟才发现写错了。

### 第 3 步：正式跑

```bash
uv run tq run configs/baseline_lightgbm.yaml --tag myexp
```

想临时改一两个参数而不动文件：

```bash
uv run tq run configs/baseline_lightgbm.yaml \
  --override strategy.kwargs.topk=20 \
  --override model.kwargs.num_boost_round=300
```

`--override` 只能改**已存在**的配置项（未知路径会直接报错），且暂不支持改列表元素（如 `segments.test`）—— 那类请直接编辑 YAML。

### 第 4 步：看结果

```bash
# 浏览器打开总览页，点 run_id 进详情
runs/index.html
```

每次运行会产出：

```
runs/<run_id>/
  report.html        自包含 HTML 报告（指标卡 + 净值图 + IC 图 + 配置明细 + 持仓摘要）★ 先看这个
  summary.json       唯一权威结果（机器可读）
  config.yaml        本次运行的完整配置快照（可直接复现）
  report_normal.csv  组合日报（净值/收益/换手/成本/基准）
  positions.csv      每日持仓明细
  equity.png         净值曲线
  ic.png             IC 序列
```

`report.html` 是**单个自包含文件**（图已 base64 内嵌），双击即可打开，也可以直接发给别人。

### 第 5 步：扫参 → 对比

```bash
uv run tq sweep      # 在 valid 段扫策略参数，产出 runs/sweeps/<id>/sweep.html
uv run tq compare    # 横向对比所有 run，产出 runs/compare.html
uv run tq robust     # 多窗口 + 多 seed 的样本外稳健性检验，产出 runs/robust/<id>/robust.html
```

- `sweep` **训练一次、扫描多次**（组合参数回测只要几秒，不必重训），结果按 `sweep.select_by` 排序，最优组合标 🏆。
  想连 test 段一起扫必须显式加 `--include-test`，页面会挂黄色警告条。
- `compare` 在**各 run 的共同日期区间**上重算指标与曲线保证可比，并列出**配置差异项**（只列取值不同的）。

### 稳健性检验（把「一次运气」变成「分布」）

```yaml
# configs/baseline_lightgbm.yaml
robust:
  seeds: [42]
  windows: []
  walk_forward:
    start: "2008-01-01"
    train_years: 5
    valid_years: 1
    test_years: 1
    step_years: 1
    end: "2020-09-25"
```

```bash
uv run tq robust                   # 按 walk-forward 规则逐窗口训练并评估
uv run tq robust --seeds 42,7,2024 # 叠加多个 seed（训练次数 = 窗口数 × seed 数）
```

执行前会打印窗口划分、训练次数与**预计耗时**（每次训练约 3 分钟）。
产物在 `runs/robust/<id>/`：`robust.html`（汇总 + 按窗口柱状图 + 明细）、`summary.json`、`results.csv`。

**三条纪律**：

- 各窗口的 **test 段互不重叠**（同一段行情不会被重复计入）
- 每个窗口内部仍是 train → valid → test 三段，valid 只用于 early stopping
- **跨窗口不做任何参数选择** —— 参数在检验前就定死了

结果要这样读：**均值会骗人，最差情况（最小值）才是你能拿来预期的数字**。页面同时给出
mean / std / min / max / median 与胜率（年化>0、IR>0 的比例）。

### ⚠ 口径：净 vs 毛

qlib 的 `report_normal['return']` 是**成本前**口径（qlib 故意把成本加回了收益列）。
本项目的组合指标默认是**净口径**：由账户净值曲线（`account`）推导，**含交易成本** ——
这才是能拿来预期的数字；报告页同时给出 `gross_*` 毛口径供对照。

这个区别不是学术问题：本项目策略的**日均换手约 42%**，成本假设一变，结论就翻转。

### 当前基线的实测结果（6 个 walk-forward 窗口 × 3 seed = 18 次训练，2014–2019 逐年）

净口径（含交易成本，假设 5bp/15bp）：

| | 数值 |
|---|---|
| 年化 mean / std | 29.2% / 27.9% |
| 年化 median | 21.8% |
| 年化 **min（最差）** | **-3.1%** |
| IR mean / min | 1.32 / **-0.14** |
| 回撤 mean / 最差 | -18.5% / -41.9% |
| IC mean / min | 0.055 / **+0.029** |
| 日均换手率 | **41.9%** |
| **胜率（年化>0）** | **16/18 = 88.9%** |
| **窗口效应**（窗口间标准差） | **0.295** |
| **种子效应**（窗口内标准差均值） | **0.039** |

毛口径（成本前）对照：年化 mean 39.0%、min +8.4%、胜率 18/18 —— **成本吃掉了约 10 个百分点的年化，
并把「100% 胜率」打回 89%**。

**窗口间波动是种子间波动的 7.5 倍** —— 不确定性几乎全部来自「市场时期」，
而非「模型训练的随机性」。换个种子最多影响 4 个百分点，换个年份能差 70 个百分点。

**topk=20 vs topk=50（同样的 18 次训练，净口径）**

| | topk=20（基线） | topk=50（qlib 默认） |
|---|---|---|
| 年化 mean | **29.2%** | 26.2% |
| 年化 **min（最差）** | **-3.1%** | **-14.4%** |
| IR mean / min | 1.32 / **-0.14** | 1.34 / **-0.62** |
| 日均换手率 | 41.9% | **17.7%** |
| **胜率（年化>0）** | **16/18 = 89%** | 12/18 = **67%** |

topk=20 在样本外的**最差情况与胜率都明显更好**（虽然换手率高 2.4 倍）——
但**逐窗口看并不一致**：2014/2015/2016/2018 topk=20 更好，2017/2019 topk=50 更好。
在**单一 2017–2020 全区间**上，净口径下 topk=50（18.4%）反而高于 topk=20（14.1%）。
**结论对区间敏感，不要把任何单一区间的排名当成定论。**

（`tq robust` 内部按窗口隔离到独立子进程、且同窗口的多个 seed 共用一份特征计算 ——
否则长循环会因 qlib 的全局缓存累积而 OOM。）

### 交易成本敏感性（valid 段，9 组成本假设）

| 买/卖成本 | 净年化 | 净IR | 净回撤 | 毛年化 |
|---|---|---|---|---|
| **5bp / 15bp（基线假设）** | **19.3%** | 0.57 | -38.2% | 28.3% |
| 5bp / 30bp | 12.5% | 0.37 | -38.4% | 28.3% |
| 5bp / 60bp | **-1.2%** | -0.03 | -40.0% | 28.2% |
| 10bp / 30bp | 10.2% | 0.30 | -38.5% | 28.2% |
| 20bp / 60bp | **-8.0%** | -0.24 | -43.5% | 28.2% |

**成本是最大的单一变量**：卖成本从 15bp 涨到 60bp，策略从年化 19.3% 变成 -1.2%。
注意毛口径那一列**几乎不动** —— 只看毛指标的人会以为成本无关紧要。

复现：`uv run tq sweep configs/cost_sensitivity.yaml`

### IC 衰减：信号该拿多久

```bash
uv run tq decay                      # 只训练一次，算各持有期的 IC（不跑回测）
uv run tq decay --horizons 1,2,3,5,10
```

每次 `tq run` 的 `summary.json` 也会带上 `ic_decay`，报告页有衰减曲线。

当前基线（test 段 2017–2020，topk=20/n_drop=5）：

| 持有期（交易日） | 1 | **3** | 5 | 10 | 20 |
|---|---|---|---|---|---|
| IC 均值 | 0.0478 | **0.0547** | 0.0500 | 0.0339 | 0.0293 |
| ICIR | 0.332 | **0.396** | 0.366 | 0.275 | 0.251 |

**信号在 3 日持有期达到峰值，比 1 日还高 14%**；10 日后衰减到 -38%。

配置隐含的平均持有期 = `topk / n_drop`，基线是 **4.0 个交易日** —— 恰好落在 IC 峰值附近。
这解释了前面那个矛盾：

- `topk=20 / n_drop=5` → 隐含持有 4 天 ✓ 与信号有效期匹配 → 样本外净口径最好
- `topk=100 / n_drop=10` → 隐含持有 **10 天** ✗ 超出信号有效期（10 日 IC 只剩 0.034）→ 样本外更差

**结论：换手节奏应该匹配信号的衰减周期，而不是越快越好。**
同时低换手配置确实更抗成本 —— 但它是用「少赚 alpha」换来「少付成本」，净账在样本外是亏的。

### 分层检验：信号是不是一个真实的排序信号

```bash
uv run tq layer <run_id>          # 用存档的预测值分析，不用重训
```

每次 `tq run` 也会把分层结果写进 `summary.json` 并渲染到报告页。

当前基线（test 段 2017–2020，按预测值分 5 组）：

| 分组 | Q1（最低） | Q2 | Q3 | Q4 | Q5（最高） |
|---|---|---|---|---|---|
| 平均前视收益 | -0.00080 | -0.00006 | +0.00037 | +0.00068 | **+0.00136** |

- **各组均值严格单调 ✓**，多空价差（Q5−Q1）日均 +0.00216、**IR 4.38**、价差为正的天数占 63.5%
- **但逐日完全单调的天数只占 6.7%** —— 单日排序噪声很大

**这个组合起来看才是关键**：信号在**平均意义上**排序正确，但**每天都排对**的次数很少。
这恰好解释了为什么**组合策略（持 20 只）有效而单票择时无效** ——
组合的价值就是把每日的排序噪声平均掉。这也解释了 IC 只有 0.048 却能做出年化 20%+：
IC 是横截面平均，相关性不需要每天都成立。

顺带产出：每次运行会存档 `predictions.csv.gz`（预测值），后续做中性化、换手归因等二次分析
**不需要重训**。

### 中性化检验：alpha 是风格暴露的代理吗

```bash
uv run tq style <run_id>          # 用存档的预测值分析，不用重训
```

每次 `tq run` 也会把中性化结果写进 `summary.json` 并渲染到报告页。

当前基线（test 段 2017–2020）：

| 指标 | 值 |
|---|---|
| 原始 IC | +0.0434 |
| 中性化后 IC | **+0.0329** |
| **保留比例** | **75.9%** |
| 信号被风格解释的比例 | 15.6% |
| 风格对收益的解释度 R² | 10.6% |
| 各风格自身 IC | 规模 +0.005 / 波动率 +0.008 / 反转 -0.003 / 动量 +0.006 |

**信号 76% 的预测力在剔除风格暴露后仍然保留** —— 它不是这几个风格代理的代理。

⚠ **强度的限制**：本地数据没有市值/行业，风格代理是用价量构造的近似
（规模=20 日均额、波动率=20 日收益标准差、反转=过去 20 日收益、动量=过去 60 日收益），
不是真实的多因子风格模型。所以这个结论只能说「**不是这四个简单代理的代理**」，
不能替代 Barra 之类的正规中性化。

### 排名缓冲策略：用少量 alpha 换大量成本

```yaml
strategy:
  class: BufferedTopkStrategy
  module_path: tidequant.strategy
  kwargs:
    topk: 20
    buffer: 0        # 排名缓冲带：持仓排名跌出 top(k+buffer) 才卖
```

基线（`TopkDropoutStrategy`）每天固定换掉 n_drop 只，日均换手 46%、成本吃掉毛收益 43.7%。
`BufferedTopkStrategy` 给持仓一个**排名缓冲带**：只有当持仓的信号排名跌出
`top(k + buffer)` 时才卖出。buffer 越大 → 换手越低，但持仓可能包含排名较差的标的
（牺牲一部分 alpha）。这是一次显式的权衡，由净口径检验来评判。

扫描：`uv run tq sweep configs/buffer_sweep.yaml`（扫 buffer ∈ 0/5/10/20/40，valid 段）

### 换手控制：n_drop 是对的旋钮，buffer 是错的方向

基线日均换手 46%、成本吃掉毛收益 43.7%，所以「降换手」是唯一能改善净收益的杠杆。试了两种机制（valid 段扫参、净口径）：

**① 排名缓冲带**（`BufferedTopkStrategy`）：持仓排名跌出 `top(k+buffer)` 才卖。
**结果：buffer 几乎不起作用**（n_drop=2 时 buffer 0/10/20 结果完全一样）—— 真正起作用的是卖出数量：
一旦触发就把带外持仓**全卖**（buffer=0 时换手 98%，反而更差）。

**② 每日卖出量 n_drop**（qlib 原生 `TopkDropoutStrategy`，只改 n_drop）：

| n_drop | 净年化 | 净IR | 换手 |
|---|---|---|---|
| 1 | 7.6% | 0.20 | 8.8%（太保守，持仓陈旧） |
| **2** | **21.6%** | **0.60** | **16.5%** |
| 3 | 17.4% | 0.51 | 23.6% |
| 5（基线） | 19.3% | 0.57 | 38.1% |

**n_drop=2 是甜点**：换手比基线低 57%，净 IR 反而更高。

但**样本外检验又一次把它否掉**（6 窗口 × 3 seed，净口径）：

| | n_drop=5（基线） | n_drop=2 |
|---|---|---|
| 年化 mean | **29.2%** | 23.1% |
| 年化 **min** | **-3.1%** | -9.4% |
| **胜率** | **16/18 = 89%** | 12/18 = 67% |

代价敏感性上 n_drop=2 完胜（valid 段，净口径）：

| 买/卖 | n_drop=2 | 净IR | n_drop=5 | 净IR |
|---|---|---|---|---|
| 5bp / 15bp | 21.7% | 0.60 | 15.6% | 0.46 |
| 20bp / 60bp | **+9.9%** | 0.28 | **-11.5%** | -0.34 |

**所以这是一个明确的取舍，而不是谁更好**：
- **n_drop=5（基线）**：样本外收益与胜率更高，但对成本假设极敏感（卖 60bp 就归零）
- **n_drop=2**：换手减半、成本假设收紧时仍为正，但样本外收益与胜率都更差

基线保持 n_drop=5；n_drop=2 记为「成本假设不确定时的备选」。

> ⚠ 这已经是**第五次**「valid 段的最优在样本外落败」（topk=20 vs 50、topk=100/n_drop=10、
> period=4 周期重排、n_drop=2 的两个实现）。**在这个策略上，单一区间的参数选择不可信。**

### 嵌套参数搜索：唯一可信的参数评估方式

```bash
uv run tq nested configs/ndrop_sweep.yaml
```

§「换手控制」里已经证明：固定切分上选出来的参数，**五次都没能迁移到样本外**。
正确的做法是把选参放进 walk-forward 窗口**内部**：

```
窗口 W:  train(W.train) → 模型
         ├─ 在 W.valid 上评估全部组合 → 选 IR 最高的那组
         └─ 用选中那组在 W.test 上评估 → 诚实的样本外成绩
```

参数只影响回测、不影响训练 → 每个窗口只训练一个模型，所有组合共用它。

实测（扫 n_drop ∈ {1,2,3,5}，6 窗口，净口径）：

| 窗口 | test 区间 | 窗口内选中 | test 年化 | test IR |
|---|---|---|---|---|
| W0 | 2014 | n_drop=5 | +63.93% | 2.89 |
| W1 | 2015 | n_drop=5 | +61.23% | 1.30 |
| W2 | 2016 | n_drop=5 | +1.28% | 0.07 |
| W3 | 2017 | n_drop=5 | +16.57% | 2.35 |
| W4 | 2018 | **n_drop=3** | +2.52% | 0.10 |
| W5 | 2019 | **n_drop=3** | +39.28% | 1.68 |

- **6/6 窗口全部盈利**，最差年化 **+1.28%**（固定参数基线在 2018 窗口是 -1.7%）
- **选择稳定性：n_drop=5 占 4/6 窗口** —— 参数选择跨窗口是有结构的

**结论**：「窗口内选参」这个**流程**比固定参数更稳健；而参数本身并非随机漂移 ——
真正不可信的是「在**固定**切分上选参」。

### 周期重排策略：一次被证伪的假设

基于 IC 衰减（峰值在 3–4 天）提出了一个假设：**持仓年龄应该与信号有效期对齐**。
为此实现了 `PeriodicTopkStrategy`（每 K 个交易日整体重排一次，`n_drop` 固定等于 `topk`）：

```yaml
strategy:
  class: PeriodicTopkStrategy
  module_path: tidequant.strategy
  kwargs:
    topk: 20
    n_drop: 20        # 周期重排 = 整体重排
    period: 4
```

**valid 段（2015–2016）上它赢了**：扫 `period × topk` 20 组，period=4 在所有 topk 下都是峰值
（净 IR 0.70 vs 每日部分换仓的 0.57，换手 26.5% vs 38.1%，回撤 -31.8% vs -38.2%），
而且成本抗性更强（卖 60bp 时 +5.7% vs -1.2%）。

**但样本外 walk-forward（6 窗口 × 3 seed）上它输了，而且输得很一致**：

| | 每日部分换仓 20/5 | 周期重排 period=4 |
|---|---|---|
| 年化 mean | **29.2%** | 19.0% |
| 年化 **min（最差）** | **-3.1%** | -15.5% |
| **胜率** | **16/18 = 89%** | 12/18 = 67% |
| 回撤 mean / 最差 | -18.5% / -41.9% | **-16.8% / -35.4%** |
| 日均换手 | 38.1% | **26.5%** |

逐窗口看，**每日部分换仓在全部 6 个窗口都赢**（2014 +72.6% vs +43.4%、
2015 +55.3% vs +45.3%、2016 +4.5% vs -3.2%、2017 持平、2018 -1.7% vs -9.6%、2019 +29.7% vs +23.5%）。

**假设被证伪，教训值得记下来**：**IC 衰减描述的是信号的期限，不是最优换手节奏**。
IC(3) > IC(1) 只说明「用 3 日持有期衡量时预测力更强」，并不意味着该每 3 天才动一次 ——
每日部分换仓能持续收割**排名动态**（任何一天出现更好的标的就换掉），而固定周期的整体重排会
把这些中间机会全部丢掉。

两个配置其实是**不同风险档位**，不是谁更好：
- **每日部分换仓**（换手 38%）：收益高、胜率高，但对成本假设极敏感
- **周期重排 period=4**（换手 26.5%）：收益低、胜率低，但回撤更小、成本抗性强

基线保留每日部分换仓（样本外三项都更好），周期重排作为「成本不确定时的备选」保留，
配置见 `configs/periodic_rebalance.yaml`。

### 一个必须记录的矛盾：换手率的两个维度结论相反

在 valid 段上扫 `topk × n_drop`（16 组，净口径）得到的最优是 **topk=100 / n_drop=10**
（净 IR 0.62、日均换手仅 16.2%），而当前基线 **topk=20 / n_drop=5** 是净 IR 0.57、换手 38.1%。
低换手配置在**所有**成本假设下都更好，成本越高优势越大：

| 买/卖 | 高换手 20/5 | 净IR | 低换手 100/10 | 净IR |
|---|---|---|---|---|
| 5bp / 15bp | 19.3% | 0.57 | **21.4%** | **0.62** |
| 10bp / 30bp | 10.2% | 0.30 | **17.6%** | **0.51** |
| 20bp / 60bp | **-8.0%** | -0.24 | **+9.9%** | **0.29** |

**但样本外 walk-forward 的结论相反**（同样 6 窗口 × 3 seed，净口径）：

| | topk=20 / n_drop=5 | topk=100 / n_drop=10 |
|---|---|---|
| 年化 mean | **29.2%** | 24.2% |
| 年化 **min（最差）** | **-3.1%** | **-20.1%** |
| **胜率** | **16/18 = 89%** | 14/18 = 78% |

**valid 段选出来的最优组合，样本外反而更差。** 两个维度（成本、样本外时间）的结论互相矛盾，
说明我们对「最优集中度/换手率」的理解并不稳定。一个合理的解释是：**这个 alpha 带有短期动量特征，
需要频繁换仓才抓得住；而频繁换仓在真实成本下会侵蚀收益** —— 也就是**可交易性可能被高估**。

基线保留 `topk=20 / n_drop=5`（样本外净口径最优），但**它的成本脆弱性是已知且已量化的风险**。
另一个候选是 `topk=100 / n_drop=10`（成本抗性强、样本外最差情况差）。

复现：`uv run tq sweep configs/turnover_sweep.yaml`

### 第 6 步：历史运行

```bash
uv run tq list            # 终端表格
uv run tq report          # 给历史 run 补生成 HTML 报告 + 重建索引页
```

---

## 命令参考

| 命令 | 作用 | 关键参数 |
|---|---|---|
| `tq doctor` | 环境与数据自检 | — |
| `tq run <config>` | 跑一次完整实验 | `--tag` `--override`（可重复） `--dry-run` |
| `tq report` | 补生成 HTML 报告 + 重建索引 | `--all`（强制全量重建）<br>`--recompute`（按当前指标口径重算，不用重跑训练） |
| `tq sweep [config]` | 策略参数扫描（默认 valid 段） | `--include-test` |
| `tq robust [config]` | 多窗口 + 多 seed 样本外稳健性检验 | `--seeds` `--override` |
| `tq decay [config]` | IC 衰减分析（信号该拿多久） | `--horizons` `--override` |
| `tq data status/sources/fetch/sync/verify` | 数据体检 / 渠道 / 抓取 / 增量同步 / 校验 | 见「数据更新」一节 |
| `tq layer <run_id>` | 分层检验（信号是否单调可分层） | `--quantiles` |
| `tq style <run_id>` | 中性化检验（alpha 是否只是风格代理） | — |
| `tq attribute <run_id>` | 换手归因（收益拆成 市场/alpha/成本） | — |
| `tq nested <config>` | 嵌套参数搜索（窗口内选参 → test 评估） | `--override` |
| `tq sweep <config>` | 参数扫描（valid 段） | `--override` |
| `tq compare` | 多 run 横向对比 | `--runs id1,id2` |
| `tq list` | 列出历史运行 | — |

也可以不用 CLI，直接当库用：

```python
from tidequant.config import load_config
from tidequant.pipeline import run_experiment

cfg = load_config("configs/baseline_lightgbm.yaml")
cfg.experiment.tag = "mytry"
res = run_experiment(cfg)
print(res.summary["portfolio"], res.summary["signal"])
print(res.run_dir)  # 产物目录
```

单步拆开调：`build_handler` → `build_dataset` → `build_model` → `model.fit` → `model.predict` → `run_backtest` → `portfolio_metrics` / `signal_metrics` → `write_run_artifacts`。

---

## 环境与安装

- Python 3.12（`uv python pin 3.12`）
- [uv](https://docs.astral.sh/uv/)
- 本机 qlib 样例数据：`~/.qlib/qlib_data/cn_data`

```bash
uv sync
```

构建后端用 uv 自带的 `uv_build`，**不需要从 PyPI 下载构建依赖**；依赖版本由 `uv.lock` 锁定。因此在 PyPI 不可达（网络受限/代理故障）时，只要缓存里有对应 wheel 仍能装上：

```bash
uv sync --offline        # 只用本地缓存，不访问网络
uv sync --locked         # 严格按 uv.lock 安装，不重新解析依赖
```

---

## 目录结构

```
configs/            实验配置（YAML，唯一配置来源）
src/tidequant/
  cli.py            tq 命令：doctor / run / report / sweep / compare / list
  config.py         配置模型、YAML 加载、点分路径覆盖
  runtime.py        provider 解析、缓存目录、qlib.init、mlflow 会话、环境自检
  dataset.py        Alpha158 特征处理与 train/valid/test 三段 DatasetH
  model.py          qlib 模型实例化
  strategy.py       组合策略构造
  backtest.py       qlib 回测执行（区间可参数化）
  evaluate.py       IC / ICIR / 风险指标（信号层为纯函数，不依赖 qlib）
  report.py         summary.json / CSV / PNG 落盘
  html_report.py    HTML 报告（详情页 / 索引页 / 扫描页 / 对比页），零新增依赖
  analysis.py       分层检验 + 中性化检验 + 换手归因
  strategy.py       组合策略：排名缓冲（降换手）、周期重排
  sweep.py          策略参数扫描（训练一次，扫描多组组合）
  pipeline.py       端到端编排（含 IC 衰减、隐含持有期）
  robustness.py     稳健性检验（walk-forward 窗口生成、逐窗口训练、汇总统计）
  compare.py        多 run 对比（共同区间对齐、指标重算、参数差异）
  runs.py           run_id、run 目录、运行索引
  pipeline.py       端到端编排
tests/              单测 + 端到端 smoke（slow 标记）
runs/               运行产物（不入库）
docs/superpowers/   设计文档与实施计划
```

---

## 测试与检查

```bash
uv run pytest              # 单测（默认跳过 slow）
uv run pytest -m slow      # 端到端：真实训练 + 回测 + 落盘（约 3–4 分钟）
uv run ruff check .
uv run ruff format --check .
```

---

## 常见问题

| 现象 | 原因与处理 |
|---|---|
| `uv sync` 报 `Failed to fetch https://pypi.org/simple/...` | 网络不通。用 `uv sync --offline`（缓存里通常都有）；加新依赖时才必须联网 |
| `tq doctor` 报 provider 目录缺失 | 需要本机有 `~/.qlib/qlib_data/cn_data`；本项目不提供下载 |
| 跑一次要好几分钟 | Alpha158 特征计算 + LightGBM 训练是大头；特征缓存后约 3 分钟（实测 179 秒） |
| `tq run` 报未知配置路径 | `--override` 只能覆盖已存在的项，且不能改列表元素 —— 改 YAML |
| 组合日报最后一天不在结果里 | 数据最后一个交易日没有次日价格，无法成交，回测区间自动回退一天 |
| 扫描结果不敢用 | 确认扫描区间是 `valid`；`--include-test` 的结果不是样本外结论 |

---

## 当前边界

- 只做**日频 A 股离线研究**，不含实盘 / 模拟盘 / 下单
- 模型限定 `LGBModel`（LightGBM）与 `LinearModel`（不装 torch）
- `handler.custom_features`（自定义特征）未实现，传入非空会明确报错
- 未实现：模型超参扫描（每组需重训）、分层回测与 IC 衰减分析、实盘接口
- 稳健性检验目前只覆盖「时间维度」与「训练随机性」两个维度，尚未做参数敏感性交叉检验
- **换手率是当前最大的成本风险**：日均换手约 42%，成本翻倍即吞掉大部分收益。
  降低换手（更大 `n_drop`、更少 `topk`）比优化信号更可能改善净收益 —— 尚未验证

---

## 数据更新：把数据补到最新

`tq data` 命令组负责把数据补到最新（数据已更新到 **2026-12-08**，6444 个交易日）：

```bash
uv sync --extra data              # 安装数据渠道依赖（baostock / akshare）
uv run tq data status              # 体检：覆盖区间、标的数、落后多少天
uv run tq data sources --probe     # 列出渠道并实测连通性
uv run tq data fetch --provider akshare --start 2020-09-26 \\
    --universe csi300 --constituents 000300 --benchmark SH000300   # 抓取 → 原始层（可 --resume 续跑）
uv run tq data sync --yes          # 原始层 → 增量写回 qlib .bin（自动备份）
uv run tq data verify              # 校验日历、行数、factor
```

**三层分离**：`fetch` 只写原始层（`~/.qlib/tidequant_raw/`），**不碰** qlib 目录；
`sync` 才写入且需 `--yes`，写前自动备份被改动的文件（`.bak-<时间戳>`）。

**渠道**（2026 现状）：

| 渠道 | 前置条件 | 特点 | 本机实测 |
|---|---|---|---|
| Baostock（默认） | pip，免注册免 token | 按日取全市场，最适合增量 | **端口 10030 不通** ❌ |
| AKShare | pip，免 token | 覆盖广；东财线并发会被限流 | ✓ 可用（需带 `sh600000` 前缀） |
| Tushare Pro | token + 积分（复权因子需 2000 分） | 批量按交易日切片最省心 | 未安装 |

**两个必须知道的限制**：
1. **复权口径**：默认用**后复权**（历史价格不随新数据改变）→ 增量追加安全。若要用前复权
   （历史会变），必须走 `tq data rebase --full` 全量重建。
2. **日历只能追加**：qlib 的 bin 按日历行索引定位，日历中间插入日期会让所有 bin 错位。
   落在日历中段、且不在日历里的日期会被跳过并告警。

> ⚠ **数据口径统一是硬要求**（详见 [METHODOLOGY.md §14](docs/METHODOLOGY.md)）：本机数据曾是
> 「qlib 官方（Yahoo）1999–2020 + AKShare 2020–2026」两段拼接，两个源的复权口径不同。
> 排查过程中还发现一个更严重的 bug：**qlib 的 bin 按日历位置存储**，而 sync 曾按「标的的实际
> 交易日」写入 → 标的一旦某天停牌，后续日期全部**错位一天**（实测 253 个 csi300 标的的
> 日收益相关性中位数只有 0.037、8.3% 为负）。修复后中位数 **0.729**、为负的 **0%**。
> 现在 provider 返回**不复权价 + point-in-time 因子**（自己从分红事件累乘，不用含未来信息的
> hfq），写入按**日历位置**对齐（缺数据填 NaN），并可用 `--replace-covered` 重建出
> 单一入口的数据集。

**数据已更新的实际验证**（2026-12-08）：
- 抓取 678 只标的（csi300 历史成分 + 当前成分 + 基准），覆盖 2020-09-21 ~ 2026-12-08
- 增量同步：**日历 4943 → 6444 天**，写入 99.6 万行，自动备份 4746 个文件
- `csi300.txt` 等指数成分文件的结束日期同步延长（259 行里 221 行延到 2026-12-08）
- qlib 读出 1519 行、**0 个 NaN**、无异常跳变；`tq data verify` 通过

扩展区间的样本外检验用 `configs/robust_extended.yaml`（walk-forward 从 6 个窗口延伸到 12 个，
test 段覆盖 2014–2025）。

### ⚠ 2026-12-09：数据 bug 推翻了「信号近 5 年衰减」这个结论

上面那批增量同步用的写入逻辑有**两个 bug**（详见 [METHODOLOGY §14](docs/METHODOLOGY.md)）：

1. **按交易日写、按日历存** → 标的停牌后**整体错位一天**；
2. **每次 sync 都清空指数成分文件** → 数据集失去 universe。

后果：2020-09 之后的增量段与正确数据的相关性中位数只有 **0.113**，个别标的出现
**-93% 的断点**。⇒ **「2020、2022、2023 是系统性亏损年」「信号近 5 年衰减」是数据 bug 造成的
假象**，不是市场行为。

修复后（写按日历位置对齐 + universe 修复 + 缓存隔离），三组**干净数据**上的同窗口结果：

| 测试年 | Yahoo-only（→2020） | 统一 PIT（→2026） | 修复后混合（→2026） |
|---|---|---|---|
| 2014 | +51.4% | **+97.0%** | +51.4% |
| 2015 | +23.7% | **+79.9%** | +23.7% |
| 2016 | +27.6% | +33.5% | +27.6% |
| 2017 | +31.4% | +56.8% | +31.4% |
| 2018 | **-6.7%** | **-13.1%** | **-6.7%** |
| 2019 | +47.9% | +48.3% | +47.9% |
| **2020** | — | **+36.6%** | **+49.5%** |
| 2021 | — | +33.3% | +40.4% |
| 2022 | — | -7.1% | -5.6% |
| 2023 | — | +13.9% | +9.0% |
| 2024 | — | +25.7% | +27.0% |
| 2025 | — | +52.9% | +42.2% |

| 汇总（净口径） | Yahoo-only（6 窗口） | 统一 PIT（12 窗口） | 修复后混合（12 窗口） |
|---|---|---|---|
| 年化 mean | +29.2% | **+38.1%** | +28.1% |
| 年化 min | -6.7% | -13.1% | -6.7% |
| IR mean | 1.60 | **1.73** | 1.30 |
| 回撤 mean | -17.0% | -19.3% | -19.2% |
| 胜率 | 83.3% | 83.3% | 83.3% |

**读法**：**「信号近 5 年衰减」被推翻**（2020–2025 除 2022 年外全部为正）；
窗口**符号一致** ⇒ 定性结论站得住；但同一批窗口的年化收益**差 9 个百分点** ⇒
**报告收益数字必须标注数据集**。

流程上因此加了一条硬要求：**换源/增量/重建之后先 `tq data audit`，再跑实验**。

### 亏损年归因：beta 拖累 vs 信号失效（2020 年那个坑）

> ⚠ 下表是**修复前的数据**上的诊断（增量段错位），数字已不可信，但**方法论仍然成立**：
> 要区分「beta 拖累」与「信号失效」，必须同时看 IC、分层单调性与多头端收益。

| 窗口 | 绝对年化 | 超额 | IC(P) | Q5−Q1 | 诊断 |
|---|---|---|---|---|---|
| W4 2018 | -6.7% | **+21.2%** | 0.060 | **+0.21%/日** | alpha 有效，**beta 拖累**（当年基准也跌） |
| **W6 2020** | **-21.2%** | **-46.0%** | **+0.083** | **-0.10%/日** | IC 为正但**多头端不赚钱** → **风格暴露**（模型偏好熊市板块） |
| W8 2022 | -4.2% | **+16.1%** | 0.018 | **+0.11%/日** | alpha 有效，**beta 拖累** |
| **W9 2023** | **-16.7%** | -3.8% | **-0.009** | -0.01%/日 | **信号真失效**（IC 与分层同时转负） |
| W10 2024 | +1.4% | -12.9% | 0.002 | +0.04%/日 | 信号接近失效（IC ≈ 0） |

**关键教训：Pearson IC 会被极端收益拉高，掩盖「高分组其实不赚钱」。**
2020 年 IC = +0.083 看起来不错，但 Q5（最高分组）的日均收益 ≈ 0 甚至为负 —— 而组合实际持有的
就是这一组，所以组合 -21%（基准 +25.5%）。只看 IC 会把这判断成「信号有效、只是市场差」。

因此本项目现在**同时输出 rank IC（Spearman）与分层结果**，并在报告页对「Q5 ≤ 0 但 IC 为正」
的情况自动挂警告。稳健性报告页也新增了「逐窗口诊断」表（年化/超额/IC(P)/IC(Rank)/Q5−Q1/单调性）。

## 换手归因：收益到底赚的是什么钱

```bash
uv run tq attribute <run_id>        # 读组合日报，不用重训
```

每次 `tq run` 也会把归因写进 `summary.json` 并渲染到报告页。

当前基线（test 段 2017–2020，topk=20/n_drop=5）：

| 项 | 年化 |
|---|---|
| 毛收益（成本前） | +25.11% |
| 交易成本拖累 | **-10.98%** |
| **净收益** | **+14.13%** |
| 其中：市场暴露（beta 1.05） | +10.44% |
| **其中：选股 alpha（净残差）** | **+3.70%** |

日均换手 46.1%，**成本占毛收益 43.7%**。

**这是整个项目最重要的一个数字**：25.1% 的毛收益里，约 4/10 是市场暴露（beta 1.05）、
43.7% 被交易成本吃掉，**真正的选股 alpha 只有约 3.7%/年** —— 而 5bp/15bp 的成本
假设本身还是乐观的。

> 年化按 **238 个交易日**折算（与 qlib `risk_analysis` 一致）。

---

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/GETTING_STARTED.md](docs/GETTING_STARTED.md) | **新人上手指南**：环境、5 分钟跑通、命令速查、结果怎么读 |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | **完整方法论**：口径、纪律、每个检验的原理与已知边界 |
| [docs/superpowers/specs/2026-12-08-data-update-design.md](docs/superpowers/specs/2026-12-08-data-update-design.md) | **数据更新模块设计**：渠道调研、qlib 二进制格式、复权口径 |

设计文档（`docs/superpowers/specs/`）与实施计划（`docs/superpowers/plans/`）：

| 主题 | 设计 | 计划 |
|---|---|---|
| MVP 框架（数据→回测→归档） | `2026-12-03-tidequant-mvp-design.md` | `2026-12-03-tidequant-mvp.md` |
| HTML 报告（详情页 / 索引页） | `2026-12-03-html-report-design.md` | `2026-12-03-html-report.md` |
| 对比台与参数扫描 | `2026-12-03-compare-and-sweep-design.md` | `2026-12-03-compare-and-sweep.md` |
| 稳健性检验（多窗口/多 seed） | `2026-12-03-robustness-design.md` | `2026-12-03-robustness.md` |
