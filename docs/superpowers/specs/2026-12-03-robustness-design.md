# TideQuant 稳健性检验 设计文档

- 日期：2026-12-03
- 状态：已实现（见 plans/2026-12-03-robustness.md）
- 范围：多窗口（walk-forward）+ 多 seed 的样本外稳健性检验

---

## 1. 意图

当前所有业绩数字都来自**一次切分、一次训练**：无法区分「策略有效」与「运气好」。

本能力回答两个问题：

| 检验 | 变什么 | 回答什么 |
|---|---|---|
| 多窗口 walk-forward | 换 train/valid/test 的时间切分 | 换个市场时期还成立吗？ |
| 多 seed | 只改训练随机种子 | 结果换个随机性会飘多少？ |

**核心原则：最差情况才是可以拿来预期的数字，均值会骗人。** 汇总统计必须同时给出 mean / std / min / max 与胜率。

## 2. 设计决策

### 2.1 窗口生成

默认用**规则生成 walk-forward 窗口**（也可显式给 `windows:` 列表覆盖）：

```yaml
robust:
  seeds: [42]
  windows: []                    # 显式窗口 [{train:[..], valid:[..], test:[..]}]
  walk_forward:                  # 规则生成
    start: "2008-01-01"
    train_years: 5
    valid_years: 1
    test_years: 1
    step_years: 1
    end: "2020-09-25"
```

规则：从 `start` 开始，`train → valid → test` 依次占用指定年数，然后整体前进 `step_years`，直到 test 段超出 `end`。

**硬约束：各窗口的 test 段互不重叠**（walk-forward 推进步长 ≥ test_years 时自然满足；显式列表则由调用方保证，生成时校验并报错）。否则同一段行情被重复计入，统计失真。

### 2.2 规模与成本

一次完整训练实测 **179 秒**（特征已缓存）。训练次数 = 窗口数 × seed 数。

| 规模 | 训练次数 | 预计耗时 |
|---|---|---|
| 5 窗口 × 1 seed（默认） | 5 | ≈ 15 分钟 |
| 5 窗口 × 3 seed | 15 | ≈ 45 分钟 |
| 10 窗口 × 3 seed | 30 | ≈ 90 分钟 |

`tq robust` **执行前**先打印训练次数与预计耗时（按每次 180 秒估算），不让用户盲等。

### 2.3 seed 的作用范围

只改 LightGBM 的 `seed`（LightGBM 会派生 `bagging_seed` / `feature_fraction_seed`），影响 bagging 与特征采样的随机性；数据本身确定、顺序不变。

这测的是「**模型训练随机性**对业绩的影响」。若换个种子年化就从 25% 飘到 10%，说明该结果本身不可信 —— 这比多窗口更可能立刻暴露问题。

### 2.4 防泄漏纪律

- 每个窗口内部仍是 train → valid → test 三段：train 训练、valid 只用于 early stopping、test 只用于评估。
- **跨窗口不做任何参数选择**：参数在跑检验之前就已定死。
- 窗口之间互不共享 test 段。

## 3. 产物

```
runs/robust/<robust_id>/
  summary.json     每个（窗口, seed）的指标 + 汇总统计
  results.csv      明细表
  robust.html      汇总卡 + 按窗口的指标柱状图 + 多 seed 分布箱线图
```

**不写入 `runs/index.jsonl`** —— 这是「一批实验的统计」而非单次运行，混入会污染 `tq list` 与索引页。

`robust.html` 必须显著写明：**这是样本外分布，最差情况才是预期**；并展示每个窗口的原始区间。

## 4. 模块划分

| 文件 | 职责 |
|---|---|
| `src/tidequant/config.py`（改） | 新增 `RobustConfig` / `WalkForwardConfig`，挂到 `ExperimentConfig.robust` |
| `src/tidequant/robustness.py`（新增） | `generate_windows(wf)`（纯函数）、`aggregate_metrics(rows)`（纯函数）、`run_robustness(cfg, root)` |
| `src/tidequant/pipeline.py`（改） | 新增 `train_and_evaluate(cfg) -> dict`（训练 + 在 test 段评估，返回组合与信号指标，不落盘产物） |
| `src/tidequant/html_report.py`（改） | 新增 `render_robust_report(summary, charts)` / `write_robust_report(...)` |
| `src/tidequant/cli.py`（改） | 新增 `tq robust [config]`，`--seeds` 覆盖 |

依赖方向：`robustness` → `pipeline.train_and_evaluate` → 既有模块；渲染仍在 `html_report`（标准库 + pandas + matplotlib，零新增依赖）。

## 5. 测试

| 测试 | 内容 |
|---|---|
| `tests/test_robustness.py`（新） | `generate_windows`：窗口数、首末窗口区间、test 段互不重叠、越界不生成；`aggregate_metrics`：mean/std/min/max 与胜率计算；seed 列表为空时只跑一次 |
| `tests/test_config.py`（扩） | `robust` 配置解析与默认值 |
| `tests/test_pipeline.py`（扩） | `train_and_evaluate` 返回指标字典（slow） |
| `tests/test_html_report.py`（扩） | 稳健性页必须包含「最差情况才是预期」的提示与各窗口区间 |
| 端到端（slow） | 真实跑一次 2 窗口 × 1 seed 的小规模检验，断言 `robust.html` / `results.csv` 存在且行数正确 |

## 6. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 检验耗时很长，用户中途放弃 | 执行前打印预计次数与耗时；支持 `--seeds` 快速试跑；窗口可缩小 |
| 多次训练导致磁盘/缓存膨胀 | 特征缓存在 `.tidequant/cache`，不随窗口重复增长 |
| 统计量被少数极端窗口主导 | 同时给出 median 与 min/max，胜率按「年化>0」「IR>0」分别统计 |
| 检验结果被误当作「策略证明」 | 页面与 CLI 明确写出「样本外分布、最差情况才是预期」，且说明参数是检验前定死的 |

## 7. 我的决策（可推翻）

1. 默认 5 窗口 × 1 seed（只测时间维度），多 seed 需显式配置。
2. 窗口规则生成优先，显式列表可覆盖。
3. seed 只作用 LightGBM。
4. 产物独立目录，不进 `index.jsonl`。
5. 预计耗时按每次训练 180 秒估算。

## 8. 留给实现者

- 窗口日期推算用 `pandas.DateOffset(years=...)`。
- 汇总统计字段名与 `results.csv` 的列顺序。
- 图表具体形态（柱状图/箱线图的配色与标注）。
