# TideQuant 对比台与参数扫描 设计文档

- 日期：2026-12-03
- 状态：已实现（见 plans/2026-12-03-compare-and-sweep.md）
- 范围：① `tq compare` 实验对比台；② `tq sweep` 策略参数敏感性扫描

---

## 1. 意图

两个能力都指向同一个目的：**让「多跑几次实验」这件事产生判断力**，而不是只留下一堆数字。

- `tq compare`：横向对比若干次运行 —— 收益从哪来、参数差在哪。
- `tq sweep`：纵向扫描一个参数维度 —— 结论对参数有多敏感。

## 2. 共同前提：区间参数化

当前 `backtest.run_backtest` 与 `dataset.fetch_label` 都硬编码使用 `segments.test`。扫描要在 valid 段回测、对比要在任意区间重算指标，因此二者都要参数化：

- `dataset.fetch_label(cfg, segment="test")`
- `backtest.backtest_time_range(cfg, segment="test")` —— 新增 `segment` 参数，test 段沿用「末日回退一个交易日」规则
- `backtest.run_backtest(cfg, pred, segment="test")` —— 新增 `segment` 参数

默认值保持 `"test"`，现有行为不变。

## 3. `tq sweep`（参数扫描）

### 3.1 性能原则

**训练一次，扫描多次**。LightGBM 训练（2008–2014，Alpha158）需数分钟，而组合参数（topk/n_drop）的回测仅数秒。扫描器只在策略参数维度上复用同一个模型与同一份预测值。

若未来要扫模型超参（每次需重训），属于第二档能力，不在本次范围。

### 3.2 配置

```yaml
sweep:
  params:
    strategy.kwargs.topk: [20, 50, 100]
    strategy.kwargs.n_drop: [1, 5, 10]
  select_by: information_ratio
  segment: valid
```

`params` 的键是配置路径（与 `--override` 同一套路径语义），值为候选列表；实际组合为笛卡尔积。

### 3.3 防泄漏纪律

**默认只在 `segments.valid` 上扫描** —— 用 test 段选参数等于把 test 变成调参集，报告出来的样本外收益将失去意义。

- `--include-test` 开关可额外在 test 段扫描，但输出与页面上必须明确标注「该结果来自 test 段，不构成样本外结论」。
- 页面上始终显示「本次扫描使用区间」与「是否包含 test 段」两个醒目字段。

### 3.4 产物

```
runs/sweeps/<sweep_id>/
  summary.json     # 机器可读：网格、每组结果、排序、最优项、扫描区间
  results.csv      # 每行一组参数 + 指标，便于再分析
  sweep.html       # 排序表 + 每组净值曲线
```

`sweep_id` 格式 `<时间戳>-<实验名>-sweep`。

### 3.5 排序

按 `sweep.select_by` 指定指标排序，默认 `information_ratio`；若指标是 `max_drawdown`，按绝对值升序（回撤越小越好），其余按降序。

## 4. `tq compare`（对比台）

### 4.1 口径：共同区间

各次运行的区间可能不同。对比时：

1. 取所有选中 run 的 `report_normal.csv` 日期索引的**交集**作为共同区间；
2. 在共同区间上**重算指标**（年化/IR/回撤/超额），保证可比；
3. 曲线也只画共同区间，并在页面上写明「对比区间 = 共同区间 [起, 止]」与各 run 原始区间的差异。

### 4.2 页面内容（`runs/compare.html`）

1. **对比区间**与 run 数量；
2. **净值曲线叠加图**：每个 run 一条线（matplotlib 画 PNG 后 base64 内嵌，沿用现有风格，不写 JS canvas）；
3. **指标对比表**：每个 run 一行，列与索引页一致，每列高亮最优值；
4. **参数差异表**：深比较各 run 的 `config`，**只列出有差异的键**，展示为「run A: 值 | run B: 值」。

### 4.3 用法

```bash
uv run tq compare                          # 全部 run
uv run tq compare --runs <id1>,<id2>       # 指定 run
```

## 5. 模块划分

| 文件 | 职责 |
|---|---|
| `src/tidequant/config.py`（改） | 新增 `SweepConfig`（`params` / `select_by` / `segment`），挂到 `ExperimentConfig.sweep` |
| `src/tidequant/dataset.py`（改） | `fetch_label(cfg, segment="test")` |
| `src/tidequant/backtest.py`（改） | `backtest_time_range(cfg, segment="test")`、`run_backtest(cfg, pred, segment="test")` |
| `src/tidequant/sweep.py`（新增） | `run_sweep(cfg, root=None, include_test=False) -> SweepResult`：网格展开、训练一次、多组回测、排序、落盘 |
| `src/tidequant/html_report.py`（改） | 新增 `render_sweep_report(...)`、`render_compare(...)`、`write_sweep_report(...)`、`write_compare(...)` |
| `src/tidequant/compare.py`（新增） | 读取选中 run 的产物 → 共同区间对齐 → 指标重算 → 参数差异 → 调用渲染 |
| `src/tidequant/cli.py`（改） | 新增 `tq sweep`、`tq compare` |
| `src/tidequant/runs.py`（小改） | `iter_run_dirs` 已具备；补 `run_summary(run_id, root)` 读取单个 run 的 summary |

依赖方向：`sweep` / `compare` → 既有模块 → `html_report`（只依赖标准库 + pandas + matplotlib，不 import qlib）。

## 6. 测试

| 测试 | 内容 |
|---|---|
| `tests/test_backtest.py`（扩） | `backtest_time_range(cfg, "valid")` 返回 valid 段区间；`run_backtest(..., segment="valid")` 可用 |
| `tests/test_dataset.py`（扩） | `fetch_label(cfg, "valid")` 能取到 valid 段标签 |
| `tests/test_config.py`（扩） | `sweep.params` 解析与校验；网格笛卡尔积展开正确（纯函数 `expand_grid`） |
| `tests/test_sweep.py`（新） | `expand_grid` 的组合数与取值；排序规则（IR 降序 / 回撤升序）；**不训练**即可测的部分 |
| `tests/test_compare.py`（新） | 共同区间对齐（构造两个不同区间的 run 产物）；参数差异表只列差异项；指标重算 |
| `tests/test_html_report.py`（扩） | 扫描页与对比页渲染：含标注「扫描区间」「是否含 test」；对比页含共同区间说明 |
| `tests/test_cli.py`（扩） | `tq compare` 退出码 0 并生成 `runs/compare.html`；`tq sweep --help` 可用 |
| 端到端（slow） | 真实跑一次 sweep（2 组参数、小区间），断言 `sweep.html` 与 `results.csv` 存在 |

## 7. 风险与缓解

| 风险 | 缓解 |
|---|---|
| 扫描结果被误当作样本外结论 | 页面与 CLI 输出都显式标注扫描区间；`--include-test` 时额外红色警告条 |
| 共同区间可能很短甚至为空（各 run 区间不重叠） | 交集为空时明确报错并列出各 run 的原始区间，不静默产出空图 |
| sweep 网格爆炸（如 5×5×5=125 组回测） | 每组回测虽快，但仍设上限（默认 64 组），超出直接报错提示收窄网格 |
| 扫描时训练一次、但不同参数组共用同一模型，可能被误解为「每个参数都重新训练」 | 页面与文档明确写出「模型训练一次，全部组合共用」 |
| 对比页需要读多个 run 的 CSV | run 缺失或文件损坏时跳过并在该 run 行标注「数据缺失」，不整体失败 |

## 8. 我的决策（可推翻）

1. 扫描默认只扫 valid 段，`--include-test` 显式开启并带警告。
2. MVP 只扫策略参数（训练一次），模型超参扫描留作后续。
3. 对比按共同区间对齐并**重算指标**。
4. 曲线用 matplotlib 画 PNG 再内嵌，不引入 JS 图表库。
5. 网格上限 64 组。

## 9. 留给实现者

- `expand_grid` 的具体实现（笛卡尔积 + 参数路径解析）。
- 对比页与扫描页的具体版式、配色与警告条样式。
- `results.csv` 的列顺序。
