# TideQuant HTML 报告设计文档

- 日期：2026-12-03
- 状态：已实现（见 plans/2026-12-03-html-report.md）
- 范围：把一次运行的散落产物汇总成可直接打开/转发的自包含 HTML 报告

---

## 1. 目标 / 非目标

### 目标
1. 一次运行产出一个**自包含 HTML**（`runs/<run_id>/report.html`）：指标卡 + 净值图 + IC 图 + 配置明细 + 持仓摘要，双击用浏览器打开，不联网、不需要服务。
2. 一个**索引页**（`runs/index.html`）：列出所有 run 的关键指标并链接到各自的详情页。
3. **零新增依赖**：只用标准库（`html.escape`、`base64`、`json`、`pathlib`）拼 HTML；图沿用已有的 PNG，转 base64 内嵌。
4. 现有产物**一个不删**：`summary.json` 仍是唯一权威结果，HTML 是它的派生物；`config.yaml` / 两个 CSV / 两张 PNG 全部保留。

### 非目标
- 不做跨 run 的曲线对比、不做图表联动筛选（那是「实验对比台」，属后续扩展）
- 不引入 jinja2 / 前端框架 / 任何静态站点生成器
- 不替换 `summary.json` / CSV 的机器可读地位（下游程序仍读 JSON）
- 不做「实时」报告页（不引入 Web 服务）

## 2. 产物形态

```
runs/
  index.html                      ← 索引页（所有 run 总览）
  index.jsonl                     ← 机器可读索引（已有，保留）
  <run_id>/
    report.html                   ← 新增：该次运行的自包含报告
    summary.json                  ← 已有，权威结果
    config.yaml                   ← 已有
    report_normal.csv / positions.csv
    equity.png / ic.png           ← 已有，report.html 内嵌其 base64
```

## 3. `report.html` 结构

单文件，从上到下：

1. **页眉**：实验名、run_id、tag、生成时间、qlib 版本、区间（train/valid/test）、数据股票池。
2. **组合指标卡**：年化收益、信息比率、最大回撤、超额年化、超额 IR（来自 `summary.json` 的 `portfolio`）。
3. **信号指标卡**：IC 均值、IC 标准差、ICIR、有效天数 / 评估天数（`summary.json` 的 `signal`）。
4. **净值图**：内嵌 `equity.png`（base64）。
5. **IC 图**：内嵌 `ic.png`（base64）。
6. **配置明细**（`<details>` 折叠，默认收起）：由 `config.yaml` 渲染成键值表。
7. **持仓摘要**（`<details>` 折叠，默认收起）：来自 `report_normal.csv` 与 `positions.csv`
   - 平均/最大每日持仓数
   - 平均换手率（`report_normal.csv` 的 `turnover` 列均值）
   - 最后交易日的持仓 Top10（按股数排序）
   - 「明细见 `positions.csv` / `report_normal.csv`」的相对链接
8. **内嵌原始数据**：`<script type="application/json">` 放入 `summary.json` 原文，供后续做对比台时直接读取（当前不消费）。

样式：内联 `<style>`，深浅色自适应（`prefers-color-scheme`），不引外部 CSS/字体。表格用简洁边框。**图表标签保持英文**（沿用现有约定）。

所有插值内容经 `html.escape` 处理。

## 4. `index.html` 结构

- 表格：run_id（链接到详情页）、experiment、tag、created_at、年化、IR、最大回撤、IC 均值、ICIR。
- 数值列做极值高亮（每列最优值加粗），便于一眼看出哪次最好。
- 无 run 时显示提示文案。

## 5. 生成方式

| 时机 | 行为 |
|---|---|
| `run_experiment` 结束 | 自动生成该 run 的 `report.html`（写完六件套之后） |
| `tq report` | 扫描 `runs/`，为**缺失** `report.html` 的历史 run 补生成，并重建 `index.html`；`--all` 强制全部重建 |

`index.html` 在每次 `run_experiment` 之后一并重建（成本低：读 `index.jsonl`）。

## 6. 模块划分

| 文件 | 职责 |
|---|---|
| `src/tidequant/html_report.py`（新增） | `render_run_report(...) -> str`、`render_index(...) -> str`、`write_run_report(...)`、`write_index(...)`；内部工具：`_embed_png`、`_esc_table`、`_metric_card` |
| `src/tidequant/report.py`（改） | 保留现有 PNG/CSV/JSON 落盘；新增调用 `html_report.write_run_report` |
| `src/tidequant/cli.py`（改） | 新增 `tq report` 子命令 |
| `src/tidequant/runs.py`（小改） | 暴露 `iter_run_dirs(root)` 供索引与补生成使用 |

依赖方向：`html_report` 只依赖标准库 + pandas（读 CSV）；不 import qlib。

## 7. 测试

| 测试 | 内容 |
|---|---|
| `tests/test_html_report.py` | 单文件自包含：生成的 HTML 含 `data:image/png;base64,`、含指标数值、不含未转义的 `<`（注入 `&`/`<` 的字段要被转义）；`index.html` 含各 run 的 run_id 与链接；缺失 PNG 时不崩（跳过该图） |
| `tests/test_cli.py`（扩） | `tq report` 退出码 0 且生成了 `runs/index.html` |
| 端到端 | 现有 smoke 测试不变；在流水线里额外断言 `report.html` 已生成 |

## 8. 风险与缓解

| 风险 | 缓解 |
|---|---|
| PNG base64 让 HTML 体积翻倍（现在 equity 93KB + ic 154KB → 约 330KB） | 可接受；若嫌大可后续加 `--no-embed` 退化为外链模式（不在本次范围） |
| `positions.csv` 有 1.7MB，嵌进 HTML 会臃肿 | 只放统计摘要，明细留 CSV |
| 历史 run 的 CSV/PNG 缺失（用户手动删过） | 生成器对缺失文件降级处理，不抛异常，图跳过并在页面上注明 |
| HTML 里内嵌 JSON 的 XSS | 内容来自自己的 run 目录，风险低；仍统一 `html.escape`，JSON 放在 `<script type="application/json">` 内并转义 `</` |

## 9. 我的决策（可推翻）

1. 文件名用 `report.html`（详情）与 `index.html`（索引）。
2. HTML 由 Python 直接拼字符串，不引入模板引擎。
3. 交互仅限 `<details>` 折叠。
4. 图内嵌为 base64，PNG 原文件保留。
5. `tq report` 默认「补生成 + 重建索引」，`--all` 才全量重建。

## 10. 留给实现者

- HTML 结构与类名的具体组织、配色细节。
- 索引页极值高亮的比较逻辑（按指标方向：回撤取最小绝对值，其余取最大）。
- 持仓摘要的具体字段与 Top N 取值（建议 N=10）。
