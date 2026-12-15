"""把一次运行的产物渲染成自包含的 HTML 报告。

只用标准库（``html.escape`` / ``base64`` / ``json``）拼 HTML，不引入模板引擎
或前端框架；图片以 base64 内嵌，生成的单个 HTML 文件可直接打开或转发。
"""

from __future__ import annotations

import base64
import html
import json
import statistics
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PORTFOLIO_LABELS = {
    "annualized_return": "年化收益（净）",
    "information_ratio": "信息比率 IR（净）",
    "max_drawdown": "最大回撤（净）",
    "gross_annualized_return": "年化收益（毛·成本前）",
    "gross_information_ratio": "信息比率 IR（毛·成本前）",
    "gross_max_drawdown": "最大回撤（毛·成本前）",
    "excess_annualized_return": "超额年化（净）",
    "excess_information_ratio": "超额 IR（净）",
    "avg_turnover": "日均换手率",
}

SIGNAL_LABELS = {
    "ic_mean": "IC 均值（Pearson）",
    "ic_std": "IC 标准差",
    "icir": "ICIR（Pearson）",
    "ic_rank_mean": "IC 均值（Rank/Spearman）",
    "ic_rank_ir": "ICIR（Rank）",
    "n_days": "评估天数",
    "n_valid_days": "有效天数",
}

STYLE = """
:root { color-scheme: light dark; }
* { box-sizing: border-box; }
body {
  margin: 0 auto; padding: 32px 24px 64px; max-width: 1080px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
  line-height: 1.6; color: #1c2024; background: #fbfbfc;
}
h1 { font-size: 24px; margin: 0 0 4px; }
h2 { font-size: 17px; margin: 32px 0 12px; }
h3 { font-size: 14px; margin: 20px 0 8px; color: #55606a; }
.meta { color: #6b7680; font-size: 13px; margin-bottom: 24px; }
.cards { display: flex; flex-wrap: wrap; gap: 12px; }
.card {
  flex: 1 1 150px; min-width: 140px; padding: 12px 16px;
  background: #fff; border: 1px solid #e3e6ea; border-radius: 10px;
}
.card .label { font-size: 12px; color: #6b7680; }
.card .value { font-size: 21px; font-weight: 600; margin-top: 2px; }
figure { margin: 0 0 8px; }
figure img { width: 100%; height: auto; border: 1px solid #e3e6ea; border-radius: 10px; background: #fff; }
figcaption { font-size: 12px; color: #6b7680; margin-top: 6px; }
details { background: #fff; border: 1px solid #e3e6ea; border-radius: 10px; padding: 10px 14px; margin-bottom: 12px; }
summary { cursor: pointer; font-weight: 600; font-size: 14px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; }
th, td { border-bottom: 1px solid #eceef1; padding: 6px 8px; text-align: left; }
th { color: #6b7680; font-weight: 500; }
td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
tr:last-child td { border-bottom: none; }
code { background: #f1f3f5; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
a { color: #1668dc; }
.note { font-size: 12px; color: #8a939c; margin-top: 6px; }
@media (prefers-color-scheme: dark) {
  body { color: #e6e9ec; background: #15181b; }
  .card, details, figure img { background: #1d2126; border-color: #2c3238; }
  th, td { border-color: #262b31; }
  th, .card .label, .meta, figcaption, .note { color: #99a3ac; }
  code { background: #23282e; }
  a { color: #6ea8ff; }
}
"""


def _esc(value: Any) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int,)):
        return f"{value:,}"
    if isinstance(value, float):
        if value != value:  # NaN
            return "—"
        return f"{value:.{digits}f}"
    return _esc(value)


def embed_png(path: Path) -> str | None:
    """把 PNG 读成 data URI；文件不存在时返回 None。"""
    path = Path(path)
    if not path.is_file():
        return None
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _cards(items: list[tuple[str, Any]]) -> str:
    cells = "".join(
        f'<div class="card"><div class="label">{_esc(label)}</div><div class="value">{_fmt(value)}</div></div>'
        for label, value in items
    )
    return f'<div class="cards">{cells}</div>'


def _ic_decay_chart(decay: dict) -> str | None:
    """IC 衰减曲线：横轴持有天数，纵轴 IC 均值。"""
    import io

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    points = sorted((int(k), v) for k, v in (decay or {}).items())
    if not points:
        return None
    horizons = [p[0] for p in points]
    means = [p[1].get("ic_mean") for p in points]
    valid = [(h, m) for h, m in zip(horizons, means, strict=True) if isinstance(m, (int, float))]
    if not valid:
        return None
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot([h for h, _ in valid], [m for _, m in valid], marker="o", linewidth=1.6, color="#4c8bf5")
    ax.axhline(0.0, color="#888", linewidth=0.8)
    ax.set_title("IC Decay by Holding Period")
    ax.set_xlabel("Holding Period (trading days)")
    ax.set_ylabel("IC")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    import base64 as _base64

    return "data:image/png;base64," + _base64.b64encode(buffer.getvalue()).decode("ascii")


def _layers_section(summary: dict) -> str:
    """分层收益区块：各组平均收益、多空价差、单调性。"""
    stats = summary.get("layers") or {}
    if not stats or not stats.get("group_means"):
        return ""
    group_means = stats["group_means"]
    rows = "".join(
        f"<tr><td>{_esc(name)}</td><td class='num'>{_fmt(value, 5)}</td></tr>" for name, value in group_means.items()
    )
    spread = stats.get("spread_mean")
    monotonicity = stats.get("monotonicity")
    win_rate = stats.get("top_bottom_win_rate")
    q5 = group_means.get("Q5")
    q1 = group_means.get("Q1")
    divergence = ""
    if isinstance(q5, (int, float)) and isinstance(q1, (int, float)) and spread is not None:
        if q5 <= 0:
            divergence = (
                "<div class='warning'>⚠ <strong>最高分组 Q5 的平均前视收益不为正</strong> —— "
                "组合实际持有的是这一组，等于多头端没抓到上涨的标的。"
                "此时若 IC（Pearson）仍为正，说明 IC 被极端收益拉高了，"
                "应以秩 IC 与分层单调性为准。</div>"
            )
    return (
        "<h2>分层检验</h2>"
        "<p class='note'>按预测值逐日分组（Q1 最低 → Q5 最高），看各组平均前视收益是否单调。"
        "单调说明信号是真实排序信号；不单调说明预测力集中在个别标的或时段。</p>"
        f"{divergence}"
        f"<table><thead><tr><th>分组</th><th class='num'>平均前视收益</th></tr></thead><tbody>{rows}</tbody></table>"
        "<p class='note'>"
        f"多空价差（Q5-Q1）均值 {_fmt(spread, 5)}"
        f" · 单调天数占比 {_fmt(monotonicity, 3)}"
        f" · 价差为正的天数占比 {_fmt(win_rate, 3)}"
        f" · 样本 {stats.get('n_days', 0)} 天"
        "</p>"
    )


def _style_section(summary: dict) -> str:
    """中性化检验区块：信号的预测力有多少来自风格暴露。"""
    stats = summary.get("style") or {}
    if not stats or stats.get("ic_raw") is None:
        return ""
    rows = "".join(
        f"<tr><td>{_esc(name)}</td><td class='num'>{_fmt(value, 4)}</td></tr>"
        for name, value in (stats.get("style_ics") or {}).items()
    )
    return (
        "<h2>中性化检验</h2>"
        "<p class='note'>把信号对风格代理（规模/波动率/反转/动量，均为价量代理）做逐日横截面回归，"
        "看残差还剩多少预测力。若残差 IC 接近 0，说明信号只是风格暴露的代理。</p>"
        f"<table><thead><tr><th>项</th><th class='num'>值</th></tr></thead><tbody>"
        f"<tr><td>原始 IC</td><td class='num'>{_fmt(stats.get('ic_raw'), 4)}</td></tr>"
        f"<tr><td>中性化后 IC</td><td class='num'>{_fmt(stats.get('ic_neutral'), 4)}</td></tr>"
        f"<tr><td>保留比例</td><td class='num'>{_fmt(stats.get('ic_retention'), 3)}</td></tr>"
        f"<tr><td>信号被风格解释的比例</td><td class='num'>{_fmt(stats.get('signal_style_r2_mean'), 3)}</td></tr>"
        f"<tr><td>风格对收益的解释度 R²</td><td class='num'>{_fmt(stats.get('style_r2_mean'), 3)}</td></tr>"
        f"</tbody></table>"
        f"<h3>各风格自身的 IC</h3>"
        f"<table><thead><tr><th>风格</th><th class='num'>IC</th></tr></thead><tbody>{rows}</tbody></table>"
    )


def _attribution_section(summary: dict) -> str:
    """换手归因区块：收益拆成 市场暴露 / 选股 alpha / 交易成本。"""
    stats = summary.get("attribution") or {}
    if not stats or stats.get("gross_annualized") is None:
        return ""
    rows = [
        ("毛收益（成本前）", stats.get("gross_annualized")),
        ("交易成本拖累", -abs(stats.get("cost_drag_annualized") or 0.0)),
        ("净收益（实际拿到）", stats.get("net_annualized")),
        ("其中：市场暴露（beta 贡献）", stats.get("market_contribution_annualized")),
        ("其中：选股 alpha（净残差）", stats.get("selection_contribution_annualized")),
    ]
    body = "".join(f"<tr><td>{_esc(label)}</td><td class='num'>{_fmt(value)}</td></tr>" for label, value in rows)
    beta = stats.get("beta")
    breakeven = stats.get("extra_cost_headroom")
    return (
        "<h2>换手归因</h2>"
        "<p class='note'>把收益拆成「市场暴露 / 选股 alpha / 交易成本」三块。"
        "额外成本余量 = 在当前成本假设之上，还能多付多少成本（买卖合计）才会让净 alpha 归零。</p>"
        f"<table><thead><tr><th>项</th><th class='num'>年化</th></tr></thead><tbody>{body}</tbody></table>"
        "<p class='note'>"
        f"beta {_fmt(beta, 3)}"
        f" · 日均换手 {_fmt(stats.get('avg_daily_turnover'), 3)}"
        f" · 成本占毛收益 {_fmt(stats.get('cost_share_of_gross'), 3)}"
        f" · 额外成本余量 {_fmt(breakeven, 4)}"
        "</p>"
    )


def _cost_sensitivity_section(summary: dict) -> str:
    """成本敏感度区块：结论对成本假设有多脆弱。"""
    curve = summary.get("cost_sensitivity") or {}
    rows_data = curve.get("rows") or []
    if not rows_data:
        return ""
    body = "".join(
        "<tr>"
        f"<td>{row.get('multiplier'):.1f}×</td>"
        f"<td class='num'>{_fmt(row.get('annualized_return'))}</td>"
        f"<td class='num'>{_fmt(row.get('information_ratio'), 2)}</td>"
        f"<td class='num'>{_fmt(row.get('excess_annualized'))}</td>"
        "</tr>"
        for row in rows_data
    )
    rate = curve.get("base_cost_rate")
    return (
        "<h2>成本敏感度</h2>"
        "<p class='note'>同一回测在不同成本假设下的结果（0× = 零成本，1× = 当前假设）。"
        "结论必须和它对成本假设的依赖一起读 —— 否则年化数字会被当成承诺。</p>"
        f"<table><thead><tr><th>成本假设</th><th class='num'>年化收益</th>"
        f"<th class='num'>IR</th><th class='num'>超额年化</th></tr></thead>"
        f"<tbody>{body}</tbody></table>"
        f"<p class='note'>当前综合费率 {_fmt(rate, 4)}（每次换手）· 样本 {curve.get('n_days', 0)} 天</p>"
    )


def _nested_section_rows(summary: dict) -> str:
    """嵌套搜索：每个窗口选了什么、test 段表现如何。"""
    selection = summary.get("selection") or {}
    rows_data = selection.get("selected") or []
    windows = summary.get("windows") or []
    spans = {w.get("window_index"): w.get("window", {}) for w in windows}

    rows = []
    for item in rows_data:
        index = item.get("window_index")
        window = spans.get(index, {})
        valid = item.get("valid") or {}
        test = item.get("test") or {}
        rows.append(
            f"<tr><td>W{index}</td>"
            f"<td>{_esc(' ~ '.join(window.get('test', [])))}</td>"
            f"<td>{_esc(json.dumps(item.get('params'), ensure_ascii=False))}</td>"
            f"<td class='num'>{_fmt(valid.get('information_ratio'), 3)}</td>"
            f"<td class='num'>{_fmt(test.get('annualized_return'))}</td>"
            f"<td class='num'>{_fmt(test.get('information_ratio'), 3)}</td></tr>"
        )
    return "".join(rows)


def render_nested_report(summary: dict) -> str:
    """渲染嵌套搜索报告页。"""
    selection = summary.get("selection") or {}
    metric = summary.get("metric", "information_ratio")
    top = selection.get("top_choice")
    frequency = selection.get("top_choice_frequency")

    cards = _cards(
        [
            ("窗口内选参 → test 均值", selection.get("selected_test_mean")),
            ("test 最差", selection.get("selected_test_min")),
            ("test 最好", selection.get("selected_test_max")),
            ("test 胜率", selection.get("selected_test_win_rate")),
            ("最高频选择", json.dumps(top, ensure_ascii=False) if top else None),
            ("选择稳定性", frequency),
        ]
    )
    table = (
        "<table><thead><tr><th>窗口</th><th>test 区间</th><th>选中的参数</th>"
        f"<th class='num'>valid IR</th><th class='num'>test 年化</th><th class='num'>test IR</th></tr></thead>"
        f"<tbody>{_nested_section_rows(summary)}</tbody></table>"
    )
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(summary.get("experiment", "nested"))} · 嵌套参数搜索</title>
<style>{STYLE}</style>
</head>
<body>
<h1>嵌套参数搜索 · {_esc(summary.get("experiment", ""))}</h1>
<div class="meta">
  <code>{_esc(summary.get("nested_id", ""))}</code>
  <br>每个 walk-forward 窗口<b>内部</b>用 valid 段选参、再用 test 段评估 ·
  窗口数 {_esc(summary.get("n_windows", 0))} · 排序指标 {_esc(metric)}
</div>
<p class="note">这是本项目里唯一不受「valid 段选参不可信」影响的评估方式：
参数在每个窗口内部选，评估始终落在该窗口的 test 段。</p>

<h2>汇总</h2>
{cards}

<h2>逐窗口</h2>
{table}

<p class="note">机器可读结果见同目录 <code>summary.json</code>。</p>
</body>
</html>
"""


def write_nested_report(nested_dir: Path, summary: dict) -> Path:
    """写出嵌套搜索报告页 ``nested.html``。"""
    nested_dir = Path(nested_dir)
    nested_dir.mkdir(parents=True, exist_ok=True)
    target = nested_dir / "nested.html"
    target.write_text(render_nested_report(summary), encoding="utf-8")
    return target


def _holding_note(summary: dict) -> str:
    """一句话说明当前配置隐含的平均持有期。"""
    days = summary.get("implied_holding_days")
    if not days:
        return ""
    return f"当前配置隐含的平均持有期约 {days:.1f} 个交易日（topk/n_drop）"


def _ic_decay_table(decay: dict) -> str:
    points = sorted((int(k), v) for k, v in (decay or {}).items())
    if not points:
        return "<p class='note'>没有 IC 衰减数据</p>"
    rows = []
    for horizon, item in points:
        rows.append(
            f"<tr><td>{horizon}</td>"
            f"<td class='num'>{_fmt(item.get('ic_mean'))}</td>"
            f"<td class='num'>{_fmt(item.get('icir'))}</td>"
            f"<td class='num'>{_fmt(item.get('n_valid_days'))}</td></tr>"
        )
    return (
        "<table><thead><tr><th>持有期（交易日）</th><th class='num'>IC 均值</th>"
        "<th class='num'>ICIR</th><th class='num'>有效天数</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def _figure(data_uri: str | None, caption: str) -> str:
    if not data_uri:
        return f'<p class="note">{_esc(caption)}：图表不可用（文件缺失）</p>'
    return f'<figure><img src="{data_uri}" alt="{_esc(caption)}"><figcaption>{_esc(caption)}</figcaption></figure>'


def _config_table(config: Any) -> str:
    if not isinstance(config, dict):
        return "<p class='note'>没有配置信息</p>"
    rows = []

    def walk(prefix: str, node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                walk(f"{prefix}.{key}" if prefix else str(key), value)
        elif isinstance(node, list):
            rendered = ", ".join(_fmt(v) for v in node)
            rows.append(f"<tr><td>{_esc(prefix)}</td><td>{rendered}</td></tr>")
        else:
            rows.append(f"<tr><td>{_esc(prefix)}</td><td>{_fmt(node)}</td></tr>")

    walk("", config)
    body = "".join(rows)
    return f"<table><tbody>{body}</tbody></table>"


def _positions_summary(run_dir: Path) -> str:
    positions_path = run_dir / "positions.csv"
    report_path = run_dir / "report_normal.csv"
    blocks: list[str] = []

    if positions_path.is_file():
        try:
            import pandas as pd

            frame = pd.read_csv(positions_path)
            if not frame.empty and {"datetime", "instrument", "amount"} <= set(frame.columns):
                per_day = frame.groupby("datetime")["instrument"].nunique()
                last_day = frame["datetime"].max()
                top = frame[frame["datetime"] == last_day].nlargest(10, "amount")
                rows = "".join(
                    f"<tr><td>{_esc(r.instrument)}</td><td class='num'>{_fmt(r.amount, 2)}</td></tr>"
                    for r in top.itertuples()
                )
                blocks.append(
                    "<h3>每日持仓数</h3>"
                    f"<p class='note'>平均 {_fmt(per_day.mean(), 1)} 只，"
                    f"最多 {_fmt(per_day.max(), 0)} 只</p>"
                    f"<h3>最后交易日（{_esc(last_day)}）持仓 Top {len(top)}</h3>"
                    f"<table><thead><tr><th>标的</th><th class='num'>数量</th></tr></thead>"
                    f"<tbody>{rows}</tbody></table>"
                )
        except Exception as exc:  # noqa: BLE001 - 摘要失败不应让整页挂掉
            blocks.append(f"<p class='note'>持仓摘要读取失败：{_esc(exc)}</p>")
    else:
        blocks.append("<p class='note'>positions.csv 不存在</p>")

    if report_path.is_file():
        try:
            import pandas as pd

            frame = pd.read_csv(report_path)
            if "turnover" in frame.columns and not frame.empty:
                blocks.append(f"<h3>换手率</h3><p class='note'>日均换手率 {_fmt(frame['turnover'].mean())}</p>")
        except Exception as exc:  # noqa: BLE001
            blocks.append(f"<p class='note'>换手率读取失败：{_esc(exc)}</p>")

    blocks.append(
        "<p class='note'>完整明细见同目录下的 <code>positions.csv</code> 与 <code>report_normal.csv</code></p>"
    )
    return "".join(blocks)


def render_run_report(run_dir: Path) -> str:
    """渲染单个 run 的自包含 HTML 报告。"""
    run_dir = Path(run_dir)
    summary_path = run_dir / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"缺少 summary.json，无法生成报告: {run_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    config = summary.get("config")
    config_yaml = run_dir / "config.yaml"
    if config is None and config_yaml.is_file():
        try:
            config = yaml.safe_load(config_yaml.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - 配置损坏不应阻断报告生成
            config = None

    portfolio = summary.get("portfolio") or {}
    signal = summary.get("signal") or {}
    segments = summary.get("segments") or {}

    meta_bits = [
        f"运行时间 {_esc(summary.get('created_at', '—'))}",
        f"qlib {_esc(summary.get('qlib_version', '—'))}",
    ]
    if segments.get("test"):
        meta_bits.append(f"测试区间 {segments['test'][0]} ~ {segments['test'][1]}")

    portfolio_cards = _cards(
        [(label, portfolio.get(key)) for key, label in PORTFOLIO_LABELS.items() if key in portfolio]
    )
    signal_cards = _cards([(label, signal.get(key)) for key, label in SIGNAL_LABELS.items() if key in signal])

    payload = json.dumps(summary, ensure_ascii=False, default=str).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(summary.get("experiment", "run"))} · {_esc(summary.get("run_id", ""))}</title>
<style>{STYLE}</style>
</head>
<body>
<h1>{_esc(summary.get("experiment", "run"))}</h1>
<div class="meta">
  <code>{_esc(summary.get("run_id", ""))}</code>
  {("&nbsp;·&nbsp;标签 " + _esc(summary.get("tag"))) if summary.get("tag") else ""}
  <br>{" · ".join(meta_bits)}
</div>

<h2>组合指标</h2>
<p class="note">标注「净」的是真实账户净值口径（<strong>含交易成本</strong>，可预期的数字）；
标注「毛」的是 qlib 的成本前口径，仅供对照。</p>
{portfolio_cards}

<h2>信号指标</h2>
{signal_cards}

<h2>净值曲线</h2>
{_figure(embed_png(run_dir / "equity.png"), "Equity Curve")}

<h2>信息系数</h2>
{_figure(embed_png(run_dir / "ic.png"), "Information Coefficient")}

<h2>IC 衰减</h2>
<p class="note">同一份预测对不同持有期的前视收益的 IC —— 用它判断「信号该拿多久」，
也就能反推换手率该不该调。
{_holding_note(summary)}</p>
{_figure(_ic_decay_chart(summary.get("ic_decay", {})), "IC Decay")}
{_ic_decay_table(summary.get("ic_decay", {}))}

{_layers_section(summary)}

{_style_section(summary)}

{_attribution_section(summary)}
{_cost_sensitivity_section(summary)}

<details>
<summary>配置明细</summary>
{_config_table(config)}
</details>

<details>
<summary>持仓摘要</summary>
{_positions_summary(run_dir)}
</details>

<p class="note">本页面由 TideQuant 自动生成；机器可读的权威结果见同目录 <code>summary.json</code>。</p>
<script type="application/json" id="run-data">{payload}</script>
</body>
</html>
"""


SWEEP_METRIC_LABELS = {
    "annualized_return": "年化收益（净）",
    "information_ratio": "IR（净）",
    "max_drawdown": "最大回撤（净）",
    "gross_annualized_return": "年化（毛）",
    "gross_information_ratio": "IR（毛）",
    "excess_annualized_return": "超额年化（净）",
    "excess_information_ratio": "超额 IR（净）",
    "ic_mean": "IC 均值",
    "icir": "ICIR",
    "avg_turnover": "日均换手率",
}


def render_sweep_report(summary: dict, curves: dict[str, dict] | None = None) -> str:
    """渲染参数扫描页。"""
    results = summary.get("results") or []
    segment = summary.get("segment", "?")
    include_test = bool(summary.get("include_test"))
    select_by = summary.get("select_by", "information_ratio")

    warning = ""
    if include_test:
        warning = (
            '<div class="warning">⚠ 本次扫描<strong>包含 test 段</strong>，'
            "这些结果来自样本外区间，<strong>不可作为样本外结论</strong>；"
            "选参数请只看 valid 段。</div>"
        )

    metric_keys: list[str] = []
    for row in results:
        for key in list(row.get("portfolio") or {}) + list(row.get("signal") or {}):
            if key in SWEEP_METRIC_LABELS and key not in metric_keys:
                metric_keys.append(key)
    param_keys: list[str] = []
    for row in results:
        for key in row.get("params", {}):
            if key not in param_keys:
                param_keys.append(key)

    # ⚠ 用 IR 排序时的已知偏差：IR 的分母惩罚低波动，会偏好**高换手**组合，
    #   而净口径下高换手常常更差（见 METHODOLOGY §20）⇒ 必须提示同时看换手列。
    turnover_warning = ""
    if select_by in {"information_ratio", "gross_information_ratio"} and results:
        best_row = results[0]
        best_turnover = (best_row.get("portfolio") or {}).get("avg_turnover")
        turnovers = [
            float((row.get("portfolio") or {}).get("avg_turnover"))
            for row in results
            if isinstance((row.get("portfolio") or {}).get("avg_turnover"), (int, float))
        ]
        if best_turnover is not None and turnovers:
            median = float(statistics.median(turnovers))
            if float(best_turnover) > median * 1.3:
                turnover_warning = (
                    f"<div class='warning'>本次按 {_esc(SWEEP_METRIC_LABELS.get(select_by, select_by))} 排序，"
                    f"而选中的组合换手率 {_fmt(best_turnover, 3)} 明显高于中位数 {_fmt(median, 3)}。"
                    "IR 的分母惩罚低波动，因此会系统性偏好高换手组合 —— 而净口径下高换手常常更差。"
                    "请务必同时检查「日均换手率」这一列，必要时改用净收益选参。</div>"
                )

    best = {}
    for key in metric_keys:
        values = []
        for row in results:
            value = (row.get("portfolio") or {}).get(key, (row.get("signal") or {}).get(key))
            if isinstance(value, (int, float)) and value == value:
                values.append(float(value))
        if values:
            best[key] = max(values) if key != "max_drawdown" else min(values, key=abs)

    header = "".join(f'<th class="num">{_esc(SWEEP_METRIC_LABELS[key])}</th>' for key in metric_keys)
    param_header = "".join(f"<th>{_esc(key)}</th>" for key in param_keys)
    body = []
    for index, row in enumerate(results):
        cells = [f"<td>{'🏆 ' if index == 0 else ''}{_esc(row.get('segment', ''))}</td>"]
        cells.extend(f"<td>{_esc(row.get('params', {}).get(key, ''))}</td>" for key in param_keys)
        for key in metric_keys:
            value = (row.get("portfolio") or {}).get(key, (row.get("signal") or {}).get(key))
            text = _fmt(value)
            if key in best and isinstance(value, (int, float)) and float(value) == best[key]:
                text = f"<strong>{text}</strong>"
            cells.append(f'<td class="num">{text}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")

    table = f"<table><thead><tr><th>区间</th>{param_header}{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    if not results:
        table = "<p class='note'>没有扫描结果</p>"

    figures = ""
    if curves:
        for key, payload in curves.items():
            data_uri = _curve_png(payload)
            if data_uri:
                figures += _figure(data_uri, key)

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(summary.get("experiment", "sweep"))} · 参数扫描</title>
<style>{STYLE}
.warning {{ background: #fff3cd; border: 1px solid #f0c36d; color: #7a5b00;
  padding: 10px 14px; border-radius: 10px; margin-bottom: 18px; }}
@media (prefers-color-scheme: dark) {{
  .warning {{ background: #3a2f12; border-color: #6b5518; color: #ffd980; }}
}}
</style>
</head>
<body>
<h1>参数扫描 · {_esc(summary.get("experiment", ""))}</h1>
<div class="meta">
  <code>{_esc(summary.get("sweep_id", ""))}</code>
  <br>扫描区间：<strong>{_esc(segment)}</strong>
  · 排序指标：{_esc(SWEEP_METRIC_LABELS.get(select_by, select_by))}
  · {_esc(summary.get("model_note", ""))}
</div>
{warning}
{turnover_warning}
<h2>结果</h2>
{table}
{("<h2>各组合净值曲线</h2>" + figures) if figures else ""}
<p class="note">机器可读结果见同目录 <code>summary.json</code> 与 <code>results.csv</code>。</p>
</body>
</html>
"""


def _curve_png(payload: dict | None) -> str | None:
    """把一条净值曲线画成 PNG 并转成 data URI。"""
    if not payload or "datetime" not in payload:
        return None
    import io

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = payload["datetime"]
    for column in payload:
        if column == "datetime":
            continue
        values = payload[column]
        ax.plot(x, values, linewidth=1.3, label=column)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    import base64 as _base64

    return "data:image/png;base64," + _base64.b64encode(buffer.getvalue()).decode("ascii")


def write_sweep_report(sweep_dir: Path, summary: dict, curves: dict[str, dict] | None = None) -> Path:
    """写出扫描页 ``sweep.html``。"""
    sweep_dir = Path(sweep_dir)
    sweep_dir.mkdir(parents=True, exist_ok=True)
    target = sweep_dir / "sweep.html"
    target.write_text(render_sweep_report(summary, curves), encoding="utf-8")
    return target


COMPARE_METRIC_LABELS = {
    "annualized_return": "年化收益（净）",
    "information_ratio": "信息比率 IR（净）",
    "max_drawdown": "最大回撤（净）",
    "gross_annualized_return": "年化收益（毛）",
    "gross_information_ratio": "IR（毛）",
    "excess_annualized_return": "超额年化（净）",
    "excess_information_ratio": "超额 IR（净）",
    "avg_turnover": "日均换手率",
}


def _equity_png(frames: dict[str, pd.DataFrame]) -> str | None:
    """把多条净值曲线画在一张图上并转成 data URI。"""
    import io

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    usable = {k: v for k, v in frames.items() if v is not None and not v.empty}
    if not usable:
        return None
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for run_id, frame in usable.items():
        series = frame["account"].astype(float) if "account" in frame.columns else None
        if series is None:
            continue
        base = series.iloc[0]
        ax.plot(series.index, series / base if base else series, linewidth=1.3, label=run_id)
    ax.set_title("Equity Curves (common window)")
    ax.set_ylabel("Normalized Value")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    import base64 as _base64

    return "data:image/png;base64," + _base64.b64encode(buffer.getvalue()).decode("ascii")


def render_compare(data: dict) -> str:
    """渲染多 run 对比页。"""
    start, end = data["window"]
    metrics = data.get("metrics") or {}
    frames = data.get("frames") or {}
    run_ids = list(data.get("run_ids") or [])

    metric_keys = [key for key in COMPARE_METRIC_LABELS if any(key in (metrics.get(r) or {}) for r in run_ids)]
    best = {}
    for key in metric_keys:
        values = [
            float(metrics[r][key])
            for r in run_ids
            if key in (metrics.get(r) or {}) and metrics[r][key] == metrics[r][key]
        ]
        if values:
            best[key] = max(values) if key != "max_drawdown" else min(values, key=abs)

    header = "".join(f'<th class="num">{_esc(COMPARE_METRIC_LABELS[key])}</th>' for key in metric_keys)
    body = []
    for run_id in run_ids:
        run_metrics = metrics.get(run_id) or {}
        cells = [
            f"<td>{_esc(run_id)}</td>",
            f"<td>{_esc((data.get('spans') or {}).get(run_id, ''))}</td>",
        ]
        for key in metric_keys:
            value = run_metrics.get(key)
            text = _fmt(value)
            if key in best and isinstance(value, (int, float)) and float(value) == best[key]:
                text = f"<strong>{text}</strong>"
            cells.append(f'<td class="num">{text}</td>')
        body.append(f"<tr>{''.join(cells)}</tr>")

    table = (
        f"<table><thead><tr><th>run_id</th><th>原始区间</th>{header}</tr></thead><tbody>{''.join(body)}</tbody></table>"
    )

    diff_rows = []
    for diff in data.get("differences") or []:
        values = " | ".join(f"{_esc(run)}: {_esc(value)}" for run, value in diff["values"].items())
        diff_rows.append(f"<tr><td>{_esc(diff['key'])}</td><td>{values}</td></tr>")
    diff_table = (
        f"<table><thead><tr><th>配置项</th><th>各 run 取值</th></tr></thead><tbody>{''.join(diff_rows)}</tbody></table>"
    )
    if not diff_rows:
        diff_table = "<p class='note'>各 run 的配置完全相同</p>"

    warning = ""
    if data.get("warnings"):
        items = "".join(f"<li>{_esc(item)}</li>" for item in data["warnings"])
        warning = f'<div class="warning">部分 run 数据缺失：<ul>{items}</ul></div>'

    curve = _equity_png(frames)
    figure = _figure(curve, "Equity Curves") if curve else ""

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TideQuant 实验对比</title>
<style>{STYLE}
.warning {{ background: #fff3cd; border: 1px solid #f0c36d; color: #7a5b00;
  padding: 10px 14px; border-radius: 10px; margin-bottom: 18px; }}
@media (prefers-color-scheme: dark) {{
  .warning {{ background: #3a2f12; border-color: #6b5518; color: #ffd980; }}
}}
</style>
</head>
<body>
<h1>实验对比</h1>
<div class="meta">
  共 {len(run_ids)} 次运行 · 对比区间（共同区间）：<strong>{_esc(start.date())} ~ {_esc(end.date())}</strong>
  · 指标已在共同区间上重算
</div>
{warning}
<h2>净值曲线</h2>
{figure}

<h2>指标对比</h2>
{table}

<h2>参数差异</h2>
<p class="note">只列出各 run 配置中取值不同的项。</p>
{diff_table}
</body>
</html>
"""


def write_compare(root: Path | None = None, run_ids: list[str] | None = None) -> Path:
    """生成 ``runs/compare.html``。"""
    from tidequant.compare import build_compare
    from tidequant.runs import iter_run_dirs, run_root

    if run_ids is None:
        run_ids = [d.name for d in iter_run_dirs(root)]
    data = build_compare(run_ids, root)
    target = run_root(root) / "compare.html"
    target.write_text(render_compare(data), encoding="utf-8")
    return target


ROBUST_METRIC_LABELS = {
    "annualized_return": "年化收益（净）",
    "information_ratio": "IR（净）",
    "max_drawdown": "最大回撤（净）",
    "gross_annualized_return": "年化（毛）",
    "gross_information_ratio": "IR（毛）",
    "excess_annualized_return": "超额年化（净）",
    "ic_mean": "IC 均值",
    "icir": "ICIR",
    "avg_turnover": "日均换手率",
}


def _robust_window_chart(rows: list[dict]) -> str | None:
    """按窗口画年化收益柱状图 + IR 折线。"""
    import io

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if not rows:
        return None
    labels = [f"W{r.get('window_index', i)}" for i, r in enumerate(rows)]
    annual = [((r.get("portfolio") or {}).get("annualized_return")) for r in rows]
    ir = [((r.get("portfolio") or {}).get("information_ratio")) for r in rows]

    fig, ax = plt.subplots(figsize=(max(7, len(rows) * 1.1), 4))
    ax.bar(labels, [v if v is not None else 0 for v in annual], color="#4c8bf5", alpha=0.85, label="Annualized Return")
    ax.axhline(0.0, color="#888", linewidth=0.8)
    ax.set_ylabel("Annualized Return")
    ax.set_xlabel("Window")
    ax.grid(alpha=0.3, axis="y")
    ax2 = ax.twinx()
    ax2.plot(labels, [v if v is not None else 0 for v in ir], color="#f59e0b", marker="o", linewidth=1.4, label="IR")
    ax2.set_ylabel("Information Ratio")
    lines = ax.get_lines() + ax.patches + ax2.lines
    ax.legend(lines, [line.get_label() for line in lines], fontsize=8, loc="upper left")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    import base64 as _base64

    return "data:image/png;base64," + _base64.b64encode(buffer.getvalue()).decode("ascii")


def _robust_seed_chart(rows: list[dict]) -> str | None:
    """按窗口分组的箱线图：每个窗口内多个 seed 的分布。"""
    import io

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    if len({r.get("seed") for r in rows}) < 2:
        return None
    per_window: dict[int, list[float]] = {}
    for row in rows:
        value = (row.get("portfolio") or {}).get("annualized_return")
        if isinstance(value, (int, float)) and value == value:
            per_window.setdefault(row.get("window_index", 0), []).append(float(value))
    if not per_window:
        return None

    labels = [f"W{key}" for key in sorted(per_window)]
    data = [per_window[key] for key in sorted(per_window)]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4))
    # 不给 boxplot 传 labels/tick_labels：不同 matplotlib 版本参数名不同，
    # 直接设 xtick 更稳。
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels)
    ax.axhline(0.0, color="#888", linewidth=0.8)
    ax.set_title("Annualized Return by Window (spread = seed effect)")
    ax.set_ylabel("Annualized Return")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    import base64 as _base64

    return "data:image/png;base64," + _base64.b64encode(buffer.getvalue()).decode("ascii")


def render_robust_report(summary: dict) -> str:
    """渲染稳健性检验报告页。"""
    stats = summary.get("stats") or {}
    rows = summary.get("rows") or []
    windows = summary.get("windows") or []

    metric_keys = [key for key in ROBUST_METRIC_LABELS if key in stats]
    cards = []
    for key in metric_keys:
        item = stats[key]
        cards.append(
            _cards(
                [
                    (f"{ROBUST_METRIC_LABELS[key]} 均值", item.get("mean")),
                    (f"{ROBUST_METRIC_LABELS[key]} 标准差", item.get("std")),
                    (f"{ROBUST_METRIC_LABELS[key]} 最小（最差）", item.get("min")),
                    (f"{ROBUST_METRIC_LABELS[key]} 中位数", item.get("median")),
                ]
            )
        )
    win_cards = _cards(
        [
            ("年化>0 比例", summary.get("win_rate_annualized")),
            ("IR>0 比例", summary.get("win_rate_ir")),
            ("训练次数", summary.get("trainings")),
            ("窗口数", len(windows)),
        ]
    )

    variation = summary.get("variation") or {}
    variation_cards = ""
    annual_variation = variation.get("annualized_return") or {}
    if annual_variation.get("seed_std_mean") is not None:
        variation_cards = (
            "<h2>波动来源分解</h2>"
            + _cards(
                [
                    ("窗口效应（窗口间标准差）", annual_variation.get("window_std")),
                    ("种子效应（窗口内标准差均值）", annual_variation.get("seed_std_mean")),
                    ("每窗口 seed 数", annual_variation.get("seeds_per_window")),
                ]
            )
            + "<p class='note'>两者相差越大，说明业绩越由该维度主导；"
            "若窗口效应远大于种子效应，说明结果对训练随机性不敏感。</p>"
        )

    window_rows = []
    for window in windows:
        window_rows.append(
            f"<tr><td>W{window.get('index', '')}</td>"
            f"<td>{_esc(' ~ '.join(window.get('train', [])))}</td>"
            f"<td>{_esc(' ~ '.join(window.get('valid', [])))}</td>"
            f"<td>{_esc(' ~ '.join(window.get('test', [])))}</td></tr>"
        )
    window_table = (
        "<table><thead><tr><th>窗口</th><th>训练区间</th><th>验证区间</th><th>测试区间</th></tr></thead>"
        f"<tbody>{''.join(window_rows)}</tbody></table>"
    )

    detail_rows = []
    for row in rows:
        cells = [
            f"<td>W{row.get('window_index', '')}</td>",
            f"<td>{_esc(row.get('seed', ''))}</td>",
            f"<td>{_esc(' ~ '.join(row.get('test', [])))}</td>",
        ]
        for key in metric_keys:
            value = (row.get("portfolio") or {}).get(key, (row.get("signal") or {}).get(key))
            cells.append(f'<td class="num">{_fmt(value)}</td>')
        detail_rows.append(f"<tr>{''.join(cells)}</tr>")
    detail_header = "".join(f'<th class="num">{_esc(ROBUST_METRIC_LABELS[key])}</th>' for key in metric_keys)
    detail_table = (
        f"<table><thead><tr><th>窗口</th><th>seed</th><th>测试区间</th>{detail_header}</tr></thead>"
        f"<tbody>{''.join(detail_rows)}</tbody></table>"
    )

    # 逐窗口诊断：IC（Pearson / Rank）与分层单调性、多头端收益
    diag_rows = []
    diag_windows = sorted({r.get("window_index") for r in rows})
    for window_index in diag_windows:
        group = [r for r in rows if r.get("window_index") == window_index]
        if not group:
            continue

        def mean(key: str, _group: list[dict] = group) -> float:
            return sum((r.get("portfolio") or {}).get(key, 0.0) for r in _group) / len(_group)

        ic = sum((r.get("signal") or {}).get("ic_mean", 0.0) for r in group) / len(group)
        ic_rank_values = [(r.get("signal") or {}).get("ic_rank_mean") for r in group]
        ic_rank_values = [v for v in ic_rank_values if isinstance(v, (int, float))]
        ic_rank = sum(ic_rank_values) / len(ic_rank_values) if ic_rank_values else None
        layers = group[0].get("layers") or {}
        means = layers.get("group_means") or {}
        q5 = means.get("Q5")
        q1 = means.get("Q1")
        spread = (q5 - q1) if isinstance(q5, (int, float)) and isinstance(q1, (int, float)) else None
        flag = ""
        if isinstance(q5, (int, float)) and q5 <= 0:
            flag = " ⚠ Q5≤0"
        diag_rows.append(
            f"<tr><td>W{window_index}</td>"
            f"<td>{_esc((group[0].get('test') or [''])[0])}</td>"
            f"<td class='num'>{_fmt(mean('annualized_return'))}</td>"
            f"<td class='num'>{_fmt(mean('excess_annualized_return'))}</td>"
            f"<td class='num'>{_fmt(ic, 4)}</td>"
            f"<td class='num'>{_fmt(ic_rank, 4)}</td>"
            f"<td class='num'>{_fmt(spread, 5)}</td>"
            f"<td class='num'>{_fmt(layers.get('monotonicity'), 2)}</td>"
            f"<td>{flag}</td></tr>"
        )
    diag_table = (
        "<table><thead><tr><th>窗口</th><th>年份</th><th class='num'>年化</th><th class='num'>超额</th>"
        "<th class='num'>IC(P)</th><th class='num'>IC(Rank)</th><th class='num'>Q5-Q1</th>"
        "<th class='num'>单调性</th><th>提示</th></tr></thead>"
        f"<tbody>{''.join(diag_rows)}</tbody></table>"
        "<p class='note'>Q5-Q1 为最高分组与最低分组的平均前视收益差（日均）。"
        "若 Q5≤0 而 IC(P) 仍为正，说明 IC 被极端收益拉高、"
        "多头端实际没抓到上涨标的 —— 此时应以秩 IC 与分层为准。</p>"
    )

    charts = []
    window_chart = _robust_window_chart(rows)
    if window_chart:
        charts.append(_figure(window_chart, "Annualized Return by Window"))
    seed_chart = _robust_seed_chart(rows)
    if seed_chart:
        charts.append(_figure(seed_chart, "Seed Distribution"))

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(summary.get("experiment", "robust"))} · 稳健性检验</title>
<style>{STYLE}
.warning {{ background: #fff3cd; border: 1px solid #f0c36d; color: #7a5b00;
  padding: 10px 14px; border-radius: 10px; margin-bottom: 18px; }}
@media (prefers-color-scheme: dark) {{
  .warning {{ background: #3a2f12; border-color: #6b5518; color: #ffd980; }}
}}
</style>
</head>
<body>
<h1>稳健性检验 · {_esc(summary.get("experiment", ""))}</h1>
<div class="meta">
  <code>{_esc(summary.get("robust_id", ""))}</code>
  <br>seeds: {_esc(", ".join(str(s) for s in summary.get("seeds", [])))}
  · 训练次数 {_esc(summary.get("trainings", 0))}
  · 窗口数 {len(windows)}
</div>
<div class="warning">这是<strong>样本外结果的分布</strong>，参数在检验前已定死。
<strong>最差情况（最小值）才是你可以拿来预期的数字</strong>，均值会骗人。</div>

<h2>汇总</h2>
{win_cards}
{"".join(cards)}
{variation_cards}

<h2>按窗口的指标</h2>
{"".join(charts)}

<h2>窗口划分</h2>
{window_table}

<h2>逐窗口诊断</h2>
{diag_table}

<h2>明细</h2>
{detail_table}

<p class="note">机器可读结果见同目录 <code>summary.json</code> 与 <code>results.csv</code>。</p>
</body>
</html>
"""


def write_robust_report(robust_dir: Path, summary: dict) -> Path:
    """写出稳健性检验报告页 ``robust.html``。"""
    robust_dir = Path(robust_dir)
    robust_dir.mkdir(parents=True, exist_ok=True)
    target = robust_dir / "robust.html"
    target.write_text(render_robust_report(summary), encoding="utf-8")
    return target


def _best_value(rows: list[dict], section: str, key: str) -> tuple[float, str] | None:
    """返回该列的最优值与取最优的策略（max / min_abs）。"""
    values = []
    for row in rows:
        value = (row.get(section) or {}).get(key)
        if isinstance(value, (int, float)) and value == value:
            values.append(float(value))
    if not values:
        return None
    if key == "max_drawdown":
        return min(values, key=abs), "min_abs"
    return max(values), "max"


def render_index(rows: list[dict], links: dict[str, str]) -> str:
    """渲染所有 run 的索引页。"""
    columns = [
        ("年化收益", "portfolio", "annualized_return"),
        ("IR", "portfolio", "information_ratio"),
        ("最大回撤", "portfolio", "max_drawdown"),
        ("超额年化", "portfolio", "excess_annualized_return"),
        ("IC 均值", "signal", "ic_mean"),
        ("ICIR", "signal", "icir"),
    ]
    best = {(section, key): _best_value(rows, section, key) for _, section, key in columns}

    header = "".join(f'<th class="num">{_esc(label)}</th>' for label, _, _ in columns)
    body_rows = []
    for row in rows:
        run_id = str(row.get("run_id", ""))
        link = links.get(run_id, f"{run_id}/report.html")
        cells = [f'<td><a href="{_esc(link)}">{_esc(run_id)}</a></td>']
        cells.append(f"<td>{_esc(row.get('experiment', ''))}</td>")
        cells.append(f"<td>{_esc(row.get('tag') or '')}</td>")
        cells.append(f"<td>{_esc(row.get('created_at', ''))}</td>")
        for _, section, key in columns:
            value = (row.get(section) or {}).get(key)
            text = _fmt(value)
            target = best[(section, key)]
            if target is not None and isinstance(value, (int, float)) and value == value:
                optimum, mode = target
                is_best = (mode == "max" and float(value) == optimum) or (
                    mode == "min_abs" and abs(float(value)) == abs(optimum)
                )
                if is_best:
                    text = f"<strong>{text}</strong>"
            cells.append(f'<td class="num">{text}</td>')
        body_rows.append(f"<tr>{''.join(cells)}</tr>")

    table = (
        f"<table><thead><tr><th>run_id</th><th>实验</th><th>标签</th><th>运行时间</th>{header}</tr>"
        f"</thead><tbody>{''.join(body_rows)}</tbody></table>"
    )
    if not rows:
        table = "<p class='note'>还没有任何运行记录，先执行 <code>tq run</code>。</p>"

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TideQuant 运行索引</title>
<style>{STYLE}</style>
</head>
<body>
<h1>TideQuant 运行索引</h1>
<div class="meta">共 {len(rows)} 次运行 · 数值列已高亮最优值 · 「净」= 含交易成本的真实净值口径</div>
{table}
</body>
</html>
"""


def write_run_report(run_dir: Path) -> Path:
    """生成并写入 ``run_dir/report.html``。"""
    run_dir = Path(run_dir)
    target = run_dir / "report.html"
    target.write_text(render_run_report(run_dir), encoding="utf-8")
    return target


def write_index(root: Path | None = None) -> Path:
    """重建 ``runs/index.html``（读取 ``runs/index.jsonl``）。"""
    from tidequant.runs import list_runs, run_root

    base = run_root(root)
    base.mkdir(parents=True, exist_ok=True)
    rows = list_runs(root)
    links = {str(row.get("run_id", "")): f"{row.get('run_id', '')}/report.html" for row in rows}
    target = base / "index.html"
    target.write_text(render_index(rows, links), encoding="utf-8")
    return target
