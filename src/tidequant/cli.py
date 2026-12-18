"""tq 命令行入口。"""

from __future__ import annotations

import sys
from pathlib import Path

import typer

from tidequant.config import load_config
from tidequant.pipeline import run_experiment, run_pipeline_dry
from tidequant.runs import list_runs
from tidequant.runtime import check_environment

app = typer.Typer(no_args_is_help=True, help="TideQuant：基于 qlib 的量化研究框架")


@app.command()
def doctor(
    config: Path | None = typer.Option(
        None, "--config", help="按这个配置检查数据目录（默认检查 ~/.qlib/qlib_data/cn_data）"
    ),
) -> None:
    """检查运行环境与本地数据可用性。"""
    from tidequant.runtime import DEFAULT_PROVIDER_URI

    provider_uri = DEFAULT_PROVIDER_URI
    if config is not None:
        from tidequant.config import load_config

        cfg = load_config(config)
        provider_uri = Path(cfg.data.provider_uri or DEFAULT_PROVIDER_URI).expanduser()
        typer.echo(f"配置文件: {config}")

    results = check_environment(provider_uri)
    for item in results:
        typer.echo(f"[{'ok' if item.ok else 'FAIL'}] {item.name}: {item.detail}")
    if not all(item.ok for item in results):
        raise typer.Exit(1)


@app.command()
def run(
    config: Path = typer.Argument(..., exists=True, readable=True, help="实验配置文件 (YAML)"),
    tag: str | None = typer.Option(None, "--tag", help="给本次运行加一个人工标记"),
    override: list[str] | None = typer.Option(
        None, "--override", help="覆盖配置项，如 model.kwargs.num_boost_round=300"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="只校验配置并打印执行计划，不训练"),
) -> None:
    """运行一次实验。"""
    overrides = list(override or [])
    cfg = load_config(config, overrides)
    if tag:
        cfg.experiment.tag = tag

    if dry_run:
        plan = run_pipeline_dry(cfg)
        typer.echo(f"experiment: {plan['experiment']}")
        typer.echo(f"universe:  {plan['universe']}")
        typer.echo(f"train:     {plan['train'][0]} ~ {plan['train'][1]}")
        typer.echo(f"valid:     {plan['valid'][0]} ~ {plan['valid'][1]}")
        typer.echo(f"test:      {plan['test'][0]} ~ {plan['test'][1]}")
        typer.echo(f"backtest:  {plan['backtest'][0]} ~ {plan['backtest'][1]}")
        typer.echo(f"stages:    {' -> '.join(plan['stages'])}")
        return

    result = run_experiment(cfg)
    typer.echo(f"run_id: {result.run_id}")
    typer.echo(f"产物目录: {result.run_dir}")
    for section in ("portfolio", "signal"):
        for key, value in result.summary.get(section, {}).items():
            typer.echo(f"  {section}.{key}: {value}")

    # 成本敏感度体检：结论必须和它对成本假设的依赖一起出现
    curve = (result.summary.get("cost_sensitivity") or {}).get("rows") or []
    if curve:
        typer.echo("  成本敏感度（0× = 零成本，1× = 当前假设）:")
        for row in curve:
            typer.echo(
                f"    {row['multiplier']:>4.1f}×  年化 {row['annualized_return']:>+8.2%}  "
                f"IR {row.get('information_ratio', float('nan')):>6.2f}  "
                f"超额 {row.get('excess_annualized', float('nan')):>+8.2%}"
            )


@app.command(name="report")
def report_command(
    all_: bool = typer.Option(False, "--all", help="强制重建所有 run 的报告"),
    recompute: bool = typer.Option(False, "--recompute", help="用当前指标口径重算组合指标（不需要重跑训练）"),
) -> None:
    """补生成 HTML 报告并重建索引页。"""
    import json

    import pandas as pd

    from tidequant.html_report import write_index, write_run_report
    from tidequant.report import recompute_summary
    from tidequant.runs import iter_run_dirs

    generated = 0
    recomputed = 0
    run_dir_list = iter_run_dirs()
    for run_dir in run_dir_list:
        if recompute:
            summary_path = run_dir / "summary.json"
            report_path = run_dir / "report_normal.csv"
            if summary_path.is_file() and report_path.is_file():
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                frame = pd.read_csv(report_path, index_col=0, parse_dates=True)
                updated = recompute_summary(summary, frame)
                summary_path.write_text(
                    json.dumps(updated, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
                )
                recomputed += 1
        target = run_dir / "report.html"
        if all_ or recompute or not target.exists():
            write_run_report(run_dir)
            generated += 1
    if recompute:
        _rewrite_index(run_dir_list)
    index = write_index()
    typer.echo(f"生成/更新了 {generated} 个 run 的报告，索引页: {index}")
    if recompute:
        typer.echo(f"按当前口径重算了 {recomputed} 个 run 的组合指标")


def _rewrite_index(run_dirs: list[Path]) -> None:
    """用重算后的 summary 覆盖 runs/index.jsonl（保持原有顺序）。"""
    import json

    from tidequant.runs import run_root

    base = run_root()
    index_file = base / "index.jsonl"
    if not index_file.is_file():
        return
    updated: dict[str, dict] = {}
    for run_dir in run_dirs:
        summary_path = run_dir / "summary.json"
        if summary_path.is_file():
            updated[run_dir.name] = json.loads(summary_path.read_text(encoding="utf-8"))
    lines = []
    for line in index_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        entry = json.loads(line)
        run_id = str(entry.get("run_id", ""))
        lines.append(json.dumps(updated.get(run_id, entry), ensure_ascii=False, default=str))
    index_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


@app.command(name="sweep")
def sweep_command(
    config: Path = typer.Argument(
        Path("configs/baseline_lightgbm.yaml"), exists=True, readable=True, help="实验配置文件 (YAML)"
    ),
    include_test: bool = typer.Option(False, "--include-test", help="额外在 test 段扫描（结果不可作为样本外结论）"),
    override: list[str] | None = typer.Option(None, "--override", help="覆盖配置项，如 strategy.kwargs.topk=100"),
) -> None:
    """扫描策略参数（默认只在 valid 段，避免把 test 变成调参集）。"""
    from tidequant.sweep import run_sweep

    cfg = load_config(config, list(override or []))
    result = run_sweep(cfg, include_test=include_test)
    typer.echo(f"sweep_id: {result.sweep_id}")
    typer.echo(f"扫描区间: {cfg.sweep.segment}" + ("（含 test 段，仅供参考）" if include_test else ""))
    typer.echo(f"产物目录: {result.sweep_dir}")
    if result.best:
        typer.echo(f"最优组合: {result.best['params']}")
        for key, value in (result.best.get("portfolio") or {}).items():
            typer.echo(f"  {key}: {value}")
        # ⚠ 用 IR 排序时会偏好高换手组合（IR 的分径惩罚低波动）—— 提醒看换手
        if cfg.sweep.select_by in {"information_ratio", "gross_information_ratio"}:
            turnover = (result.best.get("portfolio") or {}).get("avg_turnover")
            if isinstance(turnover, (int, float)):
                typer.echo(
                    f"  ⚠ 按 IR 排序会系统性偏好高换手组合（当前最优组合换手 {turnover:.1%}）—— "
                    "请同时看 avg_turnover；净口径下高换手常常更差。"
                )


@app.command(name="compare")
def compare_command(
    runs: str | None = typer.Option(None, "--runs", help="要对比的 run_id，逗号分隔（默认全部）"),
) -> None:
    """横向对比多次运行（共同区间上重算指标）。"""
    from tidequant.html_report import write_compare

    run_ids = [item.strip() for item in runs.split(",") if item.strip()] if runs else None
    target = write_compare(run_ids=run_ids)
    typer.echo(f"对比页: {target}")


@app.command(name="robust")
def robust_command(
    config: Path = typer.Argument(
        Path("configs/baseline_lightgbm.yaml"), exists=True, readable=True, help="实验配置文件 (YAML)"
    ),
    seeds: str | None = typer.Option(None, "--seeds", help="覆盖 robust.seeds，逗号分隔"),
    override: list[str] | None = typer.Option(None, "--override", help="覆盖配置项，如 strategy.kwargs.topk=50"),
    windows: str | None = typer.Option(None, "--windows", help="只跑这些窗口（编号，逗号分隔）"),
) -> None:
    """多窗口 + 多 seed 的样本外稳健性检验。"""
    from tidequant.robustness import resolve_windows, run_robustness

    overrides = list(override or [])
    cfg = load_config(config, overrides)
    if seeds:
        cfg.robust.seeds = [int(item.strip()) for item in seeds.split(",") if item.strip()]
    if windows:
        wanted = {int(item.strip()) for item in windows.split(",") if item.strip()}
        resolved = resolve_windows(cfg)
        cfg.robust.windows = [w for i, w in enumerate(resolved) if i in wanted]

    windows = resolve_windows(cfg)
    seed_list = list(cfg.robust.seeds) or [cfg.experiment.seed]
    trainings = len(windows) * len(seed_list)
    typer.echo(f"窗口数: {len(windows)}  seeds: {seed_list}  训练次数: {trainings}")
    typer.echo(f"预计耗时: 约 {trainings * 3} 分钟（每次训练约 3 分钟）")
    for index, window in enumerate(windows):
        typer.echo(
            f"  W{index}: train {window['train'][0]}~{window['train'][1]}"
            f" | test {window['test'][0]}~{window['test'][1]}"
        )

    result = run_robustness(cfg, config_path=Path(config), overrides=overrides)
    typer.echo(f"robust_id: {result.robust_id}")
    typer.echo(f"产物目录: {result.robust_dir}")
    stats = result.summary.get("stats") or {}
    for key in ("annualized_return", "information_ratio", "max_drawdown"):
        item = stats.get(key)
        if item:
            typer.echo(
                f"  {key}: mean={item['mean']:.4f} std={item['std']:.4f} min={item['min']:.4f} max={item['max']:.4f}"
            )
    typer.echo(f"  年化>0 比例: {result.summary.get('win_rate_annualized')}")


@app.command(name="layer")
def layer_command(
    run_id: str = typer.Argument(..., help="已完成的 run_id（读它存档的预测值，不用重训）"),
    quantiles: int = typer.Option(5, "--quantiles", help="分组数"),
) -> None:
    """分层检验：用已存档的预测值看信号是否单调可分层。"""
    from tidequant.analysis import layered_returns, quantile_group_stats
    from tidequant.dataset import fetch_forward_returns
    from tidequant.report import load_predictions
    from tidequant.runs import run_root
    from tidequant.runtime import ensure_dirs, init_qlib, resolve_provider_uri

    run_dir = run_root() / run_id
    if not (run_dir / "predictions.csv.gz").is_file():
        raise typer.BadParameter(f"{run_id} 没有存档的预测值（predictions.csv.gz），无法做分层分析")

    cfg = load_config(run_dir / "config.yaml")
    provider_uri = resolve_provider_uri(cfg.data)
    dirs = ensure_dirs(run_root().parent)
    init_qlib(provider_uri, dirs["cache"], cfg.data.region, cfg.data.kernels)
    pred = load_predictions(run_dir)
    forward = fetch_forward_returns(cfg, [1], "test")[1]
    layers = layered_returns(pred, forward, n_quantiles=quantiles)
    stats = quantile_group_stats(layers)

    typer.echo(f"run_id: {run_id}   样本: {stats['n_days']} 天   分组: {quantiles}")
    for name, value in stats["group_means"].items():
        typer.echo(f"  {name}: {value:.5f}")
    typer.echo(f"  多空价差(Q{max(1, quantiles)}-Q1) 均值: {stats['spread_mean']:.5f}")
    typer.echo(f"  单调天数占比: {stats['monotonicity']:.3f}")
    typer.echo(f"  价差为正天数占比: {stats['top_bottom_win_rate']:.3f}")


@app.command(name="style")
def style_command(
    run_id: str = typer.Argument(..., help="已完成的 run_id（读它存档的预测值，不用重训）"),
) -> None:
    """中性化检验：信号的预测力有多少来自风格暴露。"""
    from tidequant.analysis import style_analysis
    from tidequant.dataset import fetch_forward_returns, fetch_style_factors
    from tidequant.report import load_predictions
    from tidequant.runs import run_root
    from tidequant.runtime import ensure_dirs, init_qlib, resolve_provider_uri

    run_dir = run_root() / run_id
    if not (run_dir / "predictions.csv.gz").is_file():
        raise typer.BadParameter(f"{run_id} 没有存档的预测值（predictions.csv.gz），无法做中性化检验")

    cfg = load_config(run_dir / "config.yaml")
    provider_uri = resolve_provider_uri(cfg.data)
    dirs = ensure_dirs(run_root().parent)
    init_qlib(provider_uri, dirs["cache"], cfg.data.region, cfg.data.kernels)

    pred = load_predictions(run_dir)
    forward = fetch_forward_returns(cfg, [1], "test")[1]
    styles = fetch_style_factors(cfg, segment="test")
    out = style_analysis(pred, forward, styles)

    typer.echo(f"run_id: {run_id}   样本: {out['n_days']} 天")
    typer.echo(f"  原始 IC:     {out['ic_raw']:+.4f}")
    typer.echo(f"  中性化后 IC: {out['ic_neutral']:+.4f}")
    typer.echo(f"  保留比例:    {out['ic_retention']:.3f}")
    typer.echo(f"  信号被风格解释: {out['signal_style_r2_mean']:.3f}")
    typer.echo(f"  风格对收益 R²: {out['style_r2_mean']:.3f}")
    for name, value in out["style_ics"].items():
        typer.echo(f"    {name:<12}IC {value:+.4f}")


@app.command(name="attribute")
def attribute_command(
    run_id: str = typer.Argument(..., help="已完成的 run_id（读它的组合日报）"),
) -> None:
    """换手归因：收益拆成 市场暴露 / 选股 alpha / 交易成本。"""
    import pandas as pd

    from tidequant.analysis import turnover_attribution
    from tidequant.runs import run_root

    run_dir = run_root() / run_id
    report_path = run_dir / "report_normal.csv"
    if not report_path.is_file():
        raise typer.BadParameter(f"{run_id} 没有 report_normal.csv，无法做归因")
    frame = pd.read_csv(report_path, index_col=0, parse_dates=True)
    out = turnover_attribution(frame)

    typer.echo(f"run_id: {run_id}   样本: {out.get('n_days', 0)} 天")
    typer.echo(f"  毛收益（成本前）: {out['gross_annualized']:+.2%}")
    typer.echo(f"  交易成本拖累:     {-abs(out['cost_drag_annualized']):+.2%}")
    typer.echo(f"  净收益:           {out['net_annualized']:+.2%}")
    if out.get("market_contribution_annualized") is not None:
        typer.echo(f"    市场暴露(beta {out['beta']:.2f}): {out['market_contribution_annualized']:+.2%}")
        typer.echo(f"    选股 alpha:               {out['selection_contribution_annualized']:+.2%}")
    typer.echo(f"  日均换手:         {out['avg_daily_turnover']:.1%}")
    typer.echo(f"  成本占毛收益:     {out['cost_share_of_gross']:.1%}")
    if out.get("extra_cost_headroom") is not None:
        typer.echo(f"  额外成本余量:     {out['extra_cost_headroom']:.4f}（在当前假设之上还能多付多少，买卖合计）")


@app.command(name="cache")
def cache_command(
    clean: bool = typer.Option(False, "--clean", help="清理缓存（只保留最大的一个目录）"),
    keep: int = typer.Option(1, "--keep", help="--clean 时保留几个缓存目录"),
) -> None:
    """查看/清理 qlib 特征缓存（可随时重建，慢一点但结果相同）。"""
    from tidequant.data.cache_admin import clean_caches, scan_caches

    entries = scan_caches()
    if not entries:
        typer.echo("没有缓存目录")
        return
    total = sum(item.size for item in entries)
    typer.echo(f"缓存目录 {len(entries)} 个，合计 {total / 1024**3:.2f} GB")
    for item in entries:
        typer.echo(f"  {item.size_text:>10}  {item.n_files:>6} 文件  {item.path.name}")
    if clean:
        removed, freed = clean_caches(keep=max(keep, 0))
        typer.echo(f"已删除 {removed} 个目录，释放 {freed / 1024**3:.2f} GB")


@app.command(name="cost-sensitivity")
def cost_sensitivity_command(
    run_id: str = typer.Argument(..., help="已完成的 run_id（读它的组合日报）"),
    multipliers: str = typer.Option("0,0.5,1,2,3", "--multipliers", help="成本假设的倍数（1 = 当前假设）"),
) -> None:
    """成本假设敏感性：**不重训**，用已有日报重算不同成本水平下的结果。"""
    import pandas as pd

    from tidequant.analysis import cost_sensitivity
    from tidequant.runs import run_root

    run_dir = run_root() / run_id
    report_path = run_dir / "report_normal.csv"
    if not report_path.is_file():
        raise typer.BadParameter(f"{run_id} 没有 report_normal.csv，无法做成本敏感性分析")
    frame = pd.read_csv(report_path, index_col=0, parse_dates=True)
    factors = [float(item) for item in multipliers.split(",") if item.strip()]
    out = cost_sensitivity(frame, multipliers=factors)
    if not out:
        raise typer.BadParameter("日报数据不足，无法做成本敏感性分析")
    typer.echo(f"run_id: {run_id}   样本: {out['n_days']} 天   当前综合费率: {out['base_cost_rate']:.4%}")
    typer.echo("  倍数   年化收益   IR      超额年化")
    for row in out["rows"]:
        typer.echo(
            f"  {row['multiplier']:>4.1f}   {row['annualized_return']:>+8.2%}   "
            f"{row.get('information_ratio', float('nan')):>6.2f}   {row.get('excess_annualized', float('nan')):>+8.2%}"
        )


@app.command(name="nested")
def nested_command(
    config: Path = typer.Argument(
        Path("configs/baseline_lightgbm.yaml"), exists=True, readable=True, help="实验配置文件 (YAML)"
    ),
    override: list[str] | None = typer.Option(None, "--override", help="覆盖配置项"),
) -> None:
    """嵌套参数搜索：每个窗口内部用 valid 选参、test 评估。"""
    from tidequant.nested import run_nested_search

    cfg = load_config(config, list(override or []))
    result = run_nested_search(cfg, config_path=Path(config))
    selection = result.summary.get("selection") or {}
    typer.echo(f"nested_id: {result.nested_id}")
    typer.echo(f"产物目录: {result.nested_dir}")
    for item in selection.get("selected", []):
        typer.echo(
            f"  W{item.get('window_index')}: 选中 {item.get('params')}"
            f"  → test 年化 {((item.get('test') or {}).get('annualized_return')):+.2%}"
            f"  IR {((item.get('test') or {}).get('information_ratio')):.2f}"
        )
    typer.echo(
        f"  test 均值: {selection.get('selected_test_mean'):.4f}  最差: {selection.get('selected_test_min'):.4f}"
    )
    typer.echo(f"  选择稳定性: 最高频选择 {selection.get('top_choice')} 占比 {selection.get('top_choice_frequency')}")


@app.command(name="decay")
def decay_command(
    config: Path = typer.Argument(
        Path("configs/baseline_lightgbm.yaml"), exists=True, readable=True, help="实验配置文件 (YAML)"
    ),
    horizons: str | None = typer.Option(None, "--horizons", help="持有期列表，逗号分隔（默认 1,3,5,10,20）"),
    override: list[str] | None = typer.Option(None, "--override", help="覆盖配置项"),
) -> None:
    """IC 衰减分析：信号在不同持有期上还剩多少预测力（不用跑回测）。"""
    from tidequant.dataset import build_dataset, build_handler, fetch_forward_returns
    from tidequant.evaluate import ic_by_horizon
    from tidequant.model import build_model
    from tidequant.pipeline import IC_DECAY_HORIZONS, _prepare_runtime
    from tidequant.runtime import experiment_recorder, sqlite_uri

    cfg = load_config(config, list(override or []))
    horizon_list = (
        [int(item.strip()) for item in horizons.split(",") if item.strip()] if horizons else list(IC_DECAY_HORIZONS)
    )

    _prepare_runtime(cfg, None)
    with experiment_recorder(cfg.experiment.name, sqlite_uri(Path.cwd() / ".tidequant" / "mlflow.db")):
        handler = build_handler(cfg)
        dataset = build_dataset(cfg, handler)
        model = build_model(cfg)
        model.fit(dataset)
        pred = model.predict(dataset, segment="test")
        forward = fetch_forward_returns(cfg, horizon_list, "test")
        decay = ic_by_horizon(pred, forward)

    typer.echo(f"{'持有期':>8}{'IC 均值':>12}{'ICIR':>10}{'有效天数':>10}")
    for horizon in sorted(decay):
        item = decay[horizon]
        typer.echo(
            f"{horizon:>8}{item['ic_mean'] if item['ic_mean'] is not None else float('nan'):>12.4f}"
            f"{item['icir'] if item['icir'] is not None else float('nan'):>10.3f}{item['n_valid_days']:>10}"
        )


@app.command()
def web(
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址（默认只听本机）"),
    port: int = typer.Option(8000, "--port", help="监听端口"),
    jobs_dir: Path | None = typer.Option(None, "--jobs-dir", help="任务队列目录（默认 .tidequant/web/jobs）"),
    dev: bool = typer.Option(False, "--dev", help="开发模式：只起后端（前端用 cd web && npm run dev 跑在 :3000）"),
) -> None:
    """启动 Web 界面（需先 uv sync --extra web）。"""
    # ⚠ 函数内导入：没装 web extra 时 tq 其余命令不能因此崩溃
    import uvicorn

    from tidequant.web.app import create_app

    app = create_app(jobs_dir=jobs_dir)
    if dev:
        typer.echo("开发模式：只起后端（:3000 的前端请另开 `cd web && npm run dev`）")
    else:
        frontend = Path.cwd() / "web" / "out"
        if frontend.is_dir():
            typer.echo(f"前端: {frontend}")
        else:
            typer.echo("⚠ 没找到 web/out（前端未构建）—— 请先跑 `cd web && npm run build`，或用 --dev 模式")
    typer.echo(f"Web 界面: http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)


@app.command(name="list")
def list_runs_command() -> None:
    """列出历史运行。"""
    rows = list_runs()
    if not rows:
        typer.echo("还没有任何运行记录")
        return
    for row in rows:
        portfolio = row.get("portfolio", {}) or {}
        signal = row.get("signal", {}) or {}
        typer.echo(
            f"{row.get('run_id', '')}  {row.get('experiment', '')}  "
            f"{row.get('created_at', '')}  "
            f"annualized_return={portfolio.get('annualized_return', '')}  "
            f"ic_mean={signal.get('ic_mean', '')}"
        )


def main() -> None:
    from tidequant.data.cli import register as register_data

    register_data(app)

    # Windows 控制台默认是 GBK，中文输出会乱码；统一按 UTF-8 输出。
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            try:
                reconfigure(encoding="utf-8")
            except (ValueError, OSError):
                pass
    app()


if __name__ == "__main__":
    main()
