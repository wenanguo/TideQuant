"""`tq data` 命令组：数据体检、渠道、抓取、同步、校验。"""

from __future__ import annotations

from pathlib import Path

import typer

from tidequant.data.providers import DEFAULT_PROVIDER, get_provider, list_providers
from tidequant.data.raw_store import append_market_slice, list_symbols, write_bars
from tidequant.data.status import check_provider, default_provider_dir, summarize
from tidequant.data.sync import dump_manifest, sync_provider, verify_provider

data_app = typer.Typer(no_args_is_help=True, help="数据体检 / 抓取 / 增量同步到 qlib 格式")


@data_app.command("status")
def status_command(
    provider_dir: Path = typer.Option(None, "--provider-dir", help="qlib 数据目录（默认 ~/.qlib/qlib_data/cn_data）"),
) -> None:
    """体检现有数据：覆盖区间、标的数、缺失情况。"""
    target = Path(provider_dir) if provider_dir else default_provider_dir()
    result = check_provider(target)
    typer.echo(summarize(result))
    if result.stale_days().days > 30:
        typer.echo(f"\n提示: 数据已落后 {result.stale_days().days} 天，可用 `tq data fetch` + `tq data sync` 增量更新")


@data_app.command("sources")
def sources_command(
    probe: bool = typer.Option(False, "--probe", help="实测各渠道的网络连通性"),
) -> None:
    """列出可用数据渠道及其前置条件。"""
    for provider in list_providers():
        ok, reason = provider.available()
        mark = "✓" if ok else "✗"
        typer.echo(f"{mark} {provider.name:10s} {provider.description}")
        typer.echo(f"    前置条件: {', '.join(provider.requires) or '无'}")
        if not ok:
            typer.echo(f"    当前不可用: {reason}")
        if probe and ok:
            try:
                days = provider.trading_calendar("2024-01-01", "2024-01-10")
                typer.echo(f"    连通性: OK（取到 {len(days)} 个交易日）")
            except Exception as exc:  # noqa: BLE001 - 探测要容错
                typer.echo(f"    连通性: 失败 —— {exc}")


@data_app.command("fetch")
def fetch_command(
    provider: str = typer.Option(DEFAULT_PROVIDER, "--provider", help="数据渠道"),
    start: str = typer.Option(None, "--start", help="起始日期 YYYY-MM-DD"),
    end: str = typer.Option(None, "--end", help="结束日期 YYYY-MM-DD（默认今天）"),
    symbols: str = typer.Option(None, "--symbols", help="只抓指定标的（逗号分隔），默认全市场"),
    limit: int = typer.Option(0, "--limit", help="最多抓多少只（0 = 不限），用于试跑"),
) -> None:
    """抓取数据到本地原始层（不碰 qlib 目录）。"""
    from datetime import datetime

    impl = get_provider(provider)
    ok, reason = impl.available()
    if not ok:
        raise typer.BadParameter(f"渠道 {provider} 不可用：{reason}")

    end = end or datetime.now().strftime("%Y-%m-%d")
    start = start or "2020-09-26"

    if symbols:
        target_list = [impl._normalize_symbol(s) for s in symbols.split(",") if s.strip()]
        for symbol in target_list:
            frame = impl.daily_bars(symbol, start, end)
            if frame.empty:
                typer.echo(f"  {symbol}: 无数据")
                continue
            write_bars(provider, symbol, frame)
            typer.echo(f"  {symbol}: {len(frame)} 行")
        return

    # 全市场：优先用「按日取全市场」的接口（增量友好）
    market = getattr(impl, "daily_market", None)
    if market is None:
        typer.echo("该渠道没有按日全市场接口，改用逐只抓取（慢）")
        all_symbols = impl.instruments()
        if limit:
            all_symbols = all_symbols[:limit]
        for index, symbol in enumerate(all_symbols, 1):
            frame = impl.daily_bars(symbol, start, end)
            if not frame.empty:
                write_bars(provider, symbol, frame)
            if index % 50 == 0:
                typer.echo(f"  已处理 {index}/{len(all_symbols)}")
        return

    days = impl.trading_calendar(start, end)
    typer.echo(f"{provider}: {len(days)} 个交易日待抓取")
    written = 0
    for index, day in enumerate(days, 1):
        slice_frame = market(day)
        written += append_market_slice(provider, slice_frame)
        if index % 10 == 0 or index == len(days):
            typer.echo(f"  {index}/{len(days)} 天，累计写入 {written} 个标的")
    typer.echo(f"完成：原始层 {len(list_symbols(provider))} 个标的")


@data_app.command("sync")
def sync_command(
    provider: str = typer.Option(DEFAULT_PROVIDER, "--provider", help="数据渠道（原始层子目录）"),
    provider_dir: Path = typer.Option(None, "--provider-dir", help="qlib 数据目录"),
    yes: bool = typer.Option(False, "--yes", help="确认写入（会先自动备份被改动的文件）"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只统计不写"),
) -> None:
    """把原始层增量同步进 qlib 二进制格式。"""
    target = Path(provider_dir) if provider_dir else default_provider_dir()
    if not yes and not dry_run:
        raise typer.BadParameter("写入 qlib 数据目录需要 --yes 确认（会先自动备份）")

    result = sync_provider(provider, target, dry_run=dry_run)
    typer.echo(f"标的: {result.symbols}   写入行数: {result.rows_written}   日历新增: {result.calendar_added}")
    if result.backed_up:
        typer.echo(f"已备份 {len(result.backed_up)} 个文件（.bak-<时间戳>）")
    for item in result.skipped[:10]:
        typer.echo(f"  跳过 {item}")
    for item in result.errors:
        typer.echo(f"  ✗ {item}")
    if not dry_run:
        manifest = dump_manifest(
            target / "tidequant_sync_manifest.json",
            {
                "provider": provider,
                "symbols": result.symbols,
                "rows_written": result.rows_written,
                "calendar_added": result.calendar_added,
                "backed_up": result.backed_up,
            },
        )
        typer.echo(f"清单: {manifest}")


@data_app.command("verify")
def verify_command(
    provider_dir: Path = typer.Option(None, "--provider-dir", help="qlib 数据目录"),
    sample: int = typer.Option(5, "--sample", help="抽查多少只标的"),
) -> None:
    """校验 qlib 数据目录：日历、行数、factor。"""
    target = Path(provider_dir) if provider_dir else default_provider_dir()
    result = verify_provider(target, sample=sample)
    typer.echo(f"日历: {result['n_calendar']} 天   标的: {result['n_symbols']}   抽查: {result.get('checked', 0)}")
    if result["ok"]:
        typer.echo("✓ 校验通过")
    else:
        for issue in result["issues"]:
            typer.echo(f"  ✗ {issue}")


@data_app.command("rebase")
def rebase_command(
    provider: str = typer.Option(DEFAULT_PROVIDER, "--provider", help="数据渠道"),
    provider_dir: Path = typer.Option(None, "--provider-dir", help="qlib 数据目录"),
    full: bool = typer.Option(False, "--full", help="全量重建（重抓全部历史并全量重写 .bin）"),
) -> None:
    """复权口径重建：前复权口径下历史价格会变，必须全量重写。"""
    if not full:
        raise typer.BadParameter("rebase 需要 --full（全量重建）")
    typer.echo("全量重建流程：")
    typer.echo("  1) 清空原始层与 qlib 目录中该渠道的标的数据")
    typer.echo("  2) 重新抓取全部历史（tq data fetch）")
    typer.echo("  3) 全量重写 .bin（tq data sync --yes）")
    typer.echo("注意：这一步会重写历史价格，现有回测结论需要全部重跑")


def register(app: typer.Typer) -> None:
    """把 data 子命令挂到主 CLI 上。"""
    app.add_typer(data_app, name="data")
