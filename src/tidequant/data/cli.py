"""`tq data` 命令组：数据体检、渠道、抓取、同步、校验。"""

from __future__ import annotations

from pathlib import Path

import typer

from tidequant.data.providers import DEFAULT_PROVIDER, get_provider, list_providers
from tidequant.data.raw_store import (
    already_covered,
    list_symbols,
    write_bars,
    write_constituents,
)
from tidequant.data.status import (
    canonical_provider_dir,
    check_provider,
    default_provider_dir,
    summarize,
)
from tidequant.data.sync import dump_manifest, sync_provider, verify_provider

data_app = typer.Typer(no_args_is_help=True, help="数据体检 / 抓取 / 增量同步到 qlib 格式")


@data_app.command("status")
def status_command(
    provider_dir: Path = typer.Option(
        None,
        "--provider-dir",
        help="qlib 数据目录（默认：规范数据集 ~/.qlib/qlib_data/cn_data_pit）",
    ),
) -> None:
    """体检现有数据：覆盖区间、标的数、缺失情况。"""
    target = Path(provider_dir) if provider_dir else canonical_provider_dir()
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
    symbols: str = typer.Option(None, "--symbols", help="只抓指定标的（逗号分隔）"),
    constituents: str = typer.Option("", "--constituents", help="同时抓这些指数的成分股，如 000300,000905,000903"),
    universe: str = typer.Option("", "--universe", help="从 qlib 目录里的指数成分文件取标的（csi300,csi500,csi100）"),
    benchmark: str = typer.Option("SH000300", "--benchmark", help="同时抓基准指数"),
    limit: int = typer.Option(0, "--limit", help="最多抓多少只（0 = 不限），用于试跑"),
    resume: bool = typer.Option(True, "--resume/--no-resume", help="跳过已覆盖的标的（断点续跑）"),
    delay: float = typer.Option(0.3, "--delay", help="每次请求之间的间隔秒数（防限流）"),
) -> None:
    """抓取数据到本地原始层（不碰 qlib 目录）。"""
    from datetime import datetime

    impl = get_provider(provider)
    ok, reason = impl.available()
    if not ok:
        raise typer.BadParameter(f"渠道 {provider} 不可用：{reason}")
    impl.delay = delay

    end = end or datetime.now().strftime("%Y-%m-%d")
    start = start or "2020-09-26"

    # 1) 指数成分股（写入原始层，sync 时用来更新 csi300.txt 等）
    for index_code in [c.strip() for c in constituents.split(",") if c.strip()]:
        members = impl.index_constituents(index_code)
        if members:
            write_constituents(provider, index_code, members)
            typer.echo(f"  指数 {index_code}: {len(members)} 只成分股")

    # 2) 目标标的清单
    target: list[str] = []
    if symbols:
        target = [impl._normalize_symbol(s) for s in symbols.split(",") if s.strip()]
    else:
        if universe:
            target.extend(_symbols_from_universe(universe))
        if benchmark:
            target.append(impl._normalize_symbol(benchmark))
        target = list(dict.fromkeys(target))

    if not target:
        # 没有指定范围 → 全市场（慢）
        typer.echo("未指定标的范围，改为抓取全市场（逐只请求，可能需要数小时；可随时中断并用 --resume 续跑）")
        target = impl.instruments()
    if limit:
        target = target[:limit]

    typer.echo(f"待抓取 {len(target)} 只标的，区间 {start} ~ {end}")
    done = skipped = failed = 0
    for index, symbol in enumerate(target, 1):
        if resume and already_covered(provider, symbol, start, end):
            skipped += 1
            continue
        try:
            frame = impl.daily_bars(symbol, start, end)
        except Exception as exc:  # noqa: BLE001 - 单只失败不应中断整轮
            failed += 1
            typer.echo(f"  ! {symbol} 失败: {exc}")
            continue
        if frame.empty:
            skipped += 1
            continue
        write_bars(provider, symbol, frame)
        done += 1
        if index % 20 == 0 or index == len(target):
            typer.echo(f"  {index}/{len(target)}：新抓 {done}，跳过 {skipped}，失败 {failed}")
    typer.echo(f"完成：新抓 {done}，跳过 {skipped}，失败 {failed}；原始层共 {len(list_symbols(provider))} 只")


def _symbols_from_universe(universe: str) -> list[str]:
    """从 qlib 数据目录的指数成分文件里取标的。"""
    from tidequant.data.status import default_provider_dir

    out: list[str] = []
    for name in [u.strip() for u in universe.split(",") if u.strip()]:
        path = default_provider_dir() / "instruments" / f"{name}.txt"
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(line.split("\t")[0].upper())
    return out


@data_app.command("sync")
def sync_command(
    provider: str = typer.Option(DEFAULT_PROVIDER, "--provider", help="数据渠道（原始层子目录）"),
    provider_dir: Path = typer.Option(None, "--provider-dir", help="qlib 数据目录"),
    yes: bool = typer.Option(False, "--yes", help="确认写入（会先自动备份被改动的文件）"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只统计不写"),
    replace_covered: bool = typer.Option(
        False,
        "--replace-covered",
        help="新数据完全覆盖旧数据时，用新数据自己的锚点重写（数据统一用）",
    ),
) -> None:
    """把原始层增量同步进 qlib 二进制格式。"""
    target = Path(provider_dir) if provider_dir else default_provider_dir()
    if not yes and not dry_run:
        raise typer.BadParameter("写入 qlib 数据目录需要 --yes 确认（会先自动备份）")

    result = sync_provider(provider, target, dry_run=dry_run, replace_covered=replace_covered)
    typer.echo(f"标的: {result.symbols}   写入行数: {result.rows_written}   日历新增: {result.calendar_added}")
    if result.backed_up:
        typer.echo(f"已备份 {len(result.backed_up)} 个文件（.bak-<时间戳>）")
    for item in result.skipped[:10]:
        typer.echo(f"  跳过 {item}")
    for item in result.errors:
        typer.echo(f"  ✗ {item}")
    if not dry_run:
        # 数据变了 → 缓存里的旧条目必须清掉（qlib 缓存键不含数据指纹，会返回过期数据）
        from tidequant.runtime import clear_dataset_cache

        cache_root = Path.cwd() / ".tidequant" / "cache"
        if clear_dataset_cache(cache_root):
            typer.echo("已清空 qlib 数据集缓存（底层数据已变更，旧缓存会返回过期数据）")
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
        # ⚠ 写一份**标的清单**（不是个数）—— 用来体检「目录里有没有非本次口径的残留数据」。
        #   典型场景：从旧数据集复制目录后同步 ⇒ features/ 里会留着几千只旧口径的股票。
        #   语义 = 「本数据集里属于本口径的标的」⇒ 与已有清单**取并集**（不覆盖）。
        symbol_list = target / "tidequant_synced_symbols.txt"
        existing = set()
        if symbol_list.is_file():
            existing = {
                line.strip().lower() for line in symbol_list.read_text(encoding="utf-8").splitlines() if line.strip()
            }
        merged = existing | {s.lower() for s in result.synced_symbols}
        symbol_list.write_text("\n".join(sorted(merged)) + "\n", encoding="utf-8")
        typer.echo(f"标的清单: {symbol_list}（{len(merged)} 只）")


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


@data_app.command("audit")
def audit_command(
    baseline: Path = typer.Option(None, "--baseline", help="基准 qlib 数据目录"),
    other: Path = typer.Option(None, "--other", help="待对比的 qlib 数据目录"),
) -> None:
    """对比两套数据集的日收益一致性（排查口径差异 / 写入错位）。"""
    from tidequant.data.audit import audit_datasets, format_audit

    base = Path(baseline) if baseline else default_provider_dir()
    other_dir = Path(other) if other else base
    result = audit_datasets(base, other_dir)
    typer.echo(format_audit(result))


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
