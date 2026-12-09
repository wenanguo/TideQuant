"""运行环境装配：provider 解析、缓存目录、qlib 初始化与 mlflow 会话。"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tidequant.config import DataConfig

DEFAULT_PROVIDER_URI = Path.home() / ".qlib" / "qlib_data" / "cn_data"

_INITIALIZED = False


@dataclass
class CheckResult:
    """一项自检结果。"""

    name: str
    ok: bool
    detail: str


def resolve_provider_uri(data: DataConfig) -> Path:
    """解析 qlib provider 目录；缺失时抛出带具体路径的 FileNotFoundError。"""
    if data.provider_uri:
        provider = Path(data.provider_uri).expanduser().resolve()
    else:
        provider = DEFAULT_PROVIDER_URI
    if not provider.is_dir():
        raise FileNotFoundError(f"qlib provider 目录不存在: {provider}")
    calendar = provider / "calendars" / "day.txt"
    if not calendar.is_file():
        raise FileNotFoundError(f"qlib provider 缺少交易日历: {calendar}")
    return provider


def ensure_dirs(root: Path | None = None) -> dict[str, Path]:
    """创建并返回项目运行所需目录。"""
    root_path = Path(root) if root is not None else Path.cwd()
    tidequant_dir = root_path / ".tidequant"
    cache_dir = tidequant_dir / "cache"
    for path in (tidequant_dir, cache_dir):
        path.mkdir(parents=True, exist_ok=True)
    return {"root": root_path, "tidequant": tidequant_dir, "cache": cache_dir}


def init_qlib(provider_uri: Path, cache_dir: Path, region: str = "cn", kernels: int | None = None) -> None:
    """初始化 qlib 全局环境（幂等）。

    ``kernels`` 限制 qlib 计算特征时的并行进程数。qlib 的 joblib 后端会把每个
    worker 算出的整个 DataFrame 序列化回父进程，进程数越多峰值内存越高 ——
    在内存紧张的机器上把它调小可以避免 OOM。
    """
    global _INITIALIZED
    if _INITIALIZED:
        return
    import qlib
    from qlib.constant import REG_CN

    region_const = REG_CN if region == "cn" else region
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    # 客户端模式：expression_cache/dataset_cache 是服务端（需 Redis）的配置，
    # 这里只指定 local_cache_path，让特征/数据集缓存落在项目内的缓存目录。
    extra: dict[str, Any] = {}
    if kernels:
        extra["kernels"] = int(kernels)
    # 打开数据集缓存：qlib 客户端模式默认关闭它，导致每次都重算特征
    # （既慢又吃内存）。缓存落在项目内的 cache_dir，第一次算完后后续直接读盘。
    # SimpleDatasetCache 的目录取自 C['local_cache_path']，不接受 kwargs。
    cache_root = Path(cache_dir) / "qlib_cache"
    # ⚠ qlib **不会自动创建** local_cache_path —— 目录不存在时它会静默地拿不到缓存，
    #   表现为 "Empty data from dataset"。这里主动创建。
    cache_root.mkdir(parents=True, exist_ok=True)
    extra["local_cache_path"] = str(cache_root)
    extra["dataset_cache"] = {
        "class": "SimpleDatasetCache",
        "module_path": "qlib.data.cache",
    }
    qlib.init(
        provider_uri=str(provider_uri),
        region=region_const,
        **extra,
    )
    _INITIALIZED = True


def sqlite_uri(db_path: Path) -> str:
    """构造 mlflow 的 SQLite tracking URI（Windows 下用正斜杠）。"""
    return "sqlite:///" + Path(db_path).resolve().as_posix()


@contextmanager
def experiment_recorder(experiment_name: str, mlflow_uri: str) -> Iterator[Any]:
    """在 mlflow（SQLite backend）里开启一个实验记录器。

    qlib 的 ``LGBModel.fit`` 会调用 ``R.log_metrics``，没有 active recorder 时
    mlflow 会退回默认的 file store——mlflow 3.x 下会直接抛异常。因此所有
    模型训练都必须在这个上下文内进行。

    先把全局 tracking URI 指到 SQLite，避免任何默认 client 落回 file store。
    注：qlib 的 recorder 会把当前目录的 git diff 作为 artifact 记录下来，
    mlflow 对数据库后端的默认 artifact 根目录是 ``./mlruns``（qlib 自身的惯例），
    该目录已在 .gitignore 中。
    """
    import mlflow
    from qlib.workflow import R

    mlflow.set_tracking_uri(mlflow_uri)
    with R.start(experiment_name=experiment_name, uri=mlflow_uri) as recorder:
        yield recorder


def check_environment(provider_uri: Path) -> list[CheckResult]:
    """检查运行环境与本地数据可用性，逐项返回结果，不抛异常。"""
    results: list[CheckResult] = []

    import sys

    ok_version = (3, 12) <= sys.version_info[:2] < (3, 13)
    results.append(
        CheckResult(
            name="python",
            ok=ok_version,
            detail=f"{sys.version.split()[0]} (要求 >=3.12,<3.13)",
        )
    )

    for name, module in (("pyqlib", "qlib"), ("mlflow", "mlflow")):
        try:
            mod = __import__(module)
            results.append(CheckResult(name=name, ok=True, detail=getattr(mod, "__version__", "ok")))
        except Exception as exc:  # noqa: BLE001 - 自检需要报告任何导入失败
            results.append(CheckResult(name=name, ok=False, detail=str(exc)))

    provider = Path(provider_uri)
    results.append(
        CheckResult(
            name="provider 目录",
            ok=provider.is_dir(),
            detail=str(provider),
        )
    )
    calendar = provider / "calendars" / "day.txt"
    results.append(
        CheckResult(
            name="交易日历",
            ok=calendar.is_file(),
            detail=str(calendar),
        )
    )
    instruments = provider / "instruments" / "csi300.txt"
    results.append(
        CheckResult(
            name="股票池 csi300",
            ok=instruments.is_file(),
            detail=str(instruments),
        )
    )
    free_gb = None
    try:
        import ctypes

        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            free_gb = status.ullAvailPhys / (1024**3)
    except Exception:  # noqa: BLE001 - 内存检查只是提示，不该让它失败
        free_gb = None

    if free_gb is not None:
        ok = free_gb >= 2.0
        results.append(
            CheckResult(
                name="可用内存",
                ok=ok,
                detail=f"{free_gb:.2f} GB 可用"
                + ("" if ok else "（低于 2GB，qlib 算特征会 OOM：先关掉占内存的应用，或调小 data.kernels）"),
            )
        )

    all_instruments = provider / "instruments" / "all.txt"
    if all_instruments.is_file():
        count = sum(1 for line in all_instruments.read_text(encoding="utf-8").splitlines() if line.strip())
        results.append(CheckResult(name="标的数量", ok=count > 0, detail=f"{count} 只"))
    else:
        results.append(CheckResult(name="标的数量", ok=False, detail=str(all_instruments)))

    return results


def dataset_cache_dir(cache_dir: Path) -> Path:
    """qlib 数据集缓存目录（init_qlib 里配置的 local_cache_path）。"""
    return Path(cache_dir) / "qlib_cache"


def clear_dataset_cache(cache_dir: Path) -> bool:
    """清空 qlib 数据集缓存。

    **数据（.bin）一旦被更新，缓存里的旧条目必须清掉** ——
    qlib 的缓存键是（标的, 字段, 起止日期, 频率），不含数据内容指纹，
    所以改了底层 .bin 之后缓存会继续返回**旧数据**（表现为查询新日期区间返回空）。
    """
    target = dataset_cache_dir(cache_dir)
    if not target.is_dir():
        return False
    shutil.rmtree(target, ignore_errors=True)
    # ⚠ qlib 写缓存时**不会自动重建父目录** —— 删光目录后必须重建，
    #   否则后续训练会以 "Cannot save file into a non-existent directory" 失败。
    target.mkdir(parents=True, exist_ok=True)
    return True
