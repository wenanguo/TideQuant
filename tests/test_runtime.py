from pathlib import Path

import pytest

from tidequant.config import DataConfig
from tidequant.runtime import (
    DEFAULT_PROVIDER_URI,
    CheckResult,
    ensure_dirs,
    resolve_provider_uri,
)


def test_default_provider_uri_points_to_local_qlib_data():
    assert DEFAULT_PROVIDER_URI == Path.home() / ".qlib" / "qlib_data" / "cn_data"


def test_resolve_provider_uri_returns_default_when_none():
    data = DataConfig(provider_uri=None)
    assert resolve_provider_uri(data) == DEFAULT_PROVIDER_URI


def test_resolve_provider_uri_raises_with_missing_path(tmp_path):
    missing = tmp_path / "no_such_data"
    data = DataConfig(provider_uri=str(missing))
    with pytest.raises(FileNotFoundError) as exc:
        resolve_provider_uri(data)
    assert "no_such_data" in str(exc.value)


def test_resolve_provider_uri_accepts_existing_dir(tmp_path):
    (tmp_path / "calendars").mkdir()
    (tmp_path / "calendars" / "day.txt").write_text("2020-01-01\n", encoding="utf-8")
    data = DataConfig(provider_uri=str(tmp_path))
    assert resolve_provider_uri(data) == tmp_path.resolve()


def test_ensure_dirs_creates_cache(tmp_path):
    dirs = ensure_dirs(tmp_path)
    assert dirs["cache"].is_dir()
    assert dirs["tidequant"].is_dir()


def test_check_environment_reports_missing_provider(tmp_path):
    from tidequant.runtime import check_environment

    results = check_environment(tmp_path / "missing")
    assert any(isinstance(r, CheckResult) and not r.ok for r in results)
