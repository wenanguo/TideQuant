from typer.testing import CliRunner

from tidequant.cli import app

runner = CliRunner()


def test_doctor_command_runs():
    result = runner.invoke(app, ["doctor"])
    assert result.exit_code in (0, 1)
    assert "provider" in result.stdout.lower()


def test_list_command_runs():
    result = runner.invoke(app, ["list"])
    assert result.exit_code == 0


def test_run_dry_run_flag():
    result = runner.invoke(app, ["run", "configs/baseline_lightgbm.yaml", "--dry-run"])
    assert result.exit_code == 0


def test_report_command_runs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(app, ["report"])
    assert result.exit_code == 0
    assert (tmp_path / "runs" / "index.html").exists()


def test_robust_command_help_exists():
    result = runner.invoke(app, ["robust", "--help"])
    assert result.exit_code == 0
