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
