import tidequant


def test_version_is_exposed():
    assert isinstance(tidequant.__version__, str)
    assert tidequant.__version__


def test_cli_entrypoint_exists():
    from tidequant.cli import main

    assert callable(main)
