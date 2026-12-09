import numpy as np
import pandas as pd

from tidequant.data.qlib_bin import field_path, read_header, read_values, write_field


def test_write_field_creates_file_with_header(tmp_path):
    path = tmp_path / "close.day.bin"
    write_field(path, start_index=3, values=np.array([1.0, 2.0], dtype="float32"))
    assert read_header(path) == 3
    assert list(read_values(path)) == [1.0, 2.0]


def test_write_field_appends_with_nan_gap(tmp_path):
    path = tmp_path / "close.day.bin"
    write_field(path, start_index=0, values=np.array([1.0, 2.0], dtype="float32"))
    write_field(path, start_index=5, values=np.array([9.0], dtype="float32"))
    values = read_values(path)
    assert len(values) == 6
    assert values[0] == 1.0 and values[1] == 2.0
    assert np.isnan(values[2]) and np.isnan(values[3]) and np.isnan(values[4])
    assert values[5] == 9.0


def test_write_field_rewrite_on_overlap_prefers_new(tmp_path):
    path = tmp_path / "close.day.bin"
    write_field(path, start_index=0, values=np.array([1.0, 2.0, 3.0], dtype="float32"))
    write_field(path, start_index=1, values=np.array([20.0, 30.0], dtype="float32"))
    values = read_values(path)
    assert list(values[:3]) == [1.0, 20.0, 30.0]


def test_field_path_layout(tmp_path):
    path = field_path(tmp_path, "SH600000", "close")
    assert path == tmp_path / "features" / "sh600000" / "close.day.bin"


def test_qlib_can_read_what_we_write(tmp_path):
    """用 qlib 自己的读取器反向验证我们写的文件格式正确。

    qlib.init 是**全局单例**，不能在测试进程里改指向（会污染其他测试），
    因此放到子进程里验证。
    """
    import subprocess
    import sys

    provider = tmp_path / "cn_data"
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir(parents=True)
    dates = pd.date_range("2020-01-02", periods=5, freq="B")
    (provider / "calendars" / "day.txt").write_text(
        "\n".join(d.strftime("%Y-%m-%d") for d in dates) + "\n", encoding="utf-8"
    )
    (provider / "instruments" / "all.txt").write_text("SH600000\t2020-01-02\t2020-01-08\n", encoding="utf-8")

    close = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype="float32")
    factor = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype="float32")
    volume = np.array([100.0, 200.0, 300.0, 400.0, 500.0], dtype="float32")
    for name, values in (
        ("open", close),
        ("high", close),
        ("low", close),
        ("close", close),
        ("volume", volume),
        ("factor", factor),
    ):
        write_field(field_path(provider, "SH600000", name), 0, values)

    script = (
        "import qlib\n"
        "from qlib.data import D\n"
        f"qlib.init(provider_uri=r'{provider}', region='cn')\n"
        "df = D.features(['SH600000'], ['$close', '$volume', '$factor'],"
        " start_time='2020-01-02', end_time='2020-01-08')\n"
        "print(list(df['$close']))\n"
        "print(list(df['$volume']))\n"
        "print(list(df['$factor']))\n"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr[-2000:]
    lines = [line for line in proc.stdout.splitlines() if line.startswith("[")]
    assert len(lines) >= 3, proc.stdout
    assert "[1.0, 2.0, 3.0, 4.0, 5.0]" in lines[0]
    assert "[100.0, 200.0, 300.0, 400.0, 500.0]" in lines[1]
    assert "[1.0, 1.0, 1.0, 1.0, 1.0]" in lines[2]


def test_write_field_handles_new_data_starting_before_existing(tmp_path):
    """新数据起点早于旧数据时，合并后两段都要在，且旧数据位置不变。"""
    path = tmp_path / "close.day.bin"
    write_field(path, start_index=10, values=np.array([1.0, 2.0], dtype="float32"))
    # 新数据从更早的位置开始（index 5）
    write_field(path, start_index=5, values=np.array([9.0, 9.5, 9.9], dtype="float32"))
    assert read_header(path) == 5
    values = read_values(path)
    assert len(values) == 7  # index 5..11
    assert values[0] == 9.0 and values[2] == 9.9
    assert values[5] == 1.0 and values[6] == 2.0  # 旧数据仍在原位
