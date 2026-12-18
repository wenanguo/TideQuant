"""允许 ``python -m tidequant`` 启动 CLI。

Web 任务队列用它起子进程（``[sys.executable, "-m", "tidequant", ...]``），
这样不依赖 console script ``tq`` 在 PATH 里的位置。
"""

from tidequant.cli import main

if __name__ == "__main__":
    main()
