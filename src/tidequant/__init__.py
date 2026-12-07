"""TideQuant：基于 qlib 的量化研究框架。

注意：这里刻意在**任何 numpy / qlib 导入之前**限制 BLAS 线程数。
OpenBLAS 会为每个线程分配一份矩阵缓冲区，12 线程下很容易吃掉几个 GB ——
在内存受限的机器上会直接抛 MemoryError（连 1.8MB 的数组都分配不出来）。
"""

import os as _os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_var, "1")

__version__ = "0.1.0"
