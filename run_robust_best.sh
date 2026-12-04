#!/bin/bash
cd /d/project/TideQuant
uv run --no-sync tq robust --seeds 42,7,2024 --override strategy.kwargs.topk=100 --override strategy.kwargs.n_drop=10 > runs/robust_best.log 2>&1
echo "EXIT=$?" >> runs/robust_best.log
