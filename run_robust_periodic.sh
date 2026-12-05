#!/bin/bash
cd /d/project/TideQuant
uv run --no-sync tq robust configs/periodic_rebalance.yaml --seeds 42,7,2024 > runs/robust_periodic.log 2>&1
echo "EXIT=$?" >> runs/robust_periodic.log
