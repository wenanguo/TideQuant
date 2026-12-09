#!/bin/bash
cd /d/project/TideQuant
# 用 AKShare 重建 csi300 的全历史（1999 起）→ 存到独立的 raw 目录，不动现有数据
uv run --no-sync tq data fetch --provider akshare \
  --start 1999-01-01 --end 2026-12-08 \
  --universe csi300 --constituents 000300 --benchmark SH000300 \
  --delay 0.4 > runs/fetch_full_history.log 2>&1
echo "EXIT=$?" >> runs/fetch_full_history.log
