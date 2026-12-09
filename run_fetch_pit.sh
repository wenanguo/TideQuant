#!/bin/bash
cd /d/project/TideQuant
# 用新契约（不复权价 + point-in-time 因子）重抓 csi300 全历史 → 独立 provider 目录
uv run --no-sync tq data fetch --provider akshare_pit \
  --start 1999-01-01 --end 2026-12-08 \
  --universe csi300 --constituents 000300 --benchmark SH000300 \
  --delay 0.5 > runs/fetch_pit.log 2>&1
echo "EXIT=$?" >> runs/fetch_pit.log
