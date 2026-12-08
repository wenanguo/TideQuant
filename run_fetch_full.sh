#!/bin/bash
cd /d/project/TideQuant
uv run --no-sync tq data fetch --provider akshare \
  --start 2020-09-26 --end 2026-12-08 \
  --universe csi300 --constituents 000300 --benchmark SH000300 \
  --delay 0.4 > runs/fetch_full.log 2>&1
echo "EXIT=$?" >> runs/fetch_full.log
