#!/bin/bash
# 串行跑（内存只有 3 GB 可用，并行会 OOM）
cd /d/project/TideQuant
for cfg in rd07 rd06 topk10; do
  echo "=== 开始 $cfg $(date +%H:%M:%S) ==="
  uv run --no-sync tq robust configs/robust_pit_${cfg}.yaml > runs/robust_pit_${cfg}.log 2>&1
  echo "=== $cfg 结束 exit=$? $(date +%H:%M:%S) ==="
done
