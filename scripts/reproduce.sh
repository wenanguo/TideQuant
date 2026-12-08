#!/usr/bin/env bash
# TideQuant 完整复现脚本
#
# 用法：
#   scripts/reproduce.sh              # 跑全部阶段
#   scripts/reproduce.sh doctor baseline signal     # 只跑指定阶段
#   scripts/reproduce.sh --help
#
# 阶段：
#   doctor   环境与数据自检                （秒级）
#   baseline 跑一次基线实验并出 HTML 报告    （约 3 分钟）
#   signal   信号层检验：IC 衰减/分层/中性化/换手归因（约 4 分钟）
#   cost     交易成本敏感性扫描              （约 5 分钟）
#   robust   多窗口 × 3 seed 样本外检验      （约 25 分钟）
#   nested   嵌套参数搜索（窗口内选参）      （约 15 分钟）
#
# 所有结论与预期数值见 docs/REPRODUCE.md
set -uo pipefail
cd "$(dirname "$0")/.."

STAGES=(doctor baseline signal cost robust nested)

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [ $# -gt 0 ]; then
  STAGES=("$@")
fi

say() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
note() { printf '    %s\n' "$1"; }

run_stage() {
  case "$1" in
    doctor)
      say "0/5 doctor —— 环境与数据自检"
      uv run --no-sync tq doctor
      ;;
    baseline)
      say "1/5 baseline —— 跑一次基线实验"
      uv run --no-sync tq run configs/baseline_lightgbm.yaml --tag repro
      ;;
    signal)
      say "2/5 signal —— 信号层检验（IC 衰减 / 分层 / 中性化 / 换手归因）"
      RID=$(ls -dt runs/*-repro/ 2>/dev/null | head -1 | xargs -r basename)
      if [ -z "$RID" ]; then
        echo "找不到 tag=repro 的 run，请先跑 baseline 阶段"; return 1
      fi
      note "run_id = $RID"
      echo "--- IC 衰减 ---";   uv run --no-sync tq decay
      echo "--- 分层检验 ---";   uv run --no-sync tq layer "$RID"
      echo "--- 中性化检验 ---"; uv run --no-sync tq style "$RID"
      echo "--- 换手归因 ---";   uv run --no-sync tq attribute "$RID"
      ;;
    cost)
      say "3/5 cost —— 交易成本敏感性扫描（valid 段，净口径）"
      uv run --no-sync tq sweep configs/cost_sensitivity.yaml
      ;;
    robust)
      say "4/5 robust —— 多窗口 × 3 seed 样本外检验（约 25 分钟）"
      uv run --no-sync tq robust configs/baseline_lightgbm.yaml --seeds 42,7,2024
      ;;
    nested)
      say "5/5 nested —— 嵌套参数搜索（窗口内选参 → test 评估，约 15 分钟）"
      uv run --no-sync tq nested configs/ndrop_sweep.yaml
      ;;
    *)
      echo "未知阶段: $1（可用: ${STAGES[*]}）"; return 1 ;;
  esac
}

for stage in "${STAGES[@]}"; do
  run_stage "$stage" || { echo "阶段 $stage 失败，停止"; exit 1; }
done

say "全部阶段完成"
echo "  总览页: runs/index.html"
echo "  各阶段产物: runs/<run_id>/report.html · runs/sweeps/<id>/sweep.html · runs/robust/<id>/robust.html · runs/nested/<id>/nested.html"
