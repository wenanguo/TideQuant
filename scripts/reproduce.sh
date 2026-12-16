#!/usr/bin/env bash
# TideQuant 完整复现脚本
#
# 用法：
#   scripts/reproduce.sh              # 跑全部阶段（不含建数据）
#   scripts/reproduce.sh doctor baseline signal     # 只跑指定阶段
#   scripts/reproduce.sh data         # 只建规范数据集（需要网络，较慢）
#   scripts/reproduce.sh --help
#
# 阶段：
#   doctor   环境与数据自检                （秒级）
#   data     构建规范数据集 cn_data_pit     （约 40-60 分钟，需要网络）
#   baseline 跑一次基线实验并出 HTML 报告    （约 3 分钟）
#   signal   信号层检验：IC 衰减/分层/中性化/换手归因（约 4 分钟）
#   cost     交易成本敏感性扫描              （约 5 分钟）
#   robust   多窗口 × 3 seed 样本外检验      （约 25 分钟）
#   nested   嵌套参数搜索（窗口内选参）      （约 15 分钟）
#   final    推荐配置的最终稳健性检验        （约 25 分钟）
#
# 所有结论与预期数值见 docs/REPRODUCE.md
set -uo pipefail
cd "$(dirname "$0")/.."

STAGES=(doctor baseline signal cost robust nested final)

if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
  sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
fi

if [ $# -gt 0 ]; then
  STAGES=("$@")
fi

say() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
note() { printf '    %s\n' "$1"; }

# 规范数据集：单一来源 + point-in-time 因子
RAW_DIR="$HOME/.qlib/tidequant_raw/akshare_pit"
PIT_DIR="$HOME/.qlib/qlib_data/cn_data_pit"

run_stage() {
  case "$1" in
    doctor)
      say "doctor —— 环境与数据自检（按基线配置检查数据目录）"
      uv run --no-sync tq doctor --config configs/baseline_lightgbm.yaml
      ;;
    data)
      say "data —— 构建规范数据集 cn_data_pit（单一来源 + PIT 因子）"
      note "原始层: $RAW_DIR"
      note "数据集: $PIT_DIR"
      echo "--- 1/4 抓取原始数据（AKShare 不复权价 + point-in-time 因子） ---"
      uv run --no-sync tq data fetch --provider akshare_pit \
        --universe csi300 --constituents 000300,000905,000903 \
        --start 1999-01-01 --end "$(date +%F)"
      echo "--- 2/4 同步进 qlib 二进制格式 ---"
      uv run --no-sync tq data sync --provider akshare_pit \
        --provider-dir "$PIT_DIR" --yes
      echo "--- 3/4 校验 ---"
      uv run --no-sync tq data verify --provider-dir "$PIT_DIR"
      echo "--- 4/4 与旧数据集对比审计（看日历对齐与复权口径差异） ---"
      if [ -d "$HOME/.qlib/qlib_data/cn_data" ]; then
        uv run --no-sync tq data audit --baseline "$HOME/.qlib/qlib_data/cn_data" --other "$PIT_DIR"
      else
        note "没有 cn_data 可对比，跳过审计"
      fi
      ;;
    baseline)
      say "baseline —— 跑一次基线实验（cn_data_pit + 推荐配置）"
      uv run --no-sync tq run configs/baseline_lightgbm.yaml --tag repro
      ;;
    signal)
      say "signal —— 信号层检验（IC 衰减 / 分层 / 中性化 / 换手归因）"
      RID=$(ls -dt runs/*-repro/ 2>/dev/null | head -1 | xargs -r basename)
      if [ -z "$RID" ]; then
        echo "找不到 tag=repro 的 run，请先跑 baseline 阶段"; return 1
      fi
      note "run_id = $RID"
      echo "--- IC 衰减 ---";   uv run --no-sync tq decay
      echo "--- 分层检验 ---";   uv run --no-sync tq layer "$RID"
      echo "--- 中性化检验 ---"; uv run --no-sync tq style "$RID"
      echo "--- 换手归因 ---";   uv run --no-sync tq attribute "$RID"
      echo "--- 成本敏感度（自动体检） ---"; uv run --no-sync tq cost-sensitivity "$RID"
      ;;
    cost)
      say "cost —— 交易成本敏感性扫描（valid 段，净口径）"
      uv run --no-sync tq sweep configs/cost_sensitivity.yaml
      ;;
    robust)
      say "robust —— 多窗口 × 3 seed 样本外检验（约 25 分钟）"
      uv run --no-sync tq robust configs/baseline_lightgbm.yaml --seeds 42,7,2024
      ;;
    nested)
      say "nested —— 嵌套参数搜索（窗口内选参 → test 评估，约 15 分钟）"
      uv run --no-sync tq nested configs/nested_pit.yaml
      ;;
    final)
      say "final —— 推荐配置的最终稳健性检验（12 窗口 × 3 seed，约 25 分钟）"
      uv run --no-sync tq robust configs/robust_pit_hold5_rd08.yaml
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
