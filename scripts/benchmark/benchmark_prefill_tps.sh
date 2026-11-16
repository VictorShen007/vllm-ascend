#!/usr/bin/env bash
# step5 Prefill TPS 压测（服务需已启动，端口 8000）
# 用法: bash benchmark_prefill_tps.sh [batch列表] [input长度]
#       默认 batch=1,2,4,8,16,32, input=16384；output-len=1 纯 prefill
# 注意: batch 上限受 KV 容量约束（input 16384 → 并发 ≤17，超出自动分波聚合）
set -u
# ====== 环境适配区（其它同事按本机实际路径修改）======
# hf-config 默认取仓内 scripts/start/hf-config/(兼容旧 STEP5_ROOT 布局)
# ============================================================
RUNTIME="$(cd "$(dirname "$0")" && pwd)"
PORT=8000
MODEL=${MODEL:-step5-preview-b}
NUM_KV_CACHE=1595511
MAX_MODEL_LEN=32768
MAX_NUM_BATCHED_TOKENS=16384
TP=4
PP=4
DP=1
NUM_ITERS=1
ROW_DIR="$RUNTIME/benchmark_result"

B="${1:-1,2,4,8,16,32}"
INPUT_LENS="${2:-16384}"

mkdir -p "$ROW_DIR" "$RUNTIME/logs"

python3 "$RUNTIME/step5_benchmark_pd_tps.py" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --model "$MODEL" \
  --config-path "${CONFIG_PATH:-$(dirname "$0")/../start/hf-config/}" \
  --batch-sizes "$B" \
  --input-lens "$INPUT_LENS" \
  --output-len 1 \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --tp-size "$TP" \
  --dp-size "$DP" \
  --num-iters "$NUM_ITERS" \
  --return-token-ids \
  --failure-cleanup-mode off \
  --num-kv-cache "$NUM_KV_CACHE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --request-sock-read-timeout 900 \
  --output-file "$ROW_DIR/result.json" \
  2>&1 | tee "$RUNTIME/logs/benchmark_prefill_tps.log"
