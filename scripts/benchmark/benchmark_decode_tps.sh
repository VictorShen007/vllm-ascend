#!/usr/bin/env bash
# step5 Decode ITL/TPS 压测（服务需已启动，端口 8000）
# 用法: bash benchmark_decode_tps.sh [batch] [input] [output]
#       默认 bs=16 / in=16384 / out=1024（定版口径）
# 注意: output-len 省略时按 spec-factor 自动推导；mtp0 下 64K+ 单请求极慢勿用
set -u
# ====== 环境适配区（其它同事按本机实际路径修改）======
# hf-config 默认取仓内 scripts/start/hf-config/(兼容旧 STEP5_ROOT 布局)
# ============================================================
RUNTIME="$(cd "$(dirname "$0")" && pwd)"
PORT=8000
MODEL=${MODEL:-step5-preview-b}
NUM_KV_CACHE=316738
MAX_MODEL_LEN=34816
MAX_NUM_BATCHED_TOKENS=16384
TP=${TP:-4}
PP=${PP:-4}
EP=${EP:-4}
DP=${DP:-1}
NUM_ITERS=1
ROW_DIR="$RUNTIME/result"

B="${1:-16}"
INPUT_LENS="${2:-16384}"
OUTPUT_LEN="${3:-1024}"

mkdir -p "$ROW_DIR" "$RUNTIME/logs"

python3 "$RUNTIME/step5_benchmark_pd_tps.py" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --model "$MODEL" \
  --config-path "${CONFIG_PATH:-$(dirname "$0")/../start/hf-config/}" \
  --batch-sizes "$B" \
  --input-lens "$INPUT_LENS" \
  --output-len "$OUTPUT_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --tp-size "$TP" \
  --pp-size "$PP" \
  --ep-size "$EP" \
  --dp-size "$DP" \
  --num-iters "$NUM_ITERS" \
  --return-token-ids \
  --failure-cleanup-mode off \
  --num-kv-cache "$NUM_KV_CACHE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --request-total-timeout 1800 \
  --request-sock-read-timeout 900 \
  --output-file "$ROW_DIR/result.json" \
  2>&1 | tee "$RUNTIME/logs/benchmark_decode_tps.log"
