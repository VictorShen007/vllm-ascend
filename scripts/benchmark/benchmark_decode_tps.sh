#!/usr/bin/env bash
# =============================================================================
# Step5 decode 压测（流式请求 + return_token_ids 精确计数）
# =============================================================================
# 与 vllm bench serve 的区别：
#   - 流式请求 + return_token_ids=true，按 token_ids 精确计数（MTP 下一个 chunk
#     可含多个 token）；
#   - decode 指标取稳定窗口（窗口起点 = batch 内最晚首 token，终点 = 最早完成
#     请求的末 token），排除 prefill 与尾部污染；
#   - ITL 是客户端观测的 chunk 间隔（MTP 下 ≈ 每个 decode step 的时延）。
#
# 用法：
#   bash benchmark_decode_tps.sh                    # cc=16, in=16384, out=1024
#   bash benchmark_decode_tps.sh 16 1024 256
#   STEP5_BENCH_ITERS=5 bash benchmark_decode_tps.sh 16 16384 1024
#
# 环境变量覆盖：STEP5_BENCH_PORT/MODEL/CONFIG_PATH/NUM_KV_CACHE/MAX_MODEL_LEN/
#   MAX_NUM_BATCHED_TOKENS/TP/PP/DP/VOCAB_SIZE/SPEC_FACTOR/ITERS/
#   STATS_LAST_ITERS/RESULT_DIR/TAG
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

PORT="${STEP5_BENCH_PORT:-8000}"
MODEL="${STEP5_BENCH_MODEL:-$STEP5_SERVED_NAME}"
CONFIG_PATH="${STEP5_CONFIG_PATH:-$STEP5_HF_CONFIG}"
NUM_KV_CACHE="${STEP5_NUM_KV_CACHE:-1595511}"   # 仅容量守卫用，不影响 TPS/ITL
MAX_MODEL_LEN="${STEP5_MAX_MODEL_LEN:-131072}"
MAX_NUM_BATCHED_TOKENS="${STEP5_MAX_NUM_BATCHED_TOKENS:-16384}"
TP="${STEP5_BENCH_TP:-4}"
PP="${STEP5_BENCH_PP:-4}"
DP="${STEP5_BENCH_DP:-1}"
VOCAB_SIZE="${STEP5_VOCAB_SIZE:-128000}"
SPEC_FACTOR="${STEP5_SPEC_FACTOR:-2.87}"
NUM_ITERS="${STEP5_BENCH_ITERS:-3}"
STATS_LAST_ITERS="${STEP5_STATS_LAST_ITERS:-}"
RESULT_DIR="${STEP5_BENCH_RESULT_DIR:-$STEP5_OUT_DIR}"
TAG="${STEP5_BENCH_TAG:-decode}"

B="${1:-16}"
INPUT_LENS="${2:-16384}"
OUTPUT_LEN="${3:-1024}"
shift $(( $# < 3 ? $# : 3 ))

mkdir -p "$RESULT_DIR" "$STEP5_LOG_DIR"
STATS_ARG=()
if [ -n "$STATS_LAST_ITERS" ]; then
  STATS_ARG=(--stats-last-iters "$STATS_LAST_ITERS")
fi
STAMP="$(date +%Y%m%d-%H%M%S)"
OUT_JSON="$RESULT_DIR/${TAG}_cc${B//,/_}_in${INPUT_LENS//,/_}_out${OUTPUT_LEN}_${STAMP}.json"
LOG_FILE="$STEP5_LOG_DIR/${TAG}_${STAMP}.log"

echo "[decode-tps] target=http://127.0.0.1:$PORT model=$MODEL batch=$B in=$INPUT_LENS out=$OUTPUT_LEN iters=$NUM_ITERS"
echo "[decode-tps] kv_cache_tokens=$NUM_KV_CACHE max_model_len=$MAX_MODEL_LEN mbt=$MAX_NUM_BATCHED_TOKENS tp=$TP pp=$PP dp=$DP spec_factor=$SPEC_FACTOR"
echo "[decode-tps] result=$OUT_JSON"

python3 "$HERE/step5_benchmark_pd_tps.py" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --model "$MODEL" \
  --config-path "$CONFIG_PATH" \
  --batch-sizes "$B" \
  --input-lens "$INPUT_LENS" \
  --output-len "$OUTPUT_LEN" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --tp-size "$TP" \
  --pp-size "$PP" \
  --dp-size "$DP" \
  --vocab-size "$VOCAB_SIZE" \
  --num-iters "$NUM_ITERS" \
  "${STATS_ARG[@]}" \
  --spec-factor "$SPEC_FACTOR" \
  --num-kv-cache "$NUM_KV_CACHE" \
  --max-model-len "$MAX_MODEL_LEN" \
  --request-sock-read-timeout 900 \
  --failure-cleanup-mode off \
  --output-file "$OUT_JSON" \
  "$@" \
  2>&1 | tee "$LOG_FILE"
