#!/bin/bash
# =============================================================================
# 一轮「起服 + 正确性 + 全量基准」的封装（标准验收口径 bs16）
# 用法： bash round_runner.sh <tag> [KEY=VAL ...]
#   例： bash round_runner.sh m1 VLLM_ASCEND_MM_ALL_REDUCE_FUSION=1
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

TAG=${1:?need tag}
shift
SERVE_LOG=$STEP5_LOG_DIR/serve_${TAG}_$(date +%H%M).log
BENCH_LOG=$STEP5_LOG_DIR/bench_${TAG}.log
SERVE_SH=${SERVE_SH:-$STEP5_REPO_ROOT/scripts/start/serve_step5_mtp3.sh}

echo "[round:$TAG] stop old service"
pids=$(ps -eo pid,args | grep -E "VLLM::|vllm serve" | grep -v grep | awk '{print $1}')
[ -n "$pids" ] && kill -9 $pids
sleep 8

echo "[round:$TAG] start graph service -> $SERVE_LOG"
cd /tmp && nohup env ASYNC=1 MTP=3 TP=4 PP=4 \
  STEP5_CAPTURE_SIZES=4,8,16,32,64,128 \
  "$@" bash "$SERVE_SH" > "$SERVE_LOG" 2>&1 &
echo "[round:$TAG] serve pid $!"

echo "[round:$TAG] wait health"
for i in $(seq 1 60); do
  code=$(curl -s -m3 -o /dev/null -w '%{http_code}' localhost:${STEP5_BENCH_PORT}/health 2>/dev/null)
  [ "$code" = "200" ] && { echo "[round:$TAG] healthy after $((i*10))s"; break; }
  sleep 10
done
[ "$code" = "200" ] || { echo "[round:$TAG] HEALTH FAILED"; tail -30 "$SERVE_LOG"; exit 2; }

KV=$(grep -h "GPU KV cache size" "$SERVE_LOG" | tail -1 | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
echo "[round:$TAG] KV=$KV"

echo "[round:$TAG] correctness n=16"
"$STEP5_VENV/bin/python" -I "$STEP5_REPO_ROOT/scripts/accuracy/cap_check.py" \
  --port "$STEP5_BENCH_PORT" --n 16 --tokens 32 2>&1 | grep -E "^\[check\]"

# 长输出 smoke（默认 >=2K token）：cap_check 的 32 token 测不出 token 通道 /
# PP 交接类退化（逐 token 重复、永不 stop）。LONG_SMOKE=0 跳过。
if [ "${LONG_SMOKE:-1}" != "0" ]; then
  echo "[round:$TAG] long smoke n=16 tokens>=${LONG_SMOKE_TOKENS:-2048}"
  "$STEP5_VENV/bin/python" -I "$STEP5_REPO_ROOT/scripts/accuracy/long_smoke.py" \
    --port "$STEP5_BENCH_PORT" --n 16 --tokens "${LONG_SMOKE_TOKENS:-2048}" \
    2>&1 | grep -E "^(BAD|\[long_smoke\])"
fi

echo "[round:$TAG] full bench"
cd /tmp && PORT="$STEP5_BENCH_PORT" MODEL="$STEP5_SERVED_NAME" \
  CONFIG="$STEP5_HF_CONFIG" KV="$KV" MAXLEN=${MAXLEN:-131072} \
  SERVE_LOG="$SERVE_LOG" STEP5_VOCAB_SIZE=128000 BATCHES="${BATCHES:-16}" \
  bash "$STEP5_REPO_ROOT/scripts/benchmark/bench_baseline_mtp3.sh" "$TAG" > "$BENCH_LOG" 2>&1
echo "[round:$TAG] bench exit=$?"
tail -8 "$BENCH_LOG"
