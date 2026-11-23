#!/bin/bash
# 起服 + 只跑 prefill 门禁（快速判断某改动是否破坏 prefill 路径）。
# 用法： bash start_gate.sh <tag> [KEY=VAL ...]
set -u
TAG=${1:?need tag}
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"
SERVE_LOG=$STEP5_LOG_DIR/serve_gate_${TAG}_$(date +%H%M).log
SERVE_SH=${SERVE_SH:-$HERE/serve_step5_mtp3.sh}

# 停服：整组杀 + 清 spawn 风暴（按 PID 杀会触发 vLLM 的 worker respawn）
PG=$(ps -eo pgid,args | grep "[v]llm serve" | awk '{print $1}' | head -1)
[ -n "$PG" ] && kill -9 -- -"$PG" 2>/dev/null
sleep 4
for p in $(ps -eo pid,args | grep -E "[v]llm serve|[m]ultiprocessing.spawn|[r]esource_tracker" | awk '{print $1}'); do
  kill -9 $p 2>/dev/null
done
for i in $(seq 1 20); do
  [ "$(ps -eo args | grep -cE "^ *[^ ]*$STEP5_VENV/bin/python")" = "0" ] && break
  sleep 2
done

echo "[gate:$TAG] start -> $SERVE_LOG (env: $*)"
cd /tmp && nohup env ASYNC=1 MTP=3 TP=4 PP=4 STEP5_CAPTURE_SIZES=4,8,16,32,64,128 "$@" \
  bash "$SERVE_SH" > "$SERVE_LOG" 2>&1 &
for i in $(seq 1 70); do
  code=$(curl -s -m3 -o /dev/null -w '%{http_code}' localhost:${STEP5_BENCH_PORT}/health 2>/dev/null)
  [ "$code" = "200" ] && { echo "[gate:$TAG] healthy after $((i*10))s"; break; }
  sleep 10
done
[ "$code" = "200" ] || { echo "[gate:$TAG] HEALTH FAILED"; tail -25 "$SERVE_LOG"; exit 2; }

KV=$(grep -h "GPU KV cache size" "$SERVE_LOG" | tail -1 | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
echo "[gate:$TAG] KV=$KV bind_warnings=$(grep -c 'already been bound' "$SERVE_LOG")"

echo "[gate:$TAG] prefill gate (bs16, 2 iters, no warmup -> last iter is warm)"
# 1 轮会拿到冷态值（~10k），用 2 轮取后一轮；完整口径仍以 clean_round 为准。
PORT="$STEP5_BENCH_PORT" MODEL="$STEP5_SERVED_NAME" CONFIG="$STEP5_HF_CONFIG" KV="$KV" \
  MAXLEN=131072 BATCHES=16 ITERS=2 STATS=1 WARMUP=0 \
  timeout 300 bash "$HERE/../benchmark/bench_prefill_gate.sh" "gate_${TAG}" 2>&1 | tail -6
echo "[gate:$TAG] done rc=$?"
