#!/bin/bash
# =============================================================================
# Prefill 性能门禁（每个改动都要和基线对比，回归必须 gate/回退）
# =============================================================================
# 口径：纯 prefill（--output-len 1，in=16384），bs16/bs32 各 warmup 1 轮 +
# 测 3 轮取后 2 轮。bs16 门禁线 = 15,078 TPS（3.6 基线 15,095）。
# 回归阈值：变化 < -2% 视为回归（<±1.5% 属噪声）。
#
# 用法：
#   PORT=8000 MODEL=step5-preview-b KV=360157 bash bench_prefill_gate.sh <tag>
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

HARNESS=${HARNESS:-$HERE/step5_benchmark_pd_tps.py}

PORT=${PORT:-$STEP5_BENCH_PORT}
MODEL=${MODEL:-$STEP5_SERVED_NAME}
CONFIG=${CONFIG:-$STEP5_HF_CONFIG}
KV=${KV:-360157}
MAXLEN=${MAXLEN:-131072}
MBT=${MBT:-16384}
ITERS=${ITERS:-3}
STATS=${STATS:-2}
WARMUP=${WARMUP:-1}
GUARD_KV=${GUARD_KV:-1595511}
BATCHES=${BATCHES:-"16 32"}

TAG=${1:-prefill_gate}
STAMP=$(date +%Y%m%d-%H%M%S)
OUTDIR=$STEP5_OUT_DIR/prefill_gate_${TAG}_${STAMP}
mkdir -p "$OUTDIR"

echo "[prefill-gate] port=$PORT model=$MODEL kv=$KV maxlen=$MAXLEN mbt=$MBT batches=[$BATCHES]"
echo "[prefill-gate] outdir=$OUTDIR"

code=$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health" || true)
[ "$code" = "200" ] || { echo "[prefill-gate] health=$code, service not ready"; exit 2; }

COMMON=(--host 127.0.0.1 --port "$PORT" --model "$MODEL" --config-path "$CONFIG"
  --input-lens 16384 --max-num-batched-tokens "$MBT" --tp-size 4 --dp-size 4
  --spec-factor 2.8 --return-token-ids --failure-cleanup-mode off
  --num-kv-cache "$GUARD_KV" --max-model-len "$MAXLEN"
  --request-sock-read-timeout 900)

for B in $BATCHES; do
  if [ "$WARMUP" = "1" ]; then
    echo "=== PREFILL bs$B (warmup) ==="
    python3 "$HARNESS" "${COMMON[@]}" --batch-sizes "$B" --output-len 1 \
      --num-iters 1 --stats-last-iters 1 \
      --output-file "$OUTDIR/warmup_prefill_bs$B.json" > "$OUTDIR/warmup_prefill_bs$B.log" 2>&1
  fi
  echo "=== PREFILL bs$B ==="
  python3 "$HARNESS" "${COMMON[@]}" --batch-sizes "$B" --output-len 1 \
    --num-iters "$ITERS" --stats-last-iters "$STATS" \
    --output-file "$OUTDIR/prefill_bs$B.json" > "$OUTDIR/prefill_bs$B.log" 2>&1
  grep -E "Prefill TPS:" "$OUTDIR/prefill_bs$B.log" | sed 's/^/  /'
done
