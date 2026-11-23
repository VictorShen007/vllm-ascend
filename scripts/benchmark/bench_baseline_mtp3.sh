#!/bin/bash
# =============================================================================
# Step5 标准基线（MTP K=3）：纯 prefill + decode，bs16，in 16K / out 1K
# =============================================================================
# 口径（用户 2026-11-13 指定，2026-11-19 起只测 bs16）：
#   * prefill 与 decode 分开测；
#   * 必须开 MTP K=3；
#   * prefill: --output-len 1, input 16384；
#   * decode : input 16384 / output 1024；
#   * 每个配置先跑 1 轮 warmup（丢弃），再跑 3 轮测量、取后 2 轮统计；
#   * decode 必须 STEP5_VOCAB_SIZE=128000（默认 128896 超出本 checkpoint tokenizer）；
#   * 轮与轮之间必须重启服务（服务老化明显，单轮噪声 ±1.5ms）。
#
# 用法：
#   PORT=8000 MODEL=step5-preview-b CONFIG=.../config.json KV=360157 \
#   SERVE_LOG=/path/serve.log bash bench_baseline_mtp3.sh [tag]
#
# 输出：$STEP5_OUT_DIR/baseline_<tag>_<stamp>/
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

HARNESS=${HARNESS:-$HERE/step5_benchmark_pd_tps.py}
DECODE_WRAP=${DECODE_WRAP:-$HERE/benchmark_decode_tps.sh}

PORT=${PORT:-$STEP5_BENCH_PORT}
MODEL=${MODEL:-$STEP5_SERVED_NAME}
CONFIG=${CONFIG:-$STEP5_HF_CONFIG}
KV=${KV:-360157}                 # 服务启动日志里的 GPU KV cache size
MAXLEN=${MAXLEN:-131072}
MBT=${MBT:-16384}
ITERS=${ITERS:-3}
STATS=${STATS:-2}
WARMUP=${WARMUP:-1}
GUARD_KV=${GUARD_KV:-1595511}
VOCAB=${VOCAB:-128000}
BATCHES=${BATCHES:-16}
SERVE_LOG=${SERVE_LOG:-}

TAG=${1:-mtp3}
STAMP=$(date +%Y%m%d-%H%M%S)
OUTDIR=$STEP5_OUT_DIR/baseline_${TAG}_${STAMP}
mkdir -p "$OUTDIR"

echo "[baseline] port=$PORT model=$MODEL cfg=$CONFIG kv=$KV maxlen=$MAXLEN mbt=$MBT batches=[$BATCHES] iters=$ITERS stats=last$STATS warmup=$WARMUP"
echo "[baseline] outdir=$OUTDIR serve_log=${SERVE_LOG:-none}"

code=$(curl -s --max-time 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:${PORT}/health" || true)
[ "$code" = "200" ] || { echo "[baseline] health=$code, service not ready"; exit 2; }

COMMON=(--host 127.0.0.1 --port "$PORT" --model "$MODEL" --config-path "$CONFIG"
  --input-lens 16384 --max-num-batched-tokens "$MBT" --tp-size 4 --dp-size 4
  --spec-factor 2.8 --return-token-ids --failure-cleanup-mode off
  --num-kv-cache "$GUARD_KV" --max-model-len "$MAXLEN"
  --request-sock-read-timeout 900)

# 从服务日志的引擎指标算稳态 accept 交叉校验（窗口 = [start, end] HH:MM:SS）
_engine_accept() {
  local t0=$1 t1=$2 label=$3
  [ -n "$SERVE_LOG" ] && [ -f "$SERVE_LOG" ] || return 0
  python3 - "$SERVE_LOG" "$t0" "$t1" "$label" <<'PY'
import re, sys
log, t0, t1, label = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
pat = re.compile(
    r"\d\d-\d\d (\d\d:\d\d:\d\d).*SpecDecoding metrics: Mean acceptance length: "
    r"([0-9.]+).*Drafted: ([0-9]+) tokens.*"
    r"Per-position acceptance rate: ([0-9.]+), ([0-9.]+), ([0-9.]+)")
num = den = 0.0
p = [0.0, 0.0, 0.0]
for line in open(log, errors="ignore"):
    m = pat.search(line)
    if not m:
        continue
    ts = m.group(1)
    ml = float(m.group(2))
    dd = float(m.group(3))
    p0, p1, p2 = float(m.group(4)), float(m.group(5)), float(m.group(6))
    if t0 <= ts <= t1:
        num += ml * dd
        den += dd
        p[0] += p0 * dd; p[1] += p1 * dd; p[2] += p2 * dd
if den > 0:
    print(f"[accept-engine] {label}: mean_len={num/den:.2f} "
          f"(pos0={p[0]/den:.1%}, pos1={p[1]/den:.1%}, pos2={p[2]/den:.1%}, drafted={int(den)})")
PY
}

# ---------------- prefill（纯 prefill，out=1）----------------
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
  grep -E "Results:" "$OUTDIR/prefill_bs$B.log" | tail -1
done

# ---------------- decode（in=16384 / out=1024）----------------
for B in $BATCHES; do
  DBASE=(STEP5_BENCH_PORT="$PORT" STEP5_BENCH_MODEL="$MODEL"
    STEP5_CONFIG_PATH="$CONFIG" STEP5_NUM_KV_CACHE="$GUARD_KV"
    STEP5_MAX_MODEL_LEN="$MAXLEN" STEP5_MAX_NUM_BATCHED_TOKENS="$MBT"
    STEP5_BENCH_TP=4 STEP5_BENCH_PP=4 STEP5_BENCH_DP=1 STEP5_SPEC_FACTOR=2.87
    STEP5_VOCAB_SIZE="$VOCAB" STEP5_BENCH_ITERS="$ITERS"
    STEP5_STATS_LAST_ITERS="$STATS" STEP5_BENCH_RESULT_DIR="$OUTDIR")
  if [ "$WARMUP" = "1" ]; then
    echo "=== DECODE bs$B (warmup) ==="
    env "${DBASE[@]}" STEP5_BENCH_ITERS=1 STEP5_STATS_LAST_ITERS=1 \
      STEP5_BENCH_TAG="warmup_decode_bs$B" \
      STEP5_BENCH_RESULT_DIR="$OUTDIR/warmup" \
      bash "$DECODE_WRAP" "$B" 16384 1024 > "$OUTDIR/warmup_decode_bs$B.log" 2>&1
    mkdir -p "$OUTDIR/warmup"
  fi
  echo "=== DECODE bs$B ==="
  start_ts=$(date +%H:%M:%S)
  env "${DBASE[@]}" STEP5_BENCH_TAG="decode_bs$B" \
    bash "$DECODE_WRAP" "$B" 16384 1024 > "$OUTDIR/decode_bs$B.log" 2>&1
  end_ts=$(date +%H:%M:%S)
  grep -E "Iteration|Prefill TPS:|Results:|Accept" "$OUTDIR/decode_bs$B.log" | sed 's/^/  /'
  _engine_accept "$start_ts" "$end_ts" "decode_bs$B"
done

# ---------------- 汇总 ----------------
python3 - "$OUTDIR" "$BATCHES" <<'PY'
import glob, json, os, sys
outdir, batches = sys.argv[1], sys.argv[2].split()
print("\n[baseline] ===== SUMMARY =====")
for b in batches:
    p = json.load(open(os.path.join(outdir, f"prefill_bs{b}.json")))
    k = [x for x in p if x.startswith("bs")][0]
    print(f"prefill bs{b}: {p[k]['prefill_tps']:.1f} TPS (lat {p[k]['prefill_latency']:.1f}s)")
for b in batches:
    files = sorted(glob.glob(os.path.join(outdir, f"decode_bs{b}_*.json")))
    if not files:
        print(f"decode bs{b}: NO RESULT"); continue
    d = json.load(open(files[-1]))
    k = [x for x in d if x.startswith("bs")][0]
    r = d[k]
    acc = ""
    log = files[-1].replace(".json", ".log")
    try:
        for line in open(log, errors="ignore"):
            if "Accept:" in line:
                acc = line.strip()
    except OSError:
        pass
    print(f"decode  bs{b}: TPS={r['decode_tps_e2e_window']:.1f} | "
          f"ITL avg/p50/p90/p99={r['itl_avg']*1000:.0f}/{r['itl_p50']*1000:.0f}/"
          f"{r['itl_p90']*1000:.0f}/{r['itl_p99']*1000:.0f} ms | {acc}")
PY
