#!/usr/bin/env bash
# =============================================================================
# Step5 并发扫描（一个脚本覆盖 4/8/16/32/64 客户端并发）
# =============================================================================
# 口径（2026-12-15 定版）：
#   * 启动：scripts/start/deploy_pp4.sh（同一个实例：MAXSEQS=64、
#     VLLM_STEP5_DECODE_TOKEN_CAP=64、VLLM_STEP5_DECODE_QUANTUM_TOKENS=16）。
#   * 默认并发矩阵（输入随并发缩放，保证 0.9×KV 装得下、且不触发 32×16K 的
#     GBSA metadata AICPU 507018 硬崩）：
#       cc 4/8/16 → in 16,384 / out 1,024
#       cc 32     → in  8,192 / out 1,024
#       cc 64     → in  4,096 / out 1,024
#     PP4 KV≈379,663 tokens；16K×32 需要 557,056 tokens，物理上装不下，
#     且实测 32 个 16K 请求（无论 MAXSEQS=16 还是 64）会崩服。
#   * 每档若 need ≤ 0.9×KV → 纯 decode 口径（step5_benchmark_pd_tps.py，
#     稳定窗口 TPS + ITL p50 + coverage），所有矩阵档均走此口径。
#   * 若显式把输入压回 16K 导致装不下：默认跳过并提示（不会把服务压崩）；
#     STEP5_SWEEP_ALLOW_SERVING=1 才走端到端 serving 口径（接受排队；
#     32/64×16K 已知会崩，仅用于复现问题）。
#
# 用法：
#   bash bench_concurrency_sweep.sh                     # 4,8,16,32,64 默认矩阵
#   bash bench_concurrency_sweep.sh 4,16                # 只跑指定档
#   bash bench_concurrency_sweep.sh 4,8,16,32,64 16384  # 强制 16K（32/64 会跳过）
#   STEP5_SWEEP_ITERS=2 bash bench_concurrency_sweep.sh # 纯 decode 轮数
#   STEP5_SWEEP_RESTART_EACH=0 bash bench_concurrency_sweep.sh
#       # 快速体检：同一实例连跑（默认 1 = 每档前重起，官方复现用；约 +25 分钟）
#
# 环境变量覆盖：STEP5_BENCH_PORT、STEP5_NUM_KV_CACHE（缺省从 serve 日志读）、
#   STEP5_SWEEP_OUTPUT_LEN、STEP5_SWEEP_TAG、STEP5_SWEEP_RESTART_EACH、
#   STEP5_SWEEP_ALLOW_SERVING、STEP5_SWEEP_NUM_PROMPTS_FACTOR（serving 档
#   num_prompts = cc * factor，默认 1.5）。
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPTS=$(cd "$HERE/.." && pwd)
source "$SCRIPTS/step5_env.sh"

PORT="$STEP5_BENCH_PORT"
CC_LIST="${1:-4,8,16,32,64}"
IN_ARG="${2:-}"
OUT_LEN="${3:-${STEP5_SWEEP_OUTPUT_LEN:-1024}}"
ITERS="${STEP5_SWEEP_ITERS:-${STEP5_BENCH_ITERS:-3}}"
TAG="${STEP5_SWEEP_TAG:-conc_sweep}"
RESTART_EACH="${STEP5_SWEEP_RESTART_EACH:-1}"
ALLOW_SERVING="${STEP5_SWEEP_ALLOW_SERVING:-0}"
NP_FACTOR="${STEP5_SWEEP_NUM_PROMPTS_FACTOR:-1.5}"

# 默认并发矩阵：输入随并发缩放，让 0.9×KV 装得下，且避开 32×16K 的 AICPU 崩服。
default_in_len() {
  case "$1" in
    4|8|16|1|2) echo 16384 ;;
    32)         echo 8192 ;;
    64)         echo 4096 ;;
    *)          echo 16384 ;;
  esac
}

export PATH="$STEP5_VENV/bin:$PATH"
STAMP="$(date +%Y%m%d-%H%M%S)"
OUTDIR="${STEP5_SWEEP_OUTDIR:-$STEP5_OUT_DIR/${TAG}_${STAMP}}"
mkdir -p "$OUTDIR"
REPORT="$OUTDIR/report.txt"
SUMMARY="$OUTDIR/summary.tsv"
: > "$REPORT"
printf 'cc\tmode\tstatus\titl_ms\ttps\tttft_ms\tp99_ttft_ms\tcompleted\tcoverage\tduration_s\tnote\n' > "$SUMMARY"

log() { echo "$@" | tee -a "$REPORT"; }

kv_from_log() {
  local log_file kv
  if [ -n "${STEP5_SERVE_LOG:-}" ] && [ -f "$STEP5_SERVE_LOG" ]; then
    log_file="$STEP5_SERVE_LOG"
  else
    log_file=$(ls -t "$STEP5_LOG_DIR"/serve_*.log 2>/dev/null | head -1 || true)
  fi
  [ -n "${log_file:-}" ] || return 1
  kv=$(grep -h "GPU KV cache size" "$log_file" 2>/dev/null \
       | tail -1 | grep -oE "[0-9][0-9,]* tokens" | tr -d ', tokens' || true)
  [ -n "${kv:-}" ] || return 1
  echo "$kv"
}

read_kv() {
  if [ -n "${STEP5_NUM_KV_CACHE:-}" ]; then
    echo "$STEP5_NUM_KV_CACHE"; return 0
  fi
  if ! KV=$(kv_from_log); then
    KV=380808
    log "[warn] 未能从 serve 日志读 KV，使用 PP4 参考值 380808（可用 STEP5_NUM_KV_CACHE 覆盖）"
  fi
  echo "$KV"
}

restart_service() {
  local cc=$1
  local tag="${TAG}_cc${cc}"
  log "[restart] deploy_pp4.sh $tag（GMU=0.92 默认）"
  STEP5_START_COOLDOWN_SECS="${STEP5_START_COOLDOWN_SECS:-180}" \
    bash "$SCRIPTS/start/deploy_pp4.sh" "$tag" >> "$OUTDIR/deploy_cc${cc}.log" 2>&1
  local rc=$?
  [ "$rc" = 0 ] || { log "[FAIL] deploy rc=$rc（见 $OUTDIR/deploy_cc${cc}.log）"; return "$rc"; }
  STEP5_SERVE_LOG=$(ls -t "$STEP5_LOG_DIR"/serve_${tag}_*.log 2>/dev/null | head -1 || true)
  return 0
}

# ---- 单档：纯 decode --------------------------------------------------------
run_decode() {
  local cc=$1 json
  log "[cc=$cc] 纯 decode 口径（in=$IN_LEN out=$OUT_LEN，iters=$ITERS）"
  STEP5_NUM_KV_CACHE="$KV" \
  STEP5_BENCH_ITERS="$ITERS" \
  STEP5_BENCH_TAG="$TAG" \
  STEP5_BENCH_RESULT_DIR="$OUTDIR" \
    bash "$HERE/benchmark_decode_tps.sh" "$cc" "$IN_LEN" "$OUT_LEN" \
    > "$OUTDIR/decode_cc${cc}.log" 2>&1
  local rc=$?
  json=$(ls -t "$OUTDIR/${TAG}_cc${cc}_in${IN_LEN}_out${OUT_LEN}_"*.json 2>/dev/null | head -1 || true)
  if [ "$rc" != 0 ] || [ -z "${json:-}" ]; then
    log "[FAIL] cc=$cc decode rc=$rc（见 $OUTDIR/decode_cc${cc}.log）"
    printf '%s\tdecode\tfailed\t-\t-\t-\t-\t-\t-\t-\t%s\n' "$cc" "rc=$rc" >> "$SUMMARY"
    return 1
  fi
  python3 - "$cc" "$json" >> "$SUMMARY" <<'PY'
import json, sys
cc, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
key = next((k for k in d if isinstance(d.get(k), dict) and k.startswith("bs")), None)
r = d.get(key, {}) if key else {}
status = r.get("status") or "missing"
itl = float(r.get("itl_p50") or 0) * 1000
tps = float(r.get("decode_tps_e2e_window") or 0)
cov = r.get("decode_window_token_coverage")
comp = r.get("complete_requests")
note = r.get("skip_reason") or ""
print("\t".join([cc, "decode", status, f"{itl:.2f}", f"{tps:.1f}", "-", "-",
                 str(comp if comp is not None else "-"),
                 f"{cov:.3f}" if cov is not None else "-", "-", note]))
PY
  local st
  st=$(tail -1 "$SUMMARY" | cut -f3)
  if [ "$st" != "completed" ]; then
    log "[FAIL] cc=$cc decode status=$st（见 $OUTDIR/decode_cc${cc}.log）"
    return 1
  fi
}

# ---- 单档：端到端 serving ---------------------------------------------------
run_serving() {
  local cc=$1 np json
  np=$(awk -v c="$cc" -v f="$NP_FACTOR" 'BEGIN{printf "%d", c*f+0.5}')
  [ "$np" -lt 16 ] && np=16
  [ "$np" -gt 384 ] && np=384
  [ "$np" -lt "$cc" ] && np=$cc
  log "[cc=$cc] 端到端 serving 口径（in=$IN_LEN out=$OUT_LEN，max_concurrency=$cc，num_prompts=$np；KV 装不下，接受排队）"
  json="$OUTDIR/serve_cc${cc}_in${IN_LEN}_out${OUT_LEN}.json"
  "$STEP5_VENV/bin/vllm" bench serve \
    --backend openai \
    --base-url "http://127.0.0.1:$PORT" \
    --model "$STEP5_SERVED_NAME" \
    --served-model-name "$STEP5_SERVED_NAME" \
    --tokenizer "$STEP5_MODEL" \
    --dataset-name random \
    --random-input-len "$IN_LEN" \
    --random-output-len "$OUT_LEN" \
    --num-prompts "$np" \
    --max-concurrency "$cc" \
    --temperature 0 \
    --ignore-eos \
    --ready-check-timeout-sec 600 \
    --result-dir "$OUTDIR" \
    --result-filename "$(basename "$json")" \
    --save-result \
    > "$OUTDIR/serve_cc${cc}.log" 2>&1
  local rc=$?
  if [ "$rc" != 0 ] || [ ! -f "$json" ]; then
    log "[FAIL] cc=$cc serving rc=$rc（见 $OUTDIR/serve_cc${cc}.log）"
    printf '%s\tserve\tfailed\t-\t-\t-\t-\t-\t-\t-\t%s\n' "$cc" "rc=$rc" >> "$SUMMARY"
    return 1
  fi
  python3 - "$cc" "$json" >> "$SUMMARY" <<'PY'
import json, sys
cc, path = sys.argv[1], sys.argv[2]
d = json.load(open(path))
def f(k):
    return float(d.get(k) or 0)
comp = int(d.get("completed") or 0)
failed = int(d.get("failed") or 0)
cells = [
    cc, "serve", "completed" if failed == 0 else "partial",
    f"{f('median_itl_ms'):.2f}" if d.get("median_itl_ms") else "-",
    f"{f('output_throughput'):.1f}",
    f"{f('median_ttft_ms'):.1f}" if d.get("median_ttft_ms") else "-",
    f"{f('p99_ttft_ms'):.1f}" if d.get("p99_ttft_ms") else "-",
    str(comp),
    f"total_tps={f('total_token_throughput'):.1f}",
    f"{f('duration'):.1f}",
    "kv-limited-queueing" if failed == 0 else f"failed={failed}",
]
print("\t".join(cells))
PY
  local st
  st=$(tail -1 "$SUMMARY" | cut -f3)
  if [ "$st" != "completed" ]; then
    log "[FAIL] cc=$cc serving status=$st（见 $OUTDIR/serve_cc${cc}.log）"
    return 1
  fi
}

# ---- main -------------------------------------------------------------------
if [ -n "$IN_ARG" ]; then
  log "=== Step5 concurrency sweep: cc=$CC_LIST in=$IN_ARG out=$OUT_LEN（统一输入覆盖）==="
else
  log "=== Step5 concurrency sweep: cc=$CC_LIST out=$OUT_LEN（默认矩阵：16K/16K/16K/8K/4K）==="
fi
KV=$(read_kv)
log "    service=http://127.0.0.1:$PORT  KV=$KV tokens  usable(0.9)=$((KV*9/10))"
log "    outdir=$OUTDIR  restart_each=$RESTART_EACH"
[ "$RESTART_EACH" = 1 ] && log "[note] 官方复现：每个并发档前重启服务；快速体检可设 0"

IFS=',' read -r -a CCS <<< "$CC_LIST"
FAILED=0
for cc in "${CCS[@]}"; do
  cc="${cc// /}"
  [ -n "$cc" ] || continue
  if [ "$RESTART_EACH" = 1 ]; then
    restart_service "$cc" || { FAILED=$((FAILED+1)); continue; }
    KV=$(read_kv)
  fi
  # 服务中途崩服（GBSA metadata AICPU 等）时不要再对着死服务压测。
  code=$(curl -s -m5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  if [ "$code" != 200 ]; then
    log "[FAIL] cc=$cc health=$code，服务已不可用，中止后续档位"
    printf '%s\t-\tfailed\t-\t-\t-\t-\t-\t-\t-\t%s\n' "$cc" "health=$code" >> "$SUMMARY"
    FAILED=$((FAILED+1))
    break
  fi
  if [ -n "$IN_ARG" ]; then
    IN_LEN="$IN_ARG"
  else
    IN_LEN=$(default_in_len "$cc")
  fi
  need=$((cc * (IN_LEN + OUT_LEN)))
  usable=$((KV * 9 / 10))
  if [ "$need" -le "$usable" ]; then
    run_decode "$cc" || FAILED=$((FAILED+1))
  elif [ "$ALLOW_SERVING" = 1 ]; then
    log "[cc=$cc] in=$IN_LEN KV 需求 $need > 可用 $usable → 端到端 serving（接受排队）"
    run_serving "$cc" || FAILED=$((FAILED+1))
  else
    log "[skip] cc=$cc in=$IN_LEN：需 $need > 可用 $usable tokens。"
    log "       32/64×16K 已知触发 GBSA metadata AICPU 507018 崩服；默认矩阵用 8K/4K。"
    log "       如确需压 16K×32/64，设 STEP5_SWEEP_ALLOW_SERVING=1（会接受排队，且可能崩服）。"
    printf '%s\t-\tskipped\t-\t-\t-\t-\t-\t-\t-\t%s\n' "$cc" "kv-need=$need>usable=$usable" >> "$SUMMARY"
  fi
done

log ""
log "=== summary ==="
python3 - "$SUMMARY" <<'PY' | tee -a "$REPORT"
import sys
rows = [line.rstrip("\n").split("\t") for line in open(sys.argv[1])]
if not rows:
    sys.exit(0)
widths = [max(len(r[i]) if i < len(r) else 0 for r in rows) for i in range(len(rows[0]))]
for r in rows:
    cells = [(r[i] if i < len(r) else "").ljust(widths[i]) for i in range(len(widths))]
    print("  ".join(cells))
PY
log ""
log "产物: $OUTDIR"
log "  report.txt / summary.tsv / decode_cc*.log / serve_cc*.log / *.json"
if [ "$FAILED" != 0 ]; then
  log "VERDICT=FAIL ($FAILED 档失败)"
  exit 1
fi
log "VERDICT=PASS"
