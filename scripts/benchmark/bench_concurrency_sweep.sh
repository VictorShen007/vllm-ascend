#!/usr/bin/env bash
# =============================================================================
# Step5 并发扫描（一个脚本覆盖 4/8/16/32/64 客户端并发）
# =============================================================================
# 口径（2026-12-16 定版，吞吐/崩溃根因修复后）：
#   * 启动：scripts/start/deploy_pp4.sh（同一个实例：MAXSEQS=64、
#     VLLM_STEP5_DECODE_TOKEN_CAP=64、VLLM_STEP5_DECODE_QUANTUM_TOKENS=16、
#     VLLM_STEP5_DECODE_PHASE_BALANCE=1、VLLM_STEP5_SKIP_PROMPT_COPY=1；
#     12-16 封版默认修复均显式写入脚本，无需额外 env）。
#   * 默认并发矩阵：cc 4/8/16/32/64 全部统一 16K 输入 / 1K 输出，
#     纯 decode 口径（step5_benchmark_pd_tps.py，稳定窗口 TPS + ITL p50 + coverage）。
#     实测 32×16K 稳态 KV 占用 41.8%、64×16K 83.8%，同一实例装得下。
#   * 2026-12-16 修复了 `AscendStep5DSAMetadataBuilder.build()` 的 GBSA metadata
#     崩溃（eager 混合 batch 总 token 数恰等于 capture 桶时把非 decode 请求吞进
#     decode metadata → cu_seqlens_q 与 counts 不符 → AICPU 507018）；此前
#     16K×32/64 和单实例连续扫描的崩服都来自这一处，现已解除，无需缩放输入。
#   * KV 守卫说明：serve 日志的 `GPU KV cache size` 是按 131,072-token 请求粒度
#     估算的（2.90×131072=379,695），对 16K 请求显著低估（实测有效容量 ~1.25M
#     tokens）。harness 的 `--num-kv-cache` 只用于 0.9× 守卫判断、不影响实测；
#     这里默认用 `STEP5_SWEEP_GUARD_KV=1300000`（可用环境变量覆盖）。真实容量由
#     引擎调度器保证：若装不下，harness 会报 incomplete/coverage 不足或排队。
#   * 若某档 `cc*(in+out) > 0.9×GUARD_KV`：默认跳过并提示；
#     STEP5_SWEEP_ALLOW_SERVING=1 时改走端到端 serving 口径（接受排队）。
#
# 用法：
#   bash bench_concurrency_sweep.sh                     # 4,8,16,32,64 全 16K/1K
#   bash bench_concurrency_sweep.sh 4,16                # 只跑指定档
#   bash bench_concurrency_sweep.sh 4,8,16,32,64 16384  # 指定统一输入长度
#   STEP5_SWEEP_ITERS=2 bash bench_concurrency_sweep.sh # 纯 decode 轮数
#   STEP5_SWEEP_RESTART_EACH=0 bash bench_concurrency_sweep.sh
#       # 快速体检：同一实例连跑（默认 1 = 每档前重起，官方复现用；约 +25 分钟）
#
# 环境变量覆盖：STEP5_BENCH_PORT、STEP5_NUM_KV_CACHE（服务器日志 KV 覆盖）、
#   STEP5_SWEEP_GUARD_KV（harness 守卫用逻辑容量，默认 1300000）、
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
GUARD_KV="${STEP5_SWEEP_GUARD_KV:-1300000}"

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
  STEP5_NUM_KV_CACHE="$GUARD_KV" \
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
IN_LEN="${IN_ARG:-16384}"
log "=== Step5 concurrency sweep: cc=$CC_LIST in=$IN_LEN out=$OUT_LEN（默认矩阵：全部 16K/1K）==="
KV=$(read_kv)
log "    service=http://127.0.0.1:$PORT  日志KV=$KV tokens  guard_KV=$GUARD_KV usable(0.9)=$((GUARD_KV*9/10))"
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
  # 服务中途崩服时不要再对着死服务压测。
  code=$(curl -s -m5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  if [ "$code" != 200 ]; then
    log "[FAIL] cc=$cc health=$code，服务已不可用，中止后续档位"
    printf '%s\t-\tfailed\t-\t-\t-\t-\t-\t-\t-\t%s\n' "$cc" "health=$code" >> "$SUMMARY"
    FAILED=$((FAILED+1))
    break
  fi
  need=$((cc * (IN_LEN + OUT_LEN)))
  usable=$((GUARD_KV * 9 / 10))
  if [ "$need" -le "$usable" ]; then
    run_decode "$cc" || FAILED=$((FAILED+1))
  elif [ "$ALLOW_SERVING" = 1 ]; then
    log "[cc=$cc] in=$IN_LEN KV 需求 $need > 可用 $usable → 端到端 serving（接受排队）"
    run_serving "$cc" || FAILED=$((FAILED+1))
  else
    log "[skip] cc=$cc in=$IN_LEN：需 $need > 守卫可用 $usable tokens（可调 STEP5_SWEEP_GUARD_KV）。"
    log "       如确需测该档，设 STEP5_SWEEP_ALLOW_SERVING=1（端到端 serving，接受排队）。"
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
