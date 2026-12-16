#!/bin/bash
# =============================================================================
# Step5 四形态验收公共实现（被 verify_{pp4,pp2,pp1,dp2}.sh source）
# =============================================================================
# 前提：服务已由 scripts/start/deploy_<profile>.sh 启动且仍在运行。
# 流程：拓扑指纹核对 -> 读 KV -> prefill 门禁 -> decode 3 轮 -> cap_check -> long_smoke
# 产物：$STEP5_OUT_DIR/verify_<profile>_<tag>_<ts>/{report.txt,prefill.log,decode.*,cap_check.log,long_smoke.log}
#
# 用法: step5_verify_profile <pp4|pp2|pp1|dp2> [tag]
#   tag 省略时默认与 profile 同名（与 deploy_<profile>.sh 的默认 tag 对齐）。
# 环境变量覆盖: PORT, MODEL, OUTDIR。
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRIPTS=$(cd "$HERE/.." && pwd)
source "$SCRIPTS/step5_env.sh"

step5_verify_profile() {
  local profile=${1:?need profile: pp4|pp2|pp1|dp2}; shift
  local tag=$profile
  if [ $# -gt 0 ] && [[ $1 != *=* ]]; then tag=$1; shift; fi

  # ---- profile 参考值（2026-12-15：PP4 并发统一档 cap64+quantum16 实测） ----
  local TP PP DP B EXPECT_KV PREFILL_GATE EXP_ITL EXP_TPS
  case "$profile" in
    pp4) TP=4;  PP=4; DP=1; B=16; EXPECT_KV=379663; PREFILL_GATE=15078
         EXP_ITL=63.6; EXP_TPS=913.4 ;;
    pp2) TP=8;  PP=2; DP=1; B=16; EXPECT_KV=507271; PREFILL_GATE=10500
         EXP_ITL=74.9; EXP_TPS=807 ;;
    pp2_lat) TP=8; PP=2; DP=1; B=16; EXPECT_KV=507271; PREFILL_GATE=10500
         EXP_ITL=58.8; EXP_TPS=513 ;;
    pp1) TP=16; PP=1; DP=1; B=16; EXPECT_KV=296683; PREFILL_GATE=6370
         EXP_ITL=79.5; EXP_TPS=750 ;;
    pp1_lat) TP=16; PP=1; DP=1; B=16; EXPECT_KV=296683; PREFILL_GATE=6370
         EXP_ITL=57.5; EXP_TPS=261 ;;
    dp2) TP=4;  PP=2; DP=2; B=16; EXPECT_KV=481144; PREFILL_GATE=9000
         EXP_ITL=70.0; EXP_TPS=860 ;;
    *) echo "[verify] unknown profile=$profile (use pp4|pp2|pp1|dp2|pp2_lat|pp1_lat)" >&2; return 2 ;;
  esac

  local PORT=${PORT:-$STEP5_BENCH_PORT}
  local MODEL=${MODEL:-$STEP5_SERVED_NAME}
  local OUTDIR=${OUTDIR:-$STEP5_OUT_DIR/verify_${profile}_${tag}_$(date +%Y%m%d-%H%M%S)}
  mkdir -p "$OUTDIR"
  local REPORT="$OUTDIR/report.txt"
  : > "$REPORT"
  local VERDICT=0

  log() { echo "$@" | tee -a "$REPORT"; }
  warn() { log "[warn] $*"; }
  bad() { log "[FAIL] $*"; VERDICT=1; }

  # 子脚本（bench_prefill_gate.sh 等）内部用 python3，统一指向本仓 venv
  export PATH="$STEP5_VENV/bin:$PATH"
  local PY="$STEP5_VENV/bin/python3"

  log "=== Step5 verify: profile=$profile tag=$tag ==="
  log "    TP=$TP PP=$PP DP=$DP  load=bs$B/in16K/out1K  maxlen=131072  port=$PORT"
  log "    outdir=$OUTDIR"

  # ---- 1. health -----------------------------------------------------------
  local code
  code=$(curl -s -m5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" || true)
  if [ "$code" != "200" ]; then
    bad "health=$code，服务未就绪；先跑 bash scripts/start/deploy_${profile}.sh"
    log "VERDICT=FAIL"
    return 1
  fi
  log "[ok] health=200"

  # ---- 2. 运行中服务的拓扑指纹（防止在错的形态上测出假结果） ---------------
  local SERVE_ARGS fp=1
  SERVE_ARGS=$(ps -eo args | grep '[v]llm serve' | head -1)
  [[ $SERVE_ARGS == *"--tensor-parallel-size $TP"* ]] || fp=0
  [[ $SERVE_ARGS == *"--pipeline-parallel-size $PP"* ]] || fp=0
  if [ "$DP" -gt 1 ]; then
    [[ $SERVE_ARGS == *"--data-parallel-size $DP"* ]] || fp=0
  fi
  if [ "$fp" != 1 ]; then
    bad "运行中的服务不是 profile=$profile（TP=$TP PP=$PP DP=$DP）；先 restart: bash scripts/start/deploy_${profile}.sh"
    log "       $(echo "$SERVE_ARGS" | cut -c1-220)"
    log "VERDICT=FAIL"
    return 2
  fi
  log "[ok] service fingerprint = TP=$TP PP=$PP DP=$DP"

  # ---- 3. 从 serve 日志读 KV（DP2 取聚合；退化到参考值） -------------------
  local LOG="" KV="" kv_raw=""
  LOG=$(ls -t "$STEP5_LOG_DIR"/serve_${tag}_*.log 2>/dev/null | head -1 || true)
  if [ -z "${LOG:-}" ]; then
    LOG=$(ls -t "$STEP5_LOG_DIR"/serve_*.log 2>/dev/null | head -1 || true)
    [ -n "${LOG:-}" ] && warn "未找到 serve_${tag}_*.log，改用最新日志: $LOG"
  fi
  if [ -n "${LOG:-}" ]; then
    kv_raw=$(grep -h "GPU KV cache size" "$LOG" \
             | grep -oE "[0-9][0-9,]* tokens" | tr -d ', tokens' || true)
  fi
  if [ -n "${kv_raw:-}" ]; then
    KV=$(echo "$kv_raw" | awk '{s+=$1} END {print s+0}')
  else
    KV=$EXPECT_KV
    warn "serve 日志无 KV 行，使用 profile 参考值 $EXPECT_KV"
  fi
  log "[ok] KV=$KV tokens（参考 $EXPECT_KV；DP2 为各副本之和）"
  if [ "$KV" -lt $((EXPECT_KV * 8 / 10)) ] 2>/dev/null; then
    warn "KV 比参考值低 >20%（GMU/MAXSEQS/capture 可能不同，或 DP2 只解析到单副本）"
  fi

  # ---- 4. prefill 门禁（bs16 / 16K / out1，warmup 1 + 3 轮取后 2） ---------
  log "[step] prefill gate bs16/16K/out1 ..."
  KV="$KV" MAXLEN=131072 MBT=16384 ITERS=3 STATS=2 WARMUP=1 BATCHES=16 \
  PORT="$PORT" MODEL="$MODEL" CONFIG="$STEP5_HF_CONFIG" STEP5_OUT_DIR="$OUTDIR" \
    bash "$SCRIPTS/benchmark/bench_prefill_gate.sh" "${tag}_verify" \
    > "$OUTDIR/prefill.log" 2>&1
  local PREFILL="" PJ=""
  PJ=$(ls -t "$OUTDIR"/prefill_gate_*/prefill_bs16.json 2>/dev/null | head -1 || true)
  if [ -n "${PJ:-}" ]; then
    PREFILL=$("$PY" - "$PJ" <<'PY'
import json, sys

d = json.load(open(sys.argv[1]))
entry = next((v for k, v in d.items()
              if isinstance(v, dict) and k.startswith("bs")), None)
print(f"{float(entry.get('prefill_tps') or 0):.2f}" if entry else "")
PY
)
  fi
  # 兼容旧版脚本输出（无 JSON 时退回到门禁日志里的 Results 行）
  if [ -z "${PREFILL:-}" ]; then
    PREFILL=$(grep -oE "Results: Prefill TPS=[0-9.]+" "$OUTDIR"/prefill_gate_*/prefill_bs16.log 2>/dev/null \
              | tail -1 | grep -oE "[0-9.]+$")
  fi
  if [ -z "${PREFILL:-}" ]; then
    PREFILL=$(grep -oE "Prefill TPS: *[0-9.]+" "$OUTDIR/prefill.log" | tail -1 \
              | grep -oE "[0-9.]+$")
  fi
  if [ -z "${PREFILL:-}" ]; then
    bad "prefill 未产出 TPS；见 $OUTDIR/prefill.log"
    tail -8 "$OUTDIR/prefill.log" | sed 's/^/       /' | tee -a "$REPORT"
  else
    local gate_ok
    gate_ok=$(awk -v p="$PREFILL" -v g="$PREFILL_GATE" 'BEGIN{print (p>=g)?1:0}')
    if [ "$gate_ok" = 1 ]; then
      log "[ok] prefill TPS=$PREFILL（门禁 $PREFILL_GATE）"
    else
      bad "prefill TPS=$PREFILL < 门禁 $PREFILL_GATE"
    fi
  fi

  # ---- 5. decode 3 轮（bs B / in16K / out1K） ------------------------------
  log "[step] decode ${B}×16K/1K × 3 轮 ..."
  local HARNESS="$SCRIPTS/benchmark/step5_benchmark_pd_tps.py"
  case "$profile" in pp1|pp1_lat)
    # PP1@0.92 物理容量 296,683 ≥ bs16@16K 的 278,528，但 stock harness 的
    # 0.9× 保守 guard 会误 skip（12-02 §4.5）。用 guard=1.0 的副本。
    local HDIR="$OUTDIR/harness_guard1p0"
    mkdir -p "$HDIR"
    cp "$SCRIPTS/benchmark/step5_benchmark_pd_tps.py" \
       "$SCRIPTS/benchmark/step5_flops_calculator.py" "$HDIR/"
    sed -i 's/KV_CACHE_GUARD_FACTOR = 0.9/KV_CACHE_GUARD_FACTOR = 1.0/' \
       "$HDIR/step5_benchmark_pd_tps.py"
    HARNESS="$HDIR/step5_benchmark_pd_tps.py"
    log "[note] PP1 使用 guard=1.0 harness 副本（物理容量判定，非 0.9× 保守值）"
  esac
  local DJ="$OUTDIR/decode.json"
  "$PY" "$HARNESS" \
    --host 127.0.0.1 --port "$PORT" --model "$MODEL" \
    --config-path "$STEP5_HF_CONFIG" \
    --batch-sizes "$B" --input-lens 16384 --output-len 1024 \
    --max-num-batched-tokens 16384 \
    --tp-size "$TP" --pp-size "$PP" --dp-size "$DP" \
    --vocab-size 128000 --num-iters 3 --spec-factor 2.87 \
    --num-kv-cache "$KV" --max-model-len 131072 \
    --request-sock-read-timeout 900 --failure-cleanup-mode off \
    --output-file "$DJ" > "$OUTDIR/decode.log" 2>&1
  local metrics=""
  if [ -f "$DJ" ]; then
    metrics=$("$PY" - "$DJ" <<'PY'
import json, sys

d = json.load(open(sys.argv[1]))
entry = next((v for k, v in d.items()
              if isinstance(v, dict) and k.startswith("bs")), None)
if entry is None:
    print("NO_ENTRY\t0\t0\t0\t0\tno batch entry")
else:
    print("\t".join([
        str(entry.get("status") or ""),
        f"{float(entry.get('itl_p50') or 0) * 1000:.2f}",
        f"{float(entry.get('decode_tps_e2e_window') or 0):.2f}",
        str(entry.get("complete_requests") or 0),
        f"{float(entry.get('decode_window_token_coverage') or 0):.3f}",
        str(entry.get("skip_reason") or ""),
    ]))
PY
)
  fi
  if [ -z "${metrics:-}" ]; then
    bad "decode 未产出指标；见 $OUTDIR/decode.log"
  else
    local DSTATUS DITL DTPS DCOMP DCOV DSKIP
    IFS=$'\t' read -r DSTATUS DITL DTPS DCOMP DCOV DSKIP <<< "$metrics"
    DCOMP=${DCOMP:-0}
    if [ "$DSTATUS" != "completed" ]; then
      bad "decode status=$DSTATUS skip=${DSKIP:-none}；见 $OUTDIR/decode.log"
    else
      log "[ok] decode ITL p50=${DITL}ms  TPS=${DTPS}  complete=${DCOMP}/${B}  coverage=${DCOV}（参考 ${EXP_ITL}ms / ${EXP_TPS}）"
      awk -v v="$DITL" -v r="$EXP_ITL" 'BEGIN{exit !(v > r * 1.15)}' \
        && warn "ITL 比参考高 >15%（噪声 ±1.3ms；>15% 需排查）"
      awk -v v="$DTPS" -v r="$EXP_TPS" 'BEGIN{exit !(v < r * 0.85)}' \
        && warn "TPS 比参考低 >15%（检查并发/cap/形态）"
      awk -v c="$DCOV" 'BEGIN{exit !(c < 0.80)}' \
        && warn "coverage=$DCOV <0.80：bs16 实际没有被 16 个请求填满（decode admission cap 限流）"
      [ "$DCOMP" -eq "$B" ] 2>/dev/null || warn "complete_requests=$DCOMP/$B（有请求未完成）"
    fi
  fi

  # ---- 5b. 采信率（MTP accept：/metrics spec_decode 计数器差值） -----------
  local ACC_LINE="" ACC_MEAN="" ACC_DETAIL="" ACC_RATE=""
  ACC_LINE=$(grep -E "Accept: mean_len=" "$OUTDIR/decode.log" 2>/dev/null | tail -1 || true)
  if [ -n "${ACC_LINE:-}" ]; then
    ACC_DETAIL=$(echo "$ACC_LINE" | sed 's/^ *Accept: //')
    ACC_MEAN=$(echo "$ACC_DETAIL" | grep -oE "mean_len=[0-9.]+" | cut -d= -f2)
    if [ -n "${ACC_MEAN:-}" ]; then
      ACC_RATE=$(awk -v m="$ACC_MEAN" 'BEGIN{printf "%.1f", m / 3 * 100}')
      log "[ok] accept $ACC_DETAIL（mean_len/K = ${ACC_RATE}%，K=3）"
    else
      log "[ok] accept $ACC_DETAIL"
    fi
  else
    warn "decode.log 无 Accept 行（/metrics 的 spec_decode 计数器不可用）"
  fi

  # ---- 6. cap_check（首都问答短答正确性；基线 15-16/16） -------------------
  log "[step] cap_check（首都问答短答）n=16 ..."
  "$PY" -I "$SCRIPTS/accuracy/cap_check.py" --port "$PORT" --n 16 \
    > "$OUTDIR/cap_check.log" 2>&1
  local cap_pass=""
  cap_pass=$(grep -oE "\[check\] n=[0-9]+ [0-9]+/[0-9]+" "$OUTDIR/cap_check.log" \
             | tail -1 | grep -oE "[0-9]+/[0-9]+")
  if [ -z "${cap_pass:-}" ]; then
    bad "cap_check 未产出结果；见 $OUTDIR/cap_check.log"
  else
    local cap_n=${cap_pass%%/*}
    if [ "$cap_n" -ge 15 ]; then
      log "[ok] cap_check（首都问答）$cap_pass（基线 15-16/16）"
    else
      bad "cap_check（首都问答）$cap_pass < 15/16"
    fi
  fi

  # ---- 7. long_smoke（长生成循环退化；基线 12/16 stopped, bad=0） ----------
  log "[step] long_smoke n=16 tokens>=2048 ..."
  "$PY" -I "$SCRIPTS/accuracy/long_smoke.py" --port "$PORT" --n 16 \
    > "$OUTDIR/long_smoke.log" 2>&1
  local long_rc=$? long_line="" long_stopped="" long_bad=""
  long_line=$(grep -E "\[long_smoke\] n=" "$OUTDIR/long_smoke.log" | tail -1)
  if [ -z "${long_line:-}" ]; then
    bad "long_smoke 未产出汇总（rc=$long_rc）；见 $OUTDIR/long_smoke.log"
  else
    long_stopped=$(echo "$long_line" | grep -oE "stopped=[0-9]+" | cut -d= -f2)
    long_bad=$(echo "$long_line" | grep -oE "bad=[0-9]+" | cut -d= -f2)
    if [ "$long_rc" = 0 ] && [ "${long_bad:-1}" = 0 ]; then
      log "[ok] long_smoke stopped=$long_stopped/16 bad=0（基线 12/16；rc=0）"
    else
      bad "long_smoke rc=$long_rc stopped=$long_stopped/16 bad=${long_bad:-?}（基线 12/16 bad=0）"
    fi
  fi

  # ---- summary -------------------------------------------------------------
  log ""
  log "=== summary: profile=$profile tag=$tag ==="
  log "  KV        $KV (ref $EXPECT_KV)"
  log "  prefill   ${PREFILL:-?} TPS (gate $PREFILL_GATE)"
  log "  decode    ITL ${DITL:-?}ms / TPS ${DTPS:-?} / coverage ${DCOV:-?} (ref ${EXP_ITL}ms / ${EXP_TPS})"
  log "  accept    ${ACC_DETAIL:-?} (mean_len/K=${ACC_RATE:-?}%)"
  log "  cap_check(首都问答) ${cap_pass:-?}"
  log "  long_smoke stopped=${long_stopped:-?}/16 bad=${long_bad:-?}"
  if [ "$VERDICT" = 0 ]; then
    log "VERDICT=PASS  report=$REPORT"
  else
    log "VERDICT=FAIL  report=$REPORT"
  fi
  return "$VERDICT"
}
