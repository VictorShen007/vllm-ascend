#!/bin/bash
# 只起服 + 等 health，不发压测请求（调试用：由调用方自己控制发什么请求）。
# 用法： bash start_only.sh <tag> [KEY=VAL ...]
#
# 2026-12-04：起服硬化
#   - setsid 起 serve（独立进程组）；停服 SIGTERM -> 等待 -> SIGKILL，
#     不会误杀脚本自身；等全部 venv python 退出后固定冷却
#     STEP5_START_COOLDOWN_SECS（默认 45s）再起服。
#   - 注：worker 起服期 aclrtAllocatorGetByStream(EH0012) 是**普遍现象**
#     （16/16 worker、每次起服都有，且只在 crash dump 里可见），不是 taint
#     标记，不能据此重启；起服 taint 假设已于 12-04 证伪（见 `20261204` §10）。
set -u
TAG=${1:?need tag}
shift
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"
SERVE_LOG=$STEP5_LOG_DIR/serve_${TAG}_$(date +%H%M).log
SERVE_SH=${SERVE_SH:-$HERE/serve_step5_mtp3.sh}
COOLDOWN=${STEP5_START_COOLDOWN_SECS:-45}

stop_service() {
  local pg my_pg pid i
  my_pg=$(ps -o pgid= -p $$ | tr -d ' ')
  pg=$(ps -eo pgid,args | grep "[v]llm serve" | awk '{print $1}' | head -1)
  if [ -n "$pg" ] && [ "$pg" != "$my_pg" ]; then
    # 独立进程组（setsid 起的 serve）：整组安全。
    kill -TERM -- -"$pg" 2>/dev/null
    for i in $(seq 1 20); do
      ps -eo args | grep -q "[v]llm serve" || break
      sleep 1
    done
    pg=$(ps -eo pgid,args | grep "[v]llm serve" | awk '{print $1}' | head -1)
    if [ -n "$pg" ] && [ "$pg" != "$my_pg" ]; then
      kill -9 -- -"$pg" 2>/dev/null
    fi
  else
    # 同进程组（旧实例未 setsid）：按 PID 杀 serve，避免 kill -- -pg 杀到脚本自身。
    for pid in $(ps -eo pid,args | grep "[v]llm serve" | awk '{print $1}'); do
      kill -TERM "$pid" 2>/dev/null
    done
    sleep 3
    for pid in $(ps -eo pid,args | grep "[v]llm serve" | awk '{print $1}'); do
      kill -9 "$pid" 2>/dev/null
    done
  fi
  # 补杀残留的 spawn/资源跟踪进程。
  for pid in $(ps -eo pid,args | grep -E "[m]ultiprocessing.spawn|[r]esource_tracker|[m]ultiprocessing.forkserver" | awk '{print $1}'); do
    kill -9 "$pid" 2>/dev/null
  done
  # 等所有 venv python 退出（最多 120s）。
  for i in $(seq 1 60); do
    [ "$(ps -eo args | grep -cE "^ *[^ ]*$STEP5_VENV/bin/python")" = "0" ] && break
    sleep 2
  done
  if [ "$(ps -eo args | grep -cE "^ *[^ ]*$STEP5_VENV/bin/python")" != "0" ]; then
    echo "[start:$TAG] WARN: venv python 进程仍在，冷却后继续起服" >&2
  fi
  # 固定冷却：杀服/崩服后设备侧分配器与 AICPU 状态释放需要时间。
  if [ "${COOLDOWN}" -gt 0 ] 2>/dev/null; then
    echo "[start:$TAG] cooldown ${COOLDOWN}s（杀服后固定冷却）"
    sleep "$COOLDOWN"
  fi
  find /dev/shm -maxdepth 1 \( -name "torch_*" -o -name "vllm_*" -o -name "step5_pp_tok_v1*" \) -delete 2>/dev/null
}

echo "[start:$TAG] serve=$SERVE_SH log=$SERVE_LOG env=$*"
stop_service

printf '%s\n' "[start:$TAG] === start $(date +%H:%M:%S) ===" >> "$SERVE_LOG"
cd /tmp && nohup setsid env ASYNC=1 MTP=3 TP=4 PP=4 STEP5_CAPTURE_SIZES=4,8,16,32,64,128 "$@" \
  bash "$SERVE_SH" >> "$SERVE_LOG" 2>&1 &

for i in $(seq 1 80); do
  code=$(curl -s -m3 -o /dev/null -w '%{http_code}' localhost:${STEP5_BENCH_PORT}/health 2>/dev/null)
  [ "$code" = "200" ] && { echo "[start:$TAG] healthy after $((i*10))s"; break; }
  sleep 10
done
[ "$code" = "200" ] || { echo "[start:$TAG] HEALTH FAILED"; tail -25 "$SERVE_LOG"; exit 2; }
KV=$(grep -h "GPU KV cache size" "$SERVE_LOG" | tail -1 | grep -oE "[0-9,]+ tokens" | tr -d ', tokens')
echo "[start:$TAG] KV=$KV LOG=$SERVE_LOG"
