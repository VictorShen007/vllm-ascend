#!/bin/bash
# 干净起服包装：先杀残留服务/worker 并等 HCCL 端口（60000-60009）释放，再交给
# round_runner。残留进程会让日志出现 "port 60000 already been bound" ⇒ 两套
# HCCL 打架 ⇒ prefill 崩在 GBSA metadata AICPU（假"代码崩溃"）。
# 用法： bash clean_round.sh <tag> [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

STOP_DEADLINE=${STOP_DEADLINE:-60}
for i in $(seq 1 $((STOP_DEADLINE/2))); do
  pids=$(ps -eo pid,args | grep -E "^ *[0-9]+ (VLLM::|$STEP5_VENV/bin/python)" | awk '{print $1}')
  pids="$pids $(ps -eo pid,args | grep -E "^ *[0-9]+ $STEP5_VENV/bin/vllm serve" | awk '{print $1}')"
  [ -z "$(echo $pids | tr -d ' ')" ] && break
  kill -9 $pids 2>/dev/null
  sleep 2
done
for i in $(seq 1 30); do
  n=$(ss -lntu 2>/dev/null | grep -c ':6000[0-9]')
  [ "$n" = "0" ] && break
  sleep 2
done
procs=$(ps -eo args | grep -cE "^ *[^ ]*$STEP5_VENV/bin/python")
ports=$(ss -lntu 2>/dev/null | grep -c ':6000[0-9]')
echo "[clean_round] leftover_procs=$procs leftover_ports=$ports"
[ "$procs" = "0" ] && [ "$ports" = "0" ] || echo "[clean_round] WARNING: environment not clean, continuing (tag=$1)"
exec bash "$HERE/round_runner.sh" "$@"
