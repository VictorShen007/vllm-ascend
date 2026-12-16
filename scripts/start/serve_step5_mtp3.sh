#!/bin/bash
# =============================================================================
# Step5 标准起服脚本 —— 910B2C x16 (TP4 x PP4), triton-ascend 3.2.2
# =============================================================================
# 标准验收口径（bs16 / in 16K / out 1K）：prefill 15,177 TPS、ITL 72/72/74/89 ms、
# decode TPS 860、accept 2.88。MODE=graph 为目标栈（FULL_DECODE_ONLY）；
# eager/piecewise 只作正确性/对照，不做性能结论。
#
# 用法:
#   bash serve_step5_mtp3.sh                 # 图模式（默认）
#   MODE=eager bash serve_step5_mtp3.sh
#   MTP=0 bash serve_step5_mtp3.sh           # 关 MTP（诊断）
#   STEP5_PP_PARTITION= bash serve_step5_mtp3.sh   # 回退上游均分
#
# 常用覆盖（环境变量）: MODE, MTP, TP, PP, DP, STEP5_EP, STEP5_DEVICE_IDS,
#   PORT, CAPTURE, ASYNC, MAXLEN, MAXSEQS, GMU, MBT, STEP5_PP_PARTITION,
#   STEP5_PP_PARTITION_FILE, STEP5_MODEL, STEP5_HF_CONFIG, STEP5_VENV,
#   STEP5_VENDOR, STEP5_KEEP_TRITON_CACHE
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

VENV=$STEP5_VENV
MODEL=$STEP5_MODEL
HF_CONFIG=$STEP5_HF_CONFIG
PORT=${PORT:-$STEP5_BENCH_PORT}
VENDOR=${VENDOR:-$STEP5_VENDOR}
MODE=${MODE:-graph}
CAPTURE=${STEP5_CAPTURE_SIZES:-4,8,16,32,64,128}
ASYNC=${ASYNC:-1}          # 1 = --async-scheduling（默认）；0 = 关掉（诊断）
MTP=${MTP:-3}              # 0 = 关 MTP（诊断）；3 = 标准 MTP K=3
MAXLEN=${MAXLEN:-131072}
MAXSEQS=${MAXSEQS:-64}
MBT=${MBT:-16384}
GMU=${GMU:-0.9}
TP=${TP:-4}
PP=${PP:-4}
DP=${DP:-1}                # DP=2 需配合 MTP=3 / STEP5_EP=1 / PP=2；见 20261201 §10.2
# S7-1 TP-MoE：STEP5_EP=0 = 不传 --enable-expert-parallel，路由专家按 TP 切分。
EP=${STEP5_EP:-0}
# 11-26 默认开：shared expert 走独立 stream，与 routed experts 重叠
# （bs16/16K decode 实测 ITL p50 −1.5ms；prefill 门禁 15,23x–15,24x 仍过）。
# 关掉：`ADDCFG=` 显式置空（用 ${ADDCFG-} 而不是 ${ADDCFG:-}，空串算显式）。
ADDCFG=${ADDCFG-'{"multistream_overlap_shared_expert": true}'}
ADDCFG_ARG=()
[ -n "$ADDCFG" ] && ADDCFG_ARG=(--additional-config "$ADDCFG")
ASYNC_ARG=()
[ "$ASYNC" = "1" ] && ASYNC_ARG=(--async-scheduling)
DP_ARG=()
[ "$DP" -gt 1 ] && DP_ARG=(--data-parallel-size "$DP")
SPEC_ARG=()
[ "$MTP" != "0" ] && SPEC_ARG=(--spec-method step5_mtp --spec-tokens "$MTP")
EP_ARG=()
[ "$EP" = "1" ] && EP_ARG=(--enable-expert-parallel)
# 2026-12-02 DP2 拓扑重排：按 DP rank 切片物理卡列表，让同一 PP stage 的两份
# DP 副本落在同一个 8 卡 HCCS 岛内（DP all-gather/reduce-scatter 从 PIX 变 HCCS）。
# 例：DP=2 PP=2 TP=4 用 0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15。
# 注意 ACL 只接受单调递增的 ASCEND_RT_VISIBLE_DEVICES，全局 env 重排会
# aclInit 107001；必须走 --device-ids 的按 DP rank 切片。
DEVICE_IDS_ARG=()
[ -n "${STEP5_DEVICE_IDS:-}" ] && DEVICE_IDS_ARG=(--device-ids "$STEP5_DEVICE_IDS")
PROF_ARG=()
[ -n "${VLLM_PROF_DIR:-}" ] && PROF_ARG=(--profiler-config "{\"profiler\": \"torch\", \"torch_profiler_dir\": \"$VLLM_PROF_DIR\", \"torch_profiler_with_stack\": false, \"torch_profiler_use_gzip\": true}")

case "$MODE" in
  eager|graph|piecewise) ;;
  *) echo "[step5] unknown MODE=$MODE (use eager|graph|piecewise)"; exit 2 ;;
esac

# ---- CANN -------------------------------------------------------------------
export PYTHONPATH="$STEP5_ASCEND_HOME/python/site-packages:$STEP5_ASCEND_HOME/opp/built-in/op_impl/ai_core/tbe:/usr/local/Ascend/ascend-toolkit/latest/python/site-packages:/usr/local/Ascend/ascend-toolkit/latest/opp/built-in/op_impl/ai_core/tbe"
export LD_LIBRARY_PATH="$STEP5_ASCEND_HOME/lib64:$STEP5_ASCEND_HOME/opp/built-in/op_impl/ai_core/tbe/op_tiling:$STEP5_ASCEND_HOME/opp/built-in/op_impl/ai_core/tbe/op_tiling/lib/linux/x86_64:$STEP5_ASCEND_HOME/opp/built-in/op_graph/lib/linux/x86_64:${LD_LIBRARY_PATH:-}"
export ASCEND_TOOLKIT_HOME=$STEP5_ASCEND_HOME
export ASCEND_HOME_PATH=$STEP5_ASCEND_HOME
export ASCEND_OPP_PATH=$STEP5_ASCEND_HOME/opp
export ASCEND_AICPU_PATH=$STEP5_ASCEND_HOME

# ---- HCCL / runtime ----------------------------------------------------------
export HCCL_CONNECT_TIMEOUT=7200
export ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}
export VLLM_USE_V1=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=512
export HCCL_RDMA_TC=144
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=0
export SHM_BARRIER="true"

export TRITON_BACKENDS_IN_TREE=1
export TRITON_ALL_BLOCKS_PARALLEL=1

# ---- Step5 switches ----------------------------------------------------------
export VLLM_STEP4_FUSE_INDEXER_NORM_ROPE=${VLLM_STEP4_FUSE_INDEXER_NORM_ROPE:-1}
export VLLM_STEP4_ENABLE_FA3=0
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_PRELOAD=${LD_PRELOAD:-/lib/x86_64-linux-gnu/libjemalloc.so.2}

if [ "$MODE" != "eager" ]; then
  # 图捕获定版环境（FULL_DECODE_ONLY / PIECEWISE 与这些 env 成对使用）
  # 2026-10-28 实锤：expandable_segments=True 与 ACL graph 私有内存池交互，
  # 图 replay 后 eager 小算子会落到未对齐地址 → 507035 vector core exception。
  export PYTORCH_NPU_ALLOC_CONF="expandable_segments:False"
  export VLLM_STEP4_FUSE_QK_NORM_ROPE=${VLLM_STEP4_FUSE_QK_NORM_ROPE:-1}
  export VLLM_USE_BREAKABLE_CUDAGRAPH=0
  export VLLM_ASCEND_CAPTURE_RELAXED=1
  export VLLM_ASCEND_ENABLE_FLASHCOMM1=0
else
  unset VLLM_STEP4_FUSE_QK_NORM_ROPE
fi

# S8 PP 分区（默认 26,24,23,19）：VLLM_* env 不会可靠地到达 worker，代码走
# STEP5_PP_PARTITION_FILE 文件通道。空文件 = 上游均分。
PP_PART=${STEP5_PP_PARTITION-26,24,23,19}
PP_PART_FILE=${STEP5_PP_PARTITION_FILE:-$STEP5_REPO_ROOT/.pp_partition}
export STEP5_PP_PARTITION_FILE="$PP_PART_FILE"
printf '%s' "$PP_PART" > "$PP_PART_FILE"
echo "[step5] pp_partition=[$(cat "$PP_PART_FILE")] file=$PP_PART_FILE"

if [ -d "$VENDOR" ]; then
  export ASCEND_CUSTOM_OPP_PATH="$VENDOR"
  export LD_LIBRARY_PATH="$VENDOR/op_api/lib:$VENDOR/op_proto/lib:$VENDOR/op_impl/ai_core/tbe/op_tiling:$LD_LIBRARY_PATH"
fi

if [ "${STEP5_KEEP_TRITON_CACHE:-0}" != "1" ]; then
  rm -rf "${HOME}/.triton/cache"
fi
find /dev/shm -maxdepth 1 \( -name "torch_*" -o -name "vllm_*" -o -name "step5_pp_tok_v1*" \) -delete 2>/dev/null

echo "[step5] mode=$MODE model=$MODEL config=$HF_CONFIG vendor=${ASCEND_CUSTOM_OPP_PATH:-none} port=$PORT capture=$CAPTURE"
echo "[step5] blocking=${ASCEND_LAUNCH_BLOCKING:-unset} taskq=$TASK_QUEUE_ENABLE fuse_qknorm=${VLLM_STEP4_FUSE_QK_NORM_ROPE:-default}"

COMMON=(
  --trust-remote-code
  --served-model-name "$STEP5_SERVED_NAME"
  --tensor-parallel-size "$TP"
  --pipeline-parallel-size "$PP"
  "${DP_ARG[@]}"
  --distributed-executor-backend mp
  "${DEVICE_IDS_ARG[@]}"
  --port "$PORT"
  --max-model-len "$MAXLEN"
  --max-num-batched-tokens "$MBT"
  --max-num-seqs "$MAXSEQS"
  --gpu-memory-utilization "$GMU"
  --no-enable-prefix-caching
  --no-scheduler-reserve-full-isl
  "${ASYNC_ARG[@]}"
  "${EP_ARG[@]}"
  --reasoning-parser step5
  --enable-auto-tool-choice
  --tool-call-parser step5
  "${SPEC_ARG[@]}"
  "${PROF_ARG[@]}"
  "${ADDCFG_ARG[@]}"
)

cd /tmp
if [ "$MODE" = "graph" ]; then
  exec "$VENV/bin/vllm" serve "$MODEL" --hf-config-path "$HF_CONFIG" "${COMMON[@]}" \
    --compilation-config "{\"mode\": \"VLLM_COMPILE\", \"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [$CAPTURE]}"
elif [ "$MODE" = "piecewise" ]; then
  exec "$VENV/bin/vllm" serve "$MODEL" --hf-config-path "$HF_CONFIG" "${COMMON[@]}" \
    --compilation-config "{\"mode\": \"VLLM_COMPILE\", \"cudagraph_mode\": \"PIECEWISE\"}"
else
  exec "$VENV/bin/vllm" serve "$MODEL" --hf-config-path "$HF_CONFIG" "${COMMON[@]}" \
    --enforce-eager
fi
