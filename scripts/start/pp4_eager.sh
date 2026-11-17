#!/bin/bash
# Step5 PP=4/TP=4/EP=4 EAGER 启动（16 卡 910B2C，triton-ascend 3.2.2 定版）
# 用法: MTP=0|1|3 bash pp4_eager.sh   (PORT/GMU/MBT/MAXLEN/CAPTURE 可覆盖)
# 停止: pkill -f "vllm serve"; pkill -f "VLLM::"
cd "$(dirname "$0")" || exit 1

# ====== 环境适配区（其它同事按本机实际路径修改以下变量）======
# (hf-config 已入库 scripts/start/hf-config/,无需 STEP5_ROOT;兼容旧布局可设 STEP5_ROOT)
MODEL_PATH=${MODEL_PATH:-/mnt/hw910test-jfs/models/step5-preview-b-int8}  # 模型权重路径
LOG_DIR=${LOG_DIR:-/tmp/step5_logs}            # 服务日志输出目录
# ============================================================
HF_CONFIG_DIR=${HF_CONFIG_DIR:-$(dirname "$0")/hf-config}
[ -n "${STEP5_ROOT:-}" ] && HF_CONFIG_DIR=$STEP5_ROOT/docs/start

export PYTHONPATH="/workspace/vllm:/workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.1.0/opp/vendors/step5_910B_transformer
# [2026-11-16 BOOT-FAIL 修复] dev 源码必须手动设 VLLM_VERSION(版本信号泄漏 0.27.1 → 分派错签名),见 vllm_ascend/utils.py
export VLLM_VERSION=0.27.0
export HCCL_CONNECT_TIMEOUT=7200

# 融合核开关（3.2.2 定版口径：全部走非融合路径）
export VLLM_STEP4_FUSE_INDEXER_NORM_ROPE=0
export VLLM_STEP4_FUSE_QK_NORM_ROPE=0
export VLLM_STEP5_SWIGLU_BLOCK_M=0
export VLLM_STEP4_ENABLE_FA3=0
echo "[step5-ws] FUSE_INDEXER_NORM_ROPE=$VLLM_STEP4_FUSE_INDEXER_NORM_ROPE FUSE_QK_NORM_ROPE=$VLLM_STEP4_FUSE_QK_NORM_ROPE"

# row-parallel GEMM + TP all-reduce 融合（npu_mm_all_reduce_base）；回退设为 0
export VLLM_ASCEND_MM_ALL_REDUCE_FUSION=1
# PP 层划分：23/23/23/23（合计 92 层，按 GBSA 加权成本最优）
export VLLM_PP_LAYER_PARTITION=23,23,23,23

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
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
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_PRELOAD=/lib/x86_64-linux-gnu/libjemalloc.so.2

MTP=${MTP:-0}
PORT=${PORT:-8000}
GMU=${GMU:-0.93}
MBT=${MBT:-16384}
MAXLEN=${MAXLEN:-32768}
if [ "$MTP" -gt 0 ]; then
  SPEC_ARGS="--spec-method step5_mtp --spec-tokens $MTP"
else
  SPEC_ARGS=""
fi
echo "[step5] 参数: MODE=EAGER MTP=$MTP PORT=$PORT GMU=$GMU MBT=$MBT"

# 启动前环境清理
pkill -f "vllm serve" 2>/dev/null && sleep 2
pkill -f "VLLM::" 2>/dev/null && sleep 2
rm -rf "${HOME}/.triton/cache"
find /dev/shm -maxdepth 1 \( -name "torch_*" -o -name "vllm_*" \) -delete 2>/dev/null
echo "[step5] 启动前清理完成"

LOG_TS=$(date +%m%d_%H%M%S)
mkdir -p "$LOG_DIR"
LOG_FILE=$LOG_DIR/step5_pp4tp4_eager_ws_mtp${MTP}_${LOG_TS}.log

nohup vllm serve "$MODEL_PATH" \
  --hf-config-path "$HF_CONFIG_DIR" \
  --trust-remote-code \
  --served-model-name "step5" \
  --disable-custom-all-reduce \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --distributed-executor-backend mp \
  --port "$PORT" \
  --enforce-eager \
  --max-model-len "$MAXLEN" \
  --max-num-batched-tokens "$MBT" \
  --max-num-seqs 128 \
  --gpu-memory-utilization "$GMU" \
  --no-enable-prefix-caching \
  --no-scheduler-reserve-full-isl \
  --async-scheduling \
  --enable-expert-parallel \
  --reasoning-parser step5 \
  --enable-auto-tool-choice \
  --tool-call-parser step5 \
  --quantization=compressed-tensors \
  $SPEC_ARGS \
  > "$LOG_FILE" 2>&1 &

echo "[step5] 已启动 pid=$! ; 日志: $LOG_FILE"
