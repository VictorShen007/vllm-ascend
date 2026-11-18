#!/bin/bash
# Step5 PP=4/TP=4/EP=4 FULL_DECODE_ONLY 启动（16 卡 910B2C，triton-ascend 3.2.2 定版）
# 用法: MTP=0|1|3 bash pp4_full_decode_only.sh   (PORT/GMU/MBT/MAXLEN/CAPTURE 可覆盖)
# 停止: pkill -f "vllm serve"; pkill -f "VLLM::"
cd "$(dirname "$0")" || exit 1

# ====== 环境适配区（其它同事按本机实际路径修改以下变量）======
MODEL_PATH=${MODEL_PATH:-/mnt/hw910test-jfs/models/step5-preview-b-int8}  # 模型权重路径
LOG_DIR=${LOG_DIR:-/tmp/step5_logs}            # 服务日志输出目录
# ============================================================
# hf-config 默认用仓内 scripts/start/hf-config/（config.json 已入库）；
# 兼容旧 STEP5_ROOT 布局：若设置了 STEP5_ROOT 则用 $STEP5_ROOT/docs/start
HF_CONFIG_DIR=${HF_CONFIG_DIR:-$(dirname "$0")/hf-config}
[ -n "${STEP5_ROOT:-}" ] && HF_CONFIG_DIR=$STEP5_ROOT/docs/start

export PYTHONPATH="/workspace/vllm:/workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}"
export ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.1.0/opp/vendors/step5_910B_transformer
# [2026-11-16 BOOT-FAIL 修复] /workspace/vllm 为 dev 形态源码（无 _version.py），版本信号
# 会经旧 editable 的 _version.py 泄漏为 0.27.1 → vllm_ascend 33 处 vllm_version_is 分派
# 旧签名包装 → boot TypeError: unexpected keyword argument 'num_prefill_lookahead'。
# dev 源码必须手动设 VLLM_VERSION（见 vllm_ascend/utils.py vllm_version_is）。
export VLLM_VERSION=0.27.0
export HCCL_CONNECT_TIMEOUT=7200

# 融合核开关（2026-11-17 实验4 定版：QK 融合常开）
# - QK_NORM_ROPE=1 常开（用户裁定）：ITL p50 111→101.43ms（-9.5%），TPS 带内
#   408，Accept 2.83，精度 PASS——新基线 p50=101.43ms（23_decode_opt_sync）
# - INDEXER_NORM_ROPE=1 常开（2026-11-18 合并）：单一门控，命中即走 indexer
#   norm+rope 重写内核（常规 load/store 形态），ITL p50 101.43→98.08/98.50
#   （-3.3%），TPS/Accept 带内，精度 4/4 PASS（23_decode_opt_sync 实验4ARW/5
#   转正，VLLM_STEP5_INDEXER_FUSED_RW 门已并入本门控）。原 make_block_ptr
#   融合版 910B2C+triton3.2.2 设备级死锁，分支已删除——勿回退
# - SWIGLU_BLOCK_M=0 维持：auto(-1) 对 decode 无收益（TPS 387 微负）
export VLLM_STEP4_FUSE_INDEXER_NORM_ROPE=1
export VLLM_STEP4_FUSE_QK_NORM_ROPE=1
export VLLM_STEP5_SWIGLU_BLOCK_M=0
export VLLM_STEP5_IDX_V2=1
# [2026-11-17 注] IDX_V2=1 使图模式 decode 走 v2 向量化 indexer 核；eager prefill
# 走 v1 核（77eaff2 向量化 3D reduce 形态——extract_slice 重写版实测 -29% Prefill
# 回退，已剔除，见 22_dev_step5 CF-16）。勿设 IDX_V2=0 之外的值改动此语义。
export VLLM_STEP4_ENABLE_FA3=0
# [2026-11-17 实测] 本脚本未设 --num-kv-cache，KV 由显存自动推导：FDO 图模式
# 实测 GPU KV cache size=655,317 tokens（9.87 GiB，boot 日志 kv_cache_utils 打印）。
# benchmark_decode_tps.sh 守卫硬编码 316738 过时——bs32/in16K/out1K（需 557,056）
# 会被误跳过，重测前先把该脚本 NUM_KV_CACHE 改为 655317。
echo "[step5-ws] FUSE_INDEXER_NORM_ROPE=$VLLM_STEP4_FUSE_INDEXER_NORM_ROPE FUSE_QK_NORM_ROPE=$VLLM_STEP4_FUSE_QK_NORM_ROPE"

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
# 图模式配方（05/09/22 轮验证版）
export VLLM_ASCEND_CAPTURE_RELAXED=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_STEP5_GRAPH_REPLAY_SYNC=1
export VLLM_STEP5_PATCH_TRITON_CAPTURE=1
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-26,24,23,19}"

MTP=${MTP:-0}
PORT=${PORT:-8000}
GMU=${GMU:-0.95}
MBT=${MBT:-16384}
MAXLEN=${MAXLEN:-131072}
if [ "$MTP" -gt 0 ]; then
  SPEC_ARGS="--spec-method step5_mtp --spec-tokens $MTP"
else
  SPEC_ARGS=""
fi
echo "[step5] 参数: MODE=FULL_DECODE_ONLY MTP=$MTP PORT=$PORT GMU=$GMU MBT=$MBT"

# 启动前环境清理
pkill -f "vllm serve" 2>/dev/null && sleep 2
pkill -f "VLLM::" 2>/dev/null && sleep 2
rm -rf "${HOME}/.triton/cache"
find /dev/shm -maxdepth 1 \( -name "torch_*" -o -name "vllm_*" \) -delete 2>/dev/null
echo "[step5] 启动前清理完成"

LOG_TS=$(date +%m%d_%H%M%S)
mkdir -p "$LOG_DIR"
LOG_FILE=$LOG_DIR/step5_pp4tp4_fdo_ws_mtp${MTP}_${LOG_TS}.log

nohup vllm serve "$MODEL_PATH" \
  --hf-config-path "$HF_CONFIG_DIR" \
  --trust-remote-code \
  --served-model-name "step5-preview-b" \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 4 \
  --distributed-executor-backend mp \
  --port "$PORT" \
  --compilation-config "{\"mode\": \"VLLM_COMPILE\", \"cudagraph_mode\": \"FULL_DECODE_ONLY\", \"cudagraph_capture_sizes\": [${CAPTURE:-1,2,8,16,32,64}]}" \
  --max-model-len "$MAXLEN" \
  --max-num-batched-tokens "$MBT" \
  --max-num-seqs 64 \
  --gpu-memory-utilization "$GMU" \
  --no-enable-prefix-caching \
  --no-scheduler-reserve-full-isl \
  --async-scheduling \
  --enable-expert-parallel \
  --reasoning-parser step5 \
  --enable-auto-tool-choice \
  --tool-call-parser step5 \
  $SPEC_ARGS \
  > "$LOG_FILE" 2>&1 &

echo "[step5] 已启动 pid=$! ; 日志: $LOG_FILE"
