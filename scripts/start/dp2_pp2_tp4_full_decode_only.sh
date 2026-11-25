#!/bin/bash
# Step5 PP=2/DP=2/TP=4 (EP=DP×TP=8) FULL_DECODE_ONLY 启动（16 卡 910B2C，triton-ascend 3.2.2 定版）
# 来源：25_pp2_tp4_dp2 战场 boot_pp2_tp4_dp2.sh（2026-11-23 定版口径），仓内化
# 用法: MTP=0|1|3 bash pp2_dp2_tp4_full_decode_only.sh  (PORT/GMU/MBT/MAXLEN/CAPTURE 可覆盖)
#       EAGER=1 加 --enforce-eager（Prefill eager 口径）；CG_MODE_OVERRIDE=NONE 强制关图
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
# dev 形态源码（无 _version.py）必须手动设 VLLM_VERSION，否则版本分派错签名 boot 崩
# （详见 pp4_full_decode_only.sh 同名注释 / setup/skill.md 排坑 #1）
export VLLM_VERSION=0.27.0
export HCCL_CONNECT_TIMEOUT=7200

# 融合核开关：继承 23/24 战场定版（同 pp4_full_decode_only.sh，详见其注释）
export VLLM_STEP4_FUSE_INDEXER_NORM_ROPE=1
export VLLM_STEP4_FUSE_QK_NORM_ROPE=1
export VLLM_STEP5_SWIGLU_BLOCK_M=0
export VLLM_STEP5_IDX_V2=1
export VLLM_STEP4_ENABLE_FA3=0

export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
export VLLM_USE_V1=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export HCCL_OP_EXPANSION_MODE="AIV"
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE_OVERRIDE:-512}
export HCCL_RDMA_TC=144
export CPU_AFFINITY_CONF=1
export TASK_QUEUE_ENABLE=0
export SHM_BARRIER="true"
# [EXP13 探针，默认关] MM_FUSION=1 时启用 row-parallel GEMM + TP allReduce 融合
# （npu_mm_all_reduce_base；pp2dp2 FDO 图模式 A/B 实测 Decode TPS 785 vs 708 有收益，
#  但 Accept 波动大，正式启用前需过接受率归因复核——见 EXP11/EXP13/EXP14 记录）
MM_FUSION=${MM_FUSION:-0}
[ "$MM_FUSION" = "1" ] && export VLLM_ASCEND_MM_ALL_REDUCE_FUSION=1
export TRITON_BACKENDS_IN_TREE=1
export TRITON_ALL_BLOCKS_PARALLEL=1
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=3000
export LD_PRELOAD=/lib/x86_64-linux-gnu/libjemalloc.so.2
# 图模式配方（05/09/22 轮验证版，与 pp4_full_decode_only.sh 同款）
export VLLM_ASCEND_CAPTURE_RELAXED=1
export VLLM_USE_BREAKABLE_CUDAGRAPH=0
export VLLM_STEP5_GRAPH_REPLAY_SYNC=1
export VLLM_STEP5_PATCH_TRITON_CAPTURE=1
# PP=2：92 层对半切（显式固定，与 pp4 显式分区同风格）
export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-46,46}"

MTP=${MTP:-0}
PORT=${PORT:-8000}
# GMU 沿用 24 战场 0.90（tp4 KV/rank 是 tp8 的 2 倍，比 dp2tp8 更紧；OOM 则降 0.85）
GMU=${GMU:-0.90}
MBT=${MBT:-16384}
MAXLEN=${MAXLEN:-131072}
if [ "$MTP" -gt 0 ]; then
  SPEC_ARGS="--spec-method step5_mtp --spec-tokens $MTP"
else
  SPEC_ARGS=""
fi
EAGER=${EAGER:-0}
EAGER_ARGS=""
[ "$EAGER" = "1" ] && EAGER_ARGS="--enforce-eager"
# [EXP11 trace 探针] PROFILE_DIR 非空时挂 --profiler-config（/start_profile 端点依赖）
PROF_ARGS=()
if [ -n "${PROFILE_DIR:-}" ]; then
  PROF_ARGS+=(--profiler-config "{\"profiler\":\"torch\",\"torch_profiler_dir\":\"$PROFILE_DIR\",\"torch_profiler_with_stack\":false,\"torch_profiler_with_memory\":false}")
fi
echo "[step5-pp2dp2] 参数: PP=2 TP=4 DP=2 EP=8 MTP=$MTP PORT=$PORT GMU=$GMU MBT=$MBT EAGER=$EAGER"

# 启动前环境清理
pkill -f "vllm serve" 2>/dev/null && sleep 2
pkill -f "VLLM::" 2>/dev/null && sleep 2
rm -rf "${HOME}/.triton/cache"
find /dev/shm -maxdepth 1 \( -name "torch_*" -o -name "vllm_*" \) -delete 2>/dev/null
echo "[step5-pp2dp2] 启动前清理完成"

LOG_TS=$(date +%m%d_%H%M%S)
mkdir -p "$LOG_DIR"
LOG_FILE=$LOG_DIR/step5_pp2dp2_fdo_mtp${MTP}_${LOG_TS}.log

nohup vllm serve "$MODEL_PATH" \
  --hf-config-path "$HF_CONFIG_DIR" \
  --trust-remote-code \
  --served-model-name "step5-preview-b" \
  --tensor-parallel-size 4 \
  --pipeline-parallel-size 2 \
  --data-parallel-size 2 \
  --distributed-executor-backend mp \
  --port "$PORT" \
  --compilation-config "{\"mode\": \"VLLM_COMPILE\", \"cudagraph_mode\": \"${CG_MODE_OVERRIDE:-FULL_DECODE_ONLY}\", \"cudagraph_capture_sizes\": [${CAPTURE:-1,2,8,16,32,64}]}" \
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
  $EAGER_ARGS \
  "${PROF_ARGS[@]}" \
  > "$LOG_FILE" 2>&1 &

echo "[step5-pp2dp2] 已启动 pid=$! ; 日志: $LOG_FILE"
