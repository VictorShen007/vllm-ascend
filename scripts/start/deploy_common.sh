#!/bin/bash
# =============================================================================
# Step5 四形态部署 profile 公共实现（被 deploy_{pp4,pp2,pp1,dp2}.sh source）
# =============================================================================
# 只选参数，不改代码、不复制起服逻辑：真正起服仍是 start_only.sh ->
# serve_step5_mtp3.sh。四个 profile 定版口径（PP4 于 2026-12-15 更新为并发档）：
#   PP4/PP2/PP1 = GMU 0.92、DP2 = 0.90；MAXLEN=131072；
#   PP4 的 MAXSEQS=64 + cap64 + quantum16（2026-12-15 并发统一档），
#   其余 profile MAXSEQS=32；capture=4,8,16,32,64（图模式、MTP K=3）。
#
# 用法:
#   step5_deploy_profile <pp4|pp2|pp1|dp2|pp2_lat|pp1_lat> [tag] [KEY=VAL ...]
#   pp2/pp1 默认是 TPS 优先档（decode cap32/cap64）；*_lat 是 cap16 低时延档。
#   - tag 省略时默认与 profile 同名；
#   - KEY=VAL 追加在 profile 参数之后，可覆盖任何默认（如 GMU=0.95）；
#     注意导出型 env 会被 start_only 里硬编码的默认覆盖，必须放在 tag 之后。
#
# 起服脚本会先按进程组停掉当前服务（16 卡上一次只能跑一种形态）。
# =============================================================================
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/../step5_env.sh"

step5_deploy_profile() {
  local profile=${1:?need profile: pp4|pp2|pp1|dp2}; shift
  local tag=$profile
  if [ $# -gt 0 ] && [[ $1 != *=* ]]; then tag=$1; shift; fi

  local -a common=(MAXLEN=131072 MAXSEQS=32 MTP=3 STEP5_KEEP_TRITON_CACHE=1)
  local -a args=()
  local ref=""
  case "$profile" in
    pp4)
      # 2026-12-16 封版并发档（4/8/16/32/64 同一实例，全 16K/1K）：
      #   MAXSEQS=64 让 64 客户端并发都能进调度器；
      #   cap64 + quantum16 + PP4 解码相位均衡（8/8/8/8 @ cc32，
      #   16/16/16/16 @ cc64）+ vllm skip prompt copy（89fc615）。
      #   两项修复的 env 在本 profile 显式传入（=0 可回退；代码默认也开）。
      #   bs16 参考 63.6ms/913.4；cc32 83.6ms/1436.3；cc64 122.5ms/2030.4；
      #   矩阵与实测见 bench_concurrency_sweep.sh 与 final_itl_fix_1216/。
      args=(TP=4 PP=4 STEP5_PP_PARTITION=26,24,23,19 GMU=0.92
            MAXSEQS=64
            VLLM_STEP5_MAX_CONCURRENT_BATCHES=6
            VLLM_STEP5_DECODE_TOKEN_CAP=64
            VLLM_STEP5_DECODE_QUANTUM_TOKENS=16
            VLLM_STEP5_DECODE_PHASE_BALANCE=1
            VLLM_STEP5_SKIP_PROMPT_COPY=1
            STEP5_CAPTURE_SIZES=4,8,16,32,64)
      ref="bs16/16K/1K：ITL 63.6ms / TPS 913.4（12-16 封版：phase balance + skip prompt copy）；并发档见 bench_concurrency_sweep.sh"
      ;;
    pp2|pp2_lat)
      # TPS 优先档 = decode cap32：每 step 8 个请求在飞，TPS 513→~807；
      # 代价 ITL 58.8→74.9ms。12-03 修复 router gate 的 BLOCK_M 行覆盖后，
      # capture 恢复标准档 4,8,16,32,64（此前桶 32 图 m=32 只算前 16 行导致
      # 长生成退化，靠 32→40 桶 pad 绕过）；_lat = cap16 低时延档。
      local cap=32 capsize=4,8,16,32,64
      if [ "$profile" = "pp2_lat" ]; then cap=16; fi
      # shm=0：关闭 PP token ring（PP2 功能档可去掉该 env）
      args=(TP=8 PP=2 STEP5_PP_PARTITION=46,46 GMU=0.92 VLLM_STEP5_PP_SHM=0
            VLLM_STEP5_DECODE_TOKEN_CAP=$cap STEP5_CAPTURE_SIZES=$capsize)
      if [ "$profile" = "pp2_lat" ]; then
        ref="prefill 11,292 / ITL 58.8ms / TPS 513（cap16, shm=0）"
      else
        ref="prefill 11,231 / ITL 74.9ms / TPS ~807（cap32, capture 4,8,16,32,64）"
      fi
      ;;
    pp1|pp1_lat)
      # capture 必须含 64（MTP K=3 下 bs16 解码需要 64-token 图）。
      # TPS 优先档 = decode cap64：16 个请求全在飞，TPS 261→~750；
      # 代价 ITL 57.5→79.5ms。cap32 的 32-token 图已随 12-03 router gate
      # 修复（BLOCK_M 行覆盖），但 8 请求在飞只有 ~440 TPS，PP1 提 TPS 仍用 cap64。
      local cap=64
      if [ "$profile" = "pp1_lat" ]; then cap=16; fi
      args=(TP=16 PP=1 STEP5_PP_PARTITION=92 GMU=0.92
            VLLM_STEP5_DECODE_TOKEN_CAP=$cap
            STEP5_CAPTURE_SIZES=4,8,16,32,64)
      if [ "$profile" = "pp1_lat" ]; then
        ref="prefill 6,571 / ITL 57.5ms / TPS 261（cap16, bs16, guard=1.0）"
      else
        ref="prefill 6,57x / ITL 79.5ms / TPS ~750（cap64, bs16, guard=1.0）"
      fi
      ;;
    dp2)
      # 拓扑重排：同一 PP stage 的两份 DP 副本放进同一个 8 卡 HCCS 岛
      args=(DP=2 TP=4 PP=2 STEP5_EP=1 STEP5_PP_PARTITION=46,46 GMU=0.90
            STEP5_CAPTURE_SIZES=4,8,16,32,64
            STEP5_DEVICE_IDS=0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15)
      ref="prefill ~10,700 / ITL 69.5-70.1ms / TPS 849-881（拓扑重排）"
      ;;
    *)
      echo "[deploy] unknown profile=$profile (use pp4|pp2|pp1|dp2|pp2_lat|pp1_lat)" >&2
      return 2
      ;;
  esac

  echo "[deploy:$tag] profile=$profile"
  echo "[deploy:$tag] args: ${common[*]} ${args[*]} ${*:-<no override>}"
  if [ "${DRY_RUN:-0}" = "1" ]; then
    echo "[deploy:$tag] DRY_RUN=1，不启停服务。等价命令:"
    echo "  bash $HERE/start_only.sh $tag ${common[*]} ${args[*]} $*"
    echo "[deploy:$tag] 参考值: $ref"
    return 0
  fi
  bash "$HERE/start_only.sh" "$tag" "${common[@]}" "${args[@]}" "$@"
  local rc=$?
  if [ "$rc" = 0 ]; then
    echo "[deploy:$tag] 参考值: $ref"
    echo "[deploy:$tag] 下一步: bash scripts/verify/verify_${profile}.sh ${tag}"
  fi
  return "$rc"
}
