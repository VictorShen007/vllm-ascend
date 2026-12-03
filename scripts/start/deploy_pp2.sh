#!/bin/bash
# TP8×PP2（TPS 优先档）：GMU 0.92，shm=0，decode cap32 → TPS ~736 / ITL ~82.7ms。
# capture 必须用 4,8,16,40,64（32-token 稳态图有数值退化，32 桶 pad 到 40）。
# 低时延档用 deploy_pp2_lat.sh（cap16，ITL ~58.8ms / TPS ~513）。
# 用法: bash deploy_pp2.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp2 "$@"
