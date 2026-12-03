#!/bin/bash
# TP8×PP2（TPS 优先档）：GMU 0.92，shm=0，decode cap32 → TPS ~807 / ITL ~74.9ms。
# 12-03 修复 router gate 的 BLOCK_M 行覆盖后，capture 恢复标准档 4,8,16,32,64
# （此前桶 32 图数值退化，靠 32→40 桶 pad 绕过）。
# 低时延档用 deploy_pp2_lat.sh（cap16，ITL ~58.8ms / TPS ~513）。
# 用法: bash deploy_pp2.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp2 "$@"
