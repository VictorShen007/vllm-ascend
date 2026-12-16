#!/bin/bash
# TP16×PP1（TPS 优先档）：GMU 0.92，decode cap64 → TPS ~750 / ITL ~79.5ms。
# capture 必须含 64；cap32 的 32-token 图会退化（long_smoke 8/16 bad=2），
# 所以 PP1 提 TPS 用 cap64 而不是 cap32。
# 低时延档用 deploy_pp1_lat.sh（cap16，ITL ~57.5ms / TPS ~261）。
# 用法: bash deploy_pp1.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp1 "$@"
