#!/bin/bash
# TP8×PP2 低时延档：GMU 0.92，shm=0，decode cap16 → ITL ~58.8ms / TPS ~513。
# 用法: bash deploy_pp2_lat.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp2_lat "$@"
