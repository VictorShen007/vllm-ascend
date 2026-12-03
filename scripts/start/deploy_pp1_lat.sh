#!/bin/bash
# TP16×PP1 低时延档：GMU 0.92，decode cap16 → ITL ~57.5ms / TPS ~261。
# 用法: bash deploy_pp1_lat.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp1_lat "$@"
