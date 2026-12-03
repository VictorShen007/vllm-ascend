#!/bin/bash
# TP8×PP2：16 卡，GMU 0.92，性能档 shm=0（PP token ring 关闭）。
# 用法: bash deploy_pp2.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp2 "$@"
