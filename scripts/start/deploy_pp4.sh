#!/bin/bash
# TP4×PP4（默认形态）：16 卡，GMU 0.92，MCB=6 run-ahead。
# 用法: bash deploy_pp4.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp4 "$@"
