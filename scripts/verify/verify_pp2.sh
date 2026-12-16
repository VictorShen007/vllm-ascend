#!/bin/bash
# TP8×PP2 TPS 优先档（cap32, capture 4,8,16,32,64）：prefill + decode 3 轮 + cap_check + long_smoke。
# 低时延档见 verify_pp2_lat.sh。
# 用法: bash verify_pp2.sh [tag]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile pp2 "$@"
