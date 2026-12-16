#!/bin/bash
# TP8×PP2 低时延档（cap16）验收：prefill + decode 3 轮 + cap_check + long_smoke。
# 用法: bash verify_pp2_lat.sh [tag]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile pp2_lat "$@"
