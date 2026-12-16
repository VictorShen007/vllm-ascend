#!/bin/bash
# DP2×PP2×TP4 验收（拓扑重排）：prefill 门禁 + decode 3 轮 + cap_check + long_smoke。
# 用法: bash verify_dp2.sh [tag]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile dp2 "$@"
