#!/bin/bash
# TP8×PP2 验收（性能档 shm=0）：prefill 门禁 + decode 3 轮 + cap_check + long_smoke。
# 用法: bash verify_pp2.sh [tag]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile pp2 "$@"
