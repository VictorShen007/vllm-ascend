#!/bin/bash
# TP4×PP4 验收：prefill 门禁 + decode 3 轮 + cap_check + long_smoke。
# 用法: bash verify_pp4.sh [tag]   （tag 需与 deploy_pp4.sh 启动时一致）
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile pp4 "$@"
