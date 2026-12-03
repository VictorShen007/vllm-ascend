#!/bin/bash
# TP16×PP1 验收：prefill 门禁 + decode bs16（guard=1.0 副本）+ cap_check + long_smoke。
# 用法: bash verify_pp1.sh [tag]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile pp1 "$@"
