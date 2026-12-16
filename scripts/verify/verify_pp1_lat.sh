#!/bin/bash
# TP16×PP1 低时延档（cap16）验收：prefill + decode bs16（guard=1.0）+ cap_check + long_smoke。
# 用法: bash verify_pp1_lat.sh [tag]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/verify_common.sh"
step5_verify_profile pp1_lat "$@"
