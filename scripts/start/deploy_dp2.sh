#!/bin/bash
# DP2×PP2×TP4（EP8）：16 卡，GMU 0.90，shm=1 + --device-ids 拓扑重排。
# 依赖本分支已提交的 12-01 补丁（DP 支持 / PP2 tombstone / PP≠4 MCB 回退）。
# 用法: bash deploy_dp2.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile dp2 "$@"
