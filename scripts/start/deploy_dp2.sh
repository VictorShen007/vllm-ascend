#!/bin/bash
# DP2×PP2×TP4（EP8）：16 卡，GMU 0.90，shm=1 + --device-ids 拓扑重排。
# 依赖工作区 12-01 的 3 个未提交文件（DP 支持 / PP2 tombstone / PP≠4 MCB 回退）。
# 用法: bash deploy_dp2.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile dp2 "$@"
