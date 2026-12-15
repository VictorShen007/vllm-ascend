#!/bin/bash
# TP4×PP4（默认形态）：16 卡，GMU 0.92，MCB=6 run-ahead；
# 并发统一档 MAXSEQS=64 + decode cap64 + 16-token 准入量化（2026-12-15）：
# 同一实例服务 4/8/16/32/64 客户端并发（32/64 用 8K/4K 输入；16K×32/64
# 已知 GBSA metadata AICPU 崩服）；bs16 参考 ITL 66.0ms / TPS 921.6。
# 用法: bash deploy_pp4.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp4 "$@"
