#!/bin/bash
# TP4×PP4（默认形态）：16 卡，GMU 0.92，MCB=6 run-ahead；
# 并发统一档 MAXSEQS=64 + decode cap64 + 16-token 准入量化 + 12-16 封版修复
# （PP4 解码相位均衡 + skip prompt copy；env=0 可回退）：
# 同一实例覆盖 4/8/16/32/64 全 16K/1K 并发（507018 已修）；bs16 参考
# ITL 63.6ms / TPS 913.4；cc32 83.6ms/1436.3 TPS；cc64 122.5ms/2030.4 TPS。
# 用法: bash deploy_pp4.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp4 "$@"
