#!/bin/bash
# TP16×PP1：16 卡，GMU 0.92，长上下文形态（131K；decode 仅 bs8@16K 容量安全）。
# capture 必须含 64；PP=1 由代码 _pp_active() 旁路 token ring。
# 用法: bash deploy_pp1.sh [tag] [KEY=VAL ...]
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$HERE/deploy_common.sh"
step5_deploy_profile pp1 "$@"
