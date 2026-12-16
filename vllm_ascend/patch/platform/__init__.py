#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os

import vllm_ascend.patch.platform.patch_distributed  # noqa
import vllm_ascend.patch.platform.patch_kv_cache_utils  # noqa
import vllm_ascend.patch.platform.patch_mamba_block_aligned_split  # noqa
import vllm_ascend.patch.platform.patch_mla_prefill_backend  # noqa
import vllm_ascend.patch.platform.patch_pp_mtp  # noqa
import vllm_ascend.patch.platform.patch_use_v2_model_runner  # noqa
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

if get_current_hardware_profile().supports(HardwareCapability.STANDARD_MAMBA_PATCH):
    import vllm_ascend.patch.platform.patch_mamba_config  # noqa
else:
    import vllm_ascend.patch.platform.patch_mamba_config_310  # noqa
import vllm_ascend.patch.platform.patch_minimax_m2_config  # noqa

import vllm_ascend.patch.platform.patch_structured_output  # noqa
import vllm_ascend.patch.platform.patch_torch_accelerator  # noqa
import vllm_ascend.patch.platform.patch_mamba_manager  # noqa

if os.getenv("DYNAMIC_EPLB", "false").lower() in ("true", "1") or os.getenv("EXPERT_MAP_RECORD", "false") == "true":
    import vllm_ascend.patch.platform.patch_multiproc_executor  # noqa

import vllm_ascend.patch.platform.patch_balance_schedule  # noqa
import vllm_ascend.patch.platform.patch_dyntra_lb_core  # noqa

import vllm_ascend.patch.platform.patch_kv_cache_coordinator  # noqa
import vllm_ascend.patch.platform.patch_speculative_config  # noqa

# S7-4 dense int8（从 60ms 树移植，2026-11-19）：VLLM_STEP5_DENSE_INT8=1/2/3 分级；
# 默认 0 = 完全关闭（模块内 _LEVEL<=0 直接返回，不做任何 patch）。
import vllm_ascend.patch.platform.patch_step5_dense_int8  # noqa

# S10 诊断工具（默认关：只有 VLLM_STEP5_HOST_TIMING=1 / VLLM_STEP5_FAULTHANDLER=1 才生效）
import vllm_ascend.patch.platform.patch_step5_faulthandler  # noqa
import vllm_ascend.patch.platform.patch_step5_host_timing  # noqa

# S4 enabler（仅图模式需要：VLLM_STEP5_DECODE_TOKEN_CAP=16 把每步 decode 压到固定 16 token；
# 默认 0 = 不改变调度 = 对方原行为）
import vllm_ascend.patch.platform.patch_step5_decode_cap  # noqa

# S2 PP token shm v2（从 60ms 树移植，2026-11-19）：把 non-last stage 的上一步采样
# token 从 scheduler payload 解耦到 host 共享内存环。全部默认关：
#   VLLM_STEP5_PP_SHM=1                总开关（reader/writer/early publish 一起装）
#   VLLM_STEP5_PP_DEV_TOKENS=1         固定 current_step+pp_size 旋转 fence（可单独开）
#   VLLM_STEP5_MAX_CONCURRENT_BATCHES  队列深度（0=上游；默认 6）
#   VLLM_STEP5_MQ_MAX_CHUNKS           MessageQueue 槽位（0=上游 10；出货 16）
#   VLLM_STEP5_POP_FIRST               pop-first 引擎循环（默认 0，历史负结果）
import vllm_ascend.patch.platform.patch_step5_batch_queue  # noqa
import vllm_ascend.patch.platform.patch_step5_engine_pop_first  # noqa
import vllm_ascend.patch.platform.patch_step5_pp_dev_tokens  # noqa
import vllm_ascend.patch.platform.patch_step5_pp_shm_tokens  # noqa

# 60ms 树剩余项（2026-11-20 核对时发现的漏移植）：Step5RMSNorm 融合。
# MTP draft 的 enorm/hnorm/shared-head norm 从 5-kernel fp32 分解换成单 kernel
# `torch_npu.npu_rms_norm`（本 checkpoint 实测逐位一致，PP3 约 -0.28ms/step）；
# 默认开（VLLM_STEP5_FUSED_RMSNORM=1），=0 回退上游分解。
import vllm_ascend.patch.platform.patch_step5_rms_norm  # noqa

# triton-ascend 3.2.x 图捕获 launcher 模板（2026-11-23 A/B 降版用，来源
# tianzg 10_fix_triton 轮已验证版）：替换 driver.generate_npu_wrapper_src，
# 捕获期跳过同步 rtMemcpy/流同步、lock memset 改 aclrtMemsetAsync 录进图、
# lock/workspace 复用 warmup 缓存。3.6 下无 generate_npu_wrapper_src ⇒ 整模块
# no-op（3.6 的捕获修复走 triton36_capfix overlay）。回退：=0。
import vllm_ascend.patch.platform.patch_step5_triton_capture  # noqa

import vllm_ascend.patch.platform.patch_eplb  # noqa
import vllm_ascend.patch.platform.patch_fused_moe  # noqa
import vllm_ascend.patch.platform.patch_dp_device_ids  # noqa
import vllm_ascend.patch.platform.patch_vision  # noqa
import vllm_ascend.patch.platform.patch_glm5next_config  # noqa
import vllm_ascend.patch.platform.patch_decode_bench_connector  # noqa
