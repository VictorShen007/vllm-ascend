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

import vllm_ascend.patch.platform.patch_eplb  # noqa
import vllm_ascend.patch.platform.patch_fused_moe  # noqa
import vllm_ascend.patch.platform.patch_dp_device_ids  # noqa
import vllm_ascend.patch.platform.patch_vision  # noqa
import vllm_ascend.patch.platform.patch_glm5next_config  # noqa
import vllm_ascend.patch.platform.patch_decode_bench_connector  # noqa

# [22_dev_step5 2026-11-12 exp_dev 移植] 树侧 triton capture 兼容模板
# (10_fix_triton)：import 时 monkey-patch triton-ascend driver 模块（进程内替换，
# 不修改 triton 包文件——约束：不改 triton-ascend 代码）。门控
# VLLM_STEP5_PATCH_TRITON_CAPTURE 默认 0，图模式启动脚本显式置 1。
#
# 定版（2026-11-16 用户裁定）：triton-ascend 定版 **3.2.2**（generate_npu_
# wrapper_src 路径），3.6.0 为临时版本已弃用并整体留档 exp_dev3.6.0 分支。
# 本分支仅保留 3.2.x 补丁（patch_triton_capture_32x.py），不残留任何
# 3.6.0 专属代码。
def _patch_step5_triton_capture() -> None:
    """triton-ascend 3.2.x capture 补丁挂载（generate_npu_wrapper_src 替换）。"""
    import logging

    logger = logging.getLogger(__name__)
    try:
        from triton.backends.ascend import driver as _ascend_driver
    except Exception as exc:  # triton 包缺失/非 ascend 形态：保持基线不变
        logger.warning(
            "Step5 capture patch skipped: cannot import triton.backends.ascend.driver (%s)",
            exc,
        )
        return

    if hasattr(_ascend_driver, "generate_npu_wrapper_src"):
        # 3.2.x 路径（该函数是 patch 的替换目标，必须在 import 时存在）
        import vllm_ascend.patch.platform.patch_triton_capture_32x  # noqa: F401
        logger.info("Step5 capture patch: applied 3.2.x template (generate_npu_wrapper_src)")
    else:
        logger.warning(
            "Step5 capture patch skipped: driver has no generate_npu_wrapper_src "
            "(triton-ascend 定版为 3.2.x；其它版本不受支持)"
        )


if os.getenv("VLLM_STEP5_PATCH_TRITON_CAPTURE", "0") == "1":
    _patch_step5_triton_capture()
