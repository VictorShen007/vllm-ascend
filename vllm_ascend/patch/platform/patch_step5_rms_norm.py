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
"""Fused NPU RMSNorm for ``Step5RMSNorm``（从 60ms 树移植，2026-11-20）。

上游非 residual 路径走 ``torch.ops.vllm.optimus_rms_norm``，它在本栈（非 CUDA）上的
回退是 5 个 kernel 的 fp32 分解::

    Cast(bf16->fp32) -> Pow -> Mean -> Mul(rsqrt) -> Mul(gamma) -> Cast(bf16)

Step5 的 MTP draft 每个 draft 位置要跑 3 次（``enorm`` / ``hnorm`` /
``transformer.shared_head.norm``，16 行），全是 launch 开销。PP3 profile 实测
``Pow 0.069 + Mean 0.056 + Rsqrt 0.009 + 2x Mul`` ⇒ **~0.28ms/step/stage**。

``torch_npu.npu_rms_norm`` 是单个 aclnn kernel。

与 60ms 树的差异（重要）：60ms 版把 gamma ``cast 成 bf16`` 再 ``+1``；本 checkpoint 的
norm weight 是 **fp32 且非 bf16 可表示**（实测 ``bf16_exact=False``），那样会引入
~0.8% 的相对误差。这里改为把 fp32 gamma（zero_centered 时 ``weight+1``）直接传给
op —— 实测与 fp32 回退**逐位一致**（三个 MTP norm，max|abs| = 0.0，见 §13.8）。

Gated by ``VLLM_STEP5_FUSED_RMSNORM``（默认 1）；``=0`` 恢复上游分解。
只接管 ``residual is None and output is None and not fp16_out`` 的纯 norm 路径，
residual / out-buffer 形式保持上游实现（主层走 ``_fused_add_rms_norm_cast_kernel``）。
"""

import os

import torch
import torch_npu
from vllm.logger import init_logger
from vllm.models.step5.layernorm import Step5RMSNorm

logger = init_logger(__name__)

_ENABLED = os.environ.get("VLLM_STEP5_FUSED_RMSNORM", "1") == "1"
_ORIG_FORWARD = Step5RMSNorm.forward
_INSTALLED = False


def _fused_step5_rms_norm_forward(
    self,
    x: torch.Tensor,
    residual: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    fp16_out: bool = False,
):
    if (
        _ENABLED
        and residual is None
        and output is None
        and not fp16_out
        and x.device.type == "npu"
        and x.dtype in (torch.bfloat16, torch.float16)
    ):
        weight = self.weight
        zero_centered = bool(self.zero_centered)
        # `_version` bumps on every in-place update (weight loading, sleep/wake),
        # so a stale gamma cannot survive a reload.
        key = (weight._version, weight.dtype, zero_centered)
        cached = getattr(self, "_step5_fused_norm_cache", None)
        if cached is None or cached[0] != key:
            gamma = weight.detach().float()
            # `+1.0` already allocates; without it clone so the cached gamma never
            # aliases the parameter's storage.
            gamma = (gamma + 1.0) if zero_centered else gamma.clone()
            cached = (key, gamma.contiguous())
            self._step5_fused_norm_cache = cached
        return torch_npu.npu_rms_norm(x, cached[1], self.variance_epsilon)[0]
    return _ORIG_FORWARD(self, x, residual, output, fp16_out)


def apply_patch() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    Step5RMSNorm.forward = _fused_step5_rms_norm_forward
    _INSTALLED = True
    logger.info("[STEP5-RMSNORM] fused npu_rms_norm for Step5RMSNorm enabled=%s", _ENABLED)


apply_patch()
