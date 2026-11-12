#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#
"""Triton kernel for SwigluStepAndMul activation.

Math (identical to vllm's SwigluStepAndMul.forward_native):
    gate = x[..., :N],  up = x[..., N:]      # x is row-major [..., 2N]
    out  = silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)
    where silu(g) = g * sigmoid(g).

Order matters: silu BEFORE clamp on the gate half (SwigluStep), as opposed to
clamp-then-silu (SwigluOAI).

Launch pattern: 1D grid of size (num_vectorcore,), each program loops over
M / num_vectorcore rows. Keeping program count == core count minimizes host
launch overhead compared with a 2D BLOCK_M x BLOCK_N grid (which spawns
O(M * N / tile) programs on large shapes). Same pattern as swiglu_quant.py /
rope.py.
"""

import os

import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import (
    get_vectorcore_num,
    init_device_properties_triton,
)


@triton.jit
def _swiglustep_kernel(
    x_ptr,
    out_ptr,
    M,  # total rows (runtime value, not constexpr)
    group_list_ptr,  # per-group valid row counts (count mode); sum = total valid rows
    TOTAL_COLS: tl.constexpr,  # 2N
    HALF_COLS: tl.constexpr,  # N
    LIMIT: tl.constexpr,
    NUM_CORES: tl.constexpr,
    HAS_GROUP_LIST: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,  # group_list length
    BLOCK_E: tl.constexpr,  # next_power_of_2(NUM_EXPERTS)
    BLOCK_M: tl.constexpr,  # rows per loop iteration
):
    # Same valid-row semantics as npu_dequant_swiglu_quant's group_index:
    # only the first sum(group_list) rows hold real tokens; the tail is GMM
    # padding, so it is neither read nor written. The count-mode list is
    # summed on device -- no host sync.
    if HAS_GROUP_LIST:
        expert_offsets = tl.arange(0, BLOCK_E)
        counts = tl.load(
            group_list_ptr + expert_offsets,
            mask=expert_offsets < NUM_EXPERTS,
            other=0,
        ).to(tl.int64)
        valid_rows = tl.minimum(tl.sum(counts), M)
    else:
        valid_rows = M

    # even split of rows across cores; tail core handles the remainder
    block_size = (valid_rows - 1) // NUM_CORES + 1
    pid = tl.program_id(0)
    row_begin = pid * block_size
    if row_begin >= valid_rows:
        return
    row_end = tl.minimum((pid + 1) * block_size, valid_rows)

    cols = tl.arange(0, HALF_COLS)
    rows_off = tl.arange(0, BLOCK_M)

    # Process BLOCK_M rows per iteration. The per-row version was scalar-loop
    # bound (aiv_scalar 10-26% of kernel time) and left the vector pipe
    # under-utilised; batching rows amortises loop/address overhead and gives
    # the vectoriser more independent work. gate/up are loaded separately
    # instead of loading the full [2N] row and slicing it.
    for r0 in tl.range(row_begin, row_end, BLOCK_M):
        rows = r0 + rows_off
        mask_r = rows < row_end
        g_off = rows[:, None] * TOTAL_COLS + cols[None, :]
        gate = tl.load(x_ptr + g_off, mask=mask_r[:, None], other=0.0).to(tl.float32)
        up = tl.load(x_ptr + g_off + HALF_COLS, mask=mask_r[:, None], other=0.0).to(tl.float32)

        # silu(gate) then clamp upper bound only
        s = gate * tl.sigmoid(gate)
        s = tl.minimum(s, LIMIT)
        # up clamp both sides
        up = tl.minimum(up, LIMIT)
        up = tl.maximum(-LIMIT, up)
        out = s * up

        tl.store(
            out_ptr + rows[:, None] * HALF_COLS + cols[None, :],
            out.to(x_ptr.dtype.element_ty),
            mask=mask_r[:, None],
        )


def _pick_block_m(half_cols: int, elem_size: int) -> int:
    """Largest power-of-two row block that fits the UB budget.

    Per row the kernel materialises fp32 gate+up tiles plus a bf16 load and a
    bf16 store tile: N*(4+4+2+2) bytes, with compiler temporaries on top.
    Empirically ~88 KiB of this estimate compiles on 910B2C's 192 KiB UB
    (bm4 @N=1536, bm2 @N=3456, bm16 @N=384); N=2048 bm4 fails to compile
    (BiShengIR asks for 256 KiB), hence the conservative bound.
    """
    per_row = half_cols * (4 * 2 + elem_size * 2)
    block = max(1, (88 * 1024) // max(per_row, 1))
    return min(1 << (block.bit_length() - 1), 16)


def swiglustep_forward_triton(
    x: torch.Tensor, limit: float = 7.0, group_list: torch.Tensor | None = None
) -> torch.Tensor:
    """Fused SwigluStep: silu(gate).clamp(max=limit) * up.clamp(±limit).

    Args:
        x: row-major tensor of shape [..., 2N] (dtype: float16 / bfloat16).
        limit: clamp bound (scalar). Step-3.7 uses 7.0 for expert layers.
        group_list: optional per-group valid row counts (count mode, i.e.
            ``group_list_type == 1``). Only the first ``sum(group_list)`` rows
            are computed and the GMM padding tail is skipped (summed on
            device, no host sync); mirrors ``npu_dequant_swiglu_quant``'s
            ``group_index`` valid-row semantics.
    Returns:
        tensor of shape [..., N], same dtype as x. Rows at or beyond
        ``sum(group_list)`` are left uninitialized when group_list is given.
    """
    assert x.shape[-1] % 2 == 0, f"swiglustep: last dim must be 2N (even), got {x.shape[-1]}"
    if not x.is_contiguous():
        x = x.contiguous()

    orig_shape = x.shape
    x_2d = x.view(-1, orig_shape[-1])
    M, total_cols = x_2d.shape
    half_cols = total_cols // 2

    # NPU vector core requires UB load/store to be 32-byte aligned. The store
    # of `half_cols` (=N) elements per row is the tightest constraint, so
    # N * element_size must be a multiple of 32 (N % 16 == 0 for bf16/fp16).
    # Real MoE shapes (Step-3.7 N=1280) satisfy this; non-aligned tiny shapes
    # are rejected up front instead of crashing the AIC.
    align_elems = 32 // x.element_size()
    assert half_cols % align_elems == 0, (
        f"swiglustep: N (={half_cols}) must be a multiple of {align_elems} for 32-byte UB alignment on NPU vector core"
    )

    has_group_list = group_list is not None
    if has_group_list:
        assert group_list.ndim == 1 and group_list.numel() > 0, (
            f"swiglustep: group_list must be a non-empty 1D tensor, got shape {tuple(group_list.shape)}"
        )
        assert group_list.is_contiguous(), "swiglustep: group_list must be contiguous"
        num_experts = group_list.numel()
    else:
        # unused when HAS_GROUP_LIST is False; pass a valid pointer and 1
        group_list = x_2d
        num_experts = 1

    out_2d = torch.empty(M, half_cols, dtype=x.dtype, device=x.device)

    # idempotent: worker.py calls it once at serve time; standalone scripts need it
    init_device_properties_triton()
    num_vectorcore = get_vectorcore_num()

    # Rollback / A-B switch: 0 reverts to one row per iteration.
    block_m_env = int(os.environ.get("VLLM_STEP5_SWIGLU_BLOCK_M", "-1"))
    block_m = _pick_block_m(half_cols, x.element_size()) if block_m_env < 0 else max(1, block_m_env)

    _swiglustep_kernel[(num_vectorcore,)](
        x_2d,
        out_2d,
        M,
        group_list,
        TOTAL_COLS=total_cols,
        HALF_COLS=half_cols,
        LIMIT=limit,
        NUM_CORES=num_vectorcore,
        HAS_GROUP_LIST=has_group_list,
        NUM_EXPERTS=num_experts,
        BLOCK_E=triton.next_power_of_2(num_experts),
        BLOCK_M=block_m,
        multibuffer=True,
    )

    return out_2d.view(*orig_shape[:-1], half_cols)
