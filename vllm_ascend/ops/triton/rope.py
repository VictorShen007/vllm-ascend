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
import torch
from vllm.triton_utils import tl, triton

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


@triton.jit
def _triton_rope(
    q_ptr,
    q_row_stride,
    k_ptr,
    k_row_stride,
    cos_ptr,
    cos_row_stride,
    sin_ptr,
    sin_row_stride,
    cos_sin_ptr,
    cos_sin_row_stride,
    pos_ptr,
    num_tokens,
    nblocks,
    n_qh: tl.constexpr,
    n_kh: tl.constexpr,
    hd: tl.constexpr,
    rope_dim: tl.constexpr,
    pad_rope_dim: tl.constexpr,
    BLOCK_SIZE_HEAD: tl.constexpr,
    BLOCK_SIZE_HEAD_K: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr,
    USE_COS_SIN: tl.constexpr,
):
    """
    This triton kernel applies rotary embedding on q and k.
    It supports rope_dim != head_dim scenario.
    It supports both neox style and non-neox style rope computation.
    q/k head dimensions are tiled with BLOCK_SIZE_HEAD to avoid UB overflow.

    BLOCK_ROWS rows are processed per loop iteration to hide the per-row
    load -> compute -> store latency (single-row iterations left the vector
    pipes at ~40% on the Step5 prefill shape).  K uses its own head tile
    (BLOCK_SIZE_HEAD_K) because MQA/DSA checkpoints have n_kh=1 and a 16-head
    tile would spend 15/16 of the vector lanes on masked-out work.

    Input tensor layout assumptions:

    q size: (num_tokens, num_q_heads, head_dim)
    q stride: (num_q_heads * head_dim, head_dim, 1)
    k size: (num_tokens, num_kv_heads, head_dim)
    k stride: (num_kv_heads * head_dim, head_dim, 1)
    cos/sin size: (num_tokens, rope_dim/2)
    cos/sin stride: (rope_dim/2, 1)

    Different compute pattern of IS_NEOX_STYLE:

    if IS_NEOX_STYLE:
        x1, x2 = torch.chunk(x, 2, dim=-1)
    else:
        x1 = x[..., ::2]
        x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x2 * cos + x1 * sin
    if IS_NEOX_STYLE:
        return torch.cat((o1, o2), dim=-1)
    else:
        return torch.stack((o1, o2), dim=-1).flatten(-2)
    """
    pid = tl.program_id(0).to(tl.int64)
    nprog = tl.num_programs(0)

    row_off = tl.arange(0, BLOCK_ROWS)
    lane = tl.arange(0, pad_rope_dim // 2)
    # cos_sin_cache rows are exactly rope_dim wide (cos | sin), NOT padded
    # to pad_rope_dim: read sin at rope-relative offsets. When rope_dim is
    # a power of two this is identical to arange(pad/2, pad).
    sin_lane = lane + (rope_dim // 2)
    lane_mask = lane < (rope_dim // 2)

    for row_block in tl.range(pid, nblocks, nprog):
        rows = row_block * BLOCK_ROWS + row_off
        row_mask = rows < num_tokens
        cos_mask = row_mask[:, None] & lane_mask[None, :]

        if USE_COS_SIN:
            pos_idx = tl.load(pos_ptr + rows, mask=row_mask, other=0).to(tl.int64)
            cos_start_ptr = cos_sin_ptr + pos_idx[:, None] * cos_sin_row_stride
            cos_row = tl.load(cos_start_ptr + lane[None, :], mask=cos_mask, other=0).to(tl.float32)
            sin_row = tl.load(cos_start_ptr + sin_lane[None, :], mask=cos_mask, other=0).to(tl.float32)
        else:
            cos_start_ptr = cos_ptr + rows[:, None] * cos_row_stride
            sin_start_ptr = sin_ptr + rows[:, None] * sin_row_stride
            cos_row = tl.load(cos_start_ptr + lane[None, :], mask=cos_mask, other=0).to(tl.float32)
            sin_row = tl.load(sin_start_ptr + lane[None, :], mask=cos_mask, other=0).to(tl.float32)

        # [BLOCK_ROWS, 1, pad/2]: broadcast over the head tile below.
        cos_row = cos_row[:, None, :]
        sin_row = sin_row[:, None, :]

        # ####################################################################
        # Tile over q heads in chunks of BLOCK_SIZE_HEAD
        # ####################################################################
        q_heads = tl.arange(0, BLOCK_SIZE_HEAD)
        if IS_NEOX_STYLE:
            for q_head_base in tl.range(0, n_qh, BLOCK_SIZE_HEAD):
                q_tile_start_ptr = (
                    q_ptr
                    + rows[:, None, None] * q_row_stride
                    + (q_head_base + q_heads)[None, :, None] * hd
                )
                q_mask = (
                    row_mask[:, None, None]
                    & ((q_head_base + q_heads)[None, :, None] < n_qh)
                    & lane_mask[None, None, :]
                )
                first_half = tl.load(q_tile_start_ptr + lane[None, None, :], mask=q_mask, other=0).to(
                    tl.float32
                )
                second_half = tl.load(
                    q_tile_start_ptr + lane[None, None, :] + (rope_dim // 2), mask=q_mask, other=0
                ).to(tl.float32)
                tl.store(
                    q_tile_start_ptr + lane[None, None, :],
                    first_half * cos_row - second_half * sin_row,
                    mask=q_mask,
                )
                tl.store(
                    q_tile_start_ptr + lane[None, None, :] + (rope_dim // 2),
                    second_half * cos_row + first_half * sin_row,
                    mask=q_mask,
                )
        else:
            pair_offsets = (2 * lane)[None, None, :, None] + tl.arange(0, 2)[None, None, None, :]
            for q_head_base in tl.range(0, n_qh, BLOCK_SIZE_HEAD):
                q_tile_start_ptr = (
                    q_ptr
                    + rows[:, None, None, None] * q_row_stride
                    + (q_head_base + q_heads)[None, :, None, None] * hd
                )
                q_mask = (
                    row_mask[:, None, None, None]
                    & ((q_head_base + q_heads)[None, :, None, None] < n_qh)
                    & lane_mask[None, None, :, None]
                )
                q_tile = tl.load(q_tile_start_ptr + pair_offsets, mask=q_mask, other=0).to(tl.float32)
                q_tile_1, q_tile_2 = tl.split(q_tile)
                q_tile_out = tl.join(
                    q_tile_1 * cos_row - q_tile_2 * sin_row,
                    q_tile_2 * cos_row + q_tile_1 * sin_row,
                )
                tl.store(q_tile_start_ptr + pair_offsets, q_tile_out, mask=q_mask)

        # ####################################################################
        # Tile over k heads in chunks of BLOCK_SIZE_HEAD_K
        # ####################################################################
        k_heads = tl.arange(0, BLOCK_SIZE_HEAD_K)
        if IS_NEOX_STYLE:
            for k_head_base in tl.range(0, n_kh, BLOCK_SIZE_HEAD_K):
                k_tile_start_ptr = (
                    k_ptr
                    + rows[:, None, None] * k_row_stride
                    + (k_head_base + k_heads)[None, :, None] * hd
                )
                k_mask = (
                    row_mask[:, None, None]
                    & ((k_head_base + k_heads)[None, :, None] < n_kh)
                    & lane_mask[None, None, :]
                )
                first_half = tl.load(k_tile_start_ptr + lane[None, None, :], mask=k_mask, other=0).to(
                    tl.float32
                )
                second_half = tl.load(
                    k_tile_start_ptr + lane[None, None, :] + (rope_dim // 2), mask=k_mask, other=0
                ).to(tl.float32)
                tl.store(
                    k_tile_start_ptr + lane[None, None, :],
                    first_half * cos_row - second_half * sin_row,
                    mask=k_mask,
                )
                tl.store(
                    k_tile_start_ptr + lane[None, None, :] + (rope_dim // 2),
                    second_half * cos_row + first_half * sin_row,
                    mask=k_mask,
                )
        else:
            pair_offsets = (2 * lane)[None, None, :, None] + tl.arange(0, 2)[None, None, None, :]
            for k_head_base in tl.range(0, n_kh, BLOCK_SIZE_HEAD_K):
                k_tile_start_ptr = (
                    k_ptr
                    + rows[:, None, None, None] * k_row_stride
                    + (k_head_base + k_heads)[None, :, None, None] * hd
                )
                k_mask = (
                    row_mask[:, None, None, None]
                    & ((k_head_base + k_heads)[None, :, None, None] < n_kh)
                    & lane_mask[None, None, :, None]
                )
                k_tile = tl.load(k_tile_start_ptr + pair_offsets, mask=k_mask, other=0).to(tl.float32)
                k_tile_1, k_tile_2 = tl.split(k_tile)
                k_tile_out = tl.join(
                    k_tile_1 * cos_row - k_tile_2 * sin_row,
                    k_tile_2 * cos_row + k_tile_1 * sin_row,
                )
                tl.store(k_tile_start_ptr + pair_offsets, k_tile_out, mask=k_mask)


@triton.jit
def _triton_rope_siso(
    qk_ptr,
    qk_row_stride,
    cos_ptr,
    cos_row_stride,
    sin_ptr,
    sin_row_stride,
    cos_sin_ptr,
    cos_sin_row_stride,
    pos_ptr,
    num_tokens,
    n_h: tl.constexpr,
    hd: tl.constexpr,
    rope_dim: tl.constexpr,
    pad_n_h: tl.constexpr,
    pad_rope_dim: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    IS_NEOX_STYLE: tl.constexpr,
    USE_COS_SIN: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    row_block_size = tl.num_programs(0)

    for row_idx in tl.range(pid, num_tokens, row_block_size):
        qk_start_ptr = qk_ptr + row_idx * qk_row_stride

        # ####################################################################
        # get the cos(mθ_{i...d/2}) and sin(mθ_{i...d/2}) for token position
        # m of this program instance
        # ####################################################################
        cos_offsets = tl.arange(0, pad_rope_dim // 2)
        # cos_sin_cache rows are exactly rope_dim wide (cos | sin), NOT padded
        # to pad_rope_dim: read sin at rope-relative offsets. When rope_dim is
        # a power of two this is identical to arange(pad/2, pad).
        sin_offsets = tl.arange(0, pad_rope_dim // 2) + (rope_dim // 2)
        cos_mask = cos_offsets < (rope_dim // 2)
        if USE_COS_SIN:
            pos_idx = tl.load(pos_ptr + row_idx).to(tl.int64)
            cos_start_ptr = cos_sin_ptr + pos_idx * cos_sin_row_stride
            cos_row = tl.load(cos_start_ptr + cos_offsets, mask=cos_mask, other=0).to(tl.float32)
            sin_row = tl.load(cos_start_ptr + sin_offsets, mask=cos_mask, other=0).to(tl.float32)
        else:
            cos_start_ptr = cos_ptr + row_idx * cos_row_stride
            sin_start_ptr = sin_ptr + row_idx * sin_row_stride
            cos_row = tl.load(cos_start_ptr + cos_offsets, mask=cos_mask, other=0).to(tl.float32)
            sin_row = tl.load(sin_start_ptr + cos_offsets, mask=cos_mask, other=0).to(tl.float32)

        # ####################################################################
        # Load the left and right half of q and k for the current
        # program instance (i.e. for the current token) separately
        # ####################################################################
        # left half of the head
        if IS_NEOX_STYLE:
            first_half_offsets = tl.arange(0, pad_n_h)[:, None] * hd + tl.arange(0, pad_rope_dim // 2)[None, :]
        else:
            first_half_offsets = tl.arange(0, pad_n_h)[:, None] * hd + (2 * tl.arange(0, pad_rope_dim // 2)[None, :])

        first_mask = (tl.arange(0, pad_n_h)[:, None] < n_h) & (
            tl.arange(0, pad_rope_dim // 2)[None, :] < (rope_dim // 2)
        )
        qk_tile_1 = tl.load(qk_start_ptr + first_half_offsets, mask=first_mask, other=0).to(sin_row.dtype)

        # right half of the head
        if IS_NEOX_STYLE:
            second_half_offsets = first_half_offsets + (rope_dim // 2)
        else:
            second_half_offsets = first_half_offsets + 1
        second_mask = first_mask
        qk_tile_2 = tl.load(qk_start_ptr + second_half_offsets, mask=second_mask, other=0).to(sin_row.dtype)

        # y = [x1, x2] * [cos, cos] + [-x2, x1] * [sin, sin]
        new_qk_tile_1 = qk_tile_1 * cos_row - qk_tile_2 * sin_row
        tl.store(qk_start_ptr + first_half_offsets, new_qk_tile_1, mask=first_mask)

        new_qk_tile_2 = qk_tile_2 * cos_row + qk_tile_1 * sin_row
        tl.store(qk_start_ptr + second_half_offsets, new_qk_tile_2, mask=second_mask)


def rope_forward_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor = None,
    sin: torch.Tensor = None,
    cos_sin_cache: torch.Tensor = None,
    positions: torch.Tensor = None,
    rope_dim: int = -1,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not q.is_contiguous():
        q = q.contiguous()
    if not k.is_contiguous():
        k = k.contiguous()

    num_tokens, n_q_head, head_dim = q.shape
    n_kv_head = k.shape[1]
    # TODO: use a more robust method to get BLOCK_SIZE_HEAD
    if is_neox_style:
        BLOCK_SIZE_HEAD = 64
    else:
        BLOCK_SIZE_HEAD = 32
    # Large head_dim RoPE can overflow UB with the default tile on A2/A3.
    # Keep the original tile for common head_dim models.
    large_head_dim_threshold, large_head_block_size = 192, 16
    if head_dim >= large_head_dim_threshold:
        BLOCK_SIZE_HEAD = min(BLOCK_SIZE_HEAD, large_head_block_size)
    # MQA/DSA checkpoints have n_kv_head == 1; a 16-head k tile would spend
    # 15/16 of the vector lanes on masked work.  Tile k independently.
    BLOCK_SIZE_HEAD_K = min(BLOCK_SIZE_HEAD, triton.next_power_of_2(max(1, n_kv_head)))
    # Multi-row tiles hide the per-row load/compute/store latency (measured
    # 0.50x on the Step5 16384x16x192 shape, bit-identical).  Enable only for
    # the NeoX large-head-dim shape validated on A2/A3: rows=8 overflows the
    # 192KB UB, and other shapes keep the single-row path.
    BLOCK_ROWS = 4 if (is_neox_style and head_dim >= large_head_dim_threshold) else 1
    nblocks = (num_tokens + BLOCK_ROWS - 1) // BLOCK_ROWS
    num_vectorcore = get_vectorcore_num()
    n_row = max(1, min(nblocks, num_vectorcore))

    if cos_sin_cache is not None and positions is not None:
        assert positions.shape[0] == num_tokens
        assert rope_dim <= head_dim
        pad_rope_dim = triton.next_power_of_2(rope_dim)
        _triton_rope[(n_row,)](
            q,
            q.stride(0),
            k,
            k.stride(0),
            None,
            None,
            None,
            None,
            cos_sin_cache,
            cos_sin_cache.stride(0),
            positions,
            num_tokens,
            nblocks,
            n_q_head,
            n_kv_head,
            head_dim,
            rope_dim,
            pad_rope_dim,
            BLOCK_SIZE_HEAD=BLOCK_SIZE_HEAD,
            BLOCK_SIZE_HEAD_K=BLOCK_SIZE_HEAD_K,
            BLOCK_ROWS=BLOCK_ROWS,
            IS_NEOX_STYLE=is_neox_style,
            USE_COS_SIN=True,
        )
    elif cos is not None and sin is not None:
        assert cos.shape[0] == num_tokens and sin.shape[0] == num_tokens
        cos = cos.view(num_tokens, -1)
        sin = sin.view(num_tokens, -1)
        if rope_dim == -1:
            # If rope_dim is not specified, we assume that input cos/sin is not
            # duplicated to rope_dim, which means rope_dim == cos.shape[-1] * 2
            rope_dim = cos.shape[-1] * 2
        assert rope_dim <= head_dim
        pad_rope_dim = triton.next_power_of_2(rope_dim)
        _triton_rope[(n_row,)](
            q,
            q.stride(0),
            k,
            k.stride(0),
            cos,
            cos.stride(0),
            sin,
            sin.stride(0),
            None,
            None,
            None,
            num_tokens,
            nblocks,
            n_q_head,
            n_kv_head,
            head_dim,
            rope_dim,
            pad_rope_dim,
            BLOCK_SIZE_HEAD=BLOCK_SIZE_HEAD,
            BLOCK_SIZE_HEAD_K=BLOCK_SIZE_HEAD_K,
            BLOCK_ROWS=BLOCK_ROWS,
            IS_NEOX_STYLE=is_neox_style,
            USE_COS_SIN=False,
        )
    else:
        raise ValueError(
            "Currently, rope_forward_triton supports passing:\n"
            "1. positions and original cos_sin_cache.\n"
            "2. cos and sin which are already selected by positions\n"
            "Please check whether you call rope_forward_triton correctly."
        )
    return q, k


def rope_forward_triton_siso(
    qk: torch.Tensor,
    cos: torch.Tensor = None,
    sin: torch.Tensor = None,
    cos_sin_cache: torch.Tensor = None,
    positions: torch.Tensor = None,
    rope_dim: int = -1,
    is_neox_style: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not qk.is_contiguous():
        qk = qk.contiguous()

    num_tokens, n_head, head_dim = qk.shape
    assert rope_dim <= head_dim
    pad_rope_dim = triton.next_power_of_2(rope_dim)
    pad_n_head = triton.next_power_of_2(n_head)
    BLOCK_SIZE = pad_n_head
    num_vectorcore = get_vectorcore_num()
    n_row = min(num_tokens, num_vectorcore)

    if cos_sin_cache is not None and positions is not None:
        assert positions.shape[0] == num_tokens
        _triton_rope_siso[(n_row,)](
            qk,
            qk.stride(0),
            None,
            None,
            None,
            None,
            cos_sin_cache,
            cos_sin_cache.stride(0),
            positions,
            num_tokens,
            n_head,
            head_dim,
            rope_dim,
            pad_n_head,
            pad_rope_dim,
            BLOCK_SIZE=BLOCK_SIZE,
            IS_NEOX_STYLE=is_neox_style,
            USE_COS_SIN=True,
        )
    elif cos is not None and sin is not None:
        assert cos.shape[0] == num_tokens and sin.shape[0] == num_tokens
        cos = cos.view(num_tokens, -1)
        sin = sin.view(num_tokens, -1)
        if rope_dim == -1:
            # If rope_dim is not specified, we assume that input cos/sin is not
            # duplicated to rope_dim, which means rope_dim == cos.shape[-1] * 2
            rope_dim = cos.shape[-1] * 2
        _triton_rope_siso[(n_row,)](
            qk,
            qk.stride(0),
            cos,
            cos.stride(0),
            sin,
            sin.stride(0),
            None,
            None,
            None,
            num_tokens,
            n_head,
            head_dim,
            rope_dim,
            pad_n_head,
            pad_rope_dim,
            BLOCK_SIZE=BLOCK_SIZE,
            IS_NEOX_STYLE=is_neox_style,
            USE_COS_SIN=False,
        )
    else:
        raise ValueError(
            "Currently, rope_forward_triton supports passing:\n"
            "1. positions and original cos_sin_cache.\n"
            "2. cos and sin which are already selected by positions\n"
            "Please check whether you call rope_forward_triton correctly."
        )
    return qk
