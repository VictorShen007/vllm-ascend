# SPDX-License-Identifier: Apache-2.0
"""fused_qknorm_rope -- Ascend release build (self-contained).

Independent publishable operator: RMSNorm + NeoX RoPE fused into one SIMD
Triton kernel for Ascend (910B, Triton-Ascend backend), with in-kernel V
passthrough. No dependency on inference/kernel.py or _npu_adapt.apply();
import and call ``fused_qknorm_rope`` directly.

Numerical contract: this is an Ascend-specific SIMD implementation (vector
tree reduction for RMSNorm). RoPE rotation angles are read from the
caller-provided cos/sin cache (per-layer rope_theta / rope_scaling are baked
into that cache by the caller). It is NOT bit-identical to the CUDA per-lane
FMA/XOR-tree reference; it matches it within RMSNorm/RoPE tolerance (see
check_precision.py).

Interface (same as the original):
    q, k, v = fused_qknorm_rope(qkv, q_weight, k_weight, cos, sin, positions,
                                head_dim=192, num_q_heads=16, num_kv_heads=1,
                                rotary_pairs=96, eps=1e-5, norm_weight_bias=1.0)
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl


HEAD_DIM: int = 192

_CAPTURE_BARRIER_EVENT_KEEPALIVE: list = []
EPS: float = 1e-5
NORM_WEIGHT_BIAS: float = 1.0


def _capture_event_barrier() -> None:
    """SG-STEP5（10-22 修复，从我们 60ms 树移植）：capture-only device barrier。

    positions cast / x_cat cat+copy 等 host 侧 prep 与 fused kernel 之间在
    ACLGraph 里没有依赖边（host synchronize 录不进图）；910B2C 同流任务可并发，
    回放时 kernel 会读到未写完的 positions。capture 期用 Event.record+wait
    把依赖录成图内 EVENT_RECORD/EVENT_WAIT；eager 期 no-op。

    11-17：event 必须保活到图销毁 —— 图内的 EVENT_RECORD/EVENT_WAIT 引用的是
    host Event 对象；用完即弃会让 event 被销毁/回收，回放时 wait 永远等不到。
    """
    if os.environ.get("VLLM_STEP5_CAPTURE_STAGE_EVENT", "1") != "1":
        return
    try:
        from vllm.forward_context import get_forward_context

        if not getattr(get_forward_context(), "capturing", False):
            return
    except Exception:
        return
    ev = torch.npu.Event()
    _CAPTURE_BARRIER_EVENT_KEEPALIVE.append(ev)  # 保活（见 docstring）
    ev.record()
    torch.npu.current_stream().wait_event(ev)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": bm})
        for bm in [4, 8, 16, 32]
    ],
    key=["tokens"],
)
@triton.jit(do_not_specialize=["tokens"])
def _split_qkv_norm_rope_192_kernel(
    qkv_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    q_weight_ptr,
    k_weight_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    tokens,
    stride_qkv_token,
    stride_q_out_token,
    stride_k_out_token,
    stride_v_out_token,
    stride_cos,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    ROTARY_PAIRS: tl.constexpr,
    EPS: tl.constexpr,
    NORM_WEIGHT_BIAS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """One program per BLOCK_M tokens, loops over all Q/K heads inside.

    Split into two separate loops (Q heads, then K heads) so that:
      - q_weight / k_weight are each loaded once, outside the loops
      - RoPE shared data (angle, cos, sin, idx) hoisted outside both loops
      - No runtime is_q check, no tl.where, no complementary store masks

    V passthrough (formerly _copy_v_192_kernel) rides along the K loop: V is
    the packed head right after K in qkv, so the same tile traversal copies it
    as raw BF16 -- saving one kernel launch per call.
    """
    pid_m = tl.program_id(0)

    offs_t = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    t_mask = offs_t < tokens

    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < HEAD_DIM
    pairs = tl.arange(0, BLOCK_R)
    pair_mask = pairs < ROTARY_PAIRS

    # RoPE angles come from the caller-provided cos/sin cache: the module
    # builds it per layer with the correct rope_theta / rope_scaling, so the
    # kernel must read it instead of recomputing frequencies from a
    # hardcoded theta (previously theta=1e4 was baked in, which corrupted
    # every layer configured with a different rope_theta, e.g. 1e7).
    position = tl.load(positions_ptr + offs_t, mask=t_mask, other=0)
    rope_row = position[:, None] * stride_cos + pairs[None, :]
    rope_mask = t_mask[:, None] & pair_mask[None, :]
    cos_value = tl.load(cos_ptr + rope_row, mask=rope_mask, other=0.0).to(tl.float32)
    sin_value = tl.load(sin_ptr + rope_row, mask=rope_mask, other=0.0).to(tl.float32)

    idx0 = tl.broadcast_to(pairs[None, :], (BLOCK_M, BLOCK_R))
    idx1 = idx0 + ROTARY_PAIRS

    q_weight = tl.load(q_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32) + NORM_WEIGHT_BIAS
    k_weight = tl.load(k_weight_ptr + dims, mask=dim_mask, other=0.0).to(tl.float32) + NORM_WEIGHT_BIAS

    non_rot_mask = (dims >= 2 * ROTARY_PAIRS) & dim_mask
    rot_store_mask = t_mask[:, None] & pair_mask[None, :]
    non_rot_store_mask = non_rot_mask[None, :] & t_mask[:, None]
    load_mask = t_mask[:, None] & dim_mask[None, :]

    for q_head in tl.range(NUM_Q_HEADS):
        head_base = offs_t[:, None] * stride_qkv_token + q_head * HEAD_DIM
        values = tl.load(
            qkv_ptr + head_base + dims[None, :],
            mask=t_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_squares = tl.sum(values * values, axis=1)
        inverse_rms = tl.rsqrt(sum_squares / HEAD_DIM + EPS)

        normalized = (values * inverse_rms[:, None] * q_weight[None, :]).to(tl.bfloat16)
        normalized_f32 = normalized.to(tl.float32)

        value0 = tl.extra.cann.extension.extract_slice(normalized_f32, [0, 0], [BLOCK_M, BLOCK_R], [1, 1])
        value1 = tl.extra.cann.extension.extract_slice(normalized_f32, [0, ROTARY_PAIRS], [BLOCK_M, BLOCK_R], [1, 1])
        rotated0 = (value0 * cos_value - value1 * sin_value).to(tl.bfloat16)
        rotated1 = tl.fma(value0, sin_value, value1 * cos_value).to(tl.bfloat16)

        q_base = offs_t[:, None] * stride_q_out_token + q_head * HEAD_DIM
        tl.store(q_out_ptr + q_base + idx0, rotated0, mask=rot_store_mask)
        tl.store(q_out_ptr + q_base + idx1, rotated1, mask=rot_store_mask)
        tl.store(q_out_ptr + q_base + dims[None, :], normalized, mask=non_rot_store_mask)

    for kv_head in tl.range(NUM_KV_HEADS):
        packed_head = NUM_Q_HEADS + kv_head
        head_base = offs_t[:, None] * stride_qkv_token + packed_head * HEAD_DIM
        values = tl.load(
            qkv_ptr + head_base + dims[None, :],
            mask=t_mask[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        sum_squares = tl.sum(values * values, axis=1)
        inverse_rms = tl.rsqrt(sum_squares / HEAD_DIM + EPS)

        normalized = (values * inverse_rms[:, None] * k_weight[None, :]).to(tl.bfloat16)
        normalized_f32 = normalized.to(tl.float32)

        value0 = tl.extra.cann.extension.extract_slice(normalized_f32, [0, 0], [BLOCK_M, BLOCK_R], [1, 1])
        value1 = tl.extra.cann.extension.extract_slice(normalized_f32, [0, ROTARY_PAIRS], [BLOCK_M, BLOCK_R], [1, 1])
        rotated0 = (value0 * cos_value - value1 * sin_value).to(tl.bfloat16)
        rotated1 = tl.fma(value0, sin_value, value1 * cos_value).to(tl.bfloat16)

        k_base = offs_t[:, None] * stride_k_out_token + kv_head * HEAD_DIM
        tl.store(k_out_ptr + k_base + idx0, rotated0, mask=rot_store_mask)
        tl.store(k_out_ptr + k_base + idx1, rotated1, mask=rot_store_mask)
        tl.store(k_out_ptr + k_base + dims[None, :], normalized, mask=non_rot_store_mask)

        # V passthrough: V must retain its original bits.
        v_head = packed_head + NUM_KV_HEADS
        v_in_base = offs_t[:, None] * stride_qkv_token + v_head * HEAD_DIM
        v_value = tl.load(qkv_ptr + v_in_base + dims[None, :], mask=load_mask)
        v_out_base = offs_t[:, None] * stride_v_out_token + kv_head * HEAD_DIM
        tl.store(v_out_ptr + v_out_base + dims[None, :], v_value, mask=load_mask)


def _fused_qknorm_rope_impl(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    eps: float = EPS,
    norm_weight_bias: float = NORM_WEIGHT_BIAS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if head_dim != HEAD_DIM:
        raise ValueError(f"head_dim must be {HEAD_DIM}, got {head_dim}")

    tokens = qkv.shape[0]
    q_out = torch.empty((tokens, num_q_heads * HEAD_DIM), device=qkv.device, dtype=qkv.dtype)
    k_out = torch.empty((tokens, num_kv_heads * HEAD_DIM), device=qkv.device, dtype=qkv.dtype)
    v_out = torch.empty((tokens, num_kv_heads * HEAD_DIM), device=qkv.device, dtype=qkv.dtype)
    if tokens == 0:
        return q_out, k_out, v_out

    grid = lambda meta: (triton.cdiv(tokens, meta["BLOCK_M"]),)
    _split_qkv_norm_rope_192_kernel[grid](
        qkv,
        q_out,
        k_out,
        v_out,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        tokens,
        qkv.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        v_out.stride(0),
        cos.stride(0),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        ROTARY_PAIRS=rotary_pairs,
        EPS=float(eps),
        NORM_WEIGHT_BIAS=float(norm_weight_bias),
        HEAD_DIM=HEAD_DIM,
        BLOCK_D=256,
        BLOCK_R=128,
    )
    return q_out, k_out, v_out


def _fused_qknorm_rope_fake(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    eps: float = EPS,
    norm_weight_bias: float = NORM_WEIGHT_BIAS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = qkv.shape[0]
    q = torch.empty(
        (tokens, num_q_heads * head_dim), device=qkv.device, dtype=qkv.dtype
    )
    k = torch.empty(
        (tokens, num_kv_heads * head_dim), device=qkv.device, dtype=qkv.dtype
    )
    v = torch.empty(
        (tokens, num_kv_heads * head_dim), device=qkv.device, dtype=qkv.dtype
    )
    return q, k, v


from vllm.utils.torch_utils import direct_register_custom_op

direct_register_custom_op(
    op_name="ascend_step5_fused_qknorm_rope",
    op_func=_fused_qknorm_rope_impl,
    mutates_args=[],
    fake_impl=_fused_qknorm_rope_fake,
)


def fused_qknorm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_kv_heads: int,
    rotary_pairs: int,
    eps: float = EPS,
    norm_weight_bias: float = NORM_WEIGHT_BIAS,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.ascend_step5_fused_qknorm_rope(
        qkv,
        q_weight,
        k_weight,
        cos,
        sin,
        positions,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_kv_heads=num_kv_heads,
        rotary_pairs=rotary_pairs,
        eps=eps,
        norm_weight_bias=norm_weight_bias,
    )


# ============================================================================
# Fused indexer norm+RoPE for Q/K/Z (DSA sparse indexer)
# ============================================================================

import triton.language.extra.cann.extension as extension


def _npu_vec_core_num() -> int:
    import triton.runtime.driver as driver
    properties = driver.active.utils.get_device_properties(
        torch.npu.current_device()
    )
    return properties["num_vectorcore"]


def _pick_head_chunk(num_heads: int, head_dim: int) -> int:
    budget_cols = 4096
    width = num_heads * head_dim
    if width <= budget_cols:
        return num_heads
    h = max(1, min(num_heads, budget_cols // head_dim))
    return h


@triton.jit
def _norm_rope_tile_npu_chunk(
    x_ptr,
    out_ptr,
    cos_t,
    sin_t,
    token_start,
    stride_x_token,
    stride_out_token,
    seg_base,
    head_off,
    w_hd,
    b_hd,
    w_real,
    w_imag,
    b_real,
    b_imag,
    eps,
    weight_bias,
    tokens,
    CH: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    SUBTRACT_MEAN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
) -> None:
    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim
    gr = tl.arange(0, ROWS_PER_PROGRAM * CH)
    tok = gr // CH
    head = gr % CH
    tok_abs = token_start + tok
    row_ok = tok_abs < tokens
    out_base = tok_abs * stride_out_token + head_off + head * head_dim

    x_bp = tl.make_block_ptr(
        base=x_ptr + seg_base,
        shape=(tokens, TOTAL_HEADS * head_dim),
        strides=(stride_x_token, 1),
        offsets=(token_start, head_off),
        block_shape=(ROWS_PER_PROGRAM, CH * head_dim),
        order=(1, 0),
    )
    values = tl.reshape(
        tl.load(x_bp, boundary_check=(0,), padding_option="zero").to(tl.float32),
        (ROWS_PER_PROGRAM * CH, head_dim),
    )

    cos = tl.reshape(
        tl.broadcast_to(cos_t[:, None, :], (ROWS_PER_PROGRAM, CH, BLOCK_R)),
        (ROWS_PER_PROGRAM * CH, BLOCK_R),
    )
    sin = tl.reshape(
        tl.broadcast_to(sin_t[:, None, :], (ROWS_PER_PROGRAM, CH, BLOCK_R)),
        (ROWS_PER_PROGRAM * CH, BLOCK_R),
    )

    sum_sq = tl.sum(values * values, axis=1)
    if SUBTRACT_MEAN:
        mean = tl.sum(values, axis=1) / head_dim
        variance = sum_sq / head_dim - mean * mean
    else:
        mean = tl.zeros((ROWS_PER_PROGRAM * CH,), dtype=tl.float32)
        variance = sum_sq / head_dim
    rstd = tl.rsqrt(variance + eps)
    result_tail = (values - mean[:, None]) * rstd[:, None] * (w_hd + weight_bias)
    if HAS_BIAS:
        result_tail = result_tail + b_hd

    if CH == 1:
        # SG-STEP5（10-22 修复）：clamp 行地址，即使后端丢掉 load mask 也不会
        # 形成越界地址；tl.where 把 masked lane 的读值确定性归零。
        tok_safe = tl.minimum(tok_abs, tl.maximum(tokens - 1, 0))
        xrow = tok_safe * stride_x_token + head_off + head * head_dim + seg_base
        row_ok2 = row_ok[:, None] & half_ok[None, :]
        real_raw = tl.load(
            x_ptr + xrow[:, None] + half[None, :],
            mask=row_ok2, other=0.0).to(tl.float32)
        real_raw = tl.where(row_ok2, real_raw, 0.0)
        imag_raw = tl.load(
            x_ptr + xrow[:, None] + rotary_dim + half[None, :],
            mask=row_ok2, other=0.0).to(tl.float32)
        imag_raw = tl.where(row_ok2, imag_raw, 0.0)
    else:
        real_raw = extension.extract_slice(values, [0, 0], [ROWS_PER_PROGRAM * CH, BLOCK_R], [1, 1])
        imag_raw = extension.extract_slice(values, [0, rotary_dim], [ROWS_PER_PROGRAM * CH, BLOCK_R], [1, 1])
    real = (real_raw - mean[:, None]) * rstd[:, None] * (w_real + weight_bias)
    imaginary = (imag_raw - mean[:, None]) * rstd[:, None] * (w_imag + weight_bias)
    if HAS_BIAS:
        real = real + b_real
        imaginary = imaginary + b_imag
    real = real.to(out_ptr.dtype.element_ty).to(tl.float32)
    imaginary = imaginary.to(out_ptr.dtype.element_ty).to(tl.float32)
    rotated_first = real * cos - imaginary * sin
    rotated_second = real * sin + imaginary * cos

    out_bp = tl.make_block_ptr(
        base=out_ptr,
        shape=(tokens, TOTAL_HEADS * head_dim),
        strides=(stride_out_token, 1),
        offsets=(token_start, head_off),
        block_shape=(ROWS_PER_PROGRAM, CH * head_dim),
        order=(1, 0),
    )
    tl.store(
        out_bp,
        tl.reshape(result_tail.to(out_ptr.dtype.element_ty), (ROWS_PER_PROGRAM, CH * head_dim)),
        boundary_check=(0,),
    )
    mask_half = row_ok[:, None] & half_ok[None, :]
    tl.store(
        out_ptr + out_base[:, None] + half[None, :],
        rotated_first.to(out_ptr.dtype.element_ty),
        mask=mask_half,
    )
    tl.store(
        out_ptr + out_base[:, None] + rotary_dim + half[None, :],
        rotated_second.to(out_ptr.dtype.element_ty),
        mask=mask_half,
    )


@triton.jit
def _norm_rope_tile_npu(
    x_ptr,
    out_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    token_idx,
    token_start,
    token_ok,
    stride_x_token,
    stride_out_token,
    stride_cos,
    seg_base,
    w_all,
    w_real,
    w_imag,
    b_all,
    b_real,
    b_imag,
    eps,
    weight_bias,
    tokens,
    num_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    SUBTRACT_MEAN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ROWS_PER_PROGRAM: tl.constexpr,
    H_CHUNK: tl.constexpr,
    N_FULL: tl.constexpr,
    REM_HEADS: tl.constexpr,
) -> None:
    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim
    w_hd = extension.extract_slice(tl.reshape(w_all, (1, BLOCK_D)), [0, 0], [1, head_dim], [1, 1])
    if HAS_BIAS:
        b_hd = extension.extract_slice(tl.reshape(b_all, (1, BLOCK_D)), [0, 0], [1, head_dim], [1, 1])
    else:
        b_hd = tl.zeros((1, head_dim), dtype=tl.float32)

    # SG-STEP5: clamp the address so masked-off lanes can never point past the
    # positions tensor even if the 910B2C backend drops the mask on this vector
    # load (known miscompile class); tl.where keeps the value deterministic.
    tok_ld = tl.minimum(token_idx, tl.maximum(tokens - 1, 0))
    position = tl.load(positions_ptr + tok_ld).to(tl.int32)
    position = tl.where(token_ok, position, 0)
    cos_t = tl.load(
        cos_ptr + position[:, None] * stride_cos + half[None, :],
        mask=token_ok[:, None] & half_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    extension.compile_hint(cos_t, "mayDiscretememaccess")
    sin_t = tl.load(
        sin_ptr + position[:, None] * stride_cos + half[None, :],
        mask=token_ok[:, None] & half_ok[None, :],
        other=0.0,
    ).to(tl.float32)
    extension.compile_hint(sin_t, "mayDiscretememaccess")

    for c in tl.static_range(N_FULL):
        _norm_rope_tile_npu_chunk(
            x_ptr, out_ptr, cos_t, sin_t, token_start,
            stride_x_token, stride_out_token, seg_base, c * H_CHUNK * head_dim,
            w_hd, b_hd, w_real, w_imag, b_real, b_imag, eps, weight_bias, tokens,
            CH=H_CHUNK, TOTAL_HEADS=num_heads, head_dim=head_dim, rotary_dim=rotary_dim,
            SUBTRACT_MEAN=SUBTRACT_MEAN, HAS_BIAS=HAS_BIAS,
            BLOCK_R=BLOCK_R, ROWS_PER_PROGRAM=ROWS_PER_PROGRAM,
        )
    if REM_HEADS > 0:
        _norm_rope_tile_npu_chunk(
            x_ptr, out_ptr, cos_t, sin_t, token_start,
            stride_x_token, stride_out_token, seg_base, N_FULL * H_CHUNK * head_dim,
            w_hd, b_hd, w_real, w_imag, b_real, b_imag, eps, weight_bias, tokens,
            CH=REM_HEADS, TOTAL_HEADS=num_heads, head_dim=head_dim, rotary_dim=rotary_dim,
            SUBTRACT_MEAN=SUBTRACT_MEAN, HAS_BIAS=HAS_BIAS,
            BLOCK_R=BLOCK_R, ROWS_PER_PROGRAM=ROWS_PER_PROGRAM,
        )


@triton.autotune(
    configs=[
        triton.Config({"ROWS_PER_PROGRAM_Q": q, "ROWS_PER_PROGRAM_KZ": kv})
        # SG-STEP5（10-22 修复，f8b 验证配方）：只保留一个 config。
        #  * ROWS_PER_PROGRAM_Q=4 的 (4,16)/(4,32) 会撑爆 UB，bishengir
        #    hivm-plan-memory 失败 → "Vector core execution timed out"/507034；
        #  * 其余 config 在 ACL-graph capture 内首次编译时，autotune 的
        #    do_bench / empty-cache 会同步 → 107027 全 rank 挂死（10-22 f8b 轮1）。
        #  只保留 1 个 config 时 autotuner 直接使用，跳过 _batch_bench。
        for q, kv in ((2, 16),)
    ],
    key=["M_q", "M_k", "head_dim", "rotary_dim"],
)
@triton.jit
def _indexer_qkz_norm_rope_kernel(
    x_q_ptr,
    x_k_ptr,
    x_z_ptr,
    out_q_ptr,
    out_k_ptr,
    out_z_ptr,
    q_weight_ptr,
    q_bias_ptr,
    k_weight_ptr,
    k_bias_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    M_q,
    M_k,
    stride_x_q,
    stride_x_k,
    stride_x_z,
    stride_out_q,
    stride_out_k,
    stride_cos,
    eps,
    weight_bias_q,
    weight_bias_k,
    num_q_heads: tl.constexpr,
    num_k_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    SUBTRACT_MEAN_Q: tl.constexpr,
    HAS_BIAS_Q: tl.constexpr,
    SUBTRACT_MEAN_K: tl.constexpr,
    HAS_BIAS_K: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    ROWS_PER_PROGRAM_Q: tl.constexpr,
    ROWS_PER_PROGRAM_KZ: tl.constexpr,
    H_CHUNK_Q: tl.constexpr,
    H_CHUNK_K: tl.constexpr,
    N_FULL_Q: tl.constexpr,
    REM_Q: tl.constexpr,
    N_FULL_K: tl.constexpr,
    REM_K: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)

    dims = tl.arange(0, BLOCK_D)
    dim_ok = dims < head_dim
    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim

    w_all_q = tl.load(q_weight_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
    w_real_q = tl.load(q_weight_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
    w_imag_q = tl.load(q_weight_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    if HAS_BIAS_Q:
        b_all_q = tl.load(q_bias_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
        b_real_q = tl.load(q_bias_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
        b_imag_q = tl.load(q_bias_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    else:
        b_all_q = tl.zeros((BLOCK_D,), dtype=tl.float32)
        b_real_q = tl.zeros((BLOCK_R,), dtype=tl.float32)
        b_imag_q = tl.zeros((BLOCK_R,), dtype=tl.float32)
    num_q_tokens = M_q // num_q_heads
    num_q_tiles = (num_q_tokens + ROWS_PER_PROGRAM_Q - 1) // ROWS_PER_PROGRAM_Q
    for t in range(pid, num_q_tiles, nprog):
        token_start = t * ROWS_PER_PROGRAM_Q
        token_idx = token_start + tl.arange(0, ROWS_PER_PROGRAM_Q)
        token_ok = token_idx < num_q_tokens
        _norm_rope_tile_npu(
            x_q_ptr, out_q_ptr, cos_ptr, sin_ptr, positions_ptr,
            token_idx, token_start, token_ok,
            stride_x_q, stride_out_q, stride_cos, 0,
            w_all_q, w_real_q, w_imag_q, b_all_q, b_real_q, b_imag_q, eps, weight_bias_q,
            num_q_tokens,
            num_heads=num_q_heads, head_dim=head_dim, rotary_dim=rotary_dim,
            SUBTRACT_MEAN=SUBTRACT_MEAN_Q, HAS_BIAS=HAS_BIAS_Q,
            BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, ROWS_PER_PROGRAM=ROWS_PER_PROGRAM_Q,
            H_CHUNK=H_CHUNK_Q, N_FULL=N_FULL_Q, REM_HEADS=REM_Q,
        )

    w_all_k = tl.load(k_weight_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
    w_real_k = tl.load(k_weight_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
    w_imag_k = tl.load(k_weight_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    if HAS_BIAS_K:
        b_all_k = tl.load(k_bias_ptr + dims, mask=dim_ok, other=0.0).to(tl.float32)
        b_real_k = tl.load(k_bias_ptr + half, mask=half_ok, other=0.0).to(tl.float32)
        b_imag_k = tl.load(k_bias_ptr + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32)
    else:
        b_all_k = tl.zeros((BLOCK_D,), dtype=tl.float32)
        b_real_k = tl.zeros((BLOCK_R,), dtype=tl.float32)
        b_imag_k = tl.zeros((BLOCK_R,), dtype=tl.float32)
    num_k_tokens = M_k // num_k_heads
    num_k_tiles = (num_k_tokens + ROWS_PER_PROGRAM_KZ - 1) // ROWS_PER_PROGRAM_KZ
    for t in range(pid, num_k_tiles, nprog):
        token_start = t * ROWS_PER_PROGRAM_KZ
        token_idx = token_start + tl.arange(0, ROWS_PER_PROGRAM_KZ)
        token_ok = token_idx < num_k_tokens
        _norm_rope_tile_npu(
            x_k_ptr, out_k_ptr, cos_ptr, sin_ptr, positions_ptr,
            token_idx, token_start, token_ok,
            stride_x_k, stride_out_k, stride_cos, 0,
            w_all_k, w_real_k, w_imag_k, b_all_k, b_real_k, b_imag_k, eps, weight_bias_k,
            num_k_tokens,
            num_heads=num_k_heads, head_dim=head_dim, rotary_dim=rotary_dim,
            SUBTRACT_MEAN=SUBTRACT_MEAN_K, HAS_BIAS=HAS_BIAS_K,
            BLOCK_D=BLOCK_D, BLOCK_R=BLOCK_R, ROWS_PER_PROGRAM=ROWS_PER_PROGRAM_KZ,
            H_CHUNK=H_CHUNK_K, N_FULL=N_FULL_K, REM_HEADS=REM_K,
        )
        z_bp = tl.make_block_ptr(
            base=x_z_ptr,
            shape=(num_k_tokens, num_k_heads * head_dim),
            strides=(stride_x_z, 1),
            offsets=(token_start, 0),
            block_shape=(ROWS_PER_PROGRAM_KZ, num_k_heads * head_dim),
            order=(1, 0),
        )
        z_vals = tl.load(z_bp, boundary_check=(0,), padding_option="zero")
        z_out_bp = tl.make_block_ptr(
            base=out_z_ptr,
            shape=(num_k_tokens, num_k_heads * head_dim),
            strides=(num_k_heads * head_dim, 1),
            offsets=(token_start, 0),
            block_shape=(ROWS_PER_PROGRAM_KZ, num_k_heads * head_dim),
            order=(1, 0),
        )
        tl.store(z_out_bp, z_vals.to(out_z_ptr.dtype.element_ty), boundary_check=(0,))


def _fused_indexer_qkz_norm_rope_impl(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    q_norm_bias: torch.Tensor | None = None,
    k_norm_bias: torch.Tensor | None = None,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
    k_norm_weight_bias: float = 0.0,
    subtract_mean_q: bool = False,
    subtract_mean_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # ``rotary_dim`` follows the module convention: the number of rotated
    # dims at the head of each indexer head (sparse_indexer_rope_dim, e.g.
    # 32). The kernel works in NeoX pairs: real = dims[:rotary_pairs],
    # imag = dims[rotary_pairs:2*rotary_pairs], and indexes the cos/sin cache
    # rows (width = rotary_pairs) by pair id. Passing the dim count through
    # unchanged made the kernel treat 32 dims as 32 pairs -- imag landed on
    # dims 32-63 and cache reads ran past the 16-wide row into the next
    # position's angles. Convert dims -> pairs here.
    rotary_pairs = rotary_dim // 2

    tokens = index_q.shape[0]
    if index_k.shape[0] != tokens or index_z.shape[0] != tokens:
        raise ValueError(
            f"index_q/k/z must have the same number of tokens, got "
            f"{index_q.shape[0]}, {index_k.shape[0]}, {index_z.shape[0]}"
        )
    if index_q.shape[1] != num_q_heads * head_dim:
        raise ValueError(
            f"index_q shape {tuple(index_q.shape)} does not match "
            f"num_q_heads={num_q_heads} * head_dim={head_dim}"
        )
    if index_k.shape[1] != num_k_heads * head_dim or index_z.shape[1] != num_k_heads * head_dim:
        raise ValueError(
            f"index_k and index_z must have shape ({tokens}, {num_k_heads * head_dim}), "
            f"got {tuple(index_k.shape)} and {tuple(index_z.shape)}"
        )
    # SG-STEP5（10-22 修复）：输出多留 16 行 guard，吸收 kernel 对尾 tile 的
    # 越界读写（910B2C 图回放下可能丢 mask）；调用方仍拿到 [tokens, width] 视图。
    _store_row_pad = 16
    out_q = torch.empty(
        (tokens + _store_row_pad, num_q_heads * head_dim),
        device=index_q.device,
        dtype=index_q.dtype,
    )
    out_k = torch.empty(
        (tokens + _store_row_pad, num_k_heads * head_dim),
        device=index_k.device,
        dtype=index_k.dtype,
    )
    out_z = torch.empty(
        (tokens + _store_row_pad, num_k_heads * head_dim),
        device=index_z.device,
        dtype=index_z.dtype,
    )

    m_q = tokens * num_q_heads
    m_k = tokens * num_k_heads

    grid = lambda meta: (
        min(
            max(
                (tokens + meta["ROWS_PER_PROGRAM_Q"] - 1) // meta["ROWS_PER_PROGRAM_Q"],
                (tokens + meta["ROWS_PER_PROGRAM_KZ"] - 1) // meta["ROWS_PER_PROGRAM_KZ"],
            ),
            _npu_vec_core_num(),
        ),
    )
    # SG-STEP5（10-22 修复）：host prep（positions cast）→ fused kernel 的
    # 图内依赖边；capture 期用 event barrier 录进图。
    _capture_event_barrier()
    _indexer_qkz_norm_rope_kernel[grid](
        index_q,
        index_k,
        index_z,
        out_q,
        out_k,
        out_z,
        q_norm_weight,
        q_norm_bias if q_norm_bias is not None else q_norm_weight,
        k_norm_weight,
        k_norm_bias if k_norm_bias is not None else k_norm_weight,
        cos,
        sin,
        positions,
        m_q,
        m_k,
        index_q.stride(0),
        index_k.stride(0),
        index_z.stride(0),
        out_q.stride(0),
        out_k.stride(0),
        cos.stride(0),
        eps,
        q_norm_weight_bias,
        k_norm_weight_bias,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        head_dim=head_dim,
        rotary_dim=rotary_pairs,
        SUBTRACT_MEAN_Q=subtract_mean_q,
        HAS_BIAS_Q=q_norm_bias is not None,
        SUBTRACT_MEAN_K=subtract_mean_k,
        HAS_BIAS_K=k_norm_bias is not None,
        BLOCK_D=triton.next_power_of_2(head_dim),
        BLOCK_R=triton.next_power_of_2(rotary_pairs),
        H_CHUNK_Q=(hc_q := _pick_head_chunk(num_q_heads, head_dim)),
        H_CHUNK_K=(hc_k := _pick_head_chunk(num_k_heads, head_dim)),
        N_FULL_Q=num_q_heads // hc_q,
        REM_Q=num_q_heads % hc_q,
        N_FULL_K=num_k_heads // hc_k,
        REM_K=num_k_heads % hc_k,
    )
    return out_q[:tokens], out_k[:tokens], out_z[:tokens]


def _fused_indexer_qkz_norm_rope_fake(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    q_norm_bias: torch.Tensor | None = None,
    k_norm_bias: torch.Tensor | None = None,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
    k_norm_weight_bias: float = 0.0,
    subtract_mean_q: bool = False,
    subtract_mean_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    tokens = index_q.shape[0]
    q = torch.empty((tokens, num_q_heads * head_dim), device=index_q.device, dtype=index_q.dtype)
    k = torch.empty((tokens, num_k_heads * head_dim), device=index_q.device, dtype=index_q.dtype)
    z = torch.empty((tokens, num_k_heads * head_dim), device=index_q.device, dtype=index_q.dtype)
    return q, k, z


direct_register_custom_op(
    op_name="ascend_step5_fused_indexer_norm_rope",
    op_func=_fused_indexer_qkz_norm_rope_impl,
    mutates_args=[],
    fake_impl=_fused_indexer_qkz_norm_rope_fake,
)


def fused_indexer_qkz_norm_rope(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    q_norm_bias: torch.Tensor | None = None,
    k_norm_bias: torch.Tensor | None = None,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
    k_norm_weight_bias: float = 0.0,
    subtract_mean_q: bool = False,
    subtract_mean_k: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.ascend_step5_fused_indexer_norm_rope(
        index_q,
        index_k,
        index_z,
        q_norm_weight,
        k_norm_weight,
        cos,
        sin,
        positions,
        q_norm_bias,
        k_norm_bias,
        head_dim=head_dim,
        num_q_heads=num_q_heads,
        num_k_heads=num_k_heads,
        rotary_dim=rotary_dim,
        eps=eps,
        q_norm_weight_bias=q_norm_weight_bias,
        k_norm_weight_bias=k_norm_weight_bias,
        subtract_mean_q=subtract_mean_q,
        subtract_mean_k=subtract_mean_k,
    )


# ====== [23_decode_opt_sync 实验4A 2026-11-17] indexer norm+rope 重写内核 ======
# 原 fused_indexer_qkz_norm_rope（make_block_ptr 形态）在 910B2C + triton3.2.2
# 设备级死锁（demo/poke-2 全形状 eager 复现）。本重写按「方案重写」纪律：
# 常规 tl.load/tl.store + 静态 constexpr 分块（与 77eaff2 向量化形态同风格，
# 规避 block_ptr lowering 误编译家族），语义与 else 参照链逐算子对齐
# （q: per-head RMSNorm(w+1)+neox partial rope；k: LayerNorm+rope；z: 直通）。
# poke-3 对拍：q/k max_abs_diff<=9.5e-07（fp32 尾数级）、z 逐位一致。
# 门 VLLM_STEP5_INDEXER_FUSED_RW 默认 0（opt-in，boot A/B 后定版）。
@triton.jit
def _indexer_qkz_rw_kernel(
    q_ptr, k_ptr, z_ptr, qo_ptr, ko_ptr, zo_ptr,
    qw_ptr, kw_ptr, kb_ptr, cos_ptr, sin_ptr, pos_ptr,
    stride_q, stride_k, stride_z, stride_qo, stride_ko, stride_zo,
    stride_cos, stride_sin,
    eps,
    H: tl.constexpr, D: tl.constexpr, RD: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    half: tl.constexpr = RD // 2
    d = tl.arange(0, D)
    d2 = tl.arange(0, half)
    if part == 0:
        for hh in tl.static_range(H):
            x = tl.load(q_ptr + row * stride_q + hh * D + d).to(tl.float32)
            var = tl.sum(x * x, axis=0) / D
            scale = tl.math.rsqrt(var + eps)
            w = tl.load(qw_ptr + d).to(tl.float32) + 1.0
            xn = x * scale * w
            pos = tl.load(pos_ptr + row)
            cosv = tl.load(cos_ptr + pos * stride_cos + d2)
            sinv = tl.load(sin_ptr + pos * stride_sin + d2)
            x1r = tl.load(q_ptr + row * stride_q + hh * D + d2).to(tl.float32)
            x2 = tl.load(q_ptr + row * stride_q + hh * D + d2 + half).to(tl.float32)
            w1 = tl.load(qw_ptr + d2).to(tl.float32) + 1.0
            w2 = tl.load(qw_ptr + d2 + half).to(tl.float32) + 1.0
            n1 = x1r * scale * w1
            n2 = x2 * scale * w2
            o1 = n1 * cosv - n2 * sinv
            o2 = n2 * cosv + n1 * sinv
            tl.store(qo_ptr + row * stride_qo + hh * D + d2,
                     o1.to(qo_ptr.dtype.element_ty))
            tl.store(qo_ptr + row * stride_qo + hh * D + d2 + half,
                     o2.to(qo_ptr.dtype.element_ty))
            tl.store(qo_ptr + row * stride_qo + hh * D + d,
                     xn.to(qo_ptr.dtype.element_ty), mask=d >= RD)
    elif part == 1:
        x = tl.load(k_ptr + row * stride_k + d).to(tl.float32)
        mean = tl.sum(x, axis=0) / D
        xc = x - mean
        var = tl.sum(xc * xc, axis=0) / D
        rstd = tl.math.rsqrt(var + eps)
        xn = xc * rstd
        w = tl.load(kw_ptr + d).to(tl.float32)
        b = tl.load(kb_ptr + d).to(tl.float32)
        xn = xn * w + b
        pos = tl.load(pos_ptr + row)
        cosv = tl.load(cos_ptr + pos * stride_cos + d2)
        sinv = tl.load(sin_ptr + pos * stride_sin + d2)
        x1r = tl.load(k_ptr + row * stride_k + d2).to(tl.float32)
        x2 = tl.load(k_ptr + row * stride_k + d2 + half).to(tl.float32)
        w1 = tl.load(kw_ptr + d2).to(tl.float32)
        b1 = tl.load(kb_ptr + d2).to(tl.float32)
        w2 = tl.load(kw_ptr + d2 + half).to(tl.float32)
        b2 = tl.load(kb_ptr + d2 + half).to(tl.float32)
        n1 = (x1r - mean) * rstd * w1 + b1
        n2 = (x2 - mean) * rstd * w2 + b2
        o1 = n1 * cosv - n2 * sinv
        o2 = n2 * cosv + n1 * sinv
        tl.store(ko_ptr + row * stride_ko + d2, o1.to(ko_ptr.dtype.element_ty))
        tl.store(ko_ptr + row * stride_ko + d2 + half, o2.to(ko_ptr.dtype.element_ty))
        tl.store(ko_ptr + row * stride_ko + d, xn.to(ko_ptr.dtype.element_ty),
                 mask=d >= RD)
    else:
        z = tl.load(z_ptr + row * stride_z + d)
        tl.store(zo_ptr + row * stride_zo + d, z)


def fused_indexer_qkz_rw(
    index_q, index_k, index_z, q_norm_weight, k_norm_weight, k_norm_bias,
    cos, sin, positions, num_q_heads, head_dim, rotary_dim, eps,
):
    """重写版入口：实参对齐模型侧（num_q_heads×head_dim 展开 q 行）。

    cos/sin 为 rotary_emb.cos_sin_cache.chunk(2,-1) 两半（[maxpos, RD/2]）。
    """
    nt = index_q.shape[0]
    qo = torch.empty_like(index_q)
    ko = torch.empty_like(index_k)
    zo = torch.empty_like(index_z)
    _indexer_qkz_rw_kernel[(nt, 3)](
        index_q, index_k, index_z, qo, ko, zo,
        q_norm_weight, k_norm_weight, k_norm_bias, cos, sin, positions,
        index_q.stride(0), index_k.stride(0), index_z.stride(0),
        qo.stride(0), ko.stride(0), zo.stride(0),
        cos.stride(0), sin.stride(0),
        eps,
        H=num_q_heads, D=head_dim, RD=rotary_dim, num_warps=4,
    )
    return qo, ko, zo
