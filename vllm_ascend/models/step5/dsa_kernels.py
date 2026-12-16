"""Generated Step-4 minimal inference kernel.py; do not edit by hand.

Regenerate with ``python3 -m dsa_parity.build_step5_minimal_release``.
Numerical bodies come from the source manifest below.  Only merged-module
imports/metadata and the experimental Triton sliding-attention branch are
rewritten; sliding attention is the validated PyTorch SDPA implementation.
"""

from __future__ import annotations

# Source manifest (step5-minimal-inference-release-v1):
#   inference/dsa_kernels.py  sha256=7fa17fc7886bc20eaa9a2cb34c623b11ff152389442f43314199e3c8bcccd449
#   inference/dsa_meta.py  sha256=484ff7c6de71966cdc80d32ad58b091b49d730d3752f9b90b42f2e19d1df9e9f
#   inference/sparse_attn.py  sha256=22f733eb5fa0069dc11b688a2d3d3acd42125a4c379a660fef9454f783b49c2f
#   inference/dsa_attention.py  sha256=b3404cc32a8715b99bba14a0372e53e0ea5b35e582810536002dafa710494460
#   inference/fp8_gemm.py  sha256=808bad1273267b6587b582614e7745b80517d33f4a8cc79050fd2e93414ef943
#   inference/moe_kernels.py  sha256=c1c2c83d13758d9a16e6cec5795ecbd7a1081724f5d5098cda13ca8bf48a5f43
#   inference/qknorm_rope.py  sha256=f60bccb1bd62b0b6db268202ee526c501877bf66b5c6c9db5975dc6b9f5123ea



# ============================================================================
# merged source: inference/dsa_kernels.py
# ============================================================================
"""Triton kernels for Step-4's DeepSeek-style sparse attention (DSA).

Pure Triton on purpose: the reference implementations of this path depend either on
NVIDIA's CuTe-DSL package or on vLLM internals, neither of which can ship in an
open-source model release. Semantics here are pinned against the CuTe kernels at
Step-4 geometry; see ``dsa_parity/`` for the parity harness that enforces that.

Where this deviates from the CuTe kernels it is deliberate and noted at the point of
deviation. The one structural deviation: summaries are stored in a plain logical layout
rather than the CuTe cache's WGMMA XOR-swizzled byte order, because that swizzle exists
to feed Hopper WGMMA operands from shared memory and Triton chooses its own operand
layouts. Producer and consumer are both in this file, so the layout is ours to pick.
"""

import os

import torch
import triton
import triton.language as tl
from vllm_ascend.device.hardware_profile import (
    HardwareCapability,
    get_current_hardware_profile,
)
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num


# Step-4 compresses every 8 consecutive tokens into one summary vector. The CuTe kernels
# hard-specialize on this; we keep it a parameter but never exercise anything else.
REGION_BLOCK_SIZE = 8
PROXY_DIM = 256

# Split the per-chunk segment scan across the vector cores. The original grid is
# ``q_chunks`` (3 blocks on 910B at bs32 x 16384) and the kernel is 99% scalar,
# so the scan runs at ~1/16 of the machine. VLLM_STEP5_SEG_PARALLEL=0 restores
# the single-block-per-chunk path.
_SEG_PARALLEL = os.environ.get("VLLM_STEP5_SEG_PARALLEL", "1") != "0"

# 12-08: bound the Triton specializations of the indexer prep scan. `chunk_rows`
# is derived from the live request shape (`total_tokens`/`seq_k`), so the natural
# value changes almost every turn; every distinct value compiles/loads a new
# `_prepare_indexer_segments_scan` module (65 new variants in the 72-minute
# 12-07 tau^3 window, then `Failed to create the module object`, OPS 207001 /
# AddMemoryPool). Snapping to a power-of-two ladder keeps `chunk_rows` a multiple
# of the Q-tile stride (chunk boundaries stay tile-aligned, so the SEG_ALIGNED
# affine store is unaffected) while bounding the variant set. =0 restores the
# unbounded natural value.
_CHUNK_ROWS_BUCKET = os.environ.get("VLLM_STEP5_CHUNK_ROWS_BUCKET", "1") != "0"

# Optional one-line-per-variant trace for validating that the chunk-size ladder
# actually bounds the specialization set (default off).
_SCAN_TRACE = os.environ.get("VLLM_STEP5_SCAN_TRACE", "0") == "1"
_SCAN_TRACE_SEEN: set = set()


def _bucket_chunk_rows(chunk_rows: int, rows_per_tile: int) -> int:
    """Snap a request-derived chunk size up to the next power of two.

    ``rows_per_tile`` is a power of two and ``chunk_rows`` is a multiple of it,
    so the bucket stays tile-aligned and the masked tail scan keeps the same
    semantics; only the chunk partition (and therefore the compiled variant)
    changes.
    """
    if chunk_rows <= 0:
        return chunk_rows
    value = max(rows_per_tile, chunk_rows)
    bucket = 1 << (value - 1).bit_length()
    return max(bucket, rows_per_tile)


# S5-indexer（11-19 晚场，从我们 60ms 树移植）：decode/verify 的 batch 很小
# （groups×rows ≤ 128），64 行 Q tile 里绝大多数是 padding，而带 mask 的、
# 行索引数据相关的 store 在 910B 上会降级成逐元素标量 store —— 60ms 树实测
# 占该 kernel ~93% 的时间。改成「一行 Q tile + 完全仿射无 mask store」后
# `aiv_mte3` 从 0.94 掉下来（同形状 selector 上 6030us → 182us）。
# 默认 **开**（11-19 两轮验收：decode bs16 ITL p50 186→123/124ms、TPS 330→499/500，
# prefill 无回归、accept 持平、n=16 15–16/16）。=0 回退旧行为（带 mask 的 store +
# 64 行 tile），=2 只换 tile 保留 mask store（二分定位用）。
_INDEXER_SEG_MODE = os.environ.get("VLLM_STEP5_INDEXER_SEG_ALIGNED", "1")
_INDEXER_SEG_ALIGNED = _INDEXER_SEG_MODE in ("1", "2")
_INDEXER_SEG_STORE = _INDEXER_SEG_MODE == "1"

# 11-20：`_prepare_indexer_cache` 的 dead-tile 早退（见该 kernel 的 docstring）。
# 默认开：实测 195–212us → 62us/call，live 行逐位一致；=0 回退全量零填充。
_INDEXER_PREP_SKIP = os.environ.get("VLLM_STEP5_INDEXER_PREP_SKIP", "1") != "0"

# 11-20：`_indexer_logits_kernel` 的 dead-K-tile 早退（见 `_indexer_logits_seg_tile`）。
# logits 的列宽是 max_model_len 定下的 region 上界（128k/8 = 16384 = 128 个 K tile），
# 而 16K 上下文只有 16 个 tile 有效；原写法每个 program 对每个 segment 都 load
# 一块 64 KiB 的 `prepared_cache` 再做 [16,128]x[128,256] 的 dot，整块输出却恒为 0。
# 默认开：单卡 bs16 MTP3 verify（16 请求 x 4 行 / 16K）= 314.5 → 142.2us/call，
# 整个 `indexer_logits_paged` 530 → 358us/call，全列逐位一致；每 stage 6 个 DSA 层。
# =0 回退（无条件 load + dot）。
_INDEXER_LOGITS_SKIP = os.environ.get("VLLM_STEP5_INDEXER_LOGITS_SKIP", "1") != "0"

# 11-20：`topk_select_new` 的 re-ascend 段（把 top-k 结果按 region id 升序重排）
# 默认走**单 kernel** 融合实现（见 `_reascend_topk_kernel`）。原 torch 链在
# 910B 上是每 DSA 层 10 条 aclnn 任务（Cast→Greater→ZerosLike→ScatterElements→
# Cumsum→Gather→Sub→Full→ScatterElements→Contiguous），11-19 profile 实测
# ~1.5–2 ms/step。取值：1 = 融合（默认）、2 = 原 torch 链（对照/回退）、
# 0 = 完全不做 re-ascend（仅用于图模式定位，GBSA 要求 id 升序）。
_TOPK_REASCEND_MODE = os.environ.get("VLLM_STEP5_TOPK_REASCEND", "1")
# 融合 re-ascend 的 rank 段是 O(rows x k^2)：decode/verify 的 rows 是
# groups x (1+K) x 请求数（bs16 = 几十），prefill 的 rows = 一个 chunk 的 token
# 数（16K chunk = 16384，groups 再乘一次）。prefill 走 torch 链的原因不是它更快
# （单卡扫描 fused 在每个 rows 上都更快），而是 prefill 跑在 torch.compile 里、
# 这条链会被 Inductor 融合；换成不可融合的外挂 kernel 反而更慢 —— 实测 bs16
# prefill 15,113 -> 12,821 TPS（-15%）。因此按工作量设闸门，只接管 decode。
_REASCEND_MAX_WORK = 1 << 29


def shared_table_stride(block_table: torch.Tensor) -> int:
    """Row stride to pass for a block table, zero when the table is shared.

    A single-row table means "every request uses this mapping". Expressing that as a zero
    row stride rather than a branch inside the kernel keeps the two cases on one code path,
    and -- more importantly -- makes the shared case safe: the alternative, indexing a
    one-row table by a nonzero request id, reads past the tensor and returns plausible
    garbage instead of failing.
    """
    if block_table.ndim != 2:
        raise ValueError(
            f"block_table must be [num_reqs, pages], got {tuple(block_table.shape)}"
        )
    return 0 if block_table.shape[0] == 1 else block_table.stride(0)


@triton.jit
def _affine_normalize(
    raw,
    mean,
    rstd,
    weight_ptr,
    bias_ptr,
    offsets,
    mask,
    weight_bias,
    HAS_BIAS: tl.constexpr,
):
    """Apply ``(x - mean) * rstd * (w + weight_bias) [+ b]`` to one dim slice.

    A device function rather than a closure because Triton cannot compile nested
    ``def`` inside a kernel, and the normalization has to be applied to three different
    dim slices of the same head: the tail, and each half of the rotated span.
    """
    scale = tl.load(weight_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    result = (raw - mean) * rstd * (scale + weight_bias)
    if HAS_BIAS:
        result += tl.load(bias_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    return result


@triton.jit
def _indexer_norm_rope_kernel(
    x_ptr,
    out_ptr,
    weight_ptr,
    bias_ptr,
    cos_ptr,
    sin_ptr,
    positions_ptr,
    stride_x_token,
    stride_out_token,
    stride_cos,
    eps,
    weight_bias,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    SUBTRACT_MEAN: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """Normalize one head of one token, then rotate its leading ``2 * rotary_dim`` dims.

    ``SUBTRACT_MEAN`` selects LayerNorm over RMSNorm. The indexer needs both: q is
    RMSNorm with a zero-centered weight, k is LayerNorm with a weight and a bias. They
    differ by one reduction and are trivial to confuse, which would shift every key
    without changing any shape.

    The rotated span is written from a separate load rather than by patching the
    normalized vector in place, because Triton cannot index a value tensor by another
    tensor -- and overlapping stores from one program would depend on store ordering the
    compiler does not promise.
    """
    token = tl.program_id(0)
    head = tl.program_id(1)
    base = token * stride_x_token + head * head_dim
    out_base = token * stride_out_token + head * head_dim

    dims = tl.arange(0, BLOCK_D)
    dim_ok = dims < head_dim
    values = tl.load(x_ptr + base + dims, mask=dim_ok, other=0.0).to(tl.float32)

    sum_sq = tl.sum(values * values)
    if SUBTRACT_MEAN:
        # Match the deployed LayerNorm reduction and fast-rsqrt path.  Computing
        # ``mean((x - mean) ** 2)`` is algebraically equivalent, but changes the
        # FP32 reduction/rounding before every sparse-indexer key.
        mean = tl.sum(values) / head_dim
        variance = sum_sq / head_dim - mean * mean
    else:
        mean = 0.0
        variance = sum_sq / head_dim
    rstd = tl.rsqrt(variance + eps)

    # Dims past the rotated span keep the plain normalized value.
    tl.store(
        out_ptr + out_base + dims,
        _affine_normalize(
            values,
            mean,
            rstd,
            weight_ptr,
            bias_ptr,
            dims,
            dim_ok,
            weight_bias,
            HAS_BIAS=HAS_BIAS,
        ).to(out_ptr.dtype.element_ty),
        mask=dim_ok & (dims >= 2 * rotary_dim),
    )

    half = tl.arange(0, BLOCK_R)
    half_ok = half < rotary_dim
    position = tl.load(positions_ptr + token).to(tl.int32)
    cos = tl.load(cos_ptr + position * stride_cos + half, mask=half_ok, other=0.0).to(tl.float32)
    sin = tl.load(sin_ptr + position * stride_cos + half, mask=half_ok, other=0.0).to(tl.float32)

    real = _affine_normalize(
        tl.load(x_ptr + base + half, mask=half_ok, other=0.0).to(tl.float32),
        mean,
        rstd,
        weight_ptr,
        bias_ptr,
        half,
        half_ok,
        weight_bias,
        HAS_BIAS=HAS_BIAS,
    ).to(out_ptr.dtype.element_ty).to(tl.float32)
    imaginary = _affine_normalize(
        tl.load(x_ptr + base + rotary_dim + half, mask=half_ok, other=0.0).to(tl.float32),
        mean,
        rstd,
        weight_ptr,
        bias_ptr,
        rotary_dim + half,
        half_ok,
        weight_bias,
        HAS_BIAS=HAS_BIAS,
    ).to(out_ptr.dtype.element_ty).to(tl.float32)
    tl.store(
        out_ptr + out_base + half,
        (real * cos - imaginary * sin).to(out_ptr.dtype.element_ty),
        mask=half_ok,
    )
    tl.store(
        out_ptr + out_base + rotary_dim + half,
        (real * sin + imaginary * cos).to(out_ptr.dtype.element_ty),
        mask=half_ok,
    )


def _norm_rope(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    num_heads: int,
    head_dim: int,
    rotary_dim: int,
    eps: float,
    weight_bias: float,
    subtract_mean: bool,
) -> torch.Tensor:
    out = torch.empty_like(x)
    _indexer_norm_rope_kernel[(x.shape[0], num_heads)](
        x,
        out,
        weight,
        bias if bias is not None else weight,
        cos,
        sin,
        positions,
        x.stride(0),
        out.stride(0),
        cos.stride(0),
        eps,
        weight_bias,
        head_dim=head_dim,
        rotary_dim=rotary_dim,
        SUBTRACT_MEAN=subtract_mean,
        HAS_BIAS=bias is not None,
        BLOCK_D=triton.next_power_of_2(head_dim),
        BLOCK_R=triton.next_power_of_2(rotary_dim),
    )
    return out


def indexer_norm_rope(
    index_q: torch.Tensor,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    q_norm_weight: torch.Tensor,
    k_norm_weight: torch.Tensor,
    k_norm_bias: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    positions: torch.Tensor,
    *,
    head_dim: int,
    num_q_heads: int,
    num_k_heads: int,
    rotary_dim: int,
    eps: float = 1e-6,
    q_norm_weight_bias: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Prepare the indexer's q/k/z from their fused projection.

    Args:
        index_q: ``[tokens, num_q_heads * head_dim]``.
        index_k: ``[tokens, num_k_heads * head_dim]``.
        index_z: ``[tokens, num_k_heads * head_dim]`` -- returned untouched.
        cos, sin: ``[seq, rotary_dim]``, half the width of the rotated span.
        q_norm_weight_bias: ``1.0`` for a zero-centered RMSNorm weight (``x * (1 + w)``),
            ``0.0`` otherwise. This follows the checkpoint's norm class, so it must be
            threaded through from config rather than hardcoded.
    """
    return (
        _norm_rope(
            index_q,
            q_norm_weight,
            None,
            cos,
            sin,
            positions,
            num_heads=num_q_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=eps,
            weight_bias=q_norm_weight_bias,
            subtract_mean=False,
        ),
        _norm_rope(
            index_k,
            k_norm_weight,
            k_norm_bias,
            cos,
            sin,
            positions,
            num_heads=num_k_heads,
            head_dim=head_dim,
            rotary_dim=rotary_dim,
            eps=eps,
            weight_bias=0.0,
            subtract_mean=True,
        ),
        index_z.contiguous(),
    )


@triton.jit
def _csa_compress_regions_kernel(
    index_k_ptr,
    index_z_ptr,
    token_start_ptr,
    token_count_ptr,
    summary_ptr,
    mean_ptr,
    stride_token,
    stride_head,
    stride_summary_region,
    stride_summary_head,
    num_heads: tl.constexpr,
    proxy_dim: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
    WRITE_FP32: tl.constexpr,
    STORE_BF16: tl.constexpr,
) -> None:
    """One program per (region, head): compress a region's tokens into one vector.

    The weight is a softmax over the token axis of ``index_z`` taken **per dimension**,
    so this is an element-wise weighted mean, not a convex combination of whole key
    vectors:

        s_d = sum_t exp(z_td - m) * k_td / sum_t exp(z_td - m)

    ``m`` is a scalar over both axes. It cancels algebraically and only exists to keep
    ``exp`` in range -- but it is the *same* scalar the CuTe kernel uses, which is why
    the two agree in the last places rather than merely within tolerance.
    """
    region = tl.program_id(0)
    head = tl.program_id(1)

    start = tl.load(token_start_ptr + region).to(tl.int64)
    count = tl.load(token_count_ptr + region).to(tl.int64)

    tokens = tl.arange(0, BLOCK_T)
    dims = tl.arange(0, BLOCK_D)
    token_ok = tokens < count
    dim_ok = dims < proxy_dim
    mask = token_ok[:, None] & dim_ok[None, :]

    offsets = (
        (start + tokens.to(tl.int64))[:, None] * stride_token
        + head * stride_head
        + dims[None, :]
    )
    logits = tl.load(index_z_ptr + offsets, mask=mask, other=float("-inf")).to(tl.float32)
    values = tl.load(index_k_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    shift = tl.max(tl.where(mask, logits, float("-inf")))
    weights = tl.where(mask, tl.exp(logits - shift), 0.0)
    denominator = tl.sum(weights, axis=0)
    numerator = tl.sum(weights * values, axis=0)
    summary = tl.where(
        denominator > 0.0, numerator / tl.maximum(denominator, 1e-20), 0.0
    )

    out = region * stride_summary_region + head * stride_summary_head + dims
    if WRITE_FP32:
        tl.store(summary_ptr + out, summary, mask=dim_ok)
    if STORE_BF16:
        # 910B has no float -> fp8 lowering; the cache holds the bf16 stage.
        tl.store(mean_ptr + out, summary.to(tl.bfloat16), mask=dim_ok)
    else:
        # Round through bfloat16 on the way to e4m3, matching the CuTe kernel. Going
        # straight from fp32 is observably different: bf16 keeps 8 mantissa bits and e4m3
        # keeps 3, so a value sitting on an e4m3 midpoint can round the other way once bf16
        # has already moved it. The parity gate compares bytes, so this is not cosmetic.
        tl.store(mean_ptr + out, summary.to(tl.bfloat16).to(tl.float8e4nv), mask=dim_ok)


def csa_region_layout(
    seq_lens: torch.Tensor, *, regions_per_seq: int, region_size: int = REGION_BLOCK_SIZE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Token span of every region, for sequences packed back to back.

    ``regions_per_seq`` is the stride of the region id space, not the number of regions a
    sequence actually fills -- a sequence's regions have to land at a fixed offset so the
    summary store can be indexed without a second lookup. Regions past a sequence's end
    get a count of zero and are skipped rather than written, which keeps a stale summary
    from a previous request out of the selection.
    """
    device = seq_lens.device
    lengths = seq_lens.to(torch.int64)
    token_starts = torch.cumsum(lengths, dim=0) - lengths

    regions = torch.arange(regions_per_seq, device=device, dtype=torch.int64)
    offset = regions.view(1, -1) * region_size
    count = (lengths.view(-1, 1) - offset).clamp(0, region_size)
    start = token_starts.view(-1, 1) + offset
    return start.reshape(-1).to(torch.int32), count.reshape(-1).to(torch.int32)


def csa_compress_regions(
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    token_start: torch.Tensor,
    token_count: torch.Tensor,
    *,
    region_size: int = REGION_BLOCK_SIZE,
    write_fp32: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Compress packed tokens into per-region summaries.

    Args:
        index_k: ``[tokens, heads, proxy_dim]`` proxy keys.
        index_z: ``[tokens, heads, proxy_dim]`` per-dimension softmax logits.
        token_start: ``[regions]`` int32, first token of each region.
        token_count: ``[regions]`` int32, tokens present in each region; 0 = skip.
        write_fp32: also produce the fp32 copy. Every vLLM consumer only reads the
            storage tensor (the second return); the fp32 one exists for parity attribution,
            and skipping it saves a full-size zeros allocation per call.

    Returns:
        ``(summary_fp32, mean)``, both ``[regions, heads, proxy_dim]``. ``mean`` is the
        storage tensor selection and sparse attention actually consume -- its dtype is
        ``float8_e4m3fn`` on fp8-capable devices and ``bfloat16`` on 910B (which lacks
        float->fp8). The fp32 copy exists only because it is the only place the unrounded
        value is observable, which is what lets a parity failure be attributed to the
        reduction rather than the rounding. ``summary_fp32`` is ``None`` when
        ``write_fp32=False``.
    """
    if index_k.shape != index_z.shape:
        raise ValueError(
            f"index_k and index_z must match, got {tuple(index_k.shape)} and "
            f"{tuple(index_z.shape)}"
        )
    if index_k.ndim != 3:
        raise ValueError(f"index_k must be [tokens, heads, proxy_dim], got {tuple(index_k.shape)}")
    if index_k.stride(2) != 1:
        raise ValueError("index_k must be contiguous in the proxy dimension")

    regions = int(token_start.numel())
    _, heads, proxy_dim = index_k.shape
    mean_dtype = torch.bfloat16 if not get_current_hardware_profile().supports(HardwareCapability.STEP5_FP8_MEAN) else torch.float8_e4m3fn
    mean = torch.zeros((regions, heads, proxy_dim), device=index_k.device, dtype=mean_dtype)
    if write_fp32:
        summary = torch.zeros((regions, heads, proxy_dim), device=index_k.device, dtype=torch.float32)
    else:
        # The fp32 store is compiled out; aliasing the mean (storage) tensor keeps the
        # pointer argument valid and the strides correct for the live store. ``mean``
        # is fp8 on fp8-capable devices, bf16 on 910B -- dtype-neutral here.
        summary = mean

    _csa_compress_regions_kernel[(regions, heads)](
        index_k,
        index_z,
        token_start,
        token_count,
        summary,
        mean,
        index_k.stride(0),
        index_k.stride(1),
        mean.stride(0),
        mean.stride(1),
        num_heads=heads,
        proxy_dim=proxy_dim,
        BLOCK_T=triton.next_power_of_2(region_size),
        BLOCK_D=triton.next_power_of_2(proxy_dim),
        WRITE_FP32=write_fp32,
        STORE_BF16=mean_dtype is torch.bfloat16,
    )
    return (None if not write_fp32 else summary), mean


@triton.jit
def _append_regions_kernel(
    pending_k_ptr,
    pending_z_ptr,
    chunk_k_ptr,
    chunk_z_ptr,
    meta_ptr,
    summary_ptr,
    meta_stride,
    stride_pending_row,
    stride_pending_tok,
    stride_chunk_tok,
    stride_summary_row,
    stride_summary_region,
    REGION_SIZE: tl.constexpr,
    PROXY_DIM_C: tl.constexpr,
    STORE_BF16: tl.constexpr,
) -> None:
    """Batched prefill append: compress each request's newly completed regions.

    One program per (request, region index within this append). The region's
    tokens live in two places -- the first few in the request's pending tail
    buffer, the rest in the packed prefill chunk -- and both are read directly,
    so no per-request ``cat``/gather staging tensor is materialized. The
    softmax-weighted-mean body is byte-identical to
    ``_csa_compress_regions_kernel``; the store stage follows the same dtype
    split -- bf16 on 910B (``STORE_BF16``, no float->fp8 lowering), or the
    upstream fp32 -> bf16 -> e4m3 double rounding on fp8-capable devices --
    so the summary cache dtype is identical to that kernel's ``mean``.

    ``meta`` is an ``[R, >= 7]`` int32 device tensor, per request:
    ``[row, r0, delta, plen, ts, n_regions, q_len]`` where ``r0`` is the first
    newly completed region, ``delta`` the misalignment of the concat stream
    (0 in the steady state), ``plen`` the effective pending-tail length,
    ``ts`` the request's first token offset inside the chunk.
    """
    req = tl.program_id(0)
    j = tl.program_id(1)

    row = tl.load(meta_ptr + req * meta_stride + 0).to(tl.int64)
    n_regions = tl.load(meta_ptr + req * meta_stride + 5).to(tl.int64)
    if j >= n_regions:
        return
    r0 = tl.load(meta_ptr + req * meta_stride + 1).to(tl.int64)
    delta = tl.load(meta_ptr + req * meta_stride + 2).to(tl.int64)
    plen = tl.load(meta_ptr + req * meta_stride + 3).to(tl.int64)
    ts = tl.load(meta_ptr + req * meta_stride + 4).to(tl.int64)

    toks = tl.arange(0, REGION_SIZE)
    dims = tl.arange(0, PROXY_DIM_C)
    # Position within the virtual concat stream (pending tail ++ chunk).
    v = delta + j * REGION_SIZE + toks.to(tl.int64)
    from_pending = v < plen
    v_src = tl.where(from_pending, v, v - plen)
    off_pending = row * stride_pending_row + v_src * stride_pending_tok
    off_chunk = (ts + v_src) * stride_chunk_tok

    mask = from_pending[:, None] & (dims < PROXY_DIM_C)[None, :]
    zp = tl.load(pending_z_ptr + off_pending[:, None] + dims[None, :], mask=mask, other=0.0)
    kp = tl.load(pending_k_ptr + off_pending[:, None] + dims[None, :], mask=mask, other=0.0)
    mask_c = (~from_pending)[:, None] & (dims < PROXY_DIM_C)[None, :]
    zc = tl.load(chunk_z_ptr + off_chunk[:, None] + dims[None, :], mask=mask_c, other=0.0)
    kc = tl.load(chunk_k_ptr + off_chunk[:, None] + dims[None, :], mask=mask_c, other=0.0)

    logits = tl.where(from_pending[:, None], zp, zc).to(tl.float32)
    values = tl.where(from_pending[:, None], kp, kc).to(tl.float32)

    shift = tl.max(logits)
    weights = tl.exp(logits - shift)
    denominator = tl.sum(weights, axis=0)
    numerator = tl.sum(weights * values, axis=0)
    summary = tl.where(
        denominator > 0.0, numerator / tl.maximum(denominator, 1e-20), 0.0
    )

    out = (
        row * stride_summary_row
        + (r0 + j) * stride_summary_region
        + dims
    )
    if STORE_BF16:
        # 910B has no float -> fp8 lowering; the cache holds the bf16 stage.
        tl.store(
            summary_ptr + out,
            summary.to(tl.bfloat16),
            mask=dims < PROXY_DIM_C,
        )
    else:
        # Upstream fp32 -> bf16 -> e4m3 double rounding, matching the CuTe kernel.
        tl.store(
            summary_ptr + out,
            summary.to(tl.bfloat16).to(tl.float8e4nv),
            mask=dims < PROXY_DIM_C,
        )


@triton.jit
def _write_pending_tail_kernel(
    pending_k_ptr,
    pending_z_ptr,
    chunk_k_ptr,
    chunk_z_ptr,
    meta_ptr,
    meta_stride,
    stride_pending_row,
    stride_pending_tok,
    stride_chunk_tok,
    REGION_SIZE: tl.constexpr,
    PROXY_DIM_C: tl.constexpr,
) -> None:
    """Store each request's new ragged tail into the pending buffer.

    The tail is the last ``(plen + q_len) % REGION_SIZE`` tokens of the concat
    stream. Slots past the tail are written with clamped garbage -- they are
    never read, because every read of the pending buffer is bounded by
    ``pending_len``.
    """
    req = tl.program_id(0)

    row = tl.load(meta_ptr + req * meta_stride + 0).to(tl.int64)
    plen = tl.load(meta_ptr + req * meta_stride + 3).to(tl.int64)
    q_len = tl.load(meta_ptr + req * meta_stride + 6).to(tl.int64)
    ts = tl.load(meta_ptr + req * meta_stride + 4).to(tl.int64)
    total = plen + q_len
    tail = total % REGION_SIZE

    toks = tl.arange(0, REGION_SIZE)
    dims = tl.arange(0, PROXY_DIM_C)
    v = total - tail + toks.to(tl.int64)
    # Clamp keeps the masked-out lanes' addresses in bounds.
    v = tl.maximum(tl.minimum(v, total - 1), 0)
    from_pending = v < plen
    v_src = tl.where(from_pending, v, v - plen)
    off_pending = row * stride_pending_row + v_src * stride_pending_tok
    off_chunk = (ts + v_src) * stride_chunk_tok

    mask = (toks < REGION_SIZE)[:, None] & (dims < PROXY_DIM_C)[None, :]
    mask_p = mask & from_pending[:, None]
    mask_c = mask & (~from_pending)[:, None]
    kp = tl.load(pending_k_ptr + off_pending[:, None] + dims[None, :], mask=mask_p, other=0.0)
    z_p = tl.load(pending_z_ptr + off_pending[:, None] + dims[None, :], mask=mask_p, other=0.0)
    kc = tl.load(chunk_k_ptr + off_chunk[:, None] + dims[None, :], mask=mask_c, other=0.0)
    zc = tl.load(chunk_z_ptr + off_chunk[:, None] + dims[None, :], mask=mask_c, other=0.0)

    dst = row * stride_pending_row + toks.to(tl.int64) * stride_pending_tok
    tl.store(pending_k_ptr + dst[:, None] + dims[None, :], tl.where(from_pending[:, None], kp, kc), mask=mask)
    tl.store(pending_z_ptr + dst[:, None] + dims[None, :], tl.where(from_pending[:, None], z_p, zc), mask=mask)


def append_regions(
    pending_key: torch.Tensor,
    pending_z: torch.Tensor,
    chunk_k: torch.Tensor,
    chunk_z: torch.Tensor,
    meta: torch.Tensor,
    summary: torch.Tensor,
    *,
    region_size: int = REGION_BLOCK_SIZE,
    max_new_regions: int,
) -> None:
    """Compress and store all requests' newly completed regions in one launch.

    See ``_append_regions_kernel`` for the ``meta`` layout. ``max_new_regions``
    is a host-side upper bound on column 5 of ``meta``; extra programs exit
    after reading their count. The tail write is a second launch over the same
    metadata (``write_pending_tail``); splitting them keeps each kernel's block
    shape trivial.
    """
    rows = int(meta.shape[0])
    proxy_dim = int(pending_key.shape[-1])
    _append_regions_kernel[(rows, max_new_regions)](
        pending_key,
        pending_z,
        chunk_k,
        chunk_z,
        meta,
        summary,
        meta.stride(0),
        pending_key.stride(0),
        pending_key.stride(1),
        chunk_k.stride(0),
        summary.stride(0),
        summary.stride(1),
        REGION_SIZE=region_size,
        PROXY_DIM_C=proxy_dim,
        STORE_BF16=summary.dtype is torch.bfloat16,
    )


def write_pending_tail(
    pending_key: torch.Tensor,
    pending_z: torch.Tensor,
    chunk_k: torch.Tensor,
    chunk_z: torch.Tensor,
    meta: torch.Tensor,
    *,
    region_size: int = REGION_BLOCK_SIZE,
) -> None:
    """Refresh every request's pending tail from the concat stream (one launch)."""
    rows = int(meta.shape[0])
    proxy_dim = int(pending_key.shape[-1])
    _write_pending_tail_kernel[(rows,)](
        pending_key,
        pending_z,
        chunk_k,
        chunk_z,
        meta,
        meta.stride(0),
        pending_key.stride(0),
        pending_key.stride(1),
        chunk_k.stride(0),
        REGION_SIZE=region_size,
        PROXY_DIM_C=proxy_dim,
    )


def quantize_activations_e4m3(tensor: torch.Tensor) -> torch.Tensor:
    """Torch device-side conversion preserves the deployed e4m3 rounding."""
    return tensor.to(torch.float8_e4m3fn)


@triton.jit
def _prepare_indexer_cache_tile(
    cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
    req, rows, seq_k, padded_rows, block_table_cols,
    stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
    SUMMARIES_PER_PAGE: tl.constexpr, PROXY_DIM: tl.constexpr,
    HAS_CACHE: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """One ``BLOCK_R``-row gather/widen tile (shared by both skip modes)."""
    dims = tl.arange(0, BLOCK_D)
    page_cols = rows // SUMMARIES_PER_PAGE
    pages = tl.load(
        block_table_ptr + req.to(tl.int64) * stride_table_row
        + page_cols.to(tl.int64) * stride_table_col,
        mask=(rows < seq_k) & (page_cols < block_table_cols), other=-1,
    ).to(tl.int64)
    live = (rows < seq_k) & (page_cols < block_table_cols) & (pages >= 0) & HAS_CACHE
    safe_pages = tl.where(live, pages, 0)
    values = tl.load(
        cache_ptr + safe_pages[:, None] * stride_page
        + (rows % SUMMARIES_PER_PAGE)[:, None] * stride_region
        + dims[None, :] * stride_dim,
        mask=live[:, None] & (dims[None, :] < PROXY_DIM), other=0.0,
    ).to(tl.bfloat16)
    tl.store(
        prepared_ptr + (req.to(tl.int64) * padded_rows + rows[:, None]) * BLOCK_D
        + dims[None, :],
        values, mask=rows[:, None] < padded_rows,
    )
    tl.store(valid_ptr + req.to(tl.int64) * padded_rows + rows,
             live.to(tl.int32), mask=rows < padded_rows)


@triton.jit
def _prepare_indexer_cache_tile_paged(
    cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
    req, start, seq_k, padded_rows, block_table_cols,
    stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
    SUMMARIES_PER_PAGE: tl.constexpr, PROXY_DIM: tl.constexpr,
    HAS_CACHE: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
    I64: tl.constexpr,
):
    """``_prepare_indexer_cache_tile`` with one page per static iteration.

    11-28：一个 ``BLOCK_R`` 行 tile 只碰 ``BLOCK_R // SPP`` 个页，每页的
    ``SPP*BLOCK_D`` 个元素在 cache 里连续（stride_region == PROXY_DIM ==
    BLOCK_D 时整页连续）。旧写法把页号摊到 BLOCK_R 行上，按 (row, dim) 共
    BLOCK_R*BLOCK_D 条 lane 逐条算 int64 地址并做一次 ``rows % SPP``；in-graph
    实测 aiv_scalar_ratio=0.64、176us/次。这里页号只出现在 static 循环的标量
    里，页内 [SPP, BLOCK_D] 是纯仿射块，向量核按整页发 load/store；写回与
    valid 语义和旧路径逐位相同（dead 行仍写 0）。

    ``I64``：host 侧按元素偏移上界选 int32/int64；两个缓冲的最大偏移都在
    2^31 内时用 int32，省 UB 与标量运算，否则退回 int64。
    """
    NPAGE: tl.constexpr = BLOCK_R // SUMMARIES_PER_PAGE
    col_base = start // SUMMARIES_PER_PAGE
    req_off_valid = req.to(tl.int64) * padded_rows
    reg = tl.arange(0, SUMMARIES_PER_PAGE)
    dims = tl.arange(0, BLOCK_D)
    dim_mask = dims < PROXY_DIM
    for p in tl.static_range(NPAGE):
        raw_col = col_base + p
        col_ok = raw_col < block_table_cols
        col = tl.maximum(tl.minimum(raw_col, block_table_cols - 1), 0)
        page = tl.load(
            block_table_ptr + req.to(tl.int64) * stride_table_row
            + col.to(tl.int64) * stride_table_col,
        )
        page_ok = col_ok & (page >= 0) & HAS_CACHE
        if I64:
            base = tl.where(page_ok, page, 0).to(tl.int64) * stride_page
            off_region = reg.to(tl.int64) * stride_region
            off_dim = dims.to(tl.int64) * stride_dim
        else:
            base = tl.where(page_ok, page, 0).to(tl.int32) * stride_page
            off_region = reg.to(tl.int32) * stride_region
            off_dim = dims.to(tl.int32) * stride_dim
        row_ok = page_ok & (reg >= 0)
        values = tl.load(
            cache_ptr + base + off_region[:, None] + off_dim[None, :],
            mask=row_ok[:, None] & dim_mask[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        rows = start + p * SUMMARIES_PER_PAGE + reg
        tl.store(
            prepared_ptr
            + (req_off_valid + rows[:, None]) * BLOCK_D
            + dims[None, :],
            values,
            mask=rows[:, None] < padded_rows,
        )
        tl.store(
            valid_ptr + req_off_valid + rows,
            (row_ok & (rows < seq_k)).to(tl.int32),
            mask=rows < padded_rows,
        )


@triton.jit
def _prepare_indexer_cache(
    cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
    seq_k, padded_rows, block_table_cols,
    stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
    SUMMARIES_PER_PAGE: tl.constexpr, PROXY_DIM: tl.constexpr,
    HAS_CACHE: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_D: tl.constexpr,
    SKIP_DEAD: tl.constexpr, TILES: tl.constexpr = 1, PROBE_MODE: tl.constexpr = 1,
    PAGED: tl.constexpr = 0, I64: tl.constexpr = 1,
    seq_lens_ptr=None, BOUND_SKIP: tl.constexpr = 0, PAGE_TOKENS: tl.constexpr = 0,
):
    """Gather logical pages and widen once, before the persistent CV kernel.

    ``SKIP_DEAD``（11-20，S5 后续）：``padded_rows`` 是 **max_model_len** 定下的
    region 上界（128k/8 = 16384），而一次 decode 只有 ``context_len/8`` 个 region
    有效（16K 上下文 = 2048，即 87.5% 的 tile 是 dead）。dead tile 上唯一的工作是
    一次 bf16 零写，但 grid 有 1024 个 program、910B 每个 program 的固定开销
    ~50us —— 整 kernel 实测 195–212us。改成先做一次页表探测，整 tile 全 dead 时
    只补 ``key_valid = 0`` 就退出：实测 195 → 62us。

    11-26（图模式下的 program 数优化）：in-graph 该 kernel 仍占 174us/次 × 6 层
    × 4 stage = 4.0ms/ITL。in-graph 的成本几乎全是 **program 调度**（4096 个
    program，87.5% 只做探测就退出），与真实搬运量无关。两处改动：
      1. ``TILES``：一个 program 串行处理 TILES 个 tile，grid 按比例缩小
         （4096 → 1024），探测总量不变，但 program 数 / 波次降到 1/4。
      2. 探测从 ``BLOCK_R/SPP`` 次**串行标量 load**（互相依赖的 any_live 链）
         改成**一次向量 load + 一次 lane 内 reduce**，单 program 延迟从
         ~8 次 GM 往返降到 1 次。
    两种改法都**逐位一致**（microbench 对拍 live 行 + key_valid 全等）。

    dead 行的 ``prepared_cache`` 此时是未初始化内存，但消费端 ``_indexer_logits_kernel``
    用 ``key_ok``（= ``key_valid != 0``）在 store 时 ``tl.where`` 选 0，不参与任何
    可见输出；``topk_select_new`` 只读 ``lengths`` 之前的列。

    ``BOUND_SKIP``（11-30，默认开）：上面的探测早退是 **eager** 口径（195→62us）；
    in-graph 里每个 program 仍要把 16 个 tile 逐个探测 + 清 valid，eager
    microbench 显示全 dead 也要 26–27us/次（16K 上下文整 kernel 52us，6 层 ×
    4 stage ⇒ 0.96ms/步/段）。这里把 **device 侧** 的可见 region 上界
    ``ceil(seq_len/PAGE_TOKENS)*SPP`` 读进来（每步刷新、图内回放），program 的
    tile 循环退化成 runtime trip count：整段都在上界之外的 program 一次迭代都不
    执行；被跳过的尾段用**一次连续向量 store** 清 ``key_valid``（与旧逐 tile 清零
    写出的内容相同）。上界内的 tile 仍走原来的页表探测/写回，语义不变。
    约束（host 侧保证）：``TILES*BLOCK_R`` 是 2 的幂。
    """
    req = tl.program_id(1)
    prog_start = tl.program_id(0) * TILES * BLOCK_R
    if BOUND_SKIP:
        seq_len = tl.load(seq_lens_ptr + req.to(tl.int64)).to(tl.int32)
        bound = tl.minimum(
            seq_k,
            ((seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS) * SUMMARIES_PER_PAGE,
        )
        rem = bound - prog_start
        n_tiles = tl.minimum(
            TILES, tl.where(rem > 0, (rem + BLOCK_R - 1) // BLOCK_R, 0)
        )
    else:
        n_tiles = TILES
    if SKIP_DEAD:
        # ``PROBE_MODE``：dead-tile 早退的探测形态（见 kernel docstring）。
        #   1 = 每 tile 一次向量 load（默认；in-graph 实测 prep 174→130us）
        #   2 = 一个 program 的 TILES 个 tile 一次 load（4096→512 program；
        #       实测 156us，更差：live body 在 program 内串行 8 份）
        #   0 = 每 tile 的串行标量链（原始写法）
        live_any = tl.zeros((TILES,), tl.int32)
        if PROBE_MODE == 2:
            ncol: tl.constexpr = BLOCK_R // SUMMARIES_PER_PAGE
            span = tl.arange(0, TILES * ncol)
            first_col = (tl.program_id(0) * TILES * BLOCK_R) // SUMMARIES_PER_PAGE
            # block_table 的列数可能小于 padded_rows/PP；越界列夹回最后一列
            # （最坏只是把 tile 当 live、走完整 body，结果仍正确）。
            col = tl.maximum(tl.minimum(first_col + span, block_table_cols - 1), 0)
            page = tl.load(
                block_table_ptr + req.to(tl.int64) * stride_table_row
                + col.to(tl.int64) * stride_table_col,
            )
            live_any = tl.max(
                tl.reshape((page >= 0).to(tl.int32), (TILES, ncol)), axis=1
            )
        for ti in range(0, n_tiles):
            start = prog_start + ti * BLOCK_R
            rows = start + tl.arange(0, BLOCK_R)
            col_base = start // SUMMARIES_PER_PAGE
            if PROBE_MODE == 2:
                any_live = tl.sum(
                    tl.where(tl.arange(0, TILES) == ti, live_any, 0)
                )
            elif PROBE_MODE == 1:
                offs = tl.arange(0, BLOCK_R // SUMMARIES_PER_PAGE)
                col = tl.maximum(tl.minimum(col_base + offs, block_table_cols - 1), 0)
                page = tl.load(
                    block_table_ptr + req.to(tl.int64) * stride_table_row
                    + col.to(tl.int64) * stride_table_col,
                )
                any_live = tl.max((page >= 0).to(tl.int32))
            else:
                any_live = 0
                for off in tl.static_range(BLOCK_R // SUMMARIES_PER_PAGE):
                    col = tl.maximum(tl.minimum(col_base + off, block_table_cols - 1), 0)
                    page = tl.load(
                        block_table_ptr + req.to(tl.int64) * stride_table_row
                        + col.to(tl.int64) * stride_table_col,
                    )
                    any_live = any_live | (page >= 0).to(tl.int32)
            if (any_live > 0) & (start < seq_k) & HAS_CACHE:
                if PAGED:
                    _prepare_indexer_cache_tile_paged(
                        cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
                        req, start, seq_k, padded_rows, block_table_cols,
                        stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
                        SUMMARIES_PER_PAGE=SUMMARIES_PER_PAGE, PROXY_DIM=PROXY_DIM,
                        HAS_CACHE=HAS_CACHE, BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
                        I64=I64,
                    )
                else:
                    _prepare_indexer_cache_tile(
                        cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
                        req, rows, seq_k, padded_rows, block_table_cols,
                        stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
                        SUMMARIES_PER_PAGE=SUMMARIES_PER_PAGE, PROXY_DIM=PROXY_DIM,
                        HAS_CACHE=HAS_CACHE, BLOCK_D=BLOCK_D,
                    )
            else:
                tl.store(valid_ptr + req.to(tl.int64) * padded_rows + rows,
                         tl.zeros((BLOCK_R,), tl.int32), mask=rows < padded_rows)
        if BOUND_SKIP:
            # 被 bound 跳过的尾段，一次连续向量 store 清零（等价于旧逐 tile
            # 的 dead 分支；只覆盖本 program 的 [n_tiles*BLOCK_R, TILES*BLOCK_R)，
            # 最后一个 program 越界部分由 mask 截掉）。
            tail = tl.arange(0, TILES * BLOCK_R)
            tail_rows = prog_start + n_tiles * BLOCK_R + tail
            end = tl.minimum(padded_rows, prog_start + TILES * BLOCK_R)
            tl.store(
                valid_ptr + req.to(tl.int64) * padded_rows + tail_rows,
                tl.zeros((TILES * BLOCK_R,), tl.int32),
                mask=tail_rows < end,
            )
    else:
        for ti in range(0, n_tiles):
            start = prog_start + ti * BLOCK_R
            rows = start + tl.arange(0, BLOCK_R)
            if PAGED:
                _prepare_indexer_cache_tile_paged(
                    cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
                    req, start, seq_k, padded_rows, block_table_cols,
                    stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
                    SUMMARIES_PER_PAGE=SUMMARIES_PER_PAGE, PROXY_DIM=PROXY_DIM,
                    HAS_CACHE=HAS_CACHE, BLOCK_R=BLOCK_R, BLOCK_D=BLOCK_D,
                    I64=I64,
                )
            else:
                _prepare_indexer_cache_tile(
                    cache_ptr, block_table_ptr, prepared_ptr, valid_ptr,
                    req, rows, seq_k, padded_rows, block_table_cols,
                    stride_page, stride_region, stride_dim, stride_table_row, stride_table_col,
                    SUMMARIES_PER_PAGE=SUMMARIES_PER_PAGE, PROXY_DIM=PROXY_DIM,
                    HAS_CACHE=HAS_CACHE, BLOCK_D=BLOCK_D,
                )


@triton.jit
def _prepare_indexer_segments(
    token_req_ptr, segments_ptr, counts_ptr, total_tokens, stride_req,
    GROUPS: tl.constexpr, CHUNK_ROWS: tl.constexpr,
    SEGMENT_STRIDE: tl.constexpr, BLOCK_SCAN: tl.constexpr,
    A2: tl.constexpr,
):
    """Compact request-run boundaries independently within each Q chunk."""
    chunk = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_SCAN)
    segment_base = chunk * SEGMENT_STRIDE
    end = tl.minimum((chunk + 1) * CHUNK_ROWS, total_tokens * GROUPS)
    count = 0
    for offset in range(0, CHUNK_ROWS + 1, BLOCK_SCAN):
        local_rows = offset + lanes
        rows = chunk * CHUNK_ROWS + local_rows
        live = (local_rows < CHUNK_ROWS) & (rows < total_tokens * GROUPS)
        if A2:
            # 910B: masked gather loads miscompile to MLIR/linalg failure
            # (T=1 decode shapes). Unmasked load with in-bounds indices +
            # tl.where; op-for-op from backup1028, which served TP4xPP4 decode
            # on this exact stack.
            owner_idx = (rows % total_tokens).to(tl.int64)
            owners_raw = tl.load(token_req_ptr + owner_idx * stride_req)
            owners = tl.where(live, owners_raw, -1)
            prev_idx = (tl.maximum(rows - 1, 0) % total_tokens).to(tl.int64)
            previous_raw = tl.load(token_req_ptr + prev_idx * stride_req)
            previous = tl.where(live & (local_rows > 0), previous_raw, -1)
        else:
            # 950 (upstream): masked gather loads, verbatim.
            owners = tl.load(
                token_req_ptr + (rows % total_tokens).to(tl.int64) * stride_req,
                mask=live, other=-1,
            )
            previous = tl.load(
                token_req_ptr + ((rows - 1) % total_tokens).to(tl.int64) * stride_req,
                mask=live & (local_rows > 0), other=-1,
            )
        starts = live & ((local_rows == 0) | (owners != previous))
        boundaries = starts | (rows == end)
        ranks = tl.cumsum(boundaries.to(tl.int32)) + count
        tl.store(segments_ptr + segment_base + ranks - 1, rows, mask=boundaries)
        count += tl.sum(starts.to(tl.int32), 0)
    tl.store(counts_ptr + chunk, count)


def _is_910b() -> bool:
    """ws-line 910B predicate (fp8 query unsupported), semantics同 exp_dev _is_910b."""
    return not get_current_hardware_profile().supports(HardwareCapability.STEP5_FP8_QUERY)


_IDX_V2 = os.environ.get("VLLM_STEP5_IDX_V2") == "1"



@triton.jit
def _indexer_logits_kernel_v2(
    index_q_ptr, mean_cache_ptr, weights_ptr, out_ptr, key_valid_ptr, token_req_ptr,
    segments_ptr, counts_ptr, total_tokens, seq_k, padded_rows,
    stride_req, stride_out_row, stride_out_col,
    OUT_GROUP_GAP: tl.constexpr, SEGMENT_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """IDX-V2 (VLLM_STEP5_IDX_V2): weighted-ReLU head reduction vectorized.

    Identical to :func:`_indexer_logits_kernel` except the per-head
    ``extract_slice`` static loop (BLOCK_H x {2 slices + scalar FMA}; H=16 on
    step5 -> 88% aiv-scalar-pipe occupancy, trace 20261103-0246) is replaced
    by one broadcast multiply + ``tl.sum`` over the head axis. fp32 head
    accumulation order changes (sequential -> tree); downstream consumers are
    top-k selectors, validated by the standalone reference tests plus
    real-machine acceptance-rate band checks.

    22_dev_step5（2026-11-12）exp_dev 已跑通版本移植。
    """
    rows = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    key_lanes = tl.arange(0, BLOCK_K)
    score_lanes = tl.arange(0, BLOCK_M // BLOCK_H)
    num_k_blocks = tl.cdiv(seq_k, BLOCK_K)
    chunk = tl.program_id(0) // num_k_blocks
    keys = (tl.program_id(0) % num_k_blocks) * BLOCK_K + key_lanes
    count = tl.load(counts_ptr + chunk)
    segment_base = chunk * SEGMENT_STRIDE

    for segment in range(0, count):
        q_start = tl.load(segments_ptr + segment_base + segment)
        q_end = tl.load(segments_ptr + segment_base + segment + 1)
        req = tl.load(token_req_ptr + (q_start % total_tokens).to(tl.int64) * stride_req)
        cache_rows = req.to(tl.int64) * padded_rows + keys
        k_tile = tl.load(
            mean_cache_ptr + cache_rows[:, None] * BLOCK_D + dims[None, :],
        )
        k_transposed = tl.trans(k_tile)

        for q_local_start in range(0, q_end - q_start, BLOCK_M // BLOCK_H):
            q_group_start = q_start + q_local_start
            score_ids = q_group_start + score_lanes
            flat_rows = q_group_start.to(tl.int64) * BLOCK_H + rows
            q = tl.load(
                index_q_ptr + flat_rows[:, None] * BLOCK_D + dims[None, :],
            ).to(tl.bfloat16)
            weights = tl.load(weights_ptr + flat_rows).to(tl.float32)
            dots = tl.dot(q, k_transposed, out_dtype=tl.float32)
            dots_by_head = dots.reshape((BLOCK_M // BLOCK_H, BLOCK_H, BLOCK_K))
            weights_by_head = weights.reshape((BLOCK_M // BLOCK_H, BLOCK_H))
            scores = tl.sum(
                tl.maximum(dots_by_head, 0.0, propagate_nan=tl.PropagateNan.ALL)
                * weights_by_head[:, :, None],
                axis=1,
            )

            key_ok = tl.load(key_valid_ptr + cache_rows) != 0
            out_rows = (
                score_ids.to(tl.int64)
                + (score_ids // total_tokens).to(tl.int64) * OUT_GROUP_GAP
            )
            tl.store(
                out_ptr + out_rows[:, None] * stride_out_row
                + keys[None, :].to(tl.int64) * stride_out_col,
                tl.where(key_ok[None, :], scores, 0.0),
                mask=(score_ids[:, None] < q_end) & (keys[None, :] < seq_k),
            )


@triton.jit
def _prepare_indexer_segments_scan(
    token_req_ptr,
    tmp_ptr,
    part_starts_ptr,
    part_stored_ptr,
    total_tokens,
    stride_req,
    GROUPS: tl.constexpr,
    CHUNK_ROWS: tl.constexpr,
    PARTS: tl.constexpr,
    PART_ROWS: tl.constexpr,
    PART_CAP: tl.constexpr,
    BLOCK_SCAN: tl.constexpr,
    A2: tl.constexpr,
):
    """Scan one (chunk, part) row range into a per-part segment slot array.

    Same boundary predicate as :func:`_prepare_indexer_segments`, but each
    chunk is split across ``PARTS`` programs so the grid reaches the vector
    cores instead of 3 blocks.  A part's first row still compares against the
    previous row (which lives in the preceding part), so only the chunk's
    global row 0 forces a boundary.  ``starts_total`` excludes the trailing
    ``rows == end`` sentinel; ``stored_total`` includes it and drives the
    compaction offsets.
    """
    pid = tl.program_id(0)
    chunk = pid // PARTS
    part = pid % PARTS
    part_base = part * PART_ROWS
    base_row = chunk * CHUNK_ROWS
    end = tl.minimum((chunk + 1) * CHUNK_ROWS, total_tokens * GROUPS)
    local_end = tl.minimum(part_base + PART_ROWS, CHUNK_ROWS + 1)
    lanes = tl.arange(0, BLOCK_SCAN)
    starts_total = 0
    stored_total = 0
    # Constexpr loop bounds: the original scan is fully unrolled, and a
    # runtime ``range(local_start, local_end, ...)`` measured ~1.5 ms vs
    # ~0.9 ms for the 3-block kernel despite doing half the row work.
    for block in tl.static_range(0, PART_ROWS, BLOCK_SCAN):
        local_rows = part_base + block + lanes
        rows = base_row + local_rows
        in_part = local_rows < local_end
        live = in_part & (local_rows < CHUNK_ROWS) & (rows < total_tokens * GROUPS)
        if A2:
            # 910B: masked gather loads miscompile to segfault (T=1 decode
            # shapes), same triton-ascend bug class as the same-battle
            # line's issue #5. Unmasked load with in-bounds indices +
            # tl.where.
            owner_idx = (rows % total_tokens).to(tl.int64)
            owners_raw = tl.load(token_req_ptr + owner_idx * stride_req)
            owners = tl.where(live, owners_raw, -1)
            prev_idx = (tl.maximum(rows - 1, 0) % total_tokens).to(tl.int64)
            previous_raw = tl.load(token_req_ptr + prev_idx * stride_req)
            previous = tl.where(live & (local_rows > 0), previous_raw, -1)
        else:
            # 950 (upstream): masked gather loads, verbatim.
            owners = tl.load(
                token_req_ptr + (rows % total_tokens).to(tl.int64) * stride_req,
                mask=live,
                other=-1,
            )
            previous = tl.load(
                token_req_ptr
                + ((rows - 1) % total_tokens).to(tl.int64) * stride_req,
                mask=live & (local_rows > 0),
                other=-1,
            )
        starts = live & ((local_rows == 0) | (owners != previous))
        boundaries = (starts | (rows == end)) & in_part
        ranks = tl.cumsum(boundaries.to(tl.int32)) + stored_total
        tl.store(
            tmp_ptr + (chunk * PARTS + part) * PART_CAP + ranks - 1,
            rows,
            mask=boundaries,
        )
        starts_total += tl.sum(starts.to(tl.int32), 0)
        stored_total += tl.sum(boundaries.to(tl.int32), 0)
    tl.store(part_starts_ptr + chunk * PARTS + part, starts_total)
    tl.store(part_stored_ptr + chunk * PARTS + part, stored_total)


@triton.jit
def _prepare_indexer_segments_compact(
    segments_ptr,
    tmp_ptr,
    part_starts_ptr,
    part_stored_ptr,
    counts_ptr,
    PARTS: tl.constexpr,
    PART_CAP: tl.constexpr,
    SEGMENT_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stitch per-part boundary runs into the contiguous consumer layout.

    ``counts`` keeps the original meaning (number of *starts*, i.e. segments),
    so the consumer still reads ``segments[base + 0 .. base + counts]`` with
    the trailing ``rows == end`` sentinel at index ``counts``.
    """
    chunk = tl.program_id(0)
    lanes = tl.arange(0, BLOCK)
    base = 0
    starts_total = 0
    for part in tl.static_range(PARTS):
        n_stored = tl.load(part_stored_ptr + chunk * PARTS + part)
        n_starts = tl.load(part_starts_ptr + chunk * PARTS + part)
        src = tmp_ptr + (chunk * PARTS + part) * PART_CAP
        dst = segments_ptr + chunk * SEGMENT_STRIDE + base
        for offset in range(0, n_stored, BLOCK):
            mask = offset + lanes < n_stored
            vals = tl.load(src + offset + lanes, mask=mask, other=0)
            tl.store(dst + offset + lanes, vals, mask=mask)
        base += n_stored
        starts_total += n_starts
    tl.store(counts_ptr + chunk, starts_total)


@triton.jit
def _indexer_logits_seg_tile(
    index_q_ptr, mean_cache_ptr, weights_ptr, out_ptr, key_valid_ptr,
    cache_rows, q_start, q_end, keys, total_tokens,
    stride_out_row, stride_out_col,
    OUT_GROUP_GAP: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
    ZERO_ONLY: tl.constexpr,
):
    """One (Q chunk, K tile, request segment) tile with the SEG_ALIGNED store.

    ``ZERO_ONLY``（11-20）：该请求这一块 region 全部无效（``key_valid == 0``）时，
    原写法 ``tl.where(key_ok, scores, 0.0)`` 的整块输出恒为 0。此时跳过 64 KiB 的
    ``prepared_cache`` load 和 ``[BLOCK_M,BLOCK_D] x [BLOCK_D,BLOCK_K]`` 的 dot，
    只把 0 写下去 —— 与完整计算**逐位一致**（单卡对拍通过）。写 0 而不是完全不写，
    是为了不依赖「下游 `_mask_logits_by_lengths_` 会覆盖 dead 列」这一跨文件不变量。
    """
    rows = tl.arange(0, BLOCK_M)
    score_lanes = tl.arange(0, BLOCK_M // BLOCK_H)
    if ZERO_ONLY:
        for q_local_start in range(0, q_end - q_start, BLOCK_M // BLOCK_H):
            q_group_start = q_start + q_local_start
            row_base = q_group_start.to(tl.int64) + (
                q_group_start // total_tokens
            ).to(tl.int64) * OUT_GROUP_GAP
            tl.store(
                out_ptr
                + (row_base + score_lanes.to(tl.int64))[:, None] * stride_out_row
                + keys[None, :].to(tl.int64) * stride_out_col,
                tl.zeros((BLOCK_M // BLOCK_H, BLOCK_K), tl.float32),
            )
    else:
        dims = tl.arange(0, BLOCK_D)
        key_ok = tl.load(key_valid_ptr + cache_rows) != 0
        k_transposed = tl.trans(
            tl.load(mean_cache_ptr + cache_rows[:, None] * BLOCK_D + dims[None, :])
        )
        for q_local_start in range(0, q_end - q_start, BLOCK_M // BLOCK_H):
            q_group_start = q_start + q_local_start
            flat_rows = q_group_start.to(tl.int64) * BLOCK_H + rows
            q = tl.load(
                index_q_ptr + flat_rows[:, None] * BLOCK_D + dims[None, :],
            ).to(tl.bfloat16)
            weights = tl.load(weights_ptr + flat_rows).to(tl.float32)
            dots = tl.dot(q, k_transposed, out_dtype=tl.float32)
            scores = tl.sum(
                tl.maximum(dots.reshape((BLOCK_M // BLOCK_H, BLOCK_H, BLOCK_K)), 0.0, propagate_nan=tl.PropagateNan.ALL)
                * weights.reshape((BLOCK_M // BLOCK_H, BLOCK_H, 1)),
                axis=1,
            )
            row_base = q_group_start.to(tl.int64) + (
                q_group_start // total_tokens
            ).to(tl.int64) * OUT_GROUP_GAP
            tl.store(
                out_ptr
                + (row_base + score_lanes.to(tl.int64))[:, None] * stride_out_row
                + keys[None, :].to(tl.int64) * stride_out_col,
                tl.where(key_ok[None, :], scores, 0.0),
            )


@triton.jit
def _indexer_logits_kernel(
    index_q_ptr, mean_cache_ptr, weights_ptr, out_ptr, key_valid_ptr, token_req_ptr,
    segments_ptr, counts_ptr, total_tokens, seq_k, padded_rows,
    stride_req, stride_out_row, stride_out_col,
    OUT_GROUP_GAP: tl.constexpr, SEGMENT_STRIDE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr,
    BLOCK_K: tl.constexpr, BLOCK_D: tl.constexpr,
    CLAMP_ROWS: tl.constexpr,
    SEG_ALIGNED: tl.constexpr,
    SUMMARIES_PER_PAGE: tl.constexpr,
    SKIP_DEAD_K: tl.constexpr,
    bound_lens_ptr=None, BOUND_SKIP: tl.constexpr = 0, PAGE_TOKENS: tl.constexpr = 0,
):
    """One Q-chunk/K-tile program traverses homogeneous request segments.

    The same loops serve every request count. Full padded input loads feed
    the CV pipeline; each output mask is a contiguous segment/tile boundary.

    ``SEG_ALIGNED``（S5，从 60ms 树移植）表示每个 segment 都是 tile 高度的整数倍
    （decode/verify 上一段 Q tile 只有一行 score），且 K tile 完全落在 ``seq_k``
    内。这时 store 的行索引是仿射的、不再需要 mask —— 必须做成 **编译期** 常量：
    运行期 ``if`` 会被 triton-ascend if-convert，两个 store 都执行，带 mask 的
    那个仍然主导（60ms 树实测 aiv_mte3 0.94、822us/call 完全没有变化）。
    """
    rows = tl.arange(0, BLOCK_M)
    dims = tl.arange(0, BLOCK_D)
    key_lanes = tl.arange(0, BLOCK_K)
    score_lanes = tl.arange(0, BLOCK_M // BLOCK_H)
    num_k_blocks = tl.cdiv(seq_k, BLOCK_K)
    chunk = tl.program_id(0) // num_k_blocks
    tile_key_start = (tl.program_id(0) % num_k_blocks) * BLOCK_K
    keys = tile_key_start + key_lanes
    count = tl.load(counts_ptr + chunk)
    segment_base = chunk * SEGMENT_STRIDE

    for segment in range(0, count):
        q_start = tl.load(segments_ptr + segment_base + segment)
        q_end = tl.load(segments_ptr + segment_base + segment + 1)
        req = tl.load(token_req_ptr + (q_start % total_tokens).to(tl.int64) * stride_req)
        cache_rows = req.to(tl.int64) * padded_rows + keys

        if SEG_ALIGNED:
            # S5：每个 tile 都是满的（一行 score / 整个 K tile 在 seq_k 内），
            # 行索引仿射 ⇒ 无 mask 的连续 store（tile 体见 `_indexer_logits_seg_tile`）。
            if SKIP_DEAD_K:
                # dead K tile 早退（11-20，与 `_prepare_indexer_cache` 的
                # SKIP_DEAD 同款）：一个 K tile 跨 BLOCK_K/SUMMARIES_PER_PAGE 个页，
                # 每页只看第一行。判据必须是**标量**——`tl.sum(key_ok) > 0` 的
                # 128 lane 归约在 910B 上同形状实测 49.1us vs 37.7us/call。
                if BOUND_SKIP:
                    # 11-30：与 prep 同款的 device 侧可见上界。tile 起点 >= bound
                    # ⇒ 整 tile 的列都 >= lengths（下游 causal mask 覆盖），
                    # 省掉 8 次 key_valid 标量探测；tile < bound 时首行必然可见，
                    # 直接走 full body（key_ok 仍逐行生效）。
                    seq_len = tl.load(bound_lens_ptr + req.to(tl.int64)).to(tl.int32)
                    bound = tl.minimum(
                        seq_k,
                        ((seq_len + PAGE_TOKENS - 1) // PAGE_TOKENS)
                        * SUMMARIES_PER_PAGE,
                    )
                    live = (tile_key_start < bound).to(tl.int32)
                else:
                    row0 = req.to(tl.int64) * padded_rows + tile_key_start
                    live = 0
                    for page_off in tl.static_range(BLOCK_K // SUMMARIES_PER_PAGE):
                        live = live | (
                            tl.load(key_valid_ptr + row0 + page_off * SUMMARIES_PER_PAGE) != 0
                        ).to(tl.int32)
                if live > 0:
                    _indexer_logits_seg_tile(
                        index_q_ptr, mean_cache_ptr, weights_ptr, out_ptr, key_valid_ptr,
                        cache_rows, q_start, q_end, keys, total_tokens,
                        stride_out_row, stride_out_col,
                        OUT_GROUP_GAP=OUT_GROUP_GAP, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H,
                        BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D, ZERO_ONLY=False,
                    )
                else:
                    _indexer_logits_seg_tile(
                        index_q_ptr, mean_cache_ptr, weights_ptr, out_ptr, key_valid_ptr,
                        cache_rows, q_start, q_end, keys, total_tokens,
                        stride_out_row, stride_out_col,
                        OUT_GROUP_GAP=OUT_GROUP_GAP, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H,
                        BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D, ZERO_ONLY=True,
                    )
            else:
                _indexer_logits_seg_tile(
                    index_q_ptr, mean_cache_ptr, weights_ptr, out_ptr, key_valid_ptr,
                    cache_rows, q_start, q_end, keys, total_tokens,
                    stride_out_row, stride_out_col,
                    OUT_GROUP_GAP=OUT_GROUP_GAP, BLOCK_M=BLOCK_M, BLOCK_H=BLOCK_H,
                    BLOCK_K=BLOCK_K, BLOCK_D=BLOCK_D, ZERO_ONLY=False,
                )
        else:
            # ``key_ok`` depends only on the K tile, not on the Q rows: hoist it out
            # of the Q loop (S5，同 60ms 树)。
            key_ok = tl.load(key_valid_ptr + cache_rows) != 0
            k_transposed = tl.trans(
                tl.load(mean_cache_ptr + cache_rows[:, None] * BLOCK_D + dims[None, :])
            )

            for q_local_start in range(0, q_end - q_start, BLOCK_M // BLOCK_H):
                q_group_start = q_start + q_local_start
                score_ids = q_group_start + score_lanes
                flat_rows = q_group_start.to(tl.int64) * BLOCK_H + rows
                q = tl.load(
                    index_q_ptr + flat_rows[:, None] * BLOCK_D + dims[None, :],
                ).to(tl.bfloat16)
                weights = tl.load(weights_ptr + flat_rows).to(tl.float32)
                dots = tl.dot(q, k_transposed, out_dtype=tl.float32)
                scores = tl.sum(
                    tl.maximum(dots.reshape((BLOCK_M // BLOCK_H, BLOCK_H, BLOCK_K)), 0.0, propagate_nan=tl.PropagateNan.ALL)
                    * weights.reshape((BLOCK_M // BLOCK_H, BLOCK_H, 1)),
                    axis=1,
                )

                if CLAMP_ROWS:
                    # S1（10-22 修复）：mask-off lane 的地址必须落在缓冲区内（910B2C
                    # 图回放可能丢 store mask → MTE invalid GM）。仅在 decode/verify
                    # （图捕获路径）启用；prefill 走原始写法，因为该改写会打断这个
                    # kernel 的批量 store 路径（实测 bs16 prefill 14360→6164 TPS，−57%）。
                    safe_ids = tl.where(score_ids < q_end, score_ids, 0)
                    safe_keys = tl.where(keys < seq_k, keys, 0)
                    out_rows = (
                        safe_ids.to(tl.int64)
                        + (safe_ids // total_tokens).to(tl.int64) * OUT_GROUP_GAP
                    )
                    tl.store(
                        out_ptr + out_rows[:, None] * stride_out_row
                        + safe_keys[None, :].to(tl.int64) * stride_out_col,
                        tl.where(key_ok[None, :], scores, 0.0),
                        mask=(score_ids[:, None] < q_end) & (keys[None, :] < seq_k),
                    )
                else:
                    out_rows = (
                        score_ids.to(tl.int64)
                        + (score_ids // total_tokens).to(tl.int64) * OUT_GROUP_GAP
                    )
                    tl.store(
                        out_ptr + out_rows[:, None] * stride_out_row
                        + keys[None, :].to(tl.int64) * stride_out_col,
                        tl.where(key_ok[None, :], scores, 0.0),
                        mask=(score_ids[:, None] < q_end) & (keys[None, :] < seq_k),
                    )


_CAPTURE_BARRIER_EVENT_KEEPALIVE: list = []
"""capture 期创建的 Event 必须活到图被销毁为止。

`torch.npu.Event()` 是 host 对象，`record()/wait_event()` 被 capture 成图内的
EVENT_RECORD/EVENT_WAIT task；函数返回后局部变量被 GC，event 被销毁/进入
LazyDestroy，而图里还引用着这个 event。回放时 wait 等一个不会再被 record 的
event → **stream 上任务永不完成**（11-17 实测：PP0/PP1 卡在 stream/event
synchronize，AICore 0%，plog `JudgeHeadTailPos head=4 tail=4` 不动）。
保活代价 = 每次 capture 每层 ~10 个 event，可忽略。
"""


def _capture_event_barrier() -> None:
    """S1（从 tzg graph 修复线移植）：ACLGraph capture 期把 producer→consumer
    依赖录成 EVENT_RECORD/EVENT_WAIT（host synchronize 无法录进图）。

    910B2C 会把同流 back-to-back task 重叠；eager 时有 host sync 掩盖，
    图 replay 没有，所以必须显式录一条图内依赖边，否则 consumer 会读到
    未写好的 metadata/ids（表现为 trap 或挂死）。VLLM_STEP5_CAPTURE_STAGE_EVENT=0
    仅用于实验关闭。
    """
    if os.environ.get("VLLM_STEP5_CAPTURE_STAGE_EVENT", "1") != "1":
        return
    ev = torch.npu.Event()
    _CAPTURE_BARRIER_EVENT_KEEPALIVE.append(ev)  # 保活（见上方说明）
    ev.record()
    torch.npu.current_stream().wait_event(ev)


def _sync_host_ordering() -> None:
    """S1：host 侧 producer→consumer 排序（910B2C 同流任务可并发）。

    capture 期用 event barrier 录进图；带图 runtime 的 host-executed 段直接
    return（sync 会报 107027）。
    纯 eager（cudagraph_runtime_mode NONE）默认 **不 sync**：团队基线
    （无这些修复点）在 eager 下一直正确运行，而每次 hard sync 都会打断
    910B2C cube/vector 跨引擎重叠 —— 实测 bs16 prefill 14376→6164 TPS
    （−57%，每层命中 6 次 × 28 层 × 16 chunk ≈ 2700 次设备同步）。
    需要 eager 正确性兜底时设 VLLM_STEP5_EAGER_HOST_SYNC=1 恢复旧 hard sync。
    """
    try:
        from vllm.config import CUDAGraphMode
        from vllm.forward_context import get_forward_context

        fc = get_forward_context()
        if getattr(fc, "capturing", False):
            _capture_event_barrier()
            return
        if fc.cudagraph_runtime_mode != CUDAGraphMode.NONE:
            return
    except Exception:
        pass
    if os.environ.get("VLLM_STEP5_EAGER_HOST_SYNC", "0") == "1":
        torch.npu.synchronize()


# 11-26: ``F.pad`` lowers to aclnn ``ConstantPadNd`` = MemSet + PadV3, which on
# 910B costs ~20-55us even for a 6 KiB row pad (measured: 14.7 + 29.8 + 5.5 +
# 3.8us per DSA layer in the pre-indexer path). The pad tail is always zeros
# and only ever read as garbage that the scoring kernel masks away, so keep one
# zeroed buffer per shape and copy just the payload: one ~3us copy instead of
# the MemSet+PadV3 pair. Bit-identical (the tail stays zero). Large batches
# (prefill) keep ``F.pad`` so the per-shape cache cannot grow with live shapes.
_PAD_ROW_BUF: dict = {}


def _pad_tail_zero_buffer(src2d: torch.Tensor, pad_rows: int) -> torch.Tensor:
    if pad_rows <= 0:
        return src2d
    n = int(src2d.shape[0])
    if n > 256 or os.environ.get("VLLM_STEP5_PAD_ZERO_BUF", "1") == "0":
        return torch.nn.functional.pad(src2d, (0, 0, 0, pad_rows))
    key = (n, int(src2d.shape[1]), pad_rows, src2d.dtype, src2d.device)
    buf = _PAD_ROW_BUF.get(key)
    if buf is None:
        buf = torch.zeros(
            (n + pad_rows, int(src2d.shape[1])), dtype=src2d.dtype, device=src2d.device
        )
        _PAD_ROW_BUF[key] = buf
    buf[:n].copy_(src2d)
    return buf


def indexer_logits_paged(
    index_q: torch.Tensor,
    weights: torch.Tensor,
    mean_cache: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    *,
    out: torch.Tensor,
    out_q_stride: int | None = None,
    summaries_per_page: int,
    block_k: int = 128,
    clamp_rows: bool = False,
    seg_rows: int | None = None,
    kv_lengths: torch.Tensor | None = None,
    page_tokens: int = 0,
) -> torch.Tensor:
    """Score Q[T,G,H,D] against paged bf16 summaries, with signed weights[T,G,H].

    Cache: [physical_pages, summaries_per_page, 1, D], arbitrary page stride.
    Page table: [requests, logical_pages], -1 means unmapped. token_to_req[T]
    selects each token's request. Output is group-major [G*T, R] by default,
    with row g*out_q_stride+t (out_q_stride defaults to T).

    Q is packed with weights in [G,T,H] order so score tiles can be stored
    contiguously (upstream narrows Q to e4m3 first; 910B keeps it in bf16).
    A Vector preprocessing kernel resolves
    logical pages, widens to BF16 and zeros missing/tail rows once. The prepared
    cache is padded to whole K tiles and loaded directly into L1. A second
    preparation pass records consecutive request segments within each Q chunk,
    without moving Q rows or synchronizing with the host. All requests use the
    same segment/K-tile loops, reusing K across Q. Q widening stays on Vector,
    preserving the ssbuffer Vector->Cube->Vector stage structure.
    H/D input padding makes the CV loads full and aligned; output masks retain
    only real score rows and columns. K is prepared separately per request.
    There is no causal mask; the downstream selector bounds valid candidates.
    """
    total_tokens, groups, heads_per_group, proxy_dim = index_q.shape
    seq_k = int(out.shape[1])
    out_q_stride = total_tokens if out_q_stride is None else out_q_stride
    if total_tokens == 0 or seq_k == 0:
        return out
    if block_k <= 0 or block_k & (block_k - 1):
        raise ValueError("block_k must be a positive power of two")
    if summaries_per_page <= 0:
        raise ValueError("summaries_per_page must be positive")
    block_h = triton.next_power_of_2(heads_per_group)
    # S5：decode/verify 的 batch 很小（groups×rows 最多几十行），64 行 tile 里
    # 三/四以上是 padding，且 store 的行索引数据相关 ⇒ 910B 下降级成逐元素标量
    # store。对这么小的 batch 直接用一行的 tile（rows_per_tile == 1），store
    # 就只覆盖真实存在的行、永远仿射、不需要 mask。
    if _INDEXER_SEG_ALIGNED and total_tokens * groups <= 128:
        # 下限 16（不是 block_h）：910B 上 BLOCK_M=4 会让 score_lanes 变成
        # size-1 张量，triton-ascend 对 size-1 张量的支持有问题（10-30 记录：
        # BLOCK_ROWS=1 → tensor<1xi32> 直接 abort），而且实测服务内 capture
        # 回放会挂死。BLOCK_M=16 时 rows_per_tile = 16/block_h = 4（TP4 后
        # heads=4），正好等于 MTP verify 每请求的 1+K 行 ⇒ 依然 tile 对齐。
        block_m = max(block_h, 16)
    else:
        block_m = max(64, block_h)
    rows_per_tile = block_m // block_h
    block_d = max(16, triton.next_power_of_2(proxy_dim))
    block_k = max(16, block_k)
    num_requests = int(block_table.shape[0])
    # 11-30 BOUND_SKIP：每请求一个 seq_len（与 block_table 行同序）。
    kv_lengths = None if kv_lengths is None else kv_lengths[:num_requests]
    properties = triton.runtime.driver.active.utils.get_device_properties("npu")
    compute_heads = block_h
    compute_dim = block_d
    block_k = min(block_k, max(16, triton.next_power_of_2(seq_k)))
    # 一个 segment 是一个请求的连续若干行。当每个被 store 的 tile 都是满的
    # （单行 tile，或调用方保证每个请求贡献 rows_per_tile 的整数倍行 —— MTP
    # verify 路径 1+K 行）且 K tile 不满出 seq_k 时，store 可以完全丢掉 mask。
    # 必须在 block_k 定稿之后判断，才能与实际使用的 tiling 一致。
    seg_aligned = (
        _INDEXER_SEG_STORE
        and (
            rows_per_tile == 1
            or (seg_rows is not None and int(seg_rows) % rows_per_tile == 0)
        )
        and out_q_stride == total_tokens
        and seq_k % block_k == 0
    )
    num_k_blocks = triton.cdiv(seq_k, block_k)
    num_q_tiles = triton.cdiv(total_tokens * groups * compute_heads, block_m)
    num_cores = properties["num_aicore"]
    q_chunks = min(num_cores // math.gcd(num_cores, num_k_blocks), num_q_tiles)
    chunk_rows = triton.cdiv(num_q_tiles, q_chunks) * (block_m // compute_heads)
    if _CHUNK_ROWS_BUCKET:
        chunk_rows = _bucket_chunk_rows(chunk_rows, block_m // compute_heads)
    q_chunks = triton.cdiv(total_tokens * groups, chunk_rows)
    grid = (num_k_blocks * q_chunks,)
    if not get_current_hardware_profile().supports(HardwareCapability.STEP5_FP8_QUERY):
        # The upstream e4m3 query quantization is skipped: 910B cannot lower
        # float -> fp8 and the scoring kernel casts to bf16 regardless. Padding
        # is therefore in bf16 ELEMENT units (no uint8 byte view, as 2
        # bytes/element would make the byte-view reshape below wrong).
        index_q = index_q.permute(1, 0, 2, 3).contiguous()
    else:
        # 950 (upstream): e4m3 quantize + byte-view padding, verbatim.
        index_q = quantize_activations_e4m3(index_q).permute(1, 0, 2, 3).contiguous()
    weights = weights.permute(1, 0, 2).contiguous()
    if not get_current_hardware_profile().supports(HardwareCapability.STEP5_FP8_QUERY):
        if compute_heads != heads_per_group or compute_dim != proxy_dim:
            index_q = torch.nn.functional.pad(
                index_q,
                (0, compute_dim - proxy_dim, 0, compute_heads - heads_per_group),
            )
        if compute_heads != heads_per_group:
            weights = torch.nn.functional.pad(weights, (0, compute_heads - heads_per_group))
        extra_rows = block_m - compute_heads
        if extra_rows:
            # 11-26: the kernel over-reads up to BLOCK_H rows past the last
            # token, so the tail rows must exist and be zero; they never carry
            # real data. Copy into a zeroed buffer instead of ConstantPadNd.
            index_q = _pad_tail_zero_buffer(
                index_q.reshape(-1, compute_dim), extra_rows
            )
            weights = _pad_tail_zero_buffer(
                weights.reshape(-1, 1), extra_rows
            ).reshape(-1)
    else:
        # 950 (upstream): uint8 byte-view padding, verbatim.
        if compute_heads != heads_per_group or compute_dim != proxy_dim:
            index_q = torch.nn.functional.pad(
                index_q.view(torch.uint8),
                (0, compute_dim - proxy_dim, 0, compute_heads - heads_per_group),
            ).view(torch.float8_e4m3fn)
        if compute_heads != heads_per_group:
            weights = torch.nn.functional.pad(weights, (0, compute_heads - heads_per_group))
        extra_rows = block_m - compute_heads
        if extra_rows:
            index_q = torch.nn.functional.pad(
                index_q.view(torch.uint8).reshape(-1, compute_dim), (0, 0, 0, extra_rows),
            ).view(torch.float8_e4m3fn)
            weights = torch.nn.functional.pad(weights.reshape(-1), (0, extra_rows))
    padded_rows = triton.cdiv(seq_k, block_k) * block_k
    prepared_cache = torch.empty(
        (num_requests, padded_rows, block_d), device=mean_cache.device, dtype=torch.bfloat16,
    )
    key_valid = torch.empty((num_requests, padded_rows), device=mean_cache.device, dtype=torch.int32)
    # BLOCK_R is 64 rather than the upstream 256 on A2/A3: the cache is bf16
    # there instead of fp8, so a BLOCK_R x BLOCK_D tile costs twice the UB.
    # 64 x 256 bf16 is 32 KiB; 128 x 256 already overflowed the 192 KiB UB once
    # the kernel's other buffers were counted. The 950 fp8 cache keeps the
    # upstream 256.
    _PREP_BLOCK_R = (
        64
        if not get_current_hardware_profile().supports(HardwareCapability.STEP5_NATIVE_KERNELS)
        else 256
    )
    # S1: pads → prepare_cache 边界（910B2C 同流任务可并发）
    _sync_host_ordering()
    # 11-26: one program walks _PREP_TILES tiles -> grid shrinks by that factor.
    # In-graph measurement (2 min decode, per-op avg): TILES=1 probe-scalar
    # 177us / TILES=4 probe-vec 130us / TILES=8 probe-batch 156us.
    _prep_tiles = max(1, int(os.environ.get("VLLM_STEP5_PREP_TILES", "4") or "1"))
    # 11-28: decode-only prep variant.  The in-graph gain measured in the
    # morning (189 -> 165 us/call, 6 calls/step => -0.15 ms/step/stage) needs
    # **both** the page-major tile (PAGED) **and** TILES=16; TILES=16 alone
    # with the legacy tile measured *worse* (217 us/call, prof1130).  Both
    # change only the program partition / address math and stay bit-identical
    # (val_prep_min.py).  Gate on the decode/verify small batch so prefill keeps
    # the TILES=4 parallel grid.
    _decode_small = total_tokens <= 32
    # Default on since 11-30 (in-graph: prep 1.121 -> 0.962 ms/step/stage at
    # pp2, prof1130b vs prof1128c; PAGED+TILES=16 only pays off together).
    # Env VLLM_STEP5_PREP_TILES_DECODE=0 / ..._PAGED_DECODE=0 revert.
    _prep_tiles_decode = os.environ.get("VLLM_STEP5_PREP_TILES_DECODE", "16")
    if _prep_tiles_decode not in ("", "0") and _decode_small:
        _prep_tiles = max(1, int(_prep_tiles_decode))
    _prep_paged_decode = os.environ.get("VLLM_STEP5_PREP_PAGED_DECODE", "1") == "1"
    # 11-30：device-side 可见 region 上界（跳过 dead tile 扫描，见 kernel
    # docstring 的 BOUND_SKIP）。`kv_lengths` 只有 decode/verify 传；prefill 传
    # None 保持原路径。11-30 定版默认开：in-graph prep 160.6→29.1us/次（6 次/步
    # ⇒ -0.79ms/步/段），ITL 同机对照 68.96→65.46/66.10ms 中位；env=0 回退。
    _prep_bound_env = os.environ.get("VLLM_STEP5_PREP_BOUND", "1") == "1"
    _lanes = _PREP_BLOCK_R // int(summaries_per_page)
    _lanes_pow2 = _lanes > 0 and (_lanes & (_lanes - 1)) == 0
    _tiles_pow2 = (_prep_tiles & (_prep_tiles - 1)) == 0
    _bound_skip = (
        _prep_bound_env
        and kv_lengths is not None
        and int(page_tokens) > 0
        and _INDEXER_PREP_SKIP
        and _tiles_pow2
        and 0 < _PREP_BLOCK_R * _prep_tiles <= 4096
    )
    if _bound_skip and int(kv_lengths.shape[0]) < num_requests:
        raise ValueError(
            "VLLM_STEP5_PREP_BOUND needs one seq_len per block_table row: "
            f"lens={tuple(kv_lengths.shape)} requests={num_requests}"
        )
    if os.environ.get("VLLM_STEP5_PREP_TRACE", "0") == "1":
        _key = (
            total_tokens, groups, _prep_tiles, int(_prep_paged_decode),
            int(_bound_skip),
        )
        if _key not in _PREP_TRACE_SEEN:
            _PREP_TRACE_SEEN.add(_key)
            print(
                f"[prep-trace] tokens={total_tokens} groups={groups} "
                f"tiles={_prep_tiles} paged={int(_prep_paged_decode)} "
                f"bound={int(_bound_skip)} seq_k={seq_k} "
                f"reqs={num_requests} bt={tuple(block_table.shape)}",
                flush=True,
            )
    _mode = os.environ.get("VLLM_STEP5_PREP_PROBE", "tile")
    if _mode == "batch" and _lanes_pow2 and _tiles_pow2:
        _probe_mode = 2
    elif _mode != "scalar" and _lanes_pow2:
        _probe_mode = 1
    else:
        _probe_mode = 0
    # 11-28: page-major tile (page id only in the static loop's scalar) removes
    # the per-lane int64 address math of the legacy tile. 见
    # `_prepare_indexer_cache_tile_paged`. Global env default 0; the decode-only
    # override below has been default-on since 11-30.
    _paged = 1 if os.environ.get("VLLM_STEP5_PREP_PAGED", "0") == "1" else 0
    if _prep_paged_decode and _decode_small:
        # decode-only page-major tile; prefill keeps the legacy tile (the
        # page-major variant is unmeasured there and the prefill gate is sacred)
        _paged = 1
    _i64_env = os.environ.get("VLLM_STEP5_PREP_I64", "")
    if _i64_env in ("0", "1"):
        _prep_i64 = int(_i64_env)
    else:
        _elem_bound = max(
            int(mean_cache.numel()),
            int(prepared_cache.numel()),
            int(key_valid.numel()),
        )
        _prep_i64 = 0 if _elem_bound < 2**31 else 1
    _prepare_indexer_cache[
        (triton.cdiv(padded_rows, _PREP_BLOCK_R * _prep_tiles), num_requests)
    ](
        mean_cache, block_table, prepared_cache, key_valid,
        seq_k, padded_rows, int(block_table.shape[1]),
        mean_cache.stride(0), mean_cache.stride(1), mean_cache.stride(3),
        block_table.stride(0), block_table.stride(1),
        SUMMARIES_PER_PAGE=int(summaries_per_page), PROXY_DIM=proxy_dim,
        HAS_CACHE=mean_cache.shape[0] > 0, BLOCK_R=_PREP_BLOCK_R, BLOCK_D=block_d,
        SKIP_DEAD=_INDEXER_PREP_SKIP, TILES=_prep_tiles, PROBE_MODE=_probe_mode,
        PAGED=_paged, I64=_prep_i64,
        seq_lens_ptr=(kv_lengths if _bound_skip else key_valid),
        BOUND_SKIP=int(_bound_skip), PAGE_TOKENS=int(page_tokens or 0),
        compile_mode = "simd",
    )
    # S1: prepare_cache → segments hand-off（910B2C same-stream overlap）
    _sync_host_ordering()
    segment_stride = triton.next_power_of_2(chunk_rows + 1)
    segments = torch.empty((q_chunks, segment_stride), device=index_q.device, dtype=torch.int32)
    segment_counts = torch.empty((q_chunks,), device=index_q.device, dtype=torch.int32)
    a2 = not get_current_hardware_profile().supports(HardwareCapability.STEP5_FP8_QUERY)
    if a2 and _SEG_PARALLEL and chunk_rows > 0:
        # Split each chunk across PARTS programs: the original grid was
        # q_chunks (3) and the scan is 99% scalar. Do NOT spread over all 48
        # vector cores: each Triton program carries ~10 us of fixed prologue,
        # so on 910B grid=48 measured 554 us vs 260 us at grid=12. Target ~12
        # concurrent blocks and ~3 scan iterations per part.
        num_vectorcore = get_vectorcore_num()
        target_blocks = 12
        work_parts = triton.cdiv(chunk_rows + 1, 3 * 512)
        parts = max(
            1,
            min(
                num_vectorcore // max(1, q_chunks),
                target_blocks // max(1, q_chunks),
                work_parts,
            ),
        )
        part_rows = triton.cdiv(chunk_rows + 1, parts)
        part_cap = triton.next_power_of_2(part_rows + 1)
        if _SCAN_TRACE:
            _trace_key = (
                groups, chunk_rows, parts, part_rows, part_cap,
                min(512, part_cap),
            )
            if _trace_key not in _SCAN_TRACE_SEEN:
                _SCAN_TRACE_SEEN.add(_trace_key)
                print(
                    f"[scan-trace] groups={groups} chunk_rows={chunk_rows} "
                    f"parts={parts} part_rows={part_rows} part_cap={part_cap} "
                    f"tokens={total_tokens} seq_k={seq_k} q_chunks={q_chunks}",
                    flush=True,
                )
        seg_tmp = torch.empty(
            (q_chunks * parts * part_cap,), device=index_q.device, dtype=torch.int32
        )
        part_starts = torch.empty(
            (q_chunks * parts,), device=index_q.device, dtype=torch.int32
        )
        part_stored = torch.empty(
            (q_chunks * parts,), device=index_q.device, dtype=torch.int32
        )
        _prepare_indexer_segments_scan[(q_chunks * parts,)](
            token_to_req, seg_tmp, part_starts, part_stored,
            total_tokens, token_to_req.stride(0),
            GROUPS=groups, CHUNK_ROWS=chunk_rows, PARTS=parts,
            PART_ROWS=part_rows, PART_CAP=part_cap,
            BLOCK_SCAN=min(512, part_cap), A2=True,
        )
        _prepare_indexer_segments_compact[(q_chunks,)](
            segments, seg_tmp, part_starts, part_stored, segment_counts,
            PARTS=parts, PART_CAP=part_cap, SEGMENT_STRIDE=segment_stride,
            BLOCK=min(512, part_cap),
        )
    else:
        _prepare_indexer_segments[(q_chunks,)](
            token_to_req, segments, segment_counts, total_tokens, token_to_req.stride(0),
            GROUPS=groups, CHUNK_ROWS=chunk_rows, SEGMENT_STRIDE=segment_stride, BLOCK_SCAN=min(512, segment_stride),
            A2=a2,
        )
    # S1: segments/counts → logits hand-off（910B2C same-stream overlap）
    _sync_host_ordering()
    # IDX-V2（VLLM_STEP5_IDX_V2=1，默认 0）：vectorized head reduce，见
    # _indexer_logits_kernel_v2 的 docstring。
    _idx_kernel = _indexer_logits_kernel_v2 if _IDX_V2 else _indexer_logits_kernel
    _idx_skip_dead = bool(
        _INDEXER_LOGITS_SKIP
        and seg_aligned
        and block_k >= int(summaries_per_page)
        and block_k % int(summaries_per_page) == 0
    )
    # 11-30：consumer 侧的 dead K tile 也用 device 上界判定（同 prep 的 BOUND_SKIP），
    # 省掉每个 tile 每段 8 次 key_valid 标量探测。v2 内核不接受这两个参数（默认关）。
    # 与 prep 的上界解耦：只要求每请求 seq_len。11-30 定版默认开（in-graph
    # logits 34.8→23.9us/次，0.209→0.143ms/步/段；ITL 中性，65.94 vs 66.14 噪声内）；
    # env=0 回退逐 tile key_valid 探测。
    _logits_bound_env = os.environ.get("VLLM_STEP5_LOGITS_BOUND", "1") == "1"
    _idx_bound = bool(
        _logits_bound_env
        and _idx_skip_dead
        and not _IDX_V2
        and kv_lengths is not None
        and int(page_tokens) > 0
    )
    _idx_bound_args = (
        {}
        if _IDX_V2
        else {
            "bound_lens_ptr": (kv_lengths if _idx_bound else key_valid),
            "BOUND_SKIP": int(_idx_bound),
            "PAGE_TOKENS": int(page_tokens or 0),
        }
    )
    _idx_kernel[grid](
        index_q, prepared_cache, weights, out, key_valid, token_to_req,
        segments, segment_counts, total_tokens, seq_k, padded_rows,
        token_to_req.stride(0), out.stride(0), out.stride(1),
        OUT_GROUP_GAP=out_q_stride - total_tokens, SEGMENT_STRIDE=segment_stride,
        BLOCK_M=block_m, BLOCK_H=compute_heads, BLOCK_K=block_k, BLOCK_D=block_d,
        CLAMP_ROWS=bool(clamp_rows),
        SEG_ALIGNED=bool(seg_aligned),
        SUMMARIES_PER_PAGE=int(summaries_per_page),
        # dead K tile 早退（11-20）：只在 SEG_ALIGNED（decode/verify 图路径）下开，
        # 且要求一个 K tile 至少整页对齐（每页探一行才有意义）。
        SKIP_DEAD_K=_idx_skip_dead,
        enable_auto_bind_sub_block=False,
        multibuffer=False,
        **_idx_bound_args,
    )
    return out


# Prefill selection packs one entry as ``phys_region | (valid_tokens << 24)``.
# These are ``tl.constexpr`` because Triton kernels cannot read plain module globals.
PREFILL_REGION_VALID_SHIFT = tl.constexpr(24)
RADIX_BITS = tl.constexpr(8)
RADIX_BUCKETS = tl.constexpr(256)
RADIX_PASSES = tl.constexpr(4)


@triton.jit
def _ordered_float_key(scores):
    """Map fp32 values to monotonically ordered unsigned-32 keys held in int64.

    Negative IEEE-754 values reverse their bit ordering, while non-negative values
    become ordered after setting the sign bit. Keeping the resulting 32-bit pattern
    in a non-negative int64 lets ordinary Triton integer comparisons implement the
    required unsigned ordering. Branching on ``scores < 0`` deliberately maps
    ``-0.0`` and ``+0.0`` to the same key, matching numeric equality and CuTe.

    NaNs follow CuTe's raw ordered-float behavior and sort above ``+inf``. Production
    indexer scores are expected to be finite; this helper does not add a costly
    full-tensor finiteness scan to the hot path.
    """
    bits = scores.to(tl.int32, bitcast=True).to(tl.int64) & 0xFFFFFFFF
    return tl.where(
        scores < 0.0,
        (~bits) & 0xFFFFFFFF,
        bits | 0x80000000,
    )


@triton.jit
def _radix_topk_threshold(
    logits_ptr,
    row,
    stride_logits_row,
    visible,
    budget,
    seq_regions,
    BLOCK_R: tl.constexpr,
):
    """Find the exact score threshold separating the top ``budget`` entries of one row.

    Returns ``(threshold, remaining)``: the fp32 bit pattern of the ``budget``-th largest
    score, and how many entries *at* that exact key still belong in the selection. A
    threshold plus a tie count is what lets the caller take a **prefix** of a tied group
    rather than all or none of it, without ever materializing a sort.

    Scores may be signed. :func:`_ordered_float_key` converts their IEEE-754 bit
    patterns into unsigned-monotone keys before the radix passes.
    """
    threshold = budget.to(tl.int64) * 0
    remaining = budget
    bucket_ids = tl.arange(0, RADIX_BUCKETS)

    # Narrow the threshold one byte at a time, most significant first.
    for radix_pass in tl.static_range(RADIX_PASSES):
        shift = 32 - RADIX_BITS * (radix_pass + 1)
        histogram = tl.zeros((RADIX_BUCKETS,), dtype=tl.int32)
        for base in tl.range(0, seq_regions, BLOCK_R):
            regions = base + tl.arange(0, BLOCK_R)
            live = regions < visible
            scores = tl.load(
                logits_ptr + row * stride_logits_row + regions, mask=live, other=0.0
            )
            keys = _ordered_float_key(scores)
            if radix_pass == 0:
                # No high bits are fixed yet. Testing them would need a shift by 32,
                # which is undefined.
                matches = live
            else:
                high = shift + RADIX_BITS
                matches = live & ((keys >> high) == (threshold >> high))
            # Park non-matching lanes in bucket 0 and subtract them back out. Relying on
            # tl.histogram to drop an out-of-range sentinel would corrupt the bucket
            # totals if it clamps instead -- and the totals are what pick the cut, so the
            # failure would look like a wrong threshold rather than a bad histogram.
            buckets = tl.where(
                matches,
                ((keys >> shift) & (RADIX_BUCKETS - 1)).to(tl.int32),
                0,
            )
            counts = tl.histogram(buckets, RADIX_BUCKETS)
            parked = tl.sum((~matches).to(tl.int32))
            histogram += counts - tl.where(bucket_ids == 0, parked, 0)

        total = tl.sum(histogram)
        above = total - tl.cumsum(histogram, axis=0)
        # ``above`` is non-increasing, so the buckets satisfying above < remaining form a
        # suffix; the smallest of them is the one holding the cut.
        chosen = tl.min(tl.where(above < remaining, bucket_ids, RADIX_BUCKETS))
        remaining -= tl.sum(tl.where(bucket_ids > chosen, histogram, 0))
        # Cast before shifting the MSB byte. An int32 bucket >= 128 would otherwise
        # become negative first and sign-extend into the int64 threshold.
        threshold |= chosen.to(tl.int64) << shift

    return threshold, remaining


@triton.jit
def _region_topk_pack_kernel(
    logits_ptr,
    lengths_ptr,
    q_positions_ptr,
    block_table_ptr,
    request_ptr,
    out_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    stride_table_row,
    stride_out_row,
    topk: tl.constexpr,
    region_size: tl.constexpr,
    regions_per_page: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    """Select the top-``topk`` visible regions of one row and pack them.

    Selection is ``torch.topk`` with ties broken by ascending region id: order the
    visible scores by ``(-score, id)`` and keep the first ``min(topk, visible)``. Ties at
    the cut take a *prefix* of the tied group, they do not drop it -- and that case is
    common rather than exotic, because post-ReLU indexer scores are exactly zero about
    6.25% of the time, so the group sitting at the cut is usually the zero group.

    NPU optimisation: each program processes ``BLOCK_ROWS`` rows, but instead of
    looping one row at a time it operates on 2-D ``[SUB_ROWS, BLOCK_R]`` tiles so
    the vector engine processes ``SUB_ROWS`` rows concurrently.  Two-phase binary
    search on int32 ordered-float keys (14 + 16 iterations) finds the top-k
    threshold; the tie-breaking phase is guarded by a single scalar check so it
    is skipped entirely when no row in the sub-tile has ties at the cut.
    """
    pid = tl.program_id(0)

    # --- Initialise all output rows to -1 (single 2-D store) ------------
    all_rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    all_row_ok = all_rows < total_rows
    all_slots = tl.arange(0, BLOCK_TOPK)
    tl.store(
        out_ptr + all_rows[:, None] * stride_out_row + all_slots[None, :],
        -1,
        mask=all_row_ok[:, None] & (all_slots[None, :] < topk),
    )

    regions = tl.arange(0, BLOCK_R)
    NUM_SUBS: tl.constexpr = BLOCK_ROWS // SUB_ROWS

    # --- Process rows in SUB_ROWS-wide 2-D tiles -------------------------
    for sub_id in tl.range(0, NUM_SUBS, num_stages=2):
        sub_rows = pid * BLOCK_ROWS + sub_id * SUB_ROWS + tl.arange(0, SUB_ROWS)
        sub_ok = sub_rows < total_rows

        # Per-row metadata (1-D)
        visible = tl.load(lengths_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        visible = tl.minimum(tl.maximum(visible, 0), seq_regions)
        q_position = tl.load(q_positions_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        request = tl.load(request_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)

        # 2-D live mask
        live = sub_ok[:, None] & (regions[None, :] < visible[:, None])

        # 2-D score load
        scores = tl.load(
            logits_ptr + sub_rows[:, None] * stride_logits_row + regions[None, :],
            mask=live,
            other=0.0,
        )

        # Ordered-float keys (2-D)
        bits = scores.to(tl.int32, bitcast=True)
        keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)

        keys_16 = tl.where(live, keys_i32 >> 16, -2147483648)

        # Phase 1: per-row binary search on upper 16 bits.
        # 14 iterations narrow the range to ≤ 4, then resolve the
        # residual 4-candidate uncertainty with parallel counts that
        # have no sequential dependency on each other.
        lo = tl.full((SUB_ROWS,), -32768, dtype=tl.int32)
        hi = tl.full((SUB_ROWS,), 32767, dtype=tl.int32)
        for _bs in tl.static_range(14):
            mid = (lo + hi + 1) >> 1
            count_geq = tl.sum((keys_16 >= mid[:, None]).to(tl.int32), axis=1)
            ge_topk = count_geq >= topk
            lo = tl.where(ge_topk, mid, lo)
            hi = tl.where(ge_topk, hi, mid - 1)

        # Resolve residual: check 4 candidates (lo, lo+1, lo+2, lo+3)
        c0 = tl.sum((keys_16 >= lo[:, None]).to(tl.int32), axis=1)
        c1 = tl.sum((keys_16 >= (lo + 1)[:, None]).to(tl.int32), axis=1)
        c2 = tl.sum((keys_16 >= (lo + 2)[:, None]).to(tl.int32), axis=1)
        c3 = tl.sum((keys_16 >= (lo + 3)[:, None]).to(tl.int32), axis=1)
        threshold_16 = tl.where(c3 >= topk, lo + 3,
                       tl.where(c2 >= topk, lo + 2,
                       tl.where(c1 >= topk, lo + 1, lo)))
        count_geq = tl.where(c3 >= topk, c3,
                    tl.where(c2 >= topk, c2,
                    tl.where(c1 >= topk, c1, c0)))

        ge_threshold = keys_16 >= threshold_16[:, None]

        # Phase 2: tie-breaking.  Dead lanes hold key INT32_MIN, so
        # ``count_geq`` never exceeds the live-lane count; with
        # ``BLOCK_R <= topk`` the tie-break is provably unreachable and is
        # folded away at compile time.  At wider tiles it is computed
        # unconditionally: triton-ascend 3.6.0 miscompiles this inner binary
        # search when it sits behind a runtime scalar guard -- the
        # never-executed branch body corrupts ``selected`` at the join
        # (observed at BLOCK_R=128), so no runtime ``if`` may wrap it.
        if BLOCK_R > topk:
            in_bucket = keys_16 == threshold_16[:, None]
            bucket_count = tl.sum(in_bucket.to(tl.int32), axis=1)
            remaining = topk - (count_geq - bucket_count)
            bucket_keys = tl.where(in_bucket, keys_i32, -2147483648)
            lo32 = threshold_16 << 16
            hi32 = (threshold_16 << 16) | 0xFFFF
            for _ in tl.static_range(16):
                mid = lo32 + ((hi32 - lo32 + 1) >> 1)
                cnt = tl.sum((bucket_keys >= mid[:, None]).to(tl.int32), axis=1)
                ge_rem = cnt >= remaining
                lo32 = tl.where(ge_rem, mid, lo32)
                hi32 = tl.where(ge_rem, hi32, mid - 1)
            threshold_key = lo32
            # ``live`` is load-bearing here: dead lanes hold score 0.0 (key 0),
            # which compares greater than any negative threshold and would
            # otherwise be counted and scattered into the selection.
            greater = live & (keys_i32 > threshold_key[:, None])
            tied = live & (keys_i32 == threshold_key[:, None])
            count_greater = tl.sum(greater.to(tl.int32), axis=1)
            needed = topk - count_greater
            tied_rank = tl.cumsum(tied.to(tl.int32), axis=1) - 1
            selected_tie = greater | (tied & (tied_rank < needed[:, None]))
            need_tiebreak = count_geq > topk
            selected = tl.where(need_tiebreak[:, None], selected_tie, ge_threshold)
        else:
            selected = ge_threshold
        # Packing (2-D, deferred until after selection to reduce register
        # pressure during the binary search).
        all_pages = tl.load(
            block_table_ptr
            + request[:, None] * stride_table_row
            + regions[None, :] // regions_per_page,
            mask=live,
            other=-1,
        )
        physical = all_pages * regions_per_page + regions[None, :] % regions_per_page
        valid_tokens = tl.minimum(
            tl.maximum(q_position[:, None] + 1 - regions[None, :] * region_size, 0),
            region_size,
        )
        packed = physical | (valid_tokens << PREFILL_REGION_VALID_SHIFT)
        packed = tl.where(all_pages >= 0, packed, -1)

        # Scatter store (2-D)
        positions = tl.cumsum(selected.to(tl.int32), axis=1) - 1
        tl.store(
            out_ptr + sub_rows[:, None] * stride_out_row + positions,
            packed,
            mask=selected & (positions < topk),
         )


@triton.jit
def _find_threshold_kernel(
    logits_ptr,
    lengths_ptr,
    threshold_key_ptr,
    needed_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    topk: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """Find the exact top-k threshold key for one row, tiling over regions.

    Companion to :func:`_select_pack_kernel`.  Used when ``seq_regions`` is too
    large for the fused :func:`_region_topk_pack_kernel` (whose single-tile
    design would exceed the NPU compiler's fusion limits above ``BLOCK_R=4096``).

    Outputs two scalars per row:
    * ``threshold_key`` – the ordered int32 key of the ``topk``-th entry.
      Entries whose key is strictly greater are always selected.
    * ``needed`` – how many entries with key == ``threshold_key`` to take
      (by ascending region id).  Zero when there is no tie at the cut.
    """
    row = tl.program_id(0)
    if row >= total_rows:
        return

    visible = tl.load(lengths_ptr + row).to(tl.int32)
    visible = tl.minimum(tl.maximum(visible, 0), seq_regions)

    regions = tl.arange(0, BLOCK_R)

    # --- Phase 1: binary search on upper 16 bits of the ordered key ----------
    lo = -32768
    hi = 32767
    for _ in tl.static_range(16):
        mid = (lo + hi + 1) >> 1
        count_geq = 0
        for base in tl.range(0, seq_regions, BLOCK_R):
            regs = base + regions
            live = regs < visible
            scores = tl.load(
                logits_ptr + row * stride_logits_row + regs, mask=live, other=0.0
            )
            bits = scores.to(tl.int32, bitcast=True)
            keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
            keys_16 = tl.where(live, keys_i32 >> 16, -2147483648)
            count_geq += tl.sum((keys_16 >= mid).to(tl.int32))
        if count_geq >= topk:
            lo = mid
        else:
            hi = mid - 1

    threshold_16 = lo

    # --- Count entries >= threshold_16 and == threshold_16 -------------------
    count_geq = 0
    count_eq = 0
    for base in tl.range(0, seq_regions, BLOCK_R):
        regs = base + regions
        live = regs < visible
        scores = tl.load(
            logits_ptr + row * stride_logits_row + regs, mask=live, other=0.0
        )
        bits = scores.to(tl.int32, bitcast=True)
        keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
        keys_16 = tl.where(live, keys_i32 >> 16, -2147483648)
        count_geq += tl.sum((keys_16 >= threshold_16).to(tl.int32))
        count_eq += tl.sum((keys_16 == threshold_16).to(tl.int32))

    # --- Phase 2: tie-breaking on lower 16 bits (only when needed) -----------
    if count_geq > topk:
        remaining = topk - (count_geq - count_eq)

        lo32 = threshold_16 << 16
        hi32 = (threshold_16 << 16) | 0xFFFF
        for _ in tl.static_range(16):
            mid = lo32 + ((hi32 - lo32 + 1) >> 1)
            cnt = 0
            for base in tl.range(0, seq_regions, BLOCK_R):
                regs = base + regions
                live = regs < visible
                scores = tl.load(
                    logits_ptr + row * stride_logits_row + regs, mask=live, other=0.0
                )
                bits = scores.to(tl.int32, bitcast=True)
                keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
                keys_16 = tl.where(live, keys_i32 >> 16, -2147483648)
                in_bucket = keys_16 == threshold_16
                bucket_keys = tl.where(in_bucket, keys_i32, -2147483648)
                cnt += tl.sum((bucket_keys >= mid).to(tl.int32))
            if cnt >= remaining:
                lo32 = mid
            else:
                hi32 = mid - 1
        threshold_key = lo32

        count_greater = 0
        for base in tl.range(0, seq_regions, BLOCK_R):
            regs = base + regions
            live = regs < visible
            scores = tl.load(
                logits_ptr + row * stride_logits_row + regs, mask=live, other=0.0
            )
            bits = scores.to(tl.int32, bitcast=True)
            keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
            count_greater += tl.sum((live & (keys_i32 > threshold_key)).to(tl.int32))

        needed_val = topk - count_greater
    else:
        if threshold_16 == -32768:
            threshold_key = -2147483648
        else:
            threshold_key = (threshold_16 << 16) - 1
        needed_val = 0

    tl.store(threshold_key_ptr + row, threshold_key)
    tl.store(needed_ptr + row, needed_val)


@triton.jit
def _find_threshold_kernel_histogram(
    logits_ptr,
    lengths_ptr,
    threshold_key_ptr,
    needed_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    topk: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """Find the exact top-k threshold key for one row using tl.histogram.

    Optimized: loads all scores into registers ONCE and converts to ordered
    int32 keys ONCE, then performs four 256-bucket radix passes via
    :func:`tl.histogram` entirely on register data -- no re-reading from HBM
    and no inner tiling loop.  All non-histogram overhead (key conversion,
    byte extraction, matching, parking) is computed once on the register tile.

    Outputs the same two scalars per row as :func:`_find_threshold_kernel_bin_search`:
    * ``threshold_key`` -- the ordered int32 key of the ``topk``-th entry.
    * ``needed`` -- how many entries with key == ``threshold_key`` to take.
    """
    row = tl.program_id(0)
    if row >= total_rows:
        return

    visible = tl.load(lengths_ptr + row).to(tl.int32)
    visible = tl.minimum(tl.maximum(visible, 0), seq_regions)

    regions = tl.arange(0, BLOCK_R)
    live = regions < visible

    # --- Load all scores ONCE and convert to ordered int32 keys ONCE ---
    scores = tl.load(
        logits_ptr + row * stride_logits_row + regions,
        mask=live,
        other=0.0,
    )
    bits = scores.to(tl.int32, bitcast=True)
    keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)

    # --- 4-pass radix histogram, MSB first, 256 buckets per pass ---
    bucket_ids = tl.arange(0, 256)

    threshold = visible * 0
    remaining = visible * 0 + topk

    for radix_pass in tl.static_range(4):
        shift = 24 - 8 * radix_pass
        byte_vals = ((keys >> shift) & 0xFF).to(tl.int32)

        if radix_pass == 0:
            matches = live
        else:
            high = shift + 8
            matches = live & ((keys >> high) == (threshold >> high))

        buckets = tl.where(matches, byte_vals, 0)
        counts = tl.histogram(buckets, 256)
        parked = tl.sum((~matches).to(tl.int32))
        histogram = counts - tl.where(bucket_ids == 0, parked, 0)

        total_count = tl.sum(histogram)
        above = total_count - tl.cumsum(histogram, axis=0)
        chosen = tl.min(tl.where(above < remaining, bucket_ids, 256))
        remaining -= tl.sum(tl.where(bucket_ids > chosen, histogram, 0))
        threshold |= chosen << shift

    # --- Match bin_search output convention for the count_geq <= topk case ---
    keys_16 = tl.where(live, keys >> 16, -2147483648)
    threshold_16 = tl.maximum(-32768, tl.minimum(32767, threshold >> 16))
    count_geq_16 = tl.sum((keys_16 >= threshold_16).to(tl.int32))

    if count_geq_16 > topk:
        threshold_key = threshold
        count_greater = tl.sum((live & (keys > threshold_key)).to(tl.int32))
        needed_val = topk - count_greater
    else:
        if threshold_16 == -32768:
            threshold_key = -2147483648
        else:
            threshold_key = (threshold_16 << 16) - 1
        needed_val = 0

    tl.store(threshold_key_ptr + row, threshold_key)
    tl.store(needed_ptr + row, needed_val)

@triton.jit
def _find_threshold_kernel_bin_search(
    logits_ptr,
    lengths_ptr,
    threshold_key_ptr,
    needed_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    topk: tl.constexpr,
    BLOCK_R: tl.constexpr,
) -> None:
    """Find the exact top-k threshold key for one row via load-once binary search.

    Loads the entire row into registers once, converts to ordered int32 keys
    once, then performs all binary-search iterations as pure register
    comparisons -- no re-reading from HBM.  This replaces the four 256-bucket
    radix-histogram passes (which compiled to a 256-wide comparison matrix
    per pass on the NPU vector engine) with ~30 single-comparison iterations,
    cutting vector-compute work by ~30x.

    Outputs the same two scalars per row as :func:`_find_threshold_kernel`:
    * ``threshold_key`` -- the ordered int32 key of the ``topk``-th entry.
    * ``needed`` -- how many entries with key == ``threshold_key`` to take.
    """
    row = tl.program_id(0)
    if row >= total_rows:
        return

    visible = tl.load(lengths_ptr + row).to(tl.int32)
    visible = tl.minimum(tl.maximum(visible, 0), seq_regions)

    regions = tl.arange(0, BLOCK_R)
    live = regions < visible

    # --- Load all scores ONCE and convert to ordered keys ONCE -------------
    scores = tl.load(
        logits_ptr + row * stride_logits_row + regions,
        mask=live,
        other=0.0,
    )
    bits = scores.to(tl.int32, bitcast=True)
    keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    # Dead lanes get INT32_MIN so they sort below every live key.
    keys_16 = tl.where(live, keys_i32 >> 16, -2147483648)

    # --- Phase 1: binary search on upper 16 bits (16 iterations) -----------
    lo = -32768
    hi = 32767
    for _ in tl.static_range(16):
        mid = (lo + hi + 1) >> 1
        count_geq = tl.sum((keys_16 >= mid).to(tl.int32))
        if count_geq >= topk:
            lo = mid
        else:
            hi = mid - 1

    threshold_16 = lo

    # --- Count entries >= threshold_16 and == threshold_16 -----------------
    ge_threshold_16 = keys_16 >= threshold_16
    count_geq = tl.sum(ge_threshold_16.to(tl.int32))
    count_eq = tl.sum((keys_16 == threshold_16).to(tl.int32))

    # --- Phase 2: tie-breaking on lower 16 bits (only when needed) ---------
    if count_geq > topk:
        remaining = topk - (count_geq - count_eq)

        in_bucket = keys_16 == threshold_16
        bucket_keys = tl.where(in_bucket, keys_i32, -2147483648)

        lo32 = threshold_16 << 16
        hi32 = (threshold_16 << 16) | 0xFFFF
        for _ in tl.static_range(16):
            mid = lo32 + ((hi32 - lo32 + 1) >> 1)
            cnt = tl.sum((bucket_keys >= mid).to(tl.int32))
            if cnt >= remaining:
                lo32 = mid
            else:
                hi32 = mid - 1
        threshold_key = lo32

        count_greater = tl.sum((live & (keys_i32 > threshold_key)).to(tl.int32))
        needed_val = topk - count_greater
    else:
        if threshold_16 == -32768:
            threshold_key = -2147483648
        else:
            threshold_key = (threshold_16 << 16) - 1
        needed_val = 0

    tl.store(threshold_key_ptr + row, threshold_key)
    tl.store(needed_ptr + row, needed_val)

@triton.jit
def _region_topk_ids_v2_kernel(
    logits_ptr,
    lengths_ptr,
    out_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    stride_out_row,
    topk: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    """Fused threshold-search + selection for top-k region ids using tl.histogram.

    One row per program.  Loads scores once, converts to ordered int32 keys
    once, then performs four 256-bucket radix passes via :func:`tl.histogram`
    entirely on register data to find the exact top-k threshold.  Selection
    and scatter follow in the same pass with no intermediate global-memory
    buffers.
    """
    row = tl.program_id(0)
    if row >= total_rows:
        return

    slots = tl.arange(0, BLOCK_TOPK)
    tl.store(out_ptr + row * stride_out_row + slots, -1, mask=slots < topk)

    visible = tl.load(lengths_ptr + row).to(tl.int32)
    visible = tl.minimum(tl.maximum(visible, 0), seq_regions)

    regions = tl.arange(0, BLOCK_R)
    live = regions < visible

    # --- Load all scores ONCE and convert to ordered int32 keys ONCE ---
    scores = tl.load(
        logits_ptr + row * stride_logits_row + regions,
        mask=live,
        other=0.0,
    )
    bits = scores.to(tl.int32, bitcast=True)
    keys = bits ^ ((bits >> 31) & 0x7FFFFFFF)

    # --- 4-pass radix histogram, MSB first, 256 buckets per pass ---
    # Non-matching entries are parked in bucket 0 and subtracted, because
    # tl.histogram on NPU wraps negative sentinels (-1 → bucket 255).
    bucket_ids = tl.arange(0, 256)

    threshold = visible * 0
    remaining = visible * 0 + topk
    matches = live

    for radix_pass in tl.static_range(4):
        shift = 24 - 8 * radix_pass
        byte_vals = (keys >> shift) & 0xFF

        buckets = tl.where(matches, byte_vals, 0)
        counts = tl.histogram(buckets, 256)
        parked = tl.sum((~matches).to(tl.int32))
        histogram = counts - tl.where(bucket_ids == 0, parked, 0)

        total_count = tl.sum(histogram)
        above = total_count - tl.cumsum(histogram, axis=0)
        chosen = tl.min(tl.where(above < remaining, bucket_ids, 256))
        remaining -= tl.sum(tl.where(bucket_ids > chosen, histogram, 0))
        threshold |= chosen << shift

        matches = matches & ((keys >> shift) == (threshold >> shift))

    # --- Selection using the exact 32-bit threshold ---
    greater = live & (keys > threshold)
    tied = live & (keys == threshold)

    tied_cumsum = tl.cumsum(tied.to(tl.int32), axis=0)
    selected = greater | (tied & (tied_cumsum <= remaining))

    positions = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    tl.store(
        out_ptr + row * stride_out_row + positions,
        regions,
        mask=selected & (positions < topk),
    )

@triton.jit
def _select_pack_kernel(
    logits_ptr,
    lengths_ptr,
    q_positions_ptr,
    block_table_ptr,
    request_ptr,
    threshold_key_ptr,
    needed_ptr,
    out_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    stride_table_row,
    stride_out_row,
    topk: tl.constexpr,
    region_size: tl.constexpr,
    regions_per_page: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    """Select and pack regions using a pre-computed threshold, tiling over regions.

    Reads the per-row ``threshold_key`` and ``needed`` from the buffers produced
    by :func:`_find_threshold_kernel`, then scatters the selected entries into
    the packed output in ascending region-id order.

    A running ``output_offset`` (per row) tracks the scatter position across
    region tiles, and a running ``tied_seen`` tracks the tied-entry rank so the
    correct prefix of the tied group is taken.
    """
    pid = tl.program_id(0)

    # --- Initialise output rows to -1 ---------------------------------------
    all_rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    all_row_ok = all_rows < total_rows
    all_slots = tl.arange(0, BLOCK_TOPK)
    tl.store(
        out_ptr + all_rows[:, None] * stride_out_row + all_slots[None, :],
        -1,
        mask=all_row_ok[:, None] & (all_slots[None, :] < topk),
    )

    NUM_SUBS: tl.constexpr = BLOCK_ROWS // SUB_ROWS

    for sub_id in tl.range(0, NUM_SUBS, num_stages=2):
        sub_rows = pid * BLOCK_ROWS + sub_id * SUB_ROWS + tl.arange(0, SUB_ROWS)
        sub_ok = sub_rows < total_rows

        visible = tl.load(lengths_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        visible = tl.minimum(tl.maximum(visible, 0), seq_regions)
        q_position = tl.load(q_positions_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        request = tl.load(request_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        threshold_key = tl.load(threshold_key_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        needed = tl.load(needed_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)

        output_offset = tl.zeros((SUB_ROWS,), dtype=tl.int32)
        tied_seen = tl.zeros((SUB_ROWS,), dtype=tl.int32)

        for base_r in tl.range(0, seq_regions, BLOCK_R):
            regions = base_r + tl.arange(0, BLOCK_R)
            live = sub_ok[:, None] & (regions[None, :] < visible[:, None])

            scores = tl.load(
                logits_ptr + sub_rows[:, None] * stride_logits_row + regions[None, :],
                mask=live,
                other=0.0,
            )
            bits = scores.to(tl.int32, bitcast=True)
            keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)

            greater = (keys_i32 > threshold_key[:, None]) & live
            tied = (keys_i32 == threshold_key[:, None]) & live

            local_tied_rank = tl.cumsum(tied.to(tl.int32), axis=1) - 1
            global_tied_rank = tied_seen[:, None] + local_tied_rank
            take_tie = tied & (global_tied_rank < needed[:, None])
            selected = greater | take_tie

            # Packing
            all_pages = tl.load(
                block_table_ptr
                + request[:, None] * stride_table_row
                + regions[None, :] // regions_per_page,
                mask=live,
                other=-1,
            )
            physical = all_pages * regions_per_page + regions[None, :] % regions_per_page
            valid_tokens = tl.minimum(
                tl.maximum(q_position[:, None] + 1 - regions[None, :] * region_size, 0),
                region_size,
            )
            packed = physical | (valid_tokens << PREFILL_REGION_VALID_SHIFT)
            packed = tl.where(all_pages >= 0, packed, -1)

            # Scatter store (2-D, with cross-tile running offset)
            local_positions = tl.cumsum(selected.to(tl.int32), axis=1) - 1
            global_positions = output_offset[:, None] + local_positions
            tl.store(
                out_ptr + sub_rows[:, None] * stride_out_row + global_positions,
                packed,
                mask=selected & (global_positions < topk),
            )

            tied_seen += tl.sum(tied.to(tl.int32), axis=1)
            output_offset += tl.sum(selected.to(tl.int32), axis=1)


@triton.jit
def _select_ids_kernel(
    logits_ptr,
    lengths_ptr,
    threshold_key_ptr,
    needed_ptr,
    out_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    stride_out_row,
    topk: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    SUB_ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    """Select logical region ids using a pre-computed threshold, tiling over regions.

    Companion to :func:`_find_threshold_kernel_histogram`.  Reads the per-row
    ``threshold_key`` and ``needed`` and scatters the selected region ids into
    the output in ascending region-id order, exactly like the fused
    :func:`_region_topk_ids_kernel` but without the binary search.
    """
    pid = tl.program_id(0)

    all_rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    all_row_ok = all_rows < total_rows
    all_slots = tl.arange(0, BLOCK_TOPK)
    tl.store(
        out_ptr + all_rows[:, None] * stride_out_row + all_slots[None, :],
        -1,
        mask=all_row_ok[:, None] & (all_slots[None, :] < topk),
    )

    NUM_SUBS: tl.constexpr = BLOCK_ROWS // SUB_ROWS

    for sub_id in tl.range(0, NUM_SUBS, num_stages=2):
        sub_rows = pid * BLOCK_ROWS + sub_id * SUB_ROWS + tl.arange(0, SUB_ROWS)
        sub_ok = sub_rows < total_rows

        visible = tl.load(lengths_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        visible = tl.minimum(tl.maximum(visible, 0), seq_regions)
        threshold_key = tl.load(threshold_key_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)
        needed = tl.load(needed_ptr + sub_rows, mask=sub_ok, other=0).to(tl.int32)

        output_offset = tl.zeros((SUB_ROWS,), dtype=tl.int32)
        tied_seen = tl.zeros((SUB_ROWS,), dtype=tl.int32)

        for base_r in tl.range(0, seq_regions, BLOCK_R):
            regions = base_r + tl.arange(0, BLOCK_R)
            live = sub_ok[:, None] & (regions[None, :] < visible[:, None])

            scores = tl.load(
                logits_ptr + sub_rows[:, None] * stride_logits_row + regions[None, :],
                mask=live,
                other=0.0,
            )
            bits = scores.to(tl.int32, bitcast=True)
            keys_i32 = bits ^ ((bits >> 31) & 0x7FFFFFFF)

            greater = (keys_i32 > threshold_key[:, None]) & live
            tied = (keys_i32 == threshold_key[:, None]) & live

            local_tied_rank = tl.cumsum(tied.to(tl.int32), axis=1) - 1
            global_tied_rank = tied_seen[:, None] + local_tied_rank
            take_tie = tied & (global_tied_rank < needed[:, None])
            selected = greater | take_tie

            local_positions = tl.cumsum(selected.to(tl.int32), axis=1) - 1
            global_positions = output_offset[:, None] + local_positions
            tl.store(
                out_ptr + sub_rows[:, None] * stride_out_row + global_positions,
                regions,
                mask=selected & (global_positions < topk),
            )

            tied_seen += tl.sum(tied.to(tl.int32), axis=1)
            output_offset += tl.sum(selected.to(tl.int32), axis=1)


@triton.jit
def _region_topk_ids_kernel(
    logits_ptr,
    lengths_ptr,
    out_ptr,
    total_rows,
    seq_regions,
    stride_logits_row,
    stride_out_row,
    topk: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
) -> None:
    """Select the top-``topk`` visible regions and emit **logical ids**, ascending.

    The same selection as :func:`_region_topk_pack_kernel` with the packing left off.
    Prefill and decode pack the identical selection into two different words, and the
    decode word needs the logical region id, which the prefill word does not carry -- so
    decode metadata cannot be derived from prefill metadata, only from the raw ids.

    NPU optimisation: one program processes ``BLOCK_ROWS`` rows via a per-row loop.
    Uses the same two-phase 16-bit binary search as :func:`_region_topk_pack_kernel`.
    """
    pid = tl.program_id(0)

    all_rows = pid * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    all_row_ok = all_rows < total_rows
    all_slots = tl.arange(0, BLOCK_TOPK)
    tl.store(
        out_ptr + all_rows[:, None] * stride_out_row + all_slots[None, :],
        -1,
        mask=all_row_ok[:, None] & (all_slots[None, :] < topk),
    )

    regions = tl.arange(0, BLOCK_R)

    for i in tl.range(0, BLOCK_ROWS):
        row = pid * BLOCK_ROWS + i
        row_ok = row < total_rows

        visible = tl.load(lengths_ptr + row, mask=row_ok, other=0).to(tl.int32)
        visible = tl.minimum(tl.maximum(visible, 0), seq_regions)

        live = row_ok & (regions < visible)
        scores = tl.load(
            logits_ptr + row * stride_logits_row + regions, mask=live, other=0.0
        )

        bits = scores.to(tl.int32, bitcast=True)
        keys_i32 = tl.where(scores < 0.0, bits ^ 0x7FFFFFFF, bits & 0x7FFFFFFF)
        keys_16 = (keys_i32 >> 16).to(tl.int32)
        lo = tl.full([], -32768, dtype=tl.int32)
        hi = tl.full([], 32767, dtype=tl.int32)
        for _ in tl.static_range(16):
            mid = (lo + hi + 1) >> 1
            count_geq = tl.sum((live & (keys_16 >= mid)).to(tl.int32))
            if count_geq >= topk:
                lo = mid
            else:
                hi = mid - 1
        threshold_16 = lo
        greater = live & (keys_16 > threshold_16)
        count_greater = tl.sum(greater.to(tl.int32))
        remaining = topk - count_greater
        in_bucket = live & (keys_16 == threshold_16)
        bucket_count = tl.sum(in_bucket.to(tl.int32))
        if remaining >= bucket_count:
            greater = greater | in_bucket
            tied = tl.zeros_like(greater)
        else:
            lo32 = threshold_16 << 16
            hi32 = (threshold_16 << 16) | 0xFFFF
            for _ in tl.static_range(16):
                mid = lo32 + ((hi32 - lo32 + 1) >> 1)
                count_geq = tl.sum(
                    (in_bucket & (keys_i32 >= mid)).to(tl.int32)
                )
                if count_geq >= remaining:
                    lo32 = mid
                else:
                    hi32 = mid - 1
            threshold_key = lo32
            greater = live & (keys_i32 > threshold_key)
            tied = live & (keys_i32 == threshold_key)

        remaining = topk - tl.sum(greater.to(tl.int32))
        tied_rank = tl.cumsum(tied.to(tl.int32), axis=0) - 1
        selected = greater | (tied & (tied_rank < remaining))

        positions = tl.cumsum(selected.to(tl.int32), axis=0) - 1
        tl.store(
            out_ptr + row * stride_out_row + positions,
            regions,
            mask=selected & (positions < topk),
        )


def region_topk_ids(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    *,
    topk: int,
    block_r: int = 1024,
) -> torch.Tensor:
    """Top-k region selection, returning logical region ids in ascending order.

    Args:
        logits: ``[rows, seq_regions]`` float32 indexer scores, which may be signed.
        lengths: ``[rows]`` int32, candidate region count per row. For DSA this is the
            **history** length, ``q_position // region_size``, which excludes the region
            containing the query itself -- that one is appended by the metadata builder
            rather than made to compete.

    Returns:
        ``[rows, topk]`` int32 logical region ids, ``-1`` padding the tail.
    """
    if logits.dtype != torch.float32:
        raise ValueError(f"selector expects float32 scores, got {logits.dtype}")

    rows, seq_regions = logits.shape
    topk = int(topk)

    out = torch.empty((rows, topk), device=logits.device, dtype=torch.int32)
    BLOCK_TOPK = triton.next_power_of_2(max(topk, 1))
    pow2_regions = triton.next_power_of_2(seq_regions)

    if pow2_regions > 8192:
        # --- Tiled two-kernel path (for very large seq_regions > 8192) --------
        # The load-once kernels cap BLOCK_R at 8192, so regions >= 8192
        # would be silently truncated.  Use the tiled binary-search threshold
        # kernel + tiled selection kernel instead, both looping over region
        # sub-tiles and supporting arbitrary width.
        threshold_key = torch.empty((rows,), device=logits.device, dtype=torch.int32)
        needed = torch.empty((rows,), device=logits.device, dtype=torch.int32)
        _find_threshold_kernel[(rows,)](
            logits,
            lengths,
            threshold_key,
            needed,
            rows,
            seq_regions,
            logits.stride(0),
            topk=topk,
            BLOCK_R=4096,
        )

        _MAX_INIT_TILE = 32768
        max_block_rows = max(1, _MAX_INIT_TILE // BLOCK_TOPK)
        base_rows = max(1, triton.next_power_of_2(triton.cdiv(rows, 64)))
        BLOCK_ROWS = min(128, base_rows, max_block_rows)
        BLOCK_R = 4096
        SUB_ROWS = min(BLOCK_ROWS, max(1, 4096 // BLOCK_R))

        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _select_ids_kernel[grid](
            logits,
            lengths,
            threshold_key,
            needed,
            out,
            rows,
            seq_regions,
            logits.stride(0),
            out.stride(0),
            topk=topk,
            BLOCK_ROWS=BLOCK_ROWS,
            SUB_ROWS=SUB_ROWS,
            BLOCK_R=BLOCK_R,
            BLOCK_TOPK=BLOCK_TOPK,
        )
    elif pow2_regions > 4096:
        # --- Threshold search (4096 < seq_regions <= 8192) -------------------
        # 950 (original): load-once bin_search kernel, BLOCK_R covers the full
        # row.  910B: that shape exceeds the A2 backend's UB budget (repro/r4,
        # known issue 1 -- 1.84 Mbits needed vs 1.57 Mbits available), so the
        # tiled ``_find_threshold_kernel`` (BLOCK_R=4096, loops over region
        # sub-tiles) is used instead.  Selection logic is shared below.
        threshold_key = torch.empty((rows,), device=logits.device, dtype=torch.int32)
        needed = torch.empty((rows,), device=logits.device, dtype=torch.int32)
        if not get_current_hardware_profile().supports(HardwareCapability.STEP5_NATIVE_KERNELS):
            _find_threshold_kernel[(rows,)](
                logits,
                lengths,
                threshold_key,
                needed,
                rows,
                seq_regions,
                logits.stride(0),
                topk=topk,
                BLOCK_R=4096,
            )
        else:
            _find_threshold_kernel_bin_search[(rows,)](
                logits,
                lengths,
                threshold_key,
                needed,
                rows,
                seq_regions,
                logits.stride(0),
                topk=topk,
                BLOCK_R=min(pow2_regions, 8192),
            )

        _MAX_INIT_TILE = 32768
        max_block_rows = max(1, _MAX_INIT_TILE // BLOCK_TOPK)
        base_rows = max(1, triton.next_power_of_2(triton.cdiv(rows, 64)))
        BLOCK_ROWS = min(128, base_rows, max_block_rows)
        BLOCK_R = 4096
        SUB_ROWS = min(BLOCK_ROWS, max(1, 4096 // BLOCK_R))

        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _select_ids_kernel[grid](
            logits,
            lengths,
            threshold_key,
            needed,
            out,
            rows,
            seq_regions,
            logits.stride(0),
            out.stride(0),
            topk=topk,
            BLOCK_ROWS=BLOCK_ROWS,
            SUB_ROWS=SUB_ROWS,
            BLOCK_R=BLOCK_R,
            BLOCK_TOPK=BLOCK_TOPK,
        )
    else:
        BLOCK_R = pow2_regions
        BLOCK_ROWS = 1

        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _region_topk_ids_kernel[grid](
            logits,
            lengths,
            out,
            rows,
            seq_regions,
            logits.stride(0),
            out.stride(0),
            topk=topk,
            BLOCK_ROWS=BLOCK_ROWS,
            BLOCK_R=BLOCK_R,
            BLOCK_TOPK=BLOCK_TOPK,
        )
    return out


def region_topk_pack(
    logits: torch.Tensor,
    lengths: torch.Tensor,
    q_positions: torch.Tensor,
    block_table: torch.Tensor,
    request_indices: torch.Tensor | None = None,
    *,
    topk: int,
    region_size: int = REGION_BLOCK_SIZE,
    regions_per_page: int,
    block_r: int = 1024,
) -> torch.Tensor:
    """Top-k region selection fused with prefill metadata packing.

    Args:
        logits: ``[rows, seq_regions]`` float32 indexer scores, which may be signed, where
            ``rows = groups * seq_q`` in group-major order.
        lengths: ``[rows]`` int32, causally visible region count per row.
        q_positions: ``[rows]`` int32, absolute token position of each row's query.
        block_table: ``[num_reqs, pages]`` int32, logical page -> physical page, one row
            per request. ``-1`` marks an unmapped page. A table with a single row is
            treated as shared by every request, regardless of ``request_indices``.
        request_indices: ``[rows]`` int32, which block-table row each score row belongs
            to. Defaults to all-zero.

    Returns:
        ``[rows, topk]`` int32, each valid slot holding
        ``phys_region | (valid_tokens << 24)``, with ``-1`` padding the tail. A row fills
        exactly ``min(topk, visible)`` slots.
    """
    if logits.dtype != torch.float32:
        raise ValueError(f"selector expects float32 scores, got {logits.dtype}")
    if block_table.ndim != 2:
        raise ValueError(
            f"block_table must be [num_reqs, pages], got {tuple(block_table.shape)}"
        )

    rows, seq_regions = logits.shape
    topk = int(topk)
    if request_indices is None:
        request_indices = torch.zeros((rows,), device=logits.device, dtype=torch.int32)

    out = torch.empty((rows, topk), device=logits.device, dtype=torch.int32)

    BLOCK_TOPK = triton.next_power_of_2(max(topk, 1))

    # The NPU BiSheng compiler has a fusion-complexity ceiling.  Two factors
    # push the fused single-kernel past it: (1) BLOCK_R above 4 096 (the
    # 2-D score tile becomes too wide), and (2) the initialisation store
    # [BLOCK_ROWS, BLOCK_TOPK] exceeding ~32 K elements.  Cap both.
    _MAX_FUSED_BLOCK_R = 4096
    _MAX_INIT_TILE = 32768
    max_block_rows = max(1, _MAX_INIT_TILE // BLOCK_TOPK)

    pow2_regions = triton.next_power_of_2(seq_regions)

    if pow2_regions <= _MAX_FUSED_BLOCK_R:
        # --- Single-kernel fused path (original, for moderate seq_regions) ---
        BLOCK_R = pow2_regions
        base_rows = max(1, triton.next_power_of_2(triton.cdiv(rows, 64)))
        BLOCK_ROWS = min(128, base_rows, max_block_rows)

        # Single-row sub-tiles on purpose: wider ones are slower in practice
        # (measured ~6.5x at BLOCK_R=2048) and, with the unconditional
        # tie-break phase, hang the triton-ascend 3.6.0 compiler outright
        # (SUB_ROWS=2 / BLOCK_R=2048 never finishes compiling).
        SUB_ROWS = 1

        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _region_topk_pack_kernel[grid](
            logits,
            lengths,
            q_positions,
            block_table,
            request_indices,
            out,
            rows,
            seq_regions,
            logits.stride(0),
            shared_table_stride(block_table),
            out.stride(0),
            topk=topk,
            region_size=region_size,
            regions_per_page=regions_per_page,
            BLOCK_ROWS=BLOCK_ROWS,
            SUB_ROWS=SUB_ROWS,
            BLOCK_R=BLOCK_R,
            BLOCK_TOPK=BLOCK_TOPK,
        )
    else:
        # --- Two-kernel tiled path (for large seq_regions) ------------------
        # The fused kernel cannot tile over the region axis because the binary
        # search, tie-break, and packing are all expressed on a single 2-D
        # score tile.  Splitting the threshold search (one row at a time,
        # loops over region sub-tiles) from the packing (2-D over rows, loops
        # over the same sub-tiles) keeps each kernel inside the compiler's
        # fusion budget while supporting arbitrarily wide seq_regions.
        BLOCK_R = _MAX_FUSED_BLOCK_R

        threshold_key = torch.empty((rows,), device=logits.device, dtype=torch.int32)
        needed = torch.empty((rows,), device=logits.device, dtype=torch.int32)
        if pow2_regions > 8192:
            # Tiled threshold search for very large seq_regions: the load-once
            # histogram kernel caps BLOCK_R at 8192, so use the tiled binary
            # search kernel that loops over region sub-tiles instead.
            _find_threshold_kernel[(rows,)](
                logits,
                lengths,
                threshold_key,
                needed,
                rows,
                seq_regions,
                logits.stride(0),
                topk=topk,
                BLOCK_R=4096,
            )
        else:
            # Load-once binary search, same as the ids dispatch at this width:
            # its signed comparisons order mixed-sign scores correctly, which
            # the histogram kernel's unsigned byte ordering does not (indexer
            # weights are a bare linear projection, so negative scores occur).
            # 910B: BLOCK_R=8192 load-once exceeds the A2 UB budget (repro/r4,
            # issue 1) -> tiled threshold kernel instead.
            if not get_current_hardware_profile().supports(HardwareCapability.STEP5_NATIVE_KERNELS):
                _find_threshold_kernel[(rows,)](
                    logits,
                    lengths,
                    threshold_key,
                    needed,
                    rows,
                    seq_regions,
                    logits.stride(0),
                    topk=topk,
                    BLOCK_R=4096,
                )
            else:
                _find_threshold_kernel_bin_search[(rows,)](
                    logits,
                    lengths,
                    threshold_key,
                    needed,
                    rows,
                    seq_regions,
                    logits.stride(0),
                    topk=topk,
                    BLOCK_R=pow2_regions,
                )

        base_rows = max(1, triton.next_power_of_2(triton.cdiv(rows, 64)))
        BLOCK_ROWS = min(128, base_rows, max_block_rows)
        _MAX_2D = 4096
        SUB_ROWS = min(BLOCK_ROWS, max(1, _MAX_2D // BLOCK_R))

        grid = (triton.cdiv(rows, BLOCK_ROWS),)
        _select_pack_kernel[grid](
            logits,
            lengths,
            q_positions,
            block_table,
            request_indices,
            threshold_key,
            needed,
            out,
            rows,
            seq_regions,
            logits.stride(0),
            shared_table_stride(block_table),
            out.stride(0),
            topk=topk,
            region_size=region_size,
            regions_per_page=regions_per_page,
            BLOCK_ROWS=BLOCK_ROWS,
            SUB_ROWS=SUB_ROWS,
            BLOCK_R=BLOCK_R,
            BLOCK_TOPK=BLOCK_TOPK,
        )
    return out

# Preserve the first definition so later merged modules cannot silently
# overwrite a different metadata encoding.
_MERGED_PREFILL_REGION_VALID_SHIFT = PREFILL_REGION_VALID_SHIFT


# ============================================================================
# merged source: inference/dsa_meta.py
# ============================================================================
"""Stage 4: turn a region selection into the sparse-attention metadata.

This is the layer between the selector and the attention kernels, and it carries the two
facts about DSA that are easiest to get wrong because nothing crashes when you do.

**The query's own region never competes.** The selector's candidate range is
``[0, q_position // region_size)`` -- strictly *past* regions. The region containing the
query itself is appended afterwards, unconditionally. So a query always attends to at
least itself, and ``region_counts`` is one more than the number of history slots. Letting
the current region into the top-k instead would work for most rows and silently drop the
query's own context on the rows where it lost, which is exactly the kind of degradation
that shows up as slightly worse output rather than as a bug.

**There is no sliding window here.** ``sliding_window: 512`` in the checkpoint config
belongs to the sliding-attention layers, which are a different set of layers. The upstream
metadata converter does take a ``window`` argument -- and every DSA call site passes
``window=0``. When it is non-zero it *replaces* the single current-region append with the
full run of regions covering ``[q_position - window + 1, q_position]``, unioned with the
history; that generalisation is deliberately not implemented here, because implementing an
unused mode would leave it ungated.

The prefill and decode words are different, and so are the conventions around them:

============  ==============================  ================================
\\             prefill                         decode
============  ==============================  ================================
dtype         int32                           int64
word          ``phys | valid_tokens << 24``    ``start_token | phys << 32``
valid_tokens  packed                          derived from ``kv_seqlen``
dropped slot  left in place as ``-1``         compacted out
tail padding  ``-1``                          **zero**
order         ascending logical region        ascending logical region
============  ==============================  ================================

The zero padding on the decode side is the sharp edge: a zero word is a structurally valid
slot pointing at physical region 0 with a full complement of tokens. Nothing but
``region_counts`` distinguishes it from a real selection.

The decode ordering was changed from ascending *packed word* (physical page order) to
ascending *logical region id*, matching the H200 reference's production decode path
(``convert_region_block_topk_to_sparse_meta_step3p5`` with ``sort_output=False``,
gated by ``VLLM_STEP4_DSA_FORCE_STABLE_TOPK``, default on): a logical ordering is
reproducible under prefix-cache page remapping, a physical one is not. The attention
consumer treats the slots as an unordered set, so this only changes FP reduction
order, not the selected set.
"""


import torch
import triton
import triton.language as tl


PREFILL_REGION_VALID_SHIFT = tl.constexpr(24)
DECODE_PHYS_SHIFT = tl.constexpr(32)

# Fused causal mask threshold. Below this the generic torch chain is cheaper
# (launch dominates); the prefill matrix (16384 x 2047 fp32) is ~16x above it.
#
# 11-26: decode/verify is *below* the old 1<<20 gate (16 rows x 16384 cols
# fp32 = 262144 elems) and therefore ran the eager chain
# ``aclnnArange -> Cast -> aclnnGeTensor -> InplaceMaskedFillScalar`` =
# 55.5us per DSA layer (5.9 calls/step x 4 stage = 1.3ms of ITL). The fused
# single-pass kernel is bit-identical (same ``tl.where(col < length)`` write)
# and costs one launch over the same 1 MiB, so the gate is lowered to cover
# decode. Set ``VLLM_STEP5_MASK_FUSE_MIN_ELEMS=1048576`` for the old behaviour.
_PREP_TRACE_SEEN: set = set()

_MASK_FUSE_MIN_ELEMS = int(
    os.environ.get("VLLM_STEP5_MASK_FUSE_MIN_ELEMS", str(1 << 16)) or (1 << 16)
)


@triton.jit
def _mask_logits_by_lengths_kernel(
    logits_ptr,
    lengths_ptr,
    total_rows,
    cols,
    sentinel,
    BLOCK_N: tl.constexpr,
):
    """In-place ``logits[row, col] = sentinel`` for ``col >= lengths[row]``.

    ``lengths`` is downcast to int32: the eager selector compared an int64
    ``arange`` against an int32 length (type promotion to int64), which made
    the [16384, 2047] mask cost 1.9 ms on 910B. One pass over the fp32 matrix
    replaces Less -> LogicalNot -> MaskedFill and avoids materialising the
    [rows, cols] bool buffer twice.
    """
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_N)
    for row in tl.range(pid, total_rows, nprog):
        length = tl.load(lengths_ptr + row).to(tl.int32)
        row_base = row.to(tl.int64) * cols
        for col_start in range(0, cols, BLOCK_N):
            col_idx = col_start + offs
            in_range = col_idx < cols
            vals = tl.load(logits_ptr + row_base + col_idx, mask=in_range, other=0.0)
            vals = tl.where(col_idx < length, vals, sentinel)
            tl.store(logits_ptr + row_base + col_idx, vals, mask=in_range)


def _mask_logits_by_lengths_(logits, lengths, sentinel) -> None:
    """Apply the causal mask in place (see the kernel docstring)."""
    rows, cols = logits.shape
    if rows == 0 or cols == 0:
        return
    if (
        logits.device.type != "npu"
        or not logits.is_contiguous()
        or rows * cols < _MASK_FUSE_MIN_ELEMS
    ):
        col_idx = torch.arange(cols, device=logits.device).unsqueeze(0)
        logits.masked_fill_(col_idx >= lengths.unsqueeze(1), sentinel)
        return
    lengths32 = lengths if lengths.dtype == torch.int32 else lengths.to(torch.int32)
    if not lengths32.is_contiguous():
        lengths32 = lengths32.contiguous()
    block_n = min(4096, triton.next_power_of_2(cols))
    grid = (max(1, min(get_vectorcore_num(), rows)),)
    _mask_logits_by_lengths_kernel[grid](
        logits,
        lengths32,
        rows,
        cols,
        sentinel,
        BLOCK_N=block_n,
    )


@triton.jit
def _reascend_topk_kernel(
    indices_ptr, values_ptr, out_ptr,
    k, topk, sentinel_thr,
    stride_idx_row, stride_val_row, stride_out_row,
    BLOCK_K: tl.constexpr, CHUNK: tl.constexpr,
):
    """Re-ascend the top-k region ids in one launch (11-20).

    ``indices`` row entries are unique (``torch.topk`` never repeats a column),
    so ``rank_i = #{j : id_j < id_i}`` is a permutation of ``[0, k)``; place
    each pick at its rank instead of building the torch chain's bitmap
    (ZerosLike -> ScatterElements -> Cumsum -> Gather -> Sub -> Full ->
    ScatterElements -> Contiguous, ~10 aclnn tasks per DSA layer per step).
    Invalid picks (score == sentinel, always the largest ids because masked
    columns sit at the tail) carry ``-1`` into their rank and the ``[k, topk)``
    tail stays ``-1`` — bit-identical to the torch chain.

    The rank pass runs in ``[CHUNK, BLOCK_K]`` tiles: ``topk`` is 512 in
    production, so a full ``BLOCK_K x BLOCK_K`` tile overflows the 192 KiB UB
    (25.3 Mbit needed). One 1-D scatter store of ``k`` int32 is cheap; the
    pathological case in S5 was a *2-D* masked store with data-dependent row
    indices.
    """
    row = tl.program_id(0)
    lanes = tl.arange(0, BLOCK_K)
    live = lanes < k
    idx_base = row.to(tl.int64) * stride_idx_row
    val_base = row.to(tl.int64) * stride_val_row
    out_base = row.to(tl.int64) * stride_out_row
    ids = tl.load(indices_ptr + idx_base + lanes, mask=live, other=0).to(tl.int32)
    vals = tl.load(values_ptr + val_base + lanes, mask=live, other=0.0).to(tl.float32)
    valid = live & (vals > sentinel_thr)
    rank = tl.zeros((BLOCK_K,), tl.int32)
    for i0 in range(0, k, CHUNK):
        ii = i0 + tl.arange(0, CHUNK)
        here = tl.load(indices_ptr + idx_base + ii, mask=ii < k, other=0).to(tl.int32)
        take = (ii < k)[:, None] & live[None, :]
        rank += tl.sum(((here[:, None] < ids[None, :]) & take).to(tl.int32), axis=0)
    tl.store(out_ptr + out_base + rank.to(tl.int64), tl.where(valid, ids, -1), mask=live)
    tail = tl.arange(0, BLOCK_K)
    tl.store(out_ptr + out_base + (k + tail).to(tl.int64), -1, mask=(k + tail) < topk)


def _reascend_topk(indices: torch.Tensor, values: torch.Tensor, topk: int,
                   sentinel_thr: float) -> torch.Tensor:
    """Fused re-ascend. ``indices``/``values`` may have different row strides
    (a sliced top-k view is not contiguous), hence the separate strides."""
    rows, k = indices.shape
    out = torch.empty((rows, topk), dtype=torch.int32, device=indices.device)
    if rows == 0 or topk == 0:
        return out
    block_k = triton.next_power_of_2(max(topk, k))
    _reascend_topk_kernel[(rows,)](
        indices, values, out, k, topk, sentinel_thr,
        indices.stride(0), values.stride(0), out.stride(0),
        BLOCK_K=block_k, CHUNK=16,
    )
    return out


def topk_select_new(
    logits: torch.Tensor, lengths: torch.Tensor, *, topk: int
) -> torch.Tensor:
    """Select logical region ids per row: batched ``torch.topk`` with causal truncation.

    Replaces the per-row Python loop with a single ``torch.topk`` on the full 2-D
    score matrix.  Causal truncation (``lengths``) is fused by writing SENTINEL to
    positions beyond each row's visible window, so ``torch.topk`` never selects them.

    Output is the set of selected region ids in ascending id order, with ``-1``
    padding kept at the tail.  ``torch.topk`` returns score-descending order, so
    the selection is re-ascended below: ``_append_current_region_kernel`` inserts
    the current region at ``history_counts`` only when history ids ascend, and the
    GBSA paged copy merges physically contiguous blocks only across ascending
    neighbours (a real prefill dump went 61.7ms -> 36.8ms when sorted).
    """
    rows, cols = logits.shape
    device = logits.device
    topk = int(topk)

    # Causal mask: col_idx < lengths[row] means visible.  Fused in place to
    # avoid the int64 Less -> LogicalNot -> MaskedFill chain.
    SENTINEL = -1e30
    SENTINEL_THRESHOLD = -1e29
    scores = logits
    _mask_logits_by_lengths_(scores, lengths, SENTINEL)

    # Batch top-k: single torch.topk on the full 2-D matrix.
    # sorted=True keeps the score-desc order deterministic; the ids are
    # re-ascended below, which the downstream pack/copy path requires.
    k = min(topk, cols)
    values, indices = torch.topk(scores, k=k, dim=1, sorted=True)
    if _TOPK_REASCEND_MODE == "1" and rows * k * k <= _REASCEND_MAX_WORK:
        # 默认：re-ascend 走单 kernel 融合（见 `_reascend_topk_kernel`）。
        # sentinel 阈值以 python float 传入，capture 期不需要 H2D，因此下面的
        # `_capturing` 分支只服务于 torch 链（模式 0 / prefill）。
        return _reascend_topk(indices, values, topk, SENTINEL_THRESHOLD)
    # 0-d tensor threshold instead of a python float: the latter hits a
    # pathological broadcast path on 910B / triton-ascend (values > -1e29
    # measured ~32ms, same class as extract_slice / torch.sort). A 0-d tensor
    # scalar runs at ~0.05ms and is bit-identical.
    #
    # S1（从我们 60ms 树移植）：torch.tensor(..., device=device) 在 ACLGraph
    # capture 期会触发同步 H2D 拷贝，报 107027（ACL stream synchronize failed）。
    # capture 期改用 python float（常量折进图）；eager/replay 路径仍用 0-d 张量。
    try:
        from vllm.forward_context import get_forward_context

        _capturing = bool(getattr(get_forward_context(), "capturing", False))
    except Exception:
        _capturing = False
    if _capturing:
        valid = values > SENTINEL_THRESHOLD
    else:
        valid = values > torch.tensor(SENTINEL_THRESHOLD, device=device)

    # Build sort key directly: valid ids as-is, invalid -> INT_MAX so they
    # sit at the tail; invalid entries are restored to -1 sentinels below.
    INT_MAX = torch.iinfo(torch.int32).max
    sort_input = torch.where(valid, indices.to(torch.int32), INT_MAX)
    if k < topk:
        pad = torch.full((rows, topk - k), INT_MAX, dtype=torch.int32, device=device)
        sort_input = torch.cat([sort_input, pad], dim=1)
    logical = sort_input
    logical = torch.where(logical < INT_MAX, logical, -1)

    # [GBSA-ASCEND] Re-ascend the selected ids. The set is unchanged, only its
    # order: the sparse-attention paged copy merges contiguous blocks only
    # across ascending neighbours. 910B torch.sort is ~190ms on [16384,512];
    # a bitmap cumsum gives every selected id its rank among the row's picks
    # in ~6ms. Invalid picks are score-lowest, so they take the last ranks and
    # the -1 tail survives.
    #
    # The result MUST be contiguous and exactly ``topk`` wide: the downstream
    # ``_append_current_region_kernel`` (Triton) assumes contiguous rows and
    # indexes ``row * topk + col``, and the AICPU metadata is built for the
    # full ``gbsa_topk`` capacity. A bare ``ranked[:, 1:]`` view would make
    # every row read a shifted window of its neighbours' ids (and resize the
    # tensor to ``min(topk, cols)``), corrupting ids/counts for GBSA.
    if _TOPK_REASCEND_MODE == "0":
        # S1 图模式排查（11-17）：这段 re-ascend 用 scatter_ 实现，capture 进图
        # 后是 KERNEL_AICPU 的 ScatterElements（每 DSA 层一条
        # Cast→Greater→ScatterElements 三元组），而 60ms 树（图能跑）的图里
        # AICPU 任务数为 0。默认仍走 re-ascend（GBSA 要求 id 升序），
        # 设 0 仅用于定位图模式挂死。
        return logical
    mask = torch.zeros((rows, cols), dtype=torch.bool, device=device)
    mask.scatter_(1, indices, True)
    rank = mask.cumsum(1, dtype=torch.int32).gather(1, indices)
    rank.sub_(1)
    ranked = torch.full((rows, topk + 1), -1, dtype=torch.int32, device=device)
    ranked.scatter_(1, rank.to(torch.int64) + 1, logical)
    logical = ranked[:, 1:].contiguous()

    return logical


import math
from dataclasses import dataclass

import torch



def build_rope_cache(
    *,
    rotary_span: int,
    theta: float,
    max_position: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
    scaling: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cos/sin tables for a NEOX-style partial rotation.

    Args:
        rotary_span: how many of the head's dimensions rotate. The returned tables are
            ``[max_position, rotary_span // 2]`` -- *half* the span, because each frequency
            drives the pair ``(d, d + rotary_span // 2)``. The kernels take that halved
            width as their ``rotary_dim``, which is easy to misread as the span itself.
        scaling: the ``rope_scaling`` block, or ``None``. Only ``llama3`` is implemented,
            because it is the only type step5's config asks for; an unrecognised type
            raises rather than silently falling back to unscaled, which would look like a
            long-context quality regression rather than a bug.
    """
    if rotary_span % 2:
        raise ValueError(f"rotary span must be even, got {rotary_span}")
    half = rotary_span // 2
    # Match vLLM's RotaryEmbedding cache construction exactly.  In particular this must
    # stay float32 throughout, even though computing the table in float64 looks more
    # accurate in isolation.  The deployed model rounds the float32 frequencies/trig
    # results to the requested cache dtype; using float64 changes BF16 table entries as
    # early as position 24 (and therefore changes Q/K before the first long-context
    # feature is involved).
    inv_freq = 1.0 / (
        theta ** (torch.arange(0, rotary_span, 2, device=device, dtype=torch.float32) / rotary_span)
    )
    if scaling:
        inv_freq = _apply_llama3_scaling(inv_freq, scaling)

    positions = torch.arange(max_position, device=device, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)
    assert freqs.shape[1] == half
    return freqs.cos().to(dtype).contiguous(), freqs.sin().to(dtype).contiguous()


def _apply_llama3_scaling(inv_freq: torch.Tensor, scaling: dict) -> torch.Tensor:
    rope_type = str(scaling.get("rope_type", scaling.get("type", ""))).lower()
    if rope_type != "llama3":
        raise NotImplementedError(f"unsupported rope_scaling type {rope_type!r}")

    factor = float(scaling["factor"])
    low_freq_factor = float(scaling["low_freq_factor"])
    high_freq_factor = float(scaling["high_freq_factor"])
    original_max = float(scaling["original_max_position_embeddings"])

    low_wavelen = original_max / low_freq_factor
    high_wavelen = original_max / high_freq_factor
    wavelen = 2 * math.pi / inv_freq

    # Long wavelengths are stretched by the full factor, short ones are left alone, and the
    # band between is interpolated. Applying the stretch everywhere is the classic mistake:
    # it destroys the high-frequency positional detail the short-range heads rely on.
    scaled = torch.where(wavelen > low_wavelen, inv_freq / factor, inv_freq)
    smooth = (original_max / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor)
    smoothed = (1 - smooth) * scaled / factor + smooth * scaled
    in_band = (wavelen >= high_wavelen) & (wavelen <= low_wavelen)
    return torch.where(in_band, smoothed, scaled)


@dataclass(frozen=True)
class DSAGeometry:
    """The region/page arithmetic, in one place.

    ``regions_per_page`` is derived rather than configured: it is the ratio the metadata
    kernels use to split a logical region id into a page lookup and an offset, so a
    configured value that disagreed with ``page_size // region_size`` would address the
    wrong tokens.
    """

    proxy_dim: int
    topk: int
    region_size: int = REGION_BLOCK_SIZE
    page_size: int = 16

    @property
    def regions_per_page(self) -> int:
        if self.page_size % self.region_size:
            raise ValueError(
                f"page size {self.page_size} must be a multiple of region size {self.region_size}"
            )
        return self.page_size // self.region_size


class DSALayerCache:
    """Per-layer DSA state for one batch of in-flight sequences.

    Allocated once for a whole generation, so ``max_tokens`` is a capacity rather than a
    length; ``lengths`` tracks how much of it is live. Every tensor is addressed by the
    conventions the module docstring lists, and mixing them up is the failure this class
    exists to prevent. ``num_kv_groups`` is the *local* count: it is one for the production
    TP=8 layout, with the corresponding global KV head selected while pre-sharding.
    """

    def __init__(
        self,
        *,
        batch: int,
        max_tokens: int,
        num_kv_groups: int,
        head_dim: int,
        geometry: DSAGeometry,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        pages = -(-max_tokens // geometry.page_size)
        self.geometry = geometry
        self.batch = batch
        # Rounded up to a whole page so a request's token span never straddles the boundary
        # between two requests' page ranges.
        self.max_tokens = pages * geometry.page_size
        self.max_regions = self.max_tokens // geometry.region_size

        self.key = torch.zeros(
            (batch * self.max_tokens, num_kv_groups, head_dim), device=device, dtype=dtype
        )
        self.value = torch.zeros_like(self.key)
        self.summary = torch.zeros(
            (batch * self.max_regions, 1, geometry.proxy_dim),
            device=device,
            dtype=torch.bfloat16 if not get_current_hardware_profile().supports(HardwareCapability.STEP5_FP8_MEAN) else torch.float8_e4m3fn,
        )
        self.pending_key = torch.zeros(
            (batch, geometry.region_size, 1, geometry.proxy_dim), device=device, dtype=torch.bfloat16
        )
        self.pending_z = torch.zeros_like(self.pending_key)
        self.lengths = torch.zeros((batch,), device=device, dtype=torch.int32)

        # Request b owns pages [b * pages, (b + 1) * pages), so the mapping is an offset
        # identity. Materialising it as a real table rather than special-casing the
        # contiguous layout keeps the one code path the metadata gates actually cover.
        self.block_table = (
            torch.arange(pages, device=device, dtype=torch.int32).view(1, -1)
            + torch.arange(batch, device=device, dtype=torch.int32).view(-1, 1) * pages
        ).contiguous()

    def token_slice(self, request: int, start: int, count: int) -> slice:
        base = request * self.max_tokens + start
        return slice(base, base + count)

    def write_kv(self, request: int, start: int, key: torch.Tensor, value: torch.Tensor) -> None:
        """Store ``key``/``value`` for one request's tokens at logical position ``start``."""
        span = self.token_slice(request, start, key.shape[0])
        self.key[span] = key
        self.value[span] = value


class Step5SparseIndexer:
    """The indexer's projections and scoring, borrowing its parameters from the attention.

    Not an ``nn.Module``: the checkpoint stores the indexer weights directly under
    ``self_attn`` (``self_attn.sparse_indexer_q.weight``), so wrapping them in a submodule
    would rename every key and require a conversion step to load. The upstream
    implementation splits the same way and for the same reason.
    """

    def __init__(self, owner, *, geometry: DSAGeometry, num_kv_groups: int) -> None:
        self.owner = owner
        self.geometry = geometry
        # Provider groups and attention KV groups are the same partition.  Under TP they
        # are both local counts; for TP=8, one provider group (four indexer heads) drives
        # one local KV group (eight attention Q heads).
        self.num_kv_groups = num_kv_groups
        self.num_heads = int(owner.sparse_indexer_w.weight.shape[0])
        q_out = int(owner.sparse_indexer_q.weight.shape[0])
        if q_out != self.num_heads * geometry.proxy_dim:
            raise ValueError(
                "local sparse_indexer_q/w shapes disagree: "
                f"q rows={q_out}, w heads={self.num_heads}, proxy_dim={geometry.proxy_dim}. "
                "This commonly means stale TP shards from the old replicated-provider layout."
            )
        if self.num_heads % num_kv_groups:
            raise ValueError(
                f"{self.num_heads} indexer heads do not divide into {num_kv_groups} groups"
            )
        self.heads_per_group = self.num_heads // num_kv_groups
        # The indexer's groups *are* the attention's KV groups, so this ratio is fixed under
        # every tensor-parallel degree and the prescale below is a TP invariant.
        self.weight_prescale = float(self.heads_per_group) ** -0.5

    def project(
        self, hidden_states: torch.Tensor, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project and normalise the indexer's q/k/z, and scale its per-head weights.

        Returns:
            ``(index_q [tokens, groups, heads_per_group, proxy], index_k [tokens, 1, proxy],
            index_z [tokens, 1, proxy], weights [tokens, groups, heads_per_group] fp32)``.
        """

        owner = self.owner
        proxy_dim = self.geometry.proxy_dim
        tokens = hidden_states.shape[0]

        index_q = owner.sparse_indexer_q(hidden_states)
        index_k = owner.sparse_indexer_k(hidden_states)
        index_z = owner.sparse_indexer_z(hidden_states)

        index_q, index_k, index_z = indexer_norm_rope(
            index_q.contiguous(),
            index_k.contiguous(),
            index_z.contiguous(),
            # The factory checkpoint stores these norm parameters in FP32, while
            # vLLM constructs the runtime modules under the model's BF16 default
            # dtype and therefore rounds them during load.  Keep FP32 registered
            # parameters for a lossless checkpoint load, but reproduce that BF16
            # runtime boundary before the fused kernel consumes them.
            owner.sparse_indexer_q_norm.weight.to(dtype=index_q.dtype),
            owner.sparse_indexer_k_norm.weight.to(dtype=index_k.dtype),
            owner.sparse_indexer_k_norm.bias.to(dtype=index_k.dtype),
            owner.sparse_indexer_rope_cos,
            owner.sparse_indexer_rope_sin,
            positions,
            head_dim=proxy_dim,
            num_q_heads=self.num_heads,
            num_k_heads=1,
            rotary_dim=owner.sparse_indexer_rope_cos.shape[1],
            eps=owner.sparse_indexer_q_norm.variance_epsilon,
            q_norm_weight_bias=1.0,
        )

        # The checkpoint stores this tiny matrix in fp32, but the NV reference does not run
        # an fp32 GEMM with it. ``Step3p5SparseIndexerIndexTPLinear`` allocates the runtime
        # parameter with the attention projection's BF16 ``params_dtype`` and its loader
        # copies (therefore rounds) the fp32 checkpoint tensor into that parameter; only the
        # linear result is widened to fp32 before the prescale.  See
        # ``origin/dev/sparse_attn`` step3p5.py:887-892 and 1291-1336.  Keep our registered
        # parameter fp32 so the factory checkpoint loads without conversion, but reproduce
        # the deployed arithmetic by rounding W to the activation dtype before the GEMM.
        weights = torch.nn.functional.linear(
            hidden_states,
            owner.sparse_indexer_w.weight.to(dtype=hidden_states.dtype),
        ).float()
        weights = weights.view(tokens, self.num_kv_groups, self.heads_per_group)
        weights = weights * self.weight_prescale

        return (
            index_q.view(tokens, self.num_kv_groups, self.heads_per_group, proxy_dim),
            index_k.view(tokens, 1, proxy_dim),
            index_z.view(tokens, 1, proxy_dim),
            weights.contiguous(),
        )


def update_summaries_prefill(
    cache: DSALayerCache,
    index_k: torch.Tensor,
    index_z: torch.Tensor,
    seq_lens: torch.Tensor,
) -> None:
    """Compress a packed prefill into per-region summaries, buffering the ragged tail.

    Only regions that are *complete* get a summary. The tail tokens are held instead, and
    the region they belong to is summarised later, once it fills -- see the module
    docstring for why a partial summary must never be stored.
    """
    geometry = cache.geometry
    region_size = geometry.region_size
    starts, counts = csa_region_layout(
        seq_lens, regions_per_seq=cache.max_regions, region_size=region_size
    )
    # A count below ``region_size`` marks the ragged tail; zero makes the kernel skip it.
    counts = torch.where(counts == region_size, counts, torch.zeros_like(counts))

    _, summary_fp8 = csa_compress_regions(
        index_k, index_z, starts, counts, region_size=region_size
    )
    live = counts > 0
    cache.summary[live] = summary_fp8[live]

    token_starts = torch.cumsum(seq_lens.to(torch.int64), dim=0) - seq_lens.to(torch.int64)
    for request in range(cache.batch):
        length = int(seq_lens[request])
        tail = length % region_size
        cache.pending_key[request, :tail] = index_k[
            int(token_starts[request]) + length - tail : int(token_starts[request]) + length
        ].to(cache.pending_key.dtype)
        cache.pending_z[request, :tail] = index_z[
            int(token_starts[request]) + length - tail : int(token_starts[request]) + length
        ].to(cache.pending_z.dtype)


def update_summaries_decode(
    cache: DSALayerCache, index_k: torch.Tensor, index_z: torch.Tensor
) -> None:
    """Append one token per request and summarise any region that just filled.

    ``cache.lengths`` must already have been advanced past the new token, so the pending
    slot is derived from it rather than tracked separately -- one counter that can be wrong
    instead of two that can disagree.
    """
    geometry = cache.geometry
    region_size = geometry.region_size
    lengths = cache.lengths.tolist()

    for request in range(cache.batch):
        length = int(lengths[request])
        slot = (length - 1) % region_size
        cache.pending_key[request, slot] = index_k[request].to(cache.pending_key.dtype)
        cache.pending_z[request, slot] = index_z[request].to(cache.pending_z.dtype)
        if slot != region_size - 1:
            continue

        region = (length - 1) // region_size
        starts = torch.zeros((1,), device=index_k.device, dtype=torch.int32)
        counts = torch.full((1,), region_size, device=index_k.device, dtype=torch.int32)
        _, summary_fp8 = csa_compress_regions(
            cache.pending_key[request].contiguous(),
            cache.pending_z[request].contiguous(),
            starts,
            counts,
            region_size=region_size,
        )
        cache.summary[request * cache.max_regions + region] = summary_fp8[0]


# ============================================================================
# merged source: inference/fp8_gemm.py
# ============================================================================
"""Block-scaled fp8 GEMM for the MoE experts.

Adapted from ``deepseek-ai/DeepSeek-V4-Flash/inference/kernel.py`` (MIT,
Copyright (c) 2023 DeepSeek). Only the fp8 ``act_quant`` + ``fp8_gemm`` paths are
kept; the fp4, sinkhorn, and attention kernels in that file are intentionally
not imported -- this is the one piece the MoE experts need, and a smaller
surface is easier to audit.

Two facts about the DeepSeek scheme are easy to misimplement and invisible when
you do -- they are stated up front because neither is guessable from the
shapes alone:

* **Activations and weights use different blocking.** Activations are
  quantized dynamically at runtime in **1-D blocks of 128 along K** (the
  reduction dim), one fp32 scale per row per 128-K block. Weights are
  quantized offline in **2-D blocks of [128, 128] over (out, K)**, one fp32
  scale per block. The kernel below special-cases ``BLOCK_N == GROUP_N`` and
  ``BLOCK_K == GROUP_K`` so one tile sits inside exactly one weight block and
  one K-block; this is what lets a single weight scale (a scalar per K-iter)
  apply to the whole tile.

* **The stored weight scale uses the *inverse* convention.** The checkpoint
  name is ``weight_scale_inv`` because to dequantize you *multiply* by it,
  not divide: ``real_weight = w_fp8 * weight_scale_inv[block]``. The
  activation scale is the same kind of value (the divisor used during
  quantization); the names differ for historical reasons but both multiply
  back to the real value. The kernel folds the two scales into the fp32
  accumulator after the fp8 dot, never into the fp8 operands.

The dispatch between the fp8 path and the BF16 fallback (layers 88/89/90 ship
BF16 experts with no scale tensor) is by **presence of the scale tensor**,
never by layer index -- a layer can graduate off ``modules_to_not_convert``
without code changes here, and a grouped caller can pass ``None`` per-expert
for just the BF16 experts.
"""


import torch
import triton
import triton.language as tl

# fp8_e4m3fn has 4 exponent bits and 3 mantissa bits, with range [-448, 448].
# The activation quantizer maps each block's range into that envelope by
# dividing by ``max(amax, 1e-10) / 448``.  This is the Optimus/NV Step5
# ``per_token_group_quant_fp8`` default.  DeepSeek's standalone reference uses
# 1e-4, but that larger floor zeros low-amplitude blocks that the deployed
# Step5 path preserves.
FP8_E4M3_MAX: float = 448.0
FP8_AMAX_FLOOR: float = 1e-10

# K-block size shared by the activation quantizer and the weight scale grid.
# The kernel asserts BLOCK_K == GROUP_K so one K-iteration consumes exactly
# one act scale entry and one weight scale entry per row.
BLOCK_K: int = 128
# Weight N-block. The kernel asserts BLOCK_N == GROUP_N so one output tile
# sits inside exactly one weight N-block, keeping the weight scale a scalar
# per (tile, K-iter) instead of a vector.
BLOCK_N: int = 128


@triton.jit
def _act_quant_kernel(
    x_ptr,
    y_ptr,
    scale_ptr,
    M,
    K,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yk,
    stride_sm,
    stride_sk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    """Per-row 1-D block quantization to fp8_e4m3fn along K.

    One program handles a ``[BLOCK_M, BLOCK_K]`` tile -- exactly one quantization
    group wide. The amax is computed over the *live* elements of each row, so
    the kernel handles a final ragged K-block where the tile extends past K:
    the scale covers the live elements only, and the OOB quantized slots are
    not written (the GEMM's masked load will read them as zero, so the round
    trip stays numerically faithful).
    """
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    row_mask = rows < M
    col_mask = cols < K
    tile_mask = row_mask[:, None] & col_mask[None, :]

    x = tl.load(
        x_ptr + rows[:, None] * stride_xm + cols[None, :] * stride_xk,
        mask=tile_mask,
        other=0.0,
    ).to(tl.float32)

    # OOB elements are zero via ``other=0.0``, so they do not inflate the amax.
    amax = tl.max(tl.abs(x), axis=1)
    amax = tl.maximum(amax, 1e-10)
    scale = amax * (1.0 / 448.0)
    inv_scale = 1.0 / scale

    # Clamp to [-448, 448] before the round-to-fp8: a value just above 448 would
    # otherwise wrap to NaN instead of saturating.
    q = tl.clamp(x * inv_scale[:, None], -448.0, 448.0)

    tl.store(
        y_ptr + rows[:, None] * stride_ym + cols[None, :] * stride_yk,
        q.to(y_ptr.dtype.element_ty),
        mask=tile_mask,
    )
    tl.store(
        scale_ptr + rows * stride_sm + pid_k * stride_sk,
        scale,
        mask=row_mask,
    )


def act_quant(
    x: torch.Tensor, block_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """Block-wise FP8 quantization along the last dim of ``x``.

    Args:
        x: input tensor of shape ``[..., K]``. The last dim is the reduction
            dim K. Any leading dims are flattened; the result is reshaped back.
        block_size: K-block size, 128 by default. Must be a power of two so
            Triton accepts it as a constexpr bound on ``tl.arange``.

    Returns:
        ``(y, scale)`` where ``y`` has ``x``'s shape and dtype
        ``torch.float8_e4m3fn``, and ``scale`` has shape ``[..., ceil(K/block_size)]``
        and dtype ``torch.float32``. The recovery formula is
        ``real_x = y.float() * scale.unsqueeze(-1)``.

    Unlike the upstream DeepSeek kernel this does not assert ``K % block_size == 0``.
    A ragged last block is handled by computing the amax over the live elements
    only -- the MoE gate is exercised at K=4096 (a multiple of 128) in
    production, but the parity gate deliberately covers a ragged-K shape to
    keep the kernel honest.
    """
    if block_size & (block_size - 1):
        raise ValueError(f"block_size must be a power of two, got {block_size}")
    leading = x.shape[:-1]
    K = x.shape[-1]
    x2 = x.contiguous()
    flat = x2.view(-1, K)
    M = flat.shape[0]
    y = torch.empty_like(flat, dtype=torch.float8_e4m3fn)
    scale = torch.empty(
        M, (K + block_size - 1) // block_size, device=x.device, dtype=torch.float32
    )
    BLOCK_M = 16 if M < 32 else 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(K, block_size))
    _act_quant_kernel[grid](
        flat,
        y,
        scale,
        M,
        K,
        flat.stride(0),
        flat.stride(1),
        y.stride(0),
        y.stride(1),
        scale.stride(0),
        scale.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_K=block_size,
    )
    return y.view(*leading, K), scale.view(*leading, -1)


@triton.jit
def _fp8_gemm_kernel(
    A_ptr,
    B_ptr,
    C_ptr,
    A_scale_ptr,
    W_scale_ptr,
    M,
    N,
    K,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_asm,
    stride_ask,
    stride_wsn,
    stride_wsk,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_N: tl.constexpr,
) -> None:
    """fp8 GEMM with per-128 block scaling on both operands.

    One program computes a ``[BLOCK_M, BLOCK_N]`` output tile. ``BLOCK_N`` must
    equal ``GROUP_N`` (128) so the tile sits inside exactly one weight N-block,
    and ``BLOCK_K`` must equal the activation block size (128) so one K-iter
    consumes exactly one act scale entry and one weight scale entry per row.

    Loads B transposed (as ``[BLOCK_K, BLOCK_N]``) so ``tl.dot`` sees ``A @ B``
    in the natural orientation. The strides are the *original* N/K strides of
    B; the transpose is by index, not by stride.

    The two scales are folded into the fp32 accumulator after the fp8 dot, not
    into the fp8 operands. Folding into the operands would re-quantize and
    lose the precision fp8 GEMM is supposed to keep; the post-dot multiply is
    the whole reason the accumulator is fp32.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    n_mask = offs_n < N

    a_ptrs = A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = B_ptr + offs_n[None, :] * stride_bn + offs_k[:, None] * stride_bk

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    # Weight scale N index: tile (pid_n) sits in weight N-block ``pid_n`` when
    # ``BLOCK_N == GROUP_N``. Tiles never span weight N-block boundaries.
    n_block = pid_n * BLOCK_N // GROUP_N

    k_iters = (K + BLOCK_K - 1) // BLOCK_K
    for k_idx in tl.range(0, k_iters):
        k_offset = k_idx * BLOCK_K
        k_mask = (k_offset + offs_k) < K

        a = tl.load(
            a_ptrs + k_offset * stride_ak,
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b = tl.load(
            b_ptrs + k_offset * stride_bk,
            mask=n_mask[None, :] & k_mask[:, None],
            other=0.0,
        )
        # fp8 x fp8 -> fp32 on Hopper; this is the WGMMA path that makes the
        # scheme worth the precision cost. The accumulator is fp32 so the post-
        # dot scale multiply keeps full precision.
        partial = tl.dot(a, b, out_dtype=tl.float32)

        a_s = tl.load(
            A_scale_ptr + offs_m * stride_asm + k_idx * stride_ask,
            mask=m_mask,
            other=0.0,
        )
        # Scalar weight scale for this (n_block, k_idx) -- one fp32 per tile.
        w_s = tl.load(W_scale_ptr + n_block * stride_wsn + k_idx * stride_wsk)

        acc += partial * a_s[:, None] * w_s

    c_ptrs = C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn
    tl.store(
        c_ptrs,
        acc.to(C_ptr.dtype.element_ty),
        mask=m_mask[:, None] & n_mask[None, :],
    )


def fp8_gemm(
    x_fp8: torch.Tensor,
    x_scale: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale_inv: torch.Tensor,
) -> torch.Tensor:
    """Block-scaled fp8 matmul ``y = x @ w.T``.

    Args:
        x_fp8: ``[M, K]`` ``torch.float8_e4m3fn`` activation, already quantized
            by :func:`act_quant`.
        x_scale: ``[M, ceil(K/128)]`` ``torch.float32`` activation scales.
        w_fp8: ``[N, K]`` ``torch.float8_e4m3fn`` weight (one expert's slice).
        w_scale_inv: ``[ceil(N/128), ceil(K/128)]`` ``torch.float32`` weight
            scales stored in the *inverse* convention
            (``real_weight = w_fp8 * w_scale_inv[block]``).

    Returns:
        ``y`` of shape ``[M, N]`` in ``torch.bfloat16``.
    """
    if x_fp8.dtype != torch.float8_e4m3fn or w_fp8.dtype != torch.float8_e4m3fn:
        raise TypeError("operands must be float8_e4m3fn")
    if x_scale.dtype != torch.float32 or w_scale_inv.dtype != torch.float32:
        raise TypeError("scales must be float32")
    if x_fp8.dim() != 2 or w_fp8.dim() != 2:
        raise ValueError("operands must be 2-D; group by expert at the call site")

    M, K = x_fp8.shape
    N, K_w = w_fp8.shape
    if K != K_w:
        raise ValueError(f"K mismatch: x has {K}, weight has {K_w}")
    k_blocks = (K + BLOCK_K - 1) // BLOCK_K
    if x_scale.shape != (M, k_blocks):
        raise ValueError(
            f"x_scale shape {tuple(x_scale.shape)} != ({M}, {k_blocks})"
        )
    if w_scale_inv.shape != ((N + BLOCK_N - 1) // BLOCK_N, k_blocks):
        raise ValueError(
            f"w_scale_inv shape {tuple(w_scale_inv.shape)} != "
            f"({(N + BLOCK_N - 1) // BLOCK_N}, {k_blocks})"
        )

    x_fp8 = x_fp8.contiguous()
    w_fp8 = w_fp8.contiguous()
    x_scale = x_scale.contiguous()
    w_scale_inv = w_scale_inv.contiguous()

    y = torch.empty((M, N), device=x_fp8.device, dtype=torch.bfloat16)
    BLOCK_M = 64 if M >= 64 else 32
    grid = (triton.cdiv(M, BLOCK_M), triton.cdiv(N, BLOCK_N))
    _fp8_gemm_kernel[grid](
        x_fp8,
        w_fp8,
        y,
        x_scale,
        w_scale_inv,
        M,
        N,
        K,
        x_fp8.stride(0),
        x_fp8.stride(1),
        w_fp8.stride(0),
        w_fp8.stride(1),
        y.stride(0),
        y.stride(1),
        x_scale.stride(0),
        x_scale.stride(1),
        w_scale_inv.stride(0),
        w_scale_inv.stride(1),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        GROUP_N=BLOCK_N,
    )
    return y


def linear_fp8_or_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale_inv: torch.Tensor | None,
) -> torch.Tensor:
    """``y = x @ weight.T`` with fp8 path when a scale is present, BF16 fallback.

    The dispatcher is the only place that decides fp8 vs BF16: layers 88/89/90
    ship BF16 experts with no scale, and the criterion is *presence of the
    scale tensor*, never the layer index. A layer can graduate off the
    not-convert list without code changes here.

    Args:
        x: ``[..., K]`` activation. Cast to BF16 internally on the fallback path
            (the fp8 path quantizes through BF16 anyway).
        weight: ``[N, K]`` weight; ``torch.float8_e4m3fn`` when
            ``weight_scale_inv`` is present, otherwise BF16.
        weight_scale_inv: ``[ceil(N/128), ceil(K/128)]`` fp32 inverse scales, or
            ``None`` to select the BF16 fallback path.

    Returns:
        ``[..., N]`` BF16 activation.
    """
    if weight_scale_inv is None:
        if weight.dtype != torch.bfloat16:
            weight = weight.to(torch.bfloat16)
        x_bf = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
        return torch.nn.functional.linear(x_bf, weight)

    leading = x.shape[:-1]
    K = x.shape[-1]
    x_bf = x.to(torch.bfloat16) if x.dtype != torch.bfloat16 else x
    x_flat = x_bf.reshape(-1, K).contiguous()
    x_fp8, x_s = act_quant(x_flat)
    y = fp8_gemm(x_fp8, x_s, weight, weight_scale_inv)
    return y.view(*leading, -1)


# ============================================================================
# merged source: inference/moe_kernels.py
# ============================================================================
"""Small Triton primitives used by Step-4's MoE inference path.

The kernels in this module intentionally mirror the arithmetic of the deployed
vLLM/Optimus path rather than replacing it with mathematically equivalent
PyTorch reductions:

* SwiGLU loads the independent BF16 gate and up projections into FP32, applies
  the asymmetric clamps, multiplies in FP32, and rounds to BF16 only once.
* The top-k gather walks slots in logical order and maintains one FP32
  accumulator.  In particular, it is not a parallel reduction over the top-k
  dimension, whose reassociation could change the final BF16 value.

Importing this module does not initialize CUDA.  Triton is also an optional
import at module-import time so CPU-only tooling can inspect the modelling
code; attempting to execute either helper still requires CUDA and Triton.
"""


import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError as exc:  # pragma: no cover - exercised only without Triton installed
    triton = None
    tl = None
    _TRITON_IMPORT_ERROR: ImportError | None = exc
else:
    _TRITON_IMPORT_ERROR = None


_BLOCK_SIZE = 1024


if triton is not None:

    @triton.jit
    def _clamped_swiglu_kernel(
        gate_ptr,
        up_ptr,
        output_ptr,
        num_elements,
        LIMIT: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """FP32 SWIGLUstep over two independent, contiguous input tensors."""
        block = tl.program_id(0).to(tl.int64)
        offsets = block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_elements

        gate = tl.load(gate_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
        up = tl.load(up_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

        gate_silu = gate * tl.sigmoid(gate)
        gate_clamped = tl.minimum(gate_silu, LIMIT)
        up_clamped = tl.minimum(tl.maximum(up, -LIMIT), LIMIT)
        output = gate_clamped * up_clamped

        tl.store(
            output_ptr + offsets,
            output.to(output_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _weighted_topk_gather_kernel(
        contributions_ptr,
        weights_ptr,
        output_ptr,
        hidden_size,
        TOP_K: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Sum one ``[top_k, hidden]`` slice in logical slot order."""
        token = tl.program_id(0).to(tl.int64)
        hidden_block = tl.program_id(1).to(tl.int64)
        hidden_offsets = hidden_block * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        hidden_mask = hidden_offsets < hidden_size

        accumulator = tl.zeros((BLOCK_SIZE,), dtype=tl.float32)
        # TOP_K is constexpr, just as ``topk_num`` is in Optimus ep_gather.
        # Keeping the update in this loop produces the required slot-ordered
        # FP32 accumulation instead of a tree reduction over the K dimension.
        for slot in range(0, TOP_K):
            contribution_offset = (token * TOP_K + slot) * hidden_size + hidden_offsets
            contribution = tl.load(
                contributions_ptr + contribution_offset,
                mask=hidden_mask,
                other=0.0,
            ).to(tl.float32)
            weight = tl.load(weights_ptr + token * TOP_K + slot).to(tl.float32)
            accumulator += contribution * weight

        output_offset = token * hidden_size + hidden_offsets
        tl.store(
            output_ptr + output_offset,
            accumulator.to(output_ptr.dtype.element_ty),
            mask=hidden_mask,
        )

else:  # Keep names available to importers and type/introspection tools.
    _clamped_swiglu_kernel = None
    _weighted_topk_gather_kernel = None


def _require_cuda_and_triton(tensors: tuple[torch.Tensor, ...]) -> None:
    if _TRITON_IMPORT_ERROR is not None:
        raise RuntimeError(
            "Triton is required to execute Step-4 MoE kernels"
        ) from _TRITON_IMPORT_ERROR
    if any(tensor.device.type != "cuda" for tensor in tensors):
        devices = ", ".join(str(tensor.device) for tensor in tensors)
        raise RuntimeError(
            f"Step-4 MoE Triton kernels require CUDA tensors, got [{devices}]"
        )


def clamped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    limit: float = 7.0,
) -> torch.Tensor:
    """Apply Step-4's clamped SwiGLU to independent BF16 projections.

    Computes

    ``silu(gate.float()).clamp(max=limit) * up.float().clamp(-limit, limit)``

    in FP32 and casts the product to the input dtype once.  ``gate`` and ``up``
    must have the same shape and be contiguous BF16 CUDA tensors.
    """
    if gate.shape != up.shape:
        raise ValueError(
            f"gate/up shape mismatch: {tuple(gate.shape)} != {tuple(up.shape)}"
        )
    if gate.dtype != torch.bfloat16 or up.dtype != torch.bfloat16:
        raise TypeError(
            f"gate and up must both be torch.bfloat16, got {gate.dtype} and {up.dtype}"
        )
    if gate.device != up.device:
        raise ValueError(f"gate/up device mismatch: {gate.device} != {up.device}")
    if not gate.is_contiguous() or not up.is_contiguous():
        raise ValueError("gate and up must both be contiguous")

    try:
        limit_value = float(limit)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"limit must be a real scalar, got {limit!r}") from exc
    if not math.isfinite(limit_value) or limit_value < 0.0:
        raise ValueError(f"limit must be finite and non-negative, got {limit_value}")

    _require_cuda_and_triton((gate, up))
    output = torch.empty_like(gate)
    if gate.numel() == 0:
        return output

    assert triton is not None and _clamped_swiglu_kernel is not None
    grid = (triton.cdiv(gate.numel(), _BLOCK_SIZE),)
    _clamped_swiglu_kernel[grid](
        gate,
        up,
        output,
        gate.numel(),
        LIMIT=limit_value,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )
    return output


def weighted_topk_gather(
    contributions: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Weight and sum top-k contributions in deterministic slot order.

    Args:
        contributions: contiguous BF16 tensor of shape ``[T, K, H]``.
        weights: contiguous FP32 tensor of shape ``[T, K]``.

    Returns:
        Contiguous BF16 tensor of shape ``[T, H]``.  For every token and hidden
        element the kernel starts from FP32 zero and performs
        ``acc += contributions[:, slot].float() * weights[:, slot]`` for slots
        ``0, 1, ..., K - 1``, then casts the accumulator to BF16 once.
    """
    if contributions.ndim != 3:
        raise ValueError(
            f"contributions must have shape [T, K, H], got {tuple(contributions.shape)}"
        )
    if weights.ndim != 2:
        raise ValueError(f"weights must have shape [T, K], got {tuple(weights.shape)}")

    tokens, top_k, hidden_size = contributions.shape
    if weights.shape != (tokens, top_k):
        raise ValueError(f"weights shape {tuple(weights.shape)} != ({tokens}, {top_k})")
    if top_k <= 0:
        raise ValueError(f"top-k dimension must be positive, got {top_k}")
    if hidden_size <= 0:
        raise ValueError(f"hidden dimension must be positive, got {hidden_size}")
    if contributions.dtype != torch.bfloat16:
        raise TypeError(
            f"contributions must be torch.bfloat16, got {contributions.dtype}"
        )
    if weights.dtype != torch.float32:
        raise TypeError(f"weights must be torch.float32, got {weights.dtype}")
    if contributions.device != weights.device:
        raise ValueError(
            "contributions/weights device mismatch: "
            f"{contributions.device} != {weights.device}"
        )
    if not contributions.is_contiguous() or not weights.is_contiguous():
        raise ValueError("contributions and weights must both be contiguous")

    _require_cuda_and_triton((contributions, weights))
    output = torch.empty(
        (tokens, hidden_size),
        dtype=torch.bfloat16,
        device=contributions.device,
    )
    if tokens == 0:
        return output

    assert triton is not None and _weighted_topk_gather_kernel is not None
    grid = (tokens, triton.cdiv(hidden_size, _BLOCK_SIZE))
    _weighted_topk_gather_kernel[grid](
        contributions,
        weights,
        output,
        hidden_size,
        TOP_K=top_k,
        BLOCK_SIZE=_BLOCK_SIZE,
        num_warps=4,
    )
    return output


__all__ = [
    "REGION_BLOCK_SIZE",
    "PROXY_DIM",
    "shared_table_stride",
    "indexer_norm_rope",
    "csa_region_layout",
    "csa_compress_regions",
    "quantize_activations_e4m3",
    "indexer_logits_paged",
    "region_topk_ids",
    "region_topk_pack",
    "build_rope_cache",
    "DSAGeometry",
    "DSALayerCache",
    "Step5SparseIndexer",
    "update_summaries_prefill",
    "update_summaries_decode",
    "act_quant",
    "fp8_gemm",
    "linear_fp8_or_bf16",
    "clamped_swiglu",
    "weighted_topk_gather",
]
