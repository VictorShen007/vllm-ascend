# SPDX-License-Identifier: Apache-2.0
"""Step5 fused expert-range masking for MoE routing weights.

The AllGather dispatcher zeroes the router weights of assignments that are not
owned by this EP rank:

    mask = (topk_ids >= first_expert_idx) & (topk_ids < last_expert_idx)
    topk_weights = topk_weights * mask

On Ascend the eager form is eight tiny aclnn kernels per MoE layer
(Cast/GreaterEqual/Less/LogicalAnd/Mul + their Cast variants, ~14 us per layer
at decode shapes, 20.6 layers per engine step).  Folding it into one Triton
kernel keeps the semantics identical while removing seven launches and the
int64->float promotion round-trip.

The kernel is intentionally a single small program: the production shape is
[num_tokens * topk] = 128 elements.
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_ENABLED = True


def step5_fused_mask_enabled() -> bool:
    return _ENABLED and HAS_TRITON


@triton.jit
def _step5_mask_topk_weights_kernel(
    w_ptr,
    ids_ptr,
    out_ptr,
    n_elem,
    first_expert,
    last_expert,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n_elem
    ids = tl.load(ids_ptr + offs, mask=m, other=-1)
    w = tl.load(w_ptr + offs, mask=m, other=0.0)
    keep = (ids >= first_expert) & (ids < last_expert)
    tl.store(out_ptr + offs, tl.where(keep, w, 0.0), mask=m)


def step5_mask_topk_weights(
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    first_expert: int,
    last_expert: int,
) -> torch.Tensor:
    """Equivalent to ``topk_weights * ((ids >= first) & (ids < last))``."""
    out = torch.empty_like(topk_weights)
    n_elem = topk_weights.numel()
    block = 128
    _step5_mask_topk_weights_kernel[(triton.cdiv(n_elem, block),)](
        topk_weights,
        topk_ids,
        out,
        n_elem,
        int(first_expert),
        int(last_expert),
        BLOCK=block,
    )
    return out


# ---------------------------------------------------------------------------
# Fused MoE token unpermute (STEP5 decode / verify)
#
# ``npu_moe_token_unpermute`` costs ~10 us per MoE layer at the decode shape
# (128 permuted rows, hidden 4096).  Its semantics: the k-th occurrence of
# output row ``r`` in ``sorted_indices`` (ascending position order) receives
# ``permuted[pos] * probs[r, k]``.  With ``topk = 8`` and 16 token rows a
# single Triton program per row scans the 128 sorted indices once, resolves
# the 8 gather positions, and reduces a [topk, BLOCK_D] tile -- no atomics,
# deterministic, ~2-3 us.
# ---------------------------------------------------------------------------
_UNPERMUTE_ENABLED = True


@triton.jit
def _step5_unpermute_kernel(
    perm_ptr,
    idx_ptr,
    probs_ptr,
    out_ptr,
    hidden,
    stride_perm_row,
    stride_probs_row,
    stride_out_row,
    K: tl.constexpr,
    KP: tl.constexpr,
    BLOCK_D: tl.constexpr,
    DCHUNKS: tl.constexpr,
):
    """out[r] = sum_k perm[sorted_indices[r*K + k]] * probs[r, k].

    ``sorted_indices`` is the inverse permutation (one index into the
    permuted rows per (token, slot) pair), matching
    ``npu_moe_token_unpermute``'s contract.
    """
    pid = tl.program_id(0)
    row = pid // DCHUNKS
    chunk = pid % DCHUNKS
    ds = chunk * BLOCK_D + tl.arange(0, BLOCK_D)
    d_ok = ds < hidden
    acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
    for k in tl.static_range(K):
        idx_k = tl.load(idx_ptr + row * K + k).to(tl.int32)
        w_k = tl.load(probs_ptr + row * stride_probs_row + k).to(tl.float32)
        v = tl.load(
            perm_ptr + idx_k * stride_perm_row + ds, mask=d_ok, other=0.0
        ).to(tl.float32)
        acc += v * w_k
    tl.store(
        out_ptr + row * stride_out_row + ds,
        acc.to(out_ptr.dtype.element_ty),
        mask=d_ok,
    )


def step5_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    """Drop-in replacement for ``npu_moe_token_unpermute`` (padded_mode=False)."""
    if not (_UNPERMUTE_ENABLED and HAS_TRITON):
        return None
    if permuted_tokens.dim() != 2 or probs.dim() != 2:
        return None
    n_sorted, hidden = permuted_tokens.shape
    n_tokens, topk = probs.shape
    if n_sorted != n_tokens * topk or n_tokens > 32 or hidden > 8192:
        return None
    out = torch.empty(
        (n_tokens, hidden), device=permuted_tokens.device, dtype=permuted_tokens.dtype
    )
    block_d = 1024
    dchunks = (hidden + block_d - 1) // block_d
    _step5_unpermute_kernel[(n_tokens * dchunks,)](
        permuted_tokens,
        sorted_indices,
        probs,
        out,
        hidden,
        permuted_tokens.stride(0),
        probs.stride(0),
        out.stride(0),
        K=topk,
        KP=max(1, triton.next_power_of_2(topk)),
        BLOCK_D=block_d,
        DCHUNKS=dchunks,
    )
    return out
