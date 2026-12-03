# SPDX-License-Identifier: Apache-2.0
"""Step5 MoE router kernels (fp32 gate GEMM + optional top-k).

The router gate is ``F.linear(x_fp32 [T,4096], w_fp32 [352,4096])`` under
``Step5FP32RouterLinear``.  The 11-28 profile puts ``MatMulV3`` at 16.3us per
layer on the main chain (23 layers/step, 0.37ms/step/stage).  Standalone
msprof: vendor 11.1us, this Triton kernel 7.7us, and the outputs are
*bit-identical* (fp32 accumulate, same K order) -- see
``/workspace/analysis_1128/bench_router.py``.

Hook: ``AscendStep5FusedMoEBlock.forward`` in ``models/step5/model.py``.
Everything is opt-in via ``VLLM_STEP5_TRITON_ROUTER`` (default 0).
"""

import os

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

# Default on since 11-30: bit-identical to the vendor gate at the decode shape
# and cheaper in-graph (MatMulV3 0.367-0.398 -> _router_logits_kernel
# 0.295-0.318 ms/step/stage, prof1130b vs prof1128c). Env =0 reverts.
_ENABLED = os.environ.get("VLLM_STEP5_TRITON_ROUTER", "1") == "1"
_BN = int(os.environ.get("VLLM_STEP5_TRITON_ROUTER_BN", "0") or 0)
_BK = int(os.environ.get("VLLM_STEP5_TRITON_ROUTER_BK", "0") or 0)
_MAX_TOKENS = 32


def router_mm_enabled() -> bool:
    return _ENABLED and HAS_TRITON


def _router_block_m(m: int) -> int:
    """``BLOCK_M`` must cover every row: the kernel has no loop over M."""
    return 16 if m <= 16 else triton.next_power_of_2(m)


@triton.jit
def _router_logits_kernel(
    a_ptr, b_ptr, c_ptr,
    M, N, K,
    sa_m, sa_k, sb_n, sb_k, sc_m, sc_n,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            a_ptr + offs_m[:, None] * sa_m + offs_k[None, :] * sa_k,
            mask=(offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptr + offs_n[None, :] * sb_n + offs_k[:, None] * sb_k,
            mask=(offs_n[None, :] < N) & (offs_k[:, None] < K),
            other=0.0,
        )
        acc += tl.dot(a, b, out_dtype=tl.float32)
    tl.store(
        c_ptr + offs_m[:, None] * sc_m + offs_n[None, :] * sc_n,
        acc,
        mask=(offs_m[:, None] < M) & (offs_n[None, :] < N),
    )


def step5_router_logits(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """``x @ weight.T`` in fp32 for the decode router shape; ``None`` = fallback."""
    if not router_mm_enabled():
        return None
    if x.dim() != 2 or weight.dim() != 2:
        return None
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        return None
    m, k = x.shape
    n, k2 = weight.shape
    if m > _MAX_TOKENS or k != k2 or m == 0 or n == 0:
        return None
    if not (x.is_contiguous() and weight.is_contiguous()):
        return None
    block_n = _BN or (16 if n <= 1024 else 32)
    block_k = _BK or 256
    if k % block_k:
        return None
    # The kernel has no loop over M: BLOCK_M must cover every row or the tail
    # rows are silently left unwritten (out is torch.empty).  The 12-02
    # bucket-32 degeneration traced back here: the capture-32 graph runs with
    # m=32 while BLOCK_M was pinned to 16, so rows 16-31 (half the requests'
    # MTP rows) read stale routing.  16/40/64 buckets were clean because
    # m=16 fits one block and 40/64 fall back to the vendor gate.
    block_m = _router_block_m(m)
    out = torch.empty((m, n), dtype=torch.float32, device=x.device)
    _router_logits_kernel[(triton.cdiv(n, block_n),)](
        x, weight, out, m, n, k,
        x.stride(0), x.stride(1),
        weight.stride(0), weight.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
    )
    return out
