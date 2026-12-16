# SPDX-License-Identifier: Apache-2.0
"""Step5 fused head-wise attention gate (sigmoid + broadcast multiply).

Upstream Step5Attention applies the head-wise gate as

    attn_output = attn_output.view(..., num_heads, head_dim) \
        * extra_dims.unsqueeze(-1).sigmoid()

On Ascend that decomposes into ``aclnnSigmoid`` + ``aclnnMul`` (1.4us + 12.9us
per layer at decode shapes, 21.5 layers per engine step).  The fused kernel
keeps the rounding of the eager form: sigmoid is evaluated in fp32 and rounded
to the gate dtype before the product, which is then rounded to the activation
dtype (matching bf16 mul semantics).
"""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

_ENABLED = True


def step5_head_gate_enabled() -> bool:
    return _ENABLED and HAS_TRITON


@triton.jit
def _step5_head_gate_kernel(
    attn_ptr,
    gate_ptr,
    out_ptr,
    n_rows,
    num_heads,
    head_dim,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0)
    hs = tl.arange(0, BLOCK_H)
    ds = tl.arange(0, BLOCK_D)
    hm = hs < num_heads
    dm = ds < head_dim
    m = hm[:, None] & dm[None, :]

    g = tl.load(gate_ptr + row * num_heads + hs, mask=hm, other=0.0).to(tl.float32)
    g = 1.0 / (1.0 + tl.exp(-g))
    g = g.to(gate_ptr.dtype.element_ty).to(tl.float32)

    base = row.to(tl.int64) * num_heads * head_dim
    offs = base + hs[:, None] * head_dim + ds[None, :]
    a = tl.load(attn_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (a * g[:, None]).to(out_ptr.dtype.element_ty), mask=m)


def step5_head_gate(attn_output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    """``attn_output * sigmoid(gate).unsqueeze(-1)`` fused into one launch.

    ``attn_output`` is ``[rows, num_heads * head_dim]`` (contiguous) and
    ``gate`` is ``[rows, num_heads]``.
    """
    rows = attn_output.shape[0]
    head_dim = attn_output.shape[-1] // gate.shape[-1]
    num_heads = gate.shape[-1]
    out = torch.empty_like(attn_output)
    _step5_head_gate_kernel[(rows,)](
        attn_output,
        gate,
        out,
        rows,
        num_heads,
        head_dim,
        BLOCK_H=triton.next_power_of_2(num_heads),
        BLOCK_D=triton.next_power_of_2(head_dim),
    )
    return out
