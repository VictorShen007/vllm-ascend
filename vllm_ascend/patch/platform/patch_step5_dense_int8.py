# SPDX-License-Identifier: Apache-2.0
"""On-the-fly W8A8-dynamic quantization for Step5's unquantized Linears.

The step5-preview-b-int8 checkpoint only quantizes the routed MoE experts
(``model.layers.*.moe.experts``); every attention/MLP/shared-expert linear is
bf16.  On 910B2C decode is weight-bandwidth bound, and the profile
(``prof_1031d``, PP3) shows ``aclnnMatmul_MatMulV2`` at ~2.2 ms/step on the
main stream -- half of which is pure bf16 weight traffic.

This patch converts eligible unquantized linear layers **at weight-load time**
(runs once per worker, ~1.5 GB per PP stage) into the same int8 per-channel
layout the compressed-tensors W8A8 path uses, then swaps the layer's quant
method to ``AscendW8A8DynamicLinearMethod`` (per-token dynamic activation
quant + per-channel int8 weights, exactly the scheme the MoE experts already
run).  No checkpoint re-processing is needed.

Gated by ``VLLM_STEP5_DENSE_INT8`` (default 0):

* 0 -- off, byte-identical to upstream behaviour
* 1 -- attention qkv/o + dense MLP (skips router gate, indexer projections,
       shared expert, lm_head)
* 2 -- additionally the shared expert linears (they then take the fused
       ``npu_dequant_swiglu_quant`` int8 path in AscendSharedExperts)
* 3 -- additionally lm_head / MTP shared head (largest single matmul)

Excluded regardless of level: the router ``.gate`` (fp32 router logits) and
any layer with ``precast_fp32_weight`` / a bias.

Measured note (2026-10-31, ``bench_w4a16_dense.py``): weight-only W8A16 and
per-group W4A16 (``npu_weight_quant_batchmatmul``) are *slower* than the bf16
MatMul on 910B2C for these decode shapes (bf16 already streams at ~1.45 TB/s;
quantised kernels reach far less), and the NZ int4 path is slower still.
Do not pursue weight-only quantisation for the dense linears on this stack.
"""

import os

import torch
import torch_npu
from vllm.logger import logger

from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod
from vllm_ascend.quantization.methods.w8a8.w8a8_dynamic import (
    AscendW8A8DynamicLinearMethod,
)
from vllm_ascend.utils import maybe_trans_nz

_LEVEL = int(os.environ.get("VLLM_STEP5_DENSE_INT8", "0") or "0")
_INSTALLED = False
_STATS = {"converted": 0, "skipped": 0}


def _is_lm_head(prefix: str) -> bool:
    return (
        prefix.endswith("lm_head")
        or prefix.endswith(".head")
        or prefix == "head"
        or "shared_head" in prefix
    )


def _eligible(layer: torch.nn.Module) -> bool:
    prefix = getattr(layer, "prefix", "") or ""
    if prefix.endswith(".gate"):
        # Router gate: fp32 logits are a hard requirement of this model.
        return False
    if prefix.startswith(("vision_model", "vit_large_projector")):
        # VL checkpoints: the vision tower and its projector are decode-neutral
        # (they run once per image in the encoder) and image features are more
        # sensitive to per-channel weight rounding than text logits.
        return False
    if getattr(layer, "precast_fp32_weight", False):
        return False
    if "indexer" in prefix:
        # DSA indexer projections drive the top-k region selection; keep the
        # checkpoint's bf16 numerics for the first experiment.
        return False
    if _is_lm_head(prefix):
        return _LEVEL >= 3
    if "share_expert" in prefix:
        return _LEVEL >= 2
    weight = getattr(layer, "weight", None)
    if weight is None or weight.dim() != 2 or weight.dtype != torch.bfloat16:
        return False
    if getattr(layer, "bias", None) is not None:
        return False
    out_features, in_features = weight.shape
    if min(out_features, in_features) < 128:
        return False
    return True


def _convert(layer: torch.nn.Module) -> None:
    weight = layer.weight.data.to(torch.float32)
    amax = weight.abs().amax(dim=1)
    scale = (amax / 127.0).clamp_min(1e-8)
    quantized = torch.round(weight / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    # Same layout the compressed-tensors W8A8 path produces: int8 [in, out]
    # (optionally NZ) weight + per-output-channel [out] scale.
    quantized = maybe_trans_nz(quantized.transpose(0, 1).contiguous())
    layer.weight = torch.nn.Parameter(quantized, requires_grad=False)
    scale = scale.flatten().to(torch.bfloat16)
    layer.weight_scale = torch.nn.Parameter(scale, requires_grad=False)
    layer.weight_scale_fp32 = scale.to(torch.float32)
    layer.weight_offset = torch.nn.Parameter(
        torch.zeros_like(scale), requires_grad=False
    )
    layer.quant_method = AscendW8A8DynamicLinearMethod()
    _STATS["converted"] += 1
    prefix = getattr(layer, "prefix", "") or ""
    if _is_lm_head(prefix) or "eh_proj" in prefix:
        print(f"[STEP5-DENSE-INT8] converted {prefix} -> W8A8 {tuple(layer.weight.shape)}", flush=True)


def apply_patch() -> None:
    global _INSTALLED
    if _INSTALLED or _LEVEL <= 0:
        return
    original = AscendUnquantizedLinearMethod.process_weights_after_loading
    def process_weights_after_loading(self, layer):
        if _eligible(layer):
            _convert(layer)
            return
        _STATS["skipped"] += 1
        prefix = getattr(layer, "prefix", "") or ""
        if _is_lm_head(prefix) or "eh_proj" in prefix or "shared_head" in prefix:
            w = getattr(layer, "weight", None)
            print(
                f"[STEP5-DENSE-INT8] SKIP {prefix}: dtype={getattr(w, 'dtype', None)} "
                f"dim={getattr(w, 'dim', lambda: None)()} bias={getattr(layer, 'bias', None) is not None}",
                flush=True,
            )
        return original(self, layer)

    AscendUnquantizedLinearMethod.process_weights_after_loading = process_weights_after_loading

    # ``ParallelLMHead`` is a VocabParallelEmbedding and therefore never goes
    # through the Linear method above: vLLM resolves it with
    # ``UnquantizedEmbeddingMethod``.  Convert it here so the (target and MTP)
    # lm_head matmuls also run int8; both are the single largest weight reads
    # of the decode step.  Guarded to lm_head prefixes only, so the token
    # embedding table is never touched.
    if _LEVEL >= 3:
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            ParallelLMHead,
            UnquantizedEmbeddingMethod,
        )

        original_emb = UnquantizedEmbeddingMethod.process_weights_after_loading

        def process_weights_after_loading_emb(self, layer):
            # NOTE: VocabParallelEmbedding does not keep ``prefix`` on the
            # module, so the lm_head has to be recognised by type instead.
            # ``ParallelLMHead`` is the output head only (its ``forward``
            # raises); token embedding tables stay unquantized.
            weight = getattr(layer, "weight", None)
            if (
                isinstance(layer, ParallelLMHead)
                and weight is not None
                and weight.dim() == 2
                and weight.dtype == torch.bfloat16
                and getattr(layer, "bias", None) is None
            ):
                _convert(layer)
                print(
                    f"[STEP5-DENSE-INT8] converted (lm_head) {type(layer).__name__} "
                    f"-> W8A8 {tuple(layer.weight.shape)}",
                    flush=True,
                )
                return
            return original_emb(self, layer)

        UnquantizedEmbeddingMethod.process_weights_after_loading = (
            process_weights_after_loading_emb
        )

    _INSTALLED = True
    logger.info(
        "[STEP5-DENSE-INT8] on-the-fly W8A8 linear quantization enabled level=%d",
        _LEVEL,
    )


apply_patch()
