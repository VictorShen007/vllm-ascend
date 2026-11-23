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
"""
This file extends the functionality of linear operations by encapsulating custom
communication groups and forward functions into classes (linear ops).

Current class inheritance structure:
CustomLinearOp
├── CustomColumnParallelOp
│   ├── MLPColumnParallelOp
└── CustomRowParallelOp
│   ├── MLPRowParallelOp
│   ├── OProjRowParallelOp
└── CustomReplicatedOp
How to extend a new linear op? Taking column parallel op as an example:
1. Inherit from CustomColumnParallelOp and create a new class MyColumnParallelOp
2. [Optional] The default communication group is the TP group. If a custom communication group is needed,
   override the comm_group method
3. Override the apply method according to requirements, which will replace the original linear.forward
4. Add selection logic for MyColumnParallelOp in the get_column_parallel_op method, typically based on
   prefix and configuration judgments
Row parallel op follows a similar approach - inherit from RowColumnParallelOp and register the new class in
get_row_parallel_op.
"""

import os
import sys
from functools import lru_cache
from types import SimpleNamespace

import regex as re
import torch
import torch.distributed as dist
import torch_npu
from torch.nn.parameter import Parameter
from vllm.distributed import split_tensor_along_last_dim
from vllm.distributed.parallel_state import get_tp_group
from vllm.logger import logger

from vllm_ascend import envs
from vllm_ascend.distributed.parallel_state import (
    get_mlp_tp_group,
    get_otp_group,
)
from vllm_ascend.utils import (
    enable_dsa_cp,
    mlp_tp_enable,
    oproj_tp_enable,
    shared_expert_dp_enabled,
)


class CustomLinearOp:
    def __init__(self, layer):
        self.layer = layer
        self.bias = None
        self.skip_bias_add = None
        self.return_bias = None
        self.quant_method = None

    # Custom communication group, while determining weight sharding
    @property
    def comm_group(self):
        return get_tp_group()

    @property
    def tp_rank(self):
        return self.comm_group.rank_in_group

    @property
    def tp_size(self):
        return self.comm_group.world_size

    # Update the attributes required by apply(), obtaining them from the layer.
    # Call this after the layer completes its initialization, specifically at the end of layer.init().
    def update_attrs(self):
        if hasattr(self.layer, "bias"):
            self.bias = self.layer.bias
        self.skip_bias_add = self.layer.skip_bias_add
        self.return_bias = self.layer.return_bias
        self.quant_method = self.layer.quant_method
        self.prefix = self.layer.prefix

    def apply_impl(self, input_):
        raise NotImplementedError

    # Replace layer.forward to customize the layer computation process.
    def apply(self, input_):
        output, output_bias = self.apply_impl(input_)
        if not self.return_bias:
            return output
        return output, output_bias


class CustomColumnParallelOp(CustomLinearOp):
    def __init__(self, layer):
        super().__init__(layer)
        self.gather_output = None

    def update_attrs(self):
        super().update_attrs()
        self.gather_output = self.layer.gather_output


class CustomRowParallelOp(CustomLinearOp):
    def __init__(self, layer):
        super().__init__(layer)
        self.reduce_results = None
        self.input_is_parallel = None
        self.input_size_per_partition = None

    def update_attrs(self):
        super().update_attrs()
        self.input_is_parallel = self.layer.input_is_parallel
        self.reduce_results = self.layer.reduce_results
        self.input_size_per_partition = self.layer.input_size_per_partition

    def apply(self, input_):
        output, output_bias = self.apply_impl(input_)

        if not self.return_bias:
            return output
        return output, output_bias

    def get_input_parallel(self, input_: torch.Tensor) -> torch.Tensor:
        if self.input_is_parallel:
            return input_

        split_input = split_tensor_along_last_dim(input_, num_partitions=self.tp_size)
        return split_input[self.tp_rank].contiguous()


class CustomReplicatedOp(CustomLinearOp):
    def apply_impl(self, input_):
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None

        output = self.quant_method.apply(self.layer, input_, bias)
        output_bias = self.bias if self.skip_bias_add else None

        return output, output_bias


class MLPColumnParallelOp(CustomColumnParallelOp):
    def __init__(self, layer):
        super().__init__(layer)

    @property
    def comm_group(self):
        return get_mlp_tp_group()

    def apply_impl(
        self,
        input_: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        bias = self.bias if not self.skip_bias_add else None
        # Matrix multiply.
        assert self.quant_method is not None
        input_parallel = self.comm_group.all_gather(input_, 0)
        output = self.quant_method.apply(self.layer, input_parallel, bias)

        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class MLPRowParallelOp(CustomRowParallelOp):
    def __init__(self, layer):
        super().__init__(layer)

    @property
    def comm_group(self):
        return get_mlp_tp_group()

    def apply_impl(self, input_: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        input_parallel = self.get_input_parallel(input_)

        assert self.quant_method is not None
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.layer.bias
        output_parallel = self.quant_method.apply(self.layer, input_parallel, bias=bias_)
        output = self.comm_group.reduce_scatter(output_parallel, 0)

        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias


class DSV4OProjColumnParallelOp(CustomColumnParallelOp):
    @property
    def comm_group(self):
        return get_otp_group()

    def apply_impl(
        self,
        input_: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self.layer, input_, bias)
        output_bias = self.bias if self.skip_bias_add else None
        return output_parallel, output_bias


class DSV4OProjRowParallelOp(CustomRowParallelOp):
    @property
    def comm_group(self):
        return get_otp_group()

    def apply_impl(
        self,
        input_: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        input_parallel = self.get_input_parallel(input_)
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self.layer, input_parallel, bias=bias_)
        output_bias = self.bias if self.skip_bias_add else None
        return output_parallel, output_bias


class OProjRowParallelOp(CustomRowParallelOp):
    def __init__(self, layer):
        super().__init__(layer)

    @property
    def comm_group(self):
        return get_otp_group()

    def apply_impl(
        self,
        input_: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        input_parallel = self.get_input_parallel(input_)

        # Prepare tensors for all-to-all communication
        local_batch_size = input_parallel.size(0)
        chunk_size = self.input_size_per_partition
        total_batch_size = local_batch_size * self.tp_size

        # Reshape tensor for efficient cross-device transfer:
        # [batch, dim] -> [tp_size, batch, chunk] -> flattened
        send_buf = input_parallel.reshape(-1, self.tp_size, chunk_size).transpose(0, 1).contiguous().view(-1)

        # Create receive buffer
        recv_buf = torch.empty(total_batch_size * chunk_size, dtype=input_parallel.dtype, device=input_parallel.device)

        # Perform all-to-all communication
        dist.all_to_all_single(recv_buf, send_buf, group=self.comm_group.device_group)
        input_parallel = recv_buf.view(total_batch_size, chunk_size)

        # Only fuse bias add for rank 0 to avoid duplicate bias addition in TP>1
        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self.layer, input_parallel, bias=bias_)

        # otp-specific: Combine partial results across devices
        output = self.comm_group.reduce_scatter(output_parallel, dim=0)
        output = output.view(input_.shape[0], self.layer.output_size)

        # Handle bias return based on configuration
        output_bias = self.bias if self.skip_bias_add else None
        return output, output_bias

    def update_attrs(self):
        super().update_attrs()
        self.input_is_parallel = self.layer.input_is_parallel
        self.input_size_per_partition = self.layer.input_size_per_partition


class MMARRowParallelOp(CustomRowParallelOp):
    """Row-parallel GEMM fused with the TP all-reduce (``npu_mm_all_reduce_base``).

    On 910B2C the two-step path (aclnnMatmul -> HCCL all-reduce) serializes the
    cube work and the cross-rank reduction; the fused kernel overlaps them. The
    fused result is bit-identical to GEMM + all-reduce for the Step5 prefill
    shapes (bf16, ND weight). Only the plain unquantized 2-D case is fused;
    quantized layers, bias, 3-D inputs and NZ weights fall back to the original
    GEMM + ``comm_group.all_reduce`` path. Full-attention (DSA) layers are
    fused as well: the DSA impl zeroes the padded tail rows of the attention
    output before ``o_proj``, so no allocator-garbage NaN can reach the fused
    kernel. MTP layers stay on the two-step path (MTP is disabled in the
    validated serving config).
    """

    _SUPPORTED_WORLD_SIZES = (2, 4, 8)
    # AscendUnquantizedLinearMethod is used when quant_config is None; a
    # compressed-tensors checkpoint without a scheme for a layer yields the
    # upstream UnquantizedLinearMethod. Both are plain F.linear over an ND
    # weight, which is what the fused kernel replaces.
    _UNQUANTIZED_METHODS = ("AscendUnquantizedLinearMethod", "UnquantizedLinearMethod")

    def __init__(self, layer):
        super().__init__(layer)
        self._hcom: str | None = None
        self._weight_t: torch.Tensor | None = None
        self._weight_ptr: int | None = None
        self._unavailable = False

    def _prepare(self) -> bool:
        if self._unavailable:
            return False
        weight = self.layer.weight.data
        if self._weight_t is not None and self._weight_ptr == weight.data_ptr():
            return True
        try:
            group = self.comm_group
            if group.world_size not in self._SUPPORTED_WORLD_SIZES:
                raise RuntimeError(
                    f"world_size {group.world_size} is not supported by npu_mm_all_reduce_base"
                )
            device_group = group.device_group
            rank = torch.distributed.get_rank(group=device_group)
            backend = device_group._get_backend(torch.device("npu"))
            self._hcom = backend.get_hccl_comm_name(rank)
            # The fused kernel consumes a (k, n) ND weight. `.t()` is a view,
            # so a data_ptr change (weight reload / EPLB) triggers a rebuild.
            self._weight_t = weight.t()
            self._weight_ptr = weight.data_ptr()
            logger.info_once(
                "MMAR fusion active for row-parallel linears (hcom=%s, world_size=%d)",
                self._hcom,
                group.world_size,
            )
        except Exception as e:  # noqa: BLE001 - degrade to the two-step path
            logger.warning_once(
                "mm_all_reduce fusion unavailable for %s (%s); falling back to GEMM + all_reduce.",
                getattr(self, "prefix", "?"),
                e,
            )
            self._unavailable = True
            return False
        return True

    def _can_fuse(self, input_parallel: torch.Tensor) -> bool:
        if not (self.reduce_results and self.tp_size > 1 and self.bias is None):
            return False
        if input_parallel.dim() != 2 or input_parallel.dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            return False
        if type(self.quant_method).__name__ not in self._UNQUANTIZED_METHODS:
            return False
        weight = self.layer.weight
        if weight.dim() != 2 or weight.dtype != input_parallel.dtype:
            return False
        # NZ weights are only accepted by comm_mode="aiv", which is not what we
        # use here; keep the default ND path. get_npu_format returns a
        # torch_npu Format enum on this stack (Format.ND), so compare by name.
        weight_format = torch_npu.get_npu_format(weight.data)
        if getattr(weight_format, "name", None) not in (None, "ND"):
            return False
        return self._prepare()

    def apply_impl(
        self,
        input_: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        input_parallel = self.get_input_parallel(input_)
        if self._can_fuse(input_parallel):
            if not input_parallel.is_contiguous():
                input_parallel = input_parallel.contiguous()
            output = torch_npu.npu_mm_all_reduce_base(
                input_parallel, self._weight_t, self._hcom, reduce_op="sum"
            )
            return output, None

        bias_ = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self.layer, input_parallel, bias=bias_)
        if self.reduce_results and self.tp_size > 1:
            output = self.comm_group.all_reduce(output_parallel)
        else:
            output = output_parallel
        return output, (self.bias if self.skip_bias_add else None)


class ShardedCPColumnParallelOp(CustomColumnParallelOp):
    @property
    def comm_group(self):
        # fake comm group to bypass tp logic
        return SimpleNamespace(world_size=1, rank_in_group=0, device_group=None)

    def apply_impl(
        self,
        input_,
    ) -> torch.Tensor | tuple[torch.Tensor, Parameter | None]:
        bias = self.bias if not self.skip_bias_add else None
        assert self.quant_method is not None
        output = self.quant_method.apply(self.layer, input_, bias)
        output_bias = self.bias if self.skip_bias_add else None
        if not self.return_bias:
            return output
        return output, output_bias


def _is_shared_expert_layer(prefix: str) -> bool:
    return "shared_experts" in prefix or "shared_expert" in prefix or "share_expert" in prefix


def _get_column_parallel_op(
    prefix, layer
) -> MLPColumnParallelOp | DSV4OProjColumnParallelOp | ShardedCPColumnParallelOp | None:
    if enable_dsa_cp() and ("q_b_proj" in prefix or "kv_b_proj" in prefix):
        return ShardedCPColumnParallelOp(layer)
    if "wo_a" in prefix and oproj_tp_enable():
        return DSV4OProjColumnParallelOp(layer)
    if "gate_up_proj" in prefix and mlp_tp_enable() and not is_moe_layer(prefix):
        return MLPColumnParallelOp(layer)
    return None


def _is_full_attention_layer(prefix: str) -> bool:
    """Whether ``prefix`` belongs to a full-attention (DSA) layer.

    The Step5 DSA prefill path leaves part of the attention output buffer
    uninitialised for short prompts, so ``o_proj`` may consume NaN inputs.
    The two-step path (aclnnMatmul -> HCCL all-reduce) still produces usable
    values for those layers, while ``npu_mm_all_reduce_base`` propagates the
    NaNs into the residual stream and corrupts generation.  Keep full-attention
    layers on the two-step path.
    """
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    if match is None:
        return False
    layer_idx = int(match.group(1))
    try:
        from vllm.config import get_current_vllm_config

        hf_config = get_current_vllm_config().model_config.hf_text_config
        layer_types = getattr(hf_config, "layer_types_with_mtp", None) or getattr(
            hf_config, "layer_types", None
        )
    except Exception:  # noqa: BLE001 - no vllm config (UTs): keep the default
        return False
    if not layer_types:
        return False
    # Mirrors vllm.models.step5.model._get_step5_layer_types: layer indices
    # past the dense stack default to full attention (MTP layers).
    if layer_idx >= len(layer_types):
        return True
    return layer_types[layer_idx] == "full_attention"


def _is_mtp_layer(prefix: str) -> bool:
    """True for layer indices past the dense stack (MTP layers).

    MTP stays on the two-step path in the current serving config (MTP is
    disabled); the DSA padding-tail fix below covers the regular full-attention
    layers, so those can use the fused MM + all-reduce.
    """
    match = re.search(r"(?:^|\.)layers\.(\d+)\.", prefix)
    if match is None:
        return False
    layer_idx = int(match.group(1))
    try:
        from vllm.config import get_current_vllm_config

        hf_config = get_current_vllm_config().model_config.hf_text_config
        layer_types = getattr(hf_config, "layer_types_with_mtp", None) or getattr(
            hf_config, "layer_types", None
        )
    except Exception:  # noqa: BLE001 - no vllm config (UTs): keep the default
        return False
    if not layer_types:
        return False
    return layer_idx >= len(layer_types)


_MMAR_SENTINEL_PRINTED = False


def _get_row_parallel_op(
    prefix, layer
) -> MLPRowParallelOp | OProjRowParallelOp | DSV4OProjRowParallelOp | MMARRowParallelOp | None:
    if "wo_b" in prefix and oproj_tp_enable():
        return DSV4OProjRowParallelOp(layer)
    if "down_proj" in prefix and mlp_tp_enable() and not is_moe_layer(prefix):
        return MLPRowParallelOp(layer)
    if "o_proj" in prefix and oproj_tp_enable():
        return OProjRowParallelOp(layer)
    if envs.VLLM_ASCEND_MM_ALL_REDUCE_FUSION and not _is_mtp_layer(prefix):
        global _MMAR_SENTINEL_PRINTED
        if not _MMAR_SENTINEL_PRINTED:
            _MMAR_SENTINEL_PRINTED = True
            # 坑20：worker 的模块级 logger INFO 会丢；一行 stderr 哨兵确认 env 到达。
            print(
                f"[STEP5_MMAR] row-parallel MM+AR fusion enabled pid={os.getpid()}",
                file=sys.stderr,
                flush=True,
            )
        return MMARRowParallelOp(layer)
    return None


def get_parallel_op(disable_tp, prefix, layer, direct):
    if _is_shared_expert_layer(prefix):
        # Shared-expert weight layout is decoupled from sequence parallelism:
        # only the shared-expert DP switch replicates weights. Models still
        # pass disable_tp=is_sequence_parallel for shared experts, so SP alone
        # must not force replication here.
        if shared_expert_dp_enabled():
            return None, 0, 1
    elif disable_tp:
        return None, 0, 1
    custom_op: (
        MLPColumnParallelOp
        | DSV4OProjColumnParallelOp
        | MLPRowParallelOp
        | OProjRowParallelOp
        | DSV4OProjRowParallelOp
        | MMARRowParallelOp
        | ShardedCPColumnParallelOp
        | None
    ) = None
    if direct == "row":
        custom_op = _get_row_parallel_op(prefix, layer)

    if direct == "column":
        custom_op = _get_column_parallel_op(prefix, layer)

    if custom_op is not None:
        logger.debug(
            "get_parallel_op: prefix=%s, direct=%s -> %s (tp_rank=%d, tp_size=%d)",
            prefix,
            direct,
            type(custom_op).__name__,
            custom_op.tp_rank,
            custom_op.tp_size,
        )
        return custom_op, custom_op.tp_rank, custom_op.tp_size

    return None, get_tp_group().rank_in_group, get_tp_group().world_size


def get_replicated_op(disable_tp, prefix, layer) -> tuple[CustomReplicatedOp | None, int | None, int | None]:
    if disable_tp:
        return None, None, None

    custom_op = CustomReplicatedOp(layer)
    return custom_op, custom_op.tp_rank, custom_op.tp_size


def is_moe_layer(prefix: str) -> bool:
    @lru_cache(maxsize=1)
    def get_moe_params():
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        config = vllm_config.model_config.hf_text_config
        n_routed_experts = getattr(config, "n_routed_experts", 0)
        first_k_dense_replace = getattr(config, "first_k_dense_replace", float("inf"))
        moe_layer_freq = getattr(config, "moe_layer_freq", 1)
        return n_routed_experts, first_k_dense_replace, moe_layer_freq

    match = re.search(r"layers\.(\d+)\.", prefix)
    if match is None:
        return False
    layer_idx = int(match.group(1))

    n_routed_experts, first_k_dense_replace, moe_layer_freq = get_moe_params()

    return n_routed_experts is not None and layer_idx >= first_k_dense_replace and layer_idx % moe_layer_freq == 0
