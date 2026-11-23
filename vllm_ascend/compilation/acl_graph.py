# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
import os
import weakref
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Any
from unittest.mock import patch

import torch
import torch_npu
import vllm.envs as envs
from vllm.compilation.counter import compilation_counter
from vllm.compilation.cuda_graph import CUDAGraphOptions
from vllm.compilation.monitor import validate_cudagraph_capturing_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import BatchDescriptor, get_forward_context
from vllm.logger import logger
from vllm.platforms import current_platform

from vllm_ascend.ascend_forward_context import _EXTRA_CTX

from ..utils import vllm_version_is, weak_ref_tensors

_acl_graph_wrappers: weakref.WeakSet[Any] = weakref.WeakSet()
_STREAM_RESOURCE_ERROR_CODE = "207008"
_STREAM_RESOURCE_ERROR_MARKERS = (
    "insufficient_stream_resources",
    "stream resources are insufficient",
)
_OLD_HDK_CAPTURE_ERROR_MARKERS = ("alloc sq cq fail",)


def _is_stream_resource_capture_error(exc: RuntimeError) -> bool:
    message = str(exc)
    lowered_message = message.lower()
    has_error_code = _STREAM_RESOURCE_ERROR_CODE in message
    has_stream_resource_marker = any(marker in lowered_message for marker in _STREAM_RESOURCE_ERROR_MARKERS)
    return has_stream_resource_marker or (has_error_code and "stream resource" in lowered_message)


def _is_old_hdk_capture_error(exc: RuntimeError) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _OLD_HDK_CAPTURE_ERROR_MARKERS)


@dataclasses.dataclass
class ACLGraphEntry:
    batch_descriptor: BatchDescriptor
    aclgraph: torch.npu.NPUGraph | None = None
    output: Any | None = None

    # for aclgraph debugging, track the input addresses
    # during capture, and check if they are the same during replay
    input_addresses: list[int] | None = None


def _maybe_dump_aclgraph(aclgraph: torch.npu.NPUGraph, entry: "ACLGraphEntry") -> None:
    """S1 诊断（从我们 60ms 树移植，10-28 方法）：导出 captured graph JSON。

    仅 ``VLLM_STEP5_GRAPH_DUMP_PATH`` 设置时生效；用于比对 target/draft 图内
    HCCL task 的 notify id 序列（图内集合通信错序会表现为某个 SignalWait
    永远等不到对应的 SignalRecord）。
    """
    dump_root = os.environ.get("VLLM_STEP5_GRAPH_DUMP_PATH")
    if not dump_root:
        return
    try:
        os.makedirs(dump_root, exist_ok=True)
        desc = entry.batch_descriptor
        kind = "draft" if _EXTRA_CTX.is_draft_model else "target"
        try:
            grank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        except Exception:
            grank = -1
        fname = (
            f"graph_rank{grank:02d}_{kind}"
            f"t{desc.num_tokens}_r{desc.num_reqs}_u{int(desc.uniform)}.json"
        )
        path = os.path.join(dump_root, fname)
        aclgraph.debug_dump(path)
        logger.info("ACL graph dumped to %s", path)
    except Exception as exc:  # pragma: no cover - diagnostics only
        logger.warning("ACL graph debug_dump failed: %r", exc)


class ACLGraphWrapper:
    """Wraps a runnable to add acl graph capturing and replaying ability. And
    provide attribute access to the underlying `runnable` via `__getattr__`.

    The workflow of this wrapper in the aclgraph dispatching is as follows:
    1. At initialization, a runtime mode is assigned to the wrapper (FULL or
    PIECEWISE).
    2. At runtime, the wrapper receives a runtime_mode and a
    batch_descriptor(key) from the forward context and blindly trust them
    for aclgraph dispatching.
    3. If runtime_mode is NONE or runtime_mode does not match the mode of the
    wrapper, just call the runnable directly.
    4. Otherwise, i.e., the runtime_mode matches the mode of the wrapper,
    the wrapper will perform aclgraph capture(if key does not exist, create
    a new entry and cache it) or replay (if key exists in the cache).

    Note: ACLGraphWrapper does not store persistent buffers or copy any
    runtime inputs into that buffers for replay. We assume implementing them
    is done outside of the wrapper. That is because we do not make any
    assumption on the dynamic shape (batch size) of the runtime inputs, as a
    trade-off for staying orthogonal to compilation logic. Nevertheless,
    tracing and checking the input addresses to be consistent during replay is
    guaranteed when VLLM_LOGGING_LEVEL == "DEBUG".
    """

    def __init__(
        self,
        runnable: Callable,
        vllm_config: VllmConfig,
        runtime_mode: CUDAGraphMode,
        cudagraph_options: CUDAGraphOptions | None = None,
        *,
        use_eagle: bool = False,
        enable_enpu: bool = False,
    ):
        self.runnable = runnable
        self.vllm_config = vllm_config
        self.runtime_mode = runtime_mode
        self.compilation_config = vllm_config.compilation_config

        self.first_run_finished = False
        self.is_debugging_mode = envs.VLLM_LOGGING_LEVEL == "DEBUG"
        self._runnable_str = str(runnable) if self.is_debugging_mode else None

        # assert runtime_mode is not NONE(no aclgraph), otherwise, we don't
        # need to initialize a ACLGraphWrapper.
        assert self.runtime_mode != CUDAGraphMode.NONE
        self.graph_pool = current_platform.get_global_graph_pool()

        if cudagraph_options is None:
            cudagraph_options = CUDAGraphOptions()
        self.aclgraph_options = cudagraph_options
        # the entries for different batch descriptors that we need to capture
        # aclgraphs for.
        self.concrete_aclgraph_entries: dict[BatchDescriptor, ACLGraphEntry] = {}
        self.enable_enpu = enable_enpu
        self.use_eagle = use_eagle
        _acl_graph_wrappers.add(self)

    def __getattr__(self, key: str):
        # allow accessing the attributes of the runnable.
        # allow accessing the attributes of the runnable.
        if hasattr(self.runnable, key):
            return getattr(self.runnable, key)
        if self.is_debugging_mode:
            raise AttributeError(
                f"Attribute {key} not exists in the runnable of aclgraph wrapper: {self._runnable_str}"
            )
        raise AttributeError(f"Attribute {key} not found. Set VLLM_LOGGING_LEVEL=DEBUG for more details.")

    def unwrap(self) -> Callable:
        # in case we need to access the original runnable.
        return self.runnable

    def __call__(self, *args, **kwargs):
        forward_context = get_forward_context()
        batch_descriptor = forward_context.batch_descriptor
        aclgraph_runtime_mode = forward_context.cudagraph_runtime_mode

        if aclgraph_runtime_mode == CUDAGraphMode.NONE or aclgraph_runtime_mode != self.runtime_mode:
            # CUDAGraphMode.NONE could mean the profile run, a warmup run, or
            # running without aclgraphs.
            # We do not trigger capture/replay if the runtime mode is not
            # matches. This enables properly dispatching to the correct
            # CUDAGraphWrapper when nesting multiple instances with different
            # runtime modes.
            return self.runnable(*args, **kwargs)

        if batch_descriptor not in self.concrete_aclgraph_entries:
            # create a new entry for this batch descriptor
            self.concrete_aclgraph_entries[batch_descriptor] = ACLGraphEntry(batch_descriptor=batch_descriptor)

        entry = self.concrete_aclgraph_entries[batch_descriptor]

        if entry.aclgraph is None:
            if self.aclgraph_options.debug_log_enable:
                # Since we capture aclgraph for many different shapes and
                # capturing is fast, we don't need to log it for every
                # shape. E.g. we only log it for the first subgraph in
                # piecewise mode.
                logger.debug("Capturing a aclgraph on (%s,%s)", self.runtime_mode.name, entry.batch_descriptor)
            # validate that aclgraph capturing is legal at this point.
            validate_cudagraph_capturing_enabled()

            input_addresses = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]
            entry.input_addresses = input_addresses
            aclgraph = torch.npu.NPUGraph()

            with ExitStack() as stack:
                if self.aclgraph_options.gc_disable:
                    # during every model forward for piecewise aclgraph
                    # mode, we will capture many pieces of aclgraphs
                    # (roughly one per layer). running gc again and again
                    # across layers will make the aclgraph capture very slow.
                    # therefore, we only run gc for the first graph,
                    # and disable gc for the rest of the graphs.
                    stack.enter_context(patch("gc.collect", lambda: None))
                    stack.enter_context(patch("torch.npu.empty_cache", lambda: None))

                # mind-exploding: carefully manage the reference and memory.

                # Sync offloader's copy stream before capture.
                # Ensure any pre-capture prefetches from offloader are complete.
                from vllm.model_executor.offloader.base import get_offloader

                get_offloader().sync_prev_onload()
                forward_context.capturing = True
                try:
                    # S1（从我们 60ms 树移植）：VLLM_ASCEND_CAPTURE_RELAXED=1 用 RELAXED 捕获模式，
                    # 允许 triton launcher 的同步 rtMemcpy（如 _prepare_indexer_segments_scan 的参数上传）
                    # 在捕获期执行，否则报 107030 EE1016（GLOBAL 模式禁止 host-copy）。
                    capture_error_mode = (
                        "relaxed"
                        if os.environ.get("VLLM_ASCEND_CAPTURE_RELAXED", "0") == "1"
                        else "global"
                    )
                    with torch.npu.graph(aclgraph, pool=self.graph_pool,
                                         capture_error_mode=capture_error_mode):
                        # `output` is managed by pytorch's aclgraph pool
                        output = self.runnable(*args, **kwargs)
                        # Join offloader's copy stream after forward to avoid
                        # unjoined stream error. The last layer's start_prefetch
                        # forks copy_stream, but wait_prefetch only happens in
                        # the next forward pass.
                        get_offloader().join_after_forward()
                        if self.aclgraph_options.weak_ref_output:
                            # by converting it to weak ref,
                            # the original `output` will immediately be released
                            # to save memory. It is only safe to do this for
                            # the last graph in piecewise aclgraph mode, because
                            # the output of the last graph will not be used by
                            # any other acl graph.
                            output = weak_ref_tensors(output)
                except RuntimeError as exc:
                    if _is_old_hdk_capture_error(exc):
                        raise RuntimeError(
                            "ACL graph capture failed with an old Ascend HDK/CANN stack "
                            "signature (`Alloc sq cq fail`). Please upgrade Ascend HDK to "
                            "25.5.1 or later and use the matching CANN stack.\n"
                            f"Original error:\n{exc}"
                        ) from exc
                    elif _is_stream_resource_capture_error(exc):
                        raise RuntimeError(
                            "ACL graph capture failed with a known stream-resource exhaustion "
                            "signature. Consider reducing cudagraph_capture_sizes, lowering "
                            "max_cudagraph_capture_size, preferring FULL or FULL_DECODE_ONLY for "
                            "mostly uniform decode workloads, or temporarily disabling graph mode "
                            "to confirm the failure is capture-related.\n"
                            f"Original error:\n{exc}"
                        ) from exc
                    raise

            # S1 诊断（从我们 60ms 树移植，10-28 方法）：导出 captured graph JSON，
            # 用于比对 target/draft 图内 HCCL task 的 notify id 序列。
            # 仅 VLLM_STEP5_GRAPH_DUMP_PATH 设置时生效（默认关）。
            _maybe_dump_aclgraph(aclgraph, entry)

            # here we always use weak ref for the workspaces
            # to save memory
            global _graph_params
            global _draft_graph_params
            global _draft_graph_prefill_params
            weak_ref_workspaces(_graph_params)
            weak_ref_workspaces(_draft_graph_params)
            weak_ref_workspaces(_draft_graph_prefill_params)

            # here we always use weak ref for the output
            # to save memory
            entry.output = weak_ref_tensors(output)
            entry.aclgraph = aclgraph

            compilation_counter.num_cudagraph_captured += 1

            # important: we need to return the output, rather than
            # the weak ref of the output, so that pytorch can correctly
            # manage the memory during acl graph capture
            return output

        if self.is_debugging_mode:
            # check if the input addresses are the same
            new_input_addresses = [x.data_ptr() for x in args if isinstance(x, torch.Tensor)]
            assert new_input_addresses == entry.input_addresses, (
                f"Input addresses for aclgraphs are different "
                f"during replay. Expected {entry.input_addresses}, "
                f"got {new_input_addresses}"
            )

        logger.info_once("Replaying aclgraph")
        # In async scheduling or multi-threaded (MT) scenarios, it is possible that
        # the CPU's record event (from update_attn_params) for the iteration i completes
        # before the grph replay of iteration i-1.
        # To ensure proper ordering, we must call synchronize here before replaying,
        # so that update_attn_params only executes after the previous graph replay has fully completed.
        # If we do not in main model and in full-graph mode when using merge-eagle-graph,
        # we do not need to synchronize.
        # When enable_enpu is on, model_runner orders update vs replay; skip here.
        # When FULL + EAGLE draft (merge path), replay does not need this barrier.
        is_draft_eagle = _EXTRA_CTX.is_draft_model and self.use_eagle
        need_sync = self.runtime_mode == CUDAGraphMode.FULL and not is_draft_eagle
        # S1（从我们 60ms 树移植）：FULL_DECODE_ONLY 本身不进入上面的 barrier，但
        # async input/param 更新会和 replay 竞争（实测：MTE invalid-GM trap 或输出静默退化）。
        # 因此图回放默认 ON barrier；只有实验时才设 VLLM_STEP5_GRAPH_REPLAY_SYNC=0。
        if os.environ.get("VLLM_STEP5_GRAPH_REPLAY_SYNC", "1") == "1":
            need_sync = True
        _replay_role = "draft" if _EXTRA_CTX.is_draft_model else "target"
        # S3（60ms 树出货值 = 0）：draft 图回放前的 host sync 默认去掉（target 保留
        # barrier）。=1 恢复旧行为。
        if (
            _replay_role == "draft"
            and os.environ.get("VLLM_STEP5_DRAFT_REPLAY_SYNC", "0") == "0"
        ):
            need_sync = False
        # S1 诊断（默认关）：把 replay 的四个阶段按 rank 落到文件，用来区分
        # "卡在 barrier（上一步没跑完）" 和 "卡在 replay 内部（图内依赖/通信）"。
        # VLLM_STEP5_REPLAY_TRACE=<dir> 时生效，每进程一个文件。
        _trace_dir = os.environ.get("VLLM_STEP5_REPLAY_TRACE")
        _trace_fh = None
        if _trace_dir:
            try:
                os.makedirs(_trace_dir, exist_ok=True)
                _trace_fh = open(
                    os.path.join(_trace_dir, f"replay_{os.getpid()}.log"), "a", buffering=1
                )
            except Exception:
                _trace_fh = None

        def _tr(tag):
            if _trace_fh is None:
                return
            try:
                import time as _t

                _trace_fh.write(f"{_t.time():.3f} {tag}\n")
            except Exception:
                pass

        _tr(f"pre_sync role={_replay_role} need_sync={need_sync} tok={entry.batch_descriptor.num_tokens}")
        if not self.enable_enpu and need_sync:
            if os.environ.get("VLLM_STEP5_REPLAY_SYNC_ALL", "0") == "1":
                torch.npu.synchronize()
            else:
                torch.npu.current_stream().synchronize()
        _tr("post_sync")
        entry.aclgraph.replay()
        _tr("post_replay")
        # S1 卡点定位（11-17）：实测 PP0 的 replay 在设备侧永不结束
        # （AICore 0%，plog stream_id=2 sqHead 停在图的 ~1/3）。
        # VLLM_STEP5_REPLAY_TAIL_SYNC=1 在 replay 后立刻把设备等空，
        # 用来区分"图内卡死"与"replay 之后还有未完成工作"。
        if os.environ.get("VLLM_STEP5_REPLAY_TAIL_SYNC", "0") == "1":
            _tr("tail_sync_begin")
            torch.npu.synchronize()
            _tr("tail_sync_end")
        return entry.output


def weak_ref_workspaces(params):
    if params is None:
        return
    for num_tokens in params.workspaces:
        if params.workspaces[num_tokens] is None:
            continue
        params.workspaces[num_tokens] = weak_ref_tensors(params.workspaces[num_tokens])


def update_full_graph_params(
    attn_backend,
    update_stream,
    forward_context,
    num_tokens,
    vllm_config,
    speculative_config=None,
    draft_attn_metadatas=None,
):
    if vllm_version_is("0.27.1"):
        impl_cls = attn_backend.get_impl_cls()
        impl_cls.update_graph_params(
            update_stream,
            forward_context,
            num_tokens,
            vllm_config,
            speculative_config,
            draft_attn_metadatas=draft_attn_metadatas,
        )
    else:
        # vLLM >= 0.27.1 (main) makes get_current_vllm_config() raise
        # AssertionError outside set_current_vllm_config(); the SFA backend
        # resolution in get_impl_cls() needs the config.
        from vllm.config import set_current_vllm_config

        with set_current_vllm_config(vllm_config):
            impl_cls = attn_backend.get_impl_cls()
            impl_cls.update_graph_params(
                update_stream,
                forward_context,
                num_tokens,
                vllm_config,
                speculative_config,
                draft_attn_metadatas=draft_attn_metadatas,
            )


@dataclass
class GraphParams:
    events: dict[int, list[torch.npu.ExternalEvent]]
    workspaces: dict[int, torch.Tensor]
    handles: dict[int, list[torch_npu._C._NPUTaskGroupHandle]]
    attn_params: dict[int, list[tuple]]


_graph_params: GraphParams | None = None


def set_graph_params(aclgraph_capture_sizes: list[int]):
    global _graph_params
    if _graph_params is not None:
        raise ValueError("Graph parameters have already been set!")
    _graph_params = GraphParams(
        {size: [] for size in aclgraph_capture_sizes},
        {size: None for size in aclgraph_capture_sizes},
        {size: [] for size in aclgraph_capture_sizes},
        {size: [] for size in aclgraph_capture_sizes},
    )


def update_graph_params_workspaces(num_tokens: int, workspace: torch.Tensor):
    global _graph_params
    if _graph_params is not None:
        _graph_params.workspaces[num_tokens] = workspace


def get_graph_params():
    return _graph_params


_draft_graph_params: GraphParams | None = None


def set_draft_graph_params(aclgraph_capture_sizes: list[int]):
    global _draft_graph_params
    if _draft_graph_params is not None:
        raise ValueError("DraftGraph parameters have already been set!")
    _draft_graph_params = GraphParams(
        {size: [] for size in aclgraph_capture_sizes},
        {size: None for size in aclgraph_capture_sizes},
        {size: [] for size in aclgraph_capture_sizes},
        {size: [] for size in aclgraph_capture_sizes},
    )


def update_draft_graph_params_workspaces(num_tokens: int, workspace: Any):
    global _draft_graph_params
    if _draft_graph_params is not None:
        _draft_graph_params.workspaces[num_tokens] = workspace


def get_draft_graph_params():
    return _draft_graph_params


_draft_graph_prefill_params: GraphParams | None = None


def set_draft_graph_prefill_params(aclgraph_capture_sizes: list[int]):
    global _draft_graph_prefill_params
    if _draft_graph_prefill_params is not None:
        raise ValueError("DraftGraph preill parameters have already been set!")
    _draft_graph_prefill_params = GraphParams(
        {size: [] for size in aclgraph_capture_sizes},
        {size: None for size in aclgraph_capture_sizes},
        {size: [] for size in aclgraph_capture_sizes},
        {size: [] for size in aclgraph_capture_sizes},
    )


def update_draft_graph_prefill_params_workspaces(num_tokens: int, workspace: Any):
    global _draft_graph_prefill_params
    if _draft_graph_prefill_params is not None:
        _draft_graph_prefill_params.workspaces[num_tokens] = workspace


def get_draft_graph_prefill_params():
    return _draft_graph_prefill_params
