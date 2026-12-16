#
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
"""STEP5 host-path phase timing (worker side), env-gated, default off.

With PP4 x TP4 + FULL_DECODE_ONLY graphs the device idles ~15 ms per engine
step while the worker host thread prepares the next step.  This module splits
that host time into the execute_model phases (state update / input prep /
attention metadata / forward launch) and the sample_tokens phases (sampler
enqueue / bookkeeping D2H / MTP draft proposal), plus the idle gap between two
worker calls.

Enable with ``VLLM_STEP5_HOST_TIMING=1``; one line per window (default 20
steps) per rank, logged through ``vllm.logger.logger`` (module-level
``init_logger`` INFO is dropped in the worker processes).
"""

from __future__ import annotations

import os
import threading
import time

from contextlib import contextmanager
from functools import wraps

from vllm.logger import logger

_ENABLED = os.environ.get("VLLM_STEP5_HOST_TIMING", "0") == "1"
_WINDOW = max(1, int(os.environ.get("VLLM_STEP5_HOST_TIMING_WINDOW", "20")))
_INSTALLED = False
_PREFIX = "[STEP5 HOST TIMING]"

# method name -> phase key recorded inside execute_model / sample_tokens
_EXEC_PARTS = {
    "_update_states": "update_states",
    "_prepare_inputs": "prepare_inputs",
    "_build_attention_metadata": "build_attn",
    "_preprocess": "preprocess",
    "_model_forward": "model_fwd",
}
_SAMPLE_PARTS = {
    "_sample": "sample_op",
    "_bookkeeping_sync": "bookkeep",
    "propose_draft_token_ids": "draft",
    "_copy_draft_token_ids_to_cpu": "draft_cpu",
}


class _Acc:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.exec = 0.0
        self.sample = 0.0
        self.idle = 0.0
        self.parts: dict[str, float] = {}

    def add(self, key: str, dt: float) -> None:
        self.parts[key] = self.parts.get(key, 0.0) + dt

    def report(self, tag: str) -> None:
        if not self.steps:
            return
        n = self.steps
        parts = " ".join(
            f"{k}={v / n * 1e3:.2f}" for k, v in sorted(self.parts.items())
        )
        logger.info(
            "%s %s steps=%d exec=%.2fms sample=%.2fms idle=%.2fms host=%.2fms "
            "parts[ms/step]: %s",
            _PREFIX,
            tag,
            n,
            self.exec / n * 1e3,
            self.sample / n * 1e3,
            self.idle / n * 1e3,
            (self.exec + self.sample) / n * 1e3,
            parts,
        )
        self.reset()


_ACC = _Acc()
_LAST_SAMPLE_END: float | None = None


@contextmanager
def timer(key: str):
    """No-op unless VLLM_STEP5_HOST_TIMING=1; records into the phase table."""
    if not _ENABLED:
        yield
        return
    t0 = time.perf_counter()
    try:
        yield
    finally:
        _ACC.add(key, time.perf_counter() - t0)


# ---------------------------------------------------------------------------
# TEMP(11-03): per-step timeline, sentinel-dir gated, default off.
#
# Enable with STEP5_TIMELINE_DIR=/tmp/step5_tl (deliberately NOT a VLLM_*
# prefix: VLLM_* env vars are filtered on some worker-spawn paths).  Every
# process on the host shares CLOCK_MONOTONIC, so the CSV timestamps from
# EngineCore / PP workers / the async-output busy-loop thread can be aligned
# after the run without any clock sync.
# ---------------------------------------------------------------------------
_TL_DIR = os.environ.get("STEP5_TIMELINE_DIR", "")
_TL_ON = bool(_TL_DIR)
_TL_SEQ = 0
_TL_FILE = None
_TL_LOCK = threading.Lock()


def tl_next_step() -> int:
    global _TL_SEQ
    _TL_SEQ += 1
    return _TL_SEQ


def tl_mark(step: int, tag: str, t: float | None = None) -> None:
    """Append one timeline row; near-free when STEP5_TIMELINE_DIR is unset."""
    global _TL_FILE
    if not _TL_ON:
        return
    try:
        with _TL_LOCK:
            if _TL_FILE is None:
                os.makedirs(_TL_DIR, exist_ok=True)
                tag_name = _rank_tag().replace(" ", "_").replace("=", "")
                _TL_FILE = open(
                    os.path.join(_TL_DIR, f"{tag_name}.csv"), "w", buffering=1
                )
                _TL_FILE.write("step,tag,t\n")
            t = time.perf_counter() if t is None else float(t)
            _TL_FILE.write(f"{step},{tag},{t:.6f}\n")
    except Exception:
        pass


def _rank_tag() -> str:
    try:
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        return (
            f"pp={get_pp_group().rank_in_group} tp={get_tp_group().rank_in_group}"
            f" pid={os.getpid()}"
        )
    except Exception:
        return f"pid={os.getpid()}"


def _wrap_part(cls, name: str, bucket: str) -> None:
    orig = getattr(cls, name, None)
    if orig is None or getattr(orig, "_step5_timed", False):
        return

    @wraps(orig)
    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            _ACC.add(bucket, time.perf_counter() - t0)

    wrapper._step5_timed = True  # type: ignore[attr-defined]
    setattr(cls, name, wrapper)


def install(cls) -> None:
    """Wrap ``cls`` (NPUModelRunner) methods once; no-op unless enabled."""
    global _INSTALLED
    if not _ENABLED or _INSTALLED:
        return
    _INSTALLED = True

    for name, key in _EXEC_PARTS.items():
        _wrap_part(cls, name, key)
    for name, key in _SAMPLE_PARTS.items():
        _wrap_part(cls, name, key)

    orig_exec = cls.execute_model
    orig_sample = cls.sample_tokens

    @wraps(orig_exec)
    def execute_model(self, *args, **kwargs):
        global _LAST_SAMPLE_END
        t0 = time.perf_counter()
        if _LAST_SAMPLE_END is not None:
            _ACC.idle += t0 - _LAST_SAMPLE_END
            _LAST_SAMPLE_END = None
        try:
            return orig_exec(self, *args, **kwargs)
        finally:
            _ACC.exec += time.perf_counter() - t0
            _ACC.steps += 1
            if _ACC.steps >= _WINDOW:
                _ACC.report(_rank_tag())

    @wraps(orig_sample)
    def sample_tokens(self, *args, **kwargs):
        global _LAST_SAMPLE_END
        t0 = time.perf_counter()
        try:
            return orig_sample(self, *args, **kwargs)
        finally:
            _ACC.sample += time.perf_counter() - t0
            _LAST_SAMPLE_END = time.perf_counter()

    cls.execute_model = execute_model
    cls.sample_tokens = sample_tokens
    logger.info("%s installed (worker) window=%d", _PREFIX, _WINDOW)
