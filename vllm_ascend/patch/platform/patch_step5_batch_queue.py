#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
"""Override ``VllmConfig.max_concurrent_batches`` for STEP5 (env-gated).

With V2 model runner + async scheduling + PP the engine keeps
``pp_size + 1`` batches in flight and pops one per engine step.  On this stack
the popped batch lands exactly on the pipeline-latency edge once every
4-5 steps and the engine stalls ~7-8 ms waiting for its sampled tokens; the
stall is visible as one 22-23 ms engine step among four ~15 ms ones, and since
ITL spans four consecutive steps it dominates the p50.

Giving the queue more slack (more batches in flight) moves the pop away from
the latency edge.  The extra in-flight batches only cost KV blocks that the
cache already has (``max_in_flight_tokens``).

Activation: ``VLLM_STEP5_MAX_CONCURRENT_BATCHES``.  When ``VLLM_STEP5_PP_SHM``
is on (default on this tree) the default depth is 6 (11-30 定版；5 = 旧默认，
0 = upstream).  Values <= 0 fall back to vLLM's computed value.
"""

from __future__ import annotations

import os

from functools import wraps

from vllm.logger import logger

_APPLIED = False


def _step5_pp_shm_on() -> bool:
    """S2 master switch; the queue-depth overrides follow it.

    ``VLLM_STEP5_PP_SHM=0`` therefore restores the upstream engine behaviour
    (queue depth = pp_size, MessageQueue ring = 10) in one go.
    """
    return os.environ.get("VLLM_STEP5_PP_SHM", "1") != "0"


def _batches_default() -> int:
    # 11-30 用户拍板默认 6（历史 −0.7ms；KV 356,161→311,932，仍高于
    # 16×16K 的 262k 下限）。env=0 回退上游；5 可显式回退旧默认。
    return 6 if _step5_pp_shm_on() else 0


def _apply() -> None:
    global _APPLIED
    if _APPLIED:
        return
    try:
        value = int(
            os.environ.get("VLLM_STEP5_MAX_CONCURRENT_BATCHES", str(_batches_default()))
            or "0"
        )
    except ValueError:
        return
    if value <= 0:
        return
    _APPLIED = True

    from vllm.config import VllmConfig

    if getattr(VllmConfig.max_concurrent_batches, "_step5_override", False):
        return

    original = VllmConfig.max_concurrent_batches

    def _max_concurrent_batches(self) -> int:
        try:
            override = int(
                os.environ.get(
                    "VLLM_STEP5_MAX_CONCURRENT_BATCHES", str(_batches_default())
                )
                or "0"
            )
        except ValueError:
            override = 0
        if override > 0:
            return override
        return original.fget(self)

    _max_concurrent_batches._step5_override = True  # type: ignore[attr-defined]
    VllmConfig.max_concurrent_batches = property(_max_concurrent_batches)
    logger.info(
        "STEP5 max_concurrent_batches override enabled: %d", value
    )


_apply()

def _apply_mq_chunks() -> None:
    """Optionally deepen the executor's shm scheduler-output ring.

    ``MessageQueue`` defaults to ``max_chunks=10``; a deep PP pipeline can
    outrun a straggling worker and make the engine's dispatch write block.
    Activation: ``VLLM_STEP5_MQ_MAX_CHUNKS`` (default 16 when
    ``VLLM_STEP5_PP_SHM`` is on, 0 = upstream 10 otherwise).
    """
    try:
        chunks = int(
            os.environ.get(
                "VLLM_STEP5_MQ_MAX_CHUNKS", "16" if _step5_pp_shm_on() else "0"
            )
            or "0"
        )
    except ValueError:
        return
    if chunks <= 0:
        return
    from vllm.distributed.device_communicators.shm_broadcast import MessageQueue

    orig = MessageQueue.__init__
    if getattr(orig, "_step5_mq_chunks", False):
        return

    @wraps(orig)
    def _init(self, *args, **kwargs):
        kwargs.setdefault("max_chunks", chunks)
        return orig(self, *args, **kwargs)

    _init._step5_mq_chunks = True  # type: ignore[attr-defined]
    MessageQueue.__init__ = _init
    logger.info("STEP5 shm ring max_chunks override: %d", chunks)


_apply_mq_chunks()
