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
"""STEP5 EngineCore-side step timing, env-gated, default off.

The worker-side split lives in ``vllm_ascend/worker/step5_host_timing.py``.
This half attributes the EngineCore thread: total step time, scheduler time
and output-processing time.  The remainder (total - schedule - update) is the
dispatch + ``future.result()`` block, i.e. waiting for the worker/device.

Enable with ``VLLM_STEP5_HOST_TIMING=1``.
"""

from __future__ import annotations

import os
import time

from collections import deque

from functools import wraps

from vllm.logger import logger
from vllm_ascend.worker.step5_host_timing import (  # TEMP(11-03): step timeline
    tl_mark as _tl_mark,
    tl_next_step as _tl_next,
)

_ENABLED = os.environ.get("VLLM_STEP5_HOST_TIMING", "0") == "1"
_WINDOW = max(1, int(os.environ.get("VLLM_STEP5_HOST_TIMING_WINDOW", "20")))
_PREFIX = "[STEP5 ENGINE TIMING]"
_APPLIED = False


class _Acc:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.steps = 0
        self.total = 0.0
        self.schedule = 0.0
        self.update = 0.0
        self.post = 0.0

    def report(self) -> None:
        n = self.steps
        if not n:
            return
        block = self.total - self.schedule - self.update - self.post
        logger.info(
            "%s pid=%d steps=%d total=%.2fms schedule=%.2fms update_out=%.2fms "
            "post_step=%.2fms block+dispatch=%.2fms",
            _PREFIX,
            os.getpid(),
            n,
            self.total / n * 1e3,
            self.schedule / n * 1e3,
            self.update / n * 1e3,
            self.post / n * 1e3,
            block / n * 1e3,
        )
        self.reset()


_ACC = _Acc()

# TEMP(11-10): per-step scheduled-token count, recorded on the same timeline
# step as the engine marks.  ``total_num_scheduled_tokens`` is the number of
# rows the target model verifies this step (1 + accepted-path drafts per req),
# so it explains the period swing between consecutive engine steps.
_SCHED = [0, 0]

# TEMP(11-10): instrument the engine's per-step block on the oldest future.
# ``step_with_batch_queue`` pops one batch per step and blocks in
# ``future.result()``; the decode period is exactly that wait plus host work.
# Timing it per step tells us whether the periodic 22 ms steps are blocking
# pops or late dispatches.
_CUR_STEP = [0]


class _TimedDeque(deque):
    def appendleft(self, item):
        try:
            future = item[0]
            orig_result = future.result
            step = _CUR_STEP[0]

            @wraps(orig_result)
            def _timed_result(*a, **k):
                t0 = time.perf_counter()
                try:
                    return orig_result(*a, **k)
                finally:
                    _tl_mark(step, "e_fut", (time.perf_counter() - t0) * 1e3)

            future.result = _timed_result
        except Exception:
            pass
        return super().appendleft(item)


def _install_deque(engine_core) -> None:
    q = getattr(engine_core, "batch_queue", None)
    if q is None or isinstance(q, _TimedDeque):
        return
    try:
        timed = _TimedDeque(q, maxlen=q.maxlen)
        engine_core.batch_queue = timed
    except Exception:
        pass


def _wrap_total(orig):
    @wraps(orig)
    def wrapper(self, *args, **kwargs):
        tl_step = _tl_next()
        _CUR_STEP[0] = tl_step
        _install_deque(self)
        _tl_mark(tl_step, "e_enter")
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            _tl_mark(tl_step, "e_exit")
            _tl_mark(tl_step, "e_tok", float(_SCHED[0]))
            _tl_mark(tl_step, "e_nreq", float(_SCHED[1]))
            _ACC.total += time.perf_counter() - t0
            _ACC.steps += 1
            if _ACC.steps >= _WINDOW:
                _ACC.report()
    return wrapper


def _wrap_acc(orig, key: str, tag: str | None = None):
    @wraps(orig)
    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            return orig(self, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            setattr(_ACC, key, getattr(_ACC, key) + dt)
            if tag:
                _tl_mark(_CUR_STEP[0], tag, dt * 1e3)
    return wrapper


def _wrap_schedule(orig):
    @wraps(orig)
    def wrapper(self, *args, **kwargs):
        t0 = time.perf_counter()
        try:
            out = orig(self, *args, **kwargs)
        finally:
            dt = time.perf_counter() - t0
            _ACC.schedule += dt
            _tl_mark(_CUR_STEP[0], "e_sched", dt * 1e3)
        try:
            _SCHED[0] = int(getattr(out, "total_num_scheduled_tokens", 0) or 0)
            _SCHED[1] = len(getattr(out, "num_scheduled_tokens", {}) or {})
        except Exception:
            pass
        return out
    return wrapper


# TEMP(11-10): statement-level copy of ``EngineCore.step_with_batch_queue`` with
# timeline marks between every step (f0..f12).  The per-step decomposition
# showed ~10.7 ms on the periodic slow steps outside every instrumented call;
# this copy locates it.  Enabled with VLLM_STEP5_ENGINE_FINE=1 (diagnostic
# only; default keeps the upstream method with the _wrap_total marks).
_FINE = os.environ.get("VLLM_STEP5_ENGINE_FINE", "0") == "1"


def _marked_step_with_batch_queue(self):
    tl_step = _tl_next()
    _CUR_STEP[0] = tl_step
    t = time.perf_counter
    _install_deque(self)
    _tl_mark(tl_step, "e_enter")
    _tl_mark(tl_step, "f0", t())
    batch_queue = self.batch_queue
    assert batch_queue is not None
    assert len(batch_queue) < self.batch_queue_size
    model_executed = False
    deferred_scheduler_output = None
    has_req = self.scheduler.has_requests()
    _tl_mark(tl_step, "f1", t())
    if has_req:
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        _tl_mark(tl_step, "f2", t())
        with self.log_error_detail(scheduler_output):
            exec_future = self.model_executor.execute_model(
                scheduler_output, non_block=True
            )
        _tl_mark(tl_step, "f3", t())
        if self.is_ec_consumer:
            model_executed = scheduler_output.total_num_scheduled_tokens > 0
        if self.is_pooling_model or not model_executed:
            future = exec_future
        else:
            if not scheduler_output.pending_structured_output_tokens:
                grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
                _tl_mark(tl_step, "f4", t())
                future = self.model_executor.sample_tokens(
                    grammar_output, non_block=True
                )
                _tl_mark(tl_step, "f5", t())
            else:
                deferred_scheduler_output = scheduler_output
        if not deferred_scheduler_output:
            batch_queue.appendleft((future, scheduler_output, exec_future))
            _tl_mark(tl_step, "f6", t())
            if len(batch_queue) < self.batch_queue_size and (
                model_executed or self.scheduler.has_requests()
            ):
                _tl_mark(tl_step, "f12", t())
                _tl_mark(tl_step, "e_exit")
                return None, model_executed
    elif not batch_queue:
        _tl_mark(tl_step, "f12", t())
        _tl_mark(tl_step, "e_exit")
        return None, False

    future, scheduler_output, exec_model_fut = batch_queue.pop()
    _tl_mark(tl_step, "f7", t())
    with (
        self.capture_iteration_details(scheduler_output) as iteration_details,
        self.log_error_detail(scheduler_output),
    ):
        model_output = future.result()
        _tl_mark(tl_step, "f8", t())
        if model_output is None:
            exec_model_fut.result()
            raise RuntimeError("unexpected error")
    self._process_aborts_queue()
    _tl_mark(tl_step, "f9", t())
    engine_core_outputs = self.scheduler.update_from_output(
        scheduler_output, model_output
    )
    _tl_mark(tl_step, "f10", t())
    self._attach_iteration_details(engine_core_outputs, iteration_details)
    _tl_mark(tl_step, "f11", t())

    if deferred_scheduler_output:
        if self.check_for_draft_tokens:
            draft_token_ids = self.model_executor.take_draft_token_ids()
            if draft_token_ids is not None:
                self.scheduler.update_draft_token_ids_in_output(
                    draft_token_ids, deferred_scheduler_output
                )
        grammar_output = self.scheduler.get_grammar_bitmask(deferred_scheduler_output)
        future = self.model_executor.sample_tokens(grammar_output, non_block=True)
        batch_queue.appendleft((future, deferred_scheduler_output, exec_future))
    _tl_mark(tl_step, "f12", t())
    _tl_mark(tl_step, "e_exit")
    return engine_core_outputs, model_executed


def _apply() -> None:
    global _APPLIED
    if not _ENABLED or _APPLIED:
        return
    _APPLIED = True

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.core import EngineCore

    # TEMP(11-10): split the engine's dispatch phase (execute_model vs
    # sample_tokens).  The periodic 10.5 ms stall sits in this phase; the two
    # calls are different mechanisms (shm scheduler-output ring vs the
    # sampler/broadcast path).
    try:
        from vllm.v1.executor.multiproc_executor import MultiprocExecutor

        for _name, _tag in (("execute_model", "e_exec"), ("sample_tokens", "e_samp")):
            _orig = getattr(MultiprocExecutor, _name)

            @wraps(_orig)
            def _wrapped(self, *a, _orig=_orig, _tag=_tag, **k):
                t0 = time.perf_counter()
                try:
                    return _orig(self, *a, **k)
                finally:
                    _tl_mark(_CUR_STEP[0], _tag, (time.perf_counter() - t0) * 1e3)

            _wrapped._step5_timed = True  # type: ignore[attr-defined]
            setattr(MultiprocExecutor, _name, _wrapped)
    except Exception:
        pass

    EngineCore.step = _wrap_total(EngineCore.step)
    if _FINE:
        EngineCore.step_with_batch_queue = _marked_step_with_batch_queue
        logger.info("%s fine-grained step marks enabled", _PREFIX)
    else:
        EngineCore.step_with_batch_queue = _wrap_total(EngineCore.step_with_batch_queue)
    Scheduler.schedule = _wrap_schedule(Scheduler.schedule)
    Scheduler.update_from_output = _wrap_acc(
        Scheduler.update_from_output, "update", "e_upd"
    )
    EngineCore.post_step = _wrap_acc(EngineCore.post_step, "post")
    logger.info("%s installed (engine) window=%d", _PREFIX, _WINDOW)


_apply()
