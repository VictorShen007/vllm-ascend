#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""STEP5: pop-then-schedule engine loop for PP + async scheduling.

Why
---
With PP+async the engine keeps ``max_concurrent_batches`` steps in flight.  The
upstream loop *schedules the next step first* and only then blocks on the
oldest future.  That makes the request rotation (enforced by the vllm-ascend
PP in-flight fence, cleared in ``update_from_output``) equal to the queue
depth: a request popped in this call can only be re-scheduled in the next call,
so its next decode lands ``depth`` steps later.

The pipeline's end-to-end latency (dispatch -> pp3 sampled-token D2H ready) is
~63 ms on this box, while a 4-deep queue only leads the pop by ~50 ms: the
engine therefore waits ~12 ms on *every* step, sits exactly on the
pipeline-latency edge, and the tiny jitter turns into the known one-slow-step-
in-four convoy (ITL p50 = 3*period_p50 + period_p90).

Pop-then-schedule keeps the PP payload fresh (the popped step is the requests'
previous decode, so ``new_token_ids``/``spec_token_ids`` are exact) while
adding one slot of lead: with ``depth = 5`` the pop leads by four steps and
the rotation stays four steps (16 requests -> 4 requests / 16 rows per step).
The extra lead absorbs the pipeline jitter, so the engine stops pacing the
pipeline and the period becomes device-bound.

Activation: ``VLLM_STEP5_POP_FIRST=1`` (default 0 = upstream behaviour).
Pair it with the default ``VLLM_STEP5_MAX_CONCURRENT_BATCHES=6`` and
``VLLM_STEP5_MQ_MAX_CHUNKS=16``.
"""

from __future__ import annotations

import os

from functools import wraps

from vllm.logger import logger

_ENABLED = os.environ.get("VLLM_STEP5_POP_FIRST", "0") == "1"
_APPLIED = False


def _need_pop(self) -> bool:
    """True when the oldest batch must be drained before scheduling.

    Keeping one free slot for the batch we are about to dispatch means the
    steady-state in-flight count is ``batch_queue_size - 1`` and the rotation
    equals that count.  With ``batch_queue_size = pp_size + 1`` this is
    ``pp_size`` steps between two decodes of the same request, exactly what
    the PP in-flight fence and the 4-token payload path expect.
    """
    if not self.batch_queue:
        return False
    if not self.scheduler.has_requests():
        return True
    return len(self.batch_queue) >= self.batch_queue_size - 1


def _pop_first_step_with_batch_queue(self):
    batch_queue = self.batch_queue
    assert batch_queue is not None
    model_executed = False
    deferred_scheduler_output = None
    engine_core_outputs = None

    # Phase 1: drain the oldest in-flight batch (blocking).  This also refreshes
    # the scheduler state (sampled tokens / draft ids) that the next schedule
    # consumes, so the non-last PP stages always get an exact payload.
    if _need_pop(self):
        future, scheduler_output, exec_model_fut = batch_queue.pop()
        with (
            self.capture_iteration_details(scheduler_output) as iteration_details,
            self.log_error_detail(scheduler_output),
        ):
            model_output = future.result()
            if model_output is None:
                exec_model_fut.result()
                raise RuntimeError("unexpected error")
        self._process_aborts_queue()
        engine_core_outputs = self.scheduler.update_from_output(
            scheduler_output, model_output
        )
        self._attach_iteration_details(engine_core_outputs, iteration_details)

    # Phase 2: schedule and dispatch the next batch.
    if self.scheduler.has_requests():
        scheduler_output = self.scheduler.schedule(self._should_throttle_prefills())
        with self.log_error_detail(scheduler_output):
            exec_future = self.model_executor.execute_model(
                scheduler_output, non_block=True
            )
        if self.is_ec_consumer:
            model_executed = scheduler_output.total_num_scheduled_tokens > 0
        future = None
        if self.is_pooling_model or not model_executed:
            future = exec_future
        else:
            if not scheduler_output.pending_structured_output_tokens:
                grammar_output = self.scheduler.get_grammar_bitmask(scheduler_output)
                future = self.model_executor.sample_tokens(
                    grammar_output, non_block=True
                )
            else:
                deferred_scheduler_output = scheduler_output
        if not deferred_scheduler_output:
            batch_queue.appendleft((future, scheduler_output, exec_future))

    # Phase 3: a deferred structured-output sample.  The previous output has
    # already been processed in phase 1, so the grammar bitmask can be built
    # right away instead of waiting for the next call.
    if deferred_scheduler_output is not None:
        if self.check_for_draft_tokens:
            draft_token_ids = self.model_executor.take_draft_token_ids()
            if draft_token_ids is not None:
                self.scheduler.update_draft_token_ids_in_output(
                    draft_token_ids, deferred_scheduler_output
                )
        grammar_output = self.scheduler.get_grammar_bitmask(deferred_scheduler_output)
        future = self.model_executor.sample_tokens(grammar_output, non_block=True)
        batch_queue.appendleft((future, deferred_scheduler_output, exec_future))

    return engine_core_outputs, model_executed


def _apply() -> None:
    global _APPLIED
    if not _ENABLED or _APPLIED:
        return
    _APPLIED = True

    from vllm.v1.engine.core import EngineCore

    orig = EngineCore.step_with_batch_queue
    if getattr(orig, "_step5_pop_first", False):
        return

    @wraps(orig)
    def _step_with_batch_queue(self):
        if getattr(self, "batch_queue", None) is None:
            return orig(self)
        return _pop_first_step_with_batch_queue(self)

    _step_with_batch_queue._step5_pop_first = True  # type: ignore[attr-defined]
    EngineCore.step_with_batch_queue = _step_with_batch_queue
    logger.info(
        "STEP5 pop-first engine loop enabled (batch_queue_size=%s)",
        os.environ.get("VLLM_STEP5_MAX_CONCURRENT_BATCHES", "upstream"),
    )


_apply()
