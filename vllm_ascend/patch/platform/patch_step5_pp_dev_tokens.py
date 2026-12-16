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
"""STEP5: decouple PP+async scheduling from the last rank's output arrival.

Why
---
``patch_pp_mtp`` fences every scheduled decode request until its sampled
tokens come back (``next_decode_eligible_step = _PP_IN_FLIGHT_STEP`` until
``update_from_output`` clears it).  With 16 requests and PP4 that produces the
familiar 4-step rotation, but it also means the engine cannot schedule a
request's next decode before the *previous* step's output has travelled all the
way back (pp0 forward -> pp3 forward -> sample -> D2H -> engine), i.e.
``ITL >= end-to-end latency``; the pipeline depth and the queue depth are
exactly equal, so every 4th step pays a ~7 ms convoy stall.

With ``VLLM_STEP5_PP_DEV_TOKENS=1`` the non-last PP stages get
``[sampled | drafts]`` directly from the last rank over a device collective
(see the helpers in ``model_runner_v1``), so the scheduler no longer needs the
tokens to build valid input ids.  This patch therefore

* replaces the "wait for the output" fence with a fixed
  ``current_step + pp_size`` rotation (same 4-request / 16-row per step shape),
* stops ``update_from_output`` from clearing that fence,
* disables the stale-payload fence (which would otherwise defer the decodes
  whose scheduler payload is not ready yet),

so the engine can run ``batch_queue_size - 1`` steps ahead of the outputs.  Pair
with ``VLLM_STEP5_MAX_CONCURRENT_BATCHES=6`` (one extra batch queue slot ->
~1 period of pipeline slack) and ``VLLM_STEP5_MQ_MAX_CHUNKS=16``.

Activation: ``VLLM_STEP5_PP_DEV_TOKENS=1``, or ``VLLM_STEP5_PP_SHM`` which is
on by default on this tree (``=0`` restores the upstream fence).
"""

from __future__ import annotations

import os
import time

from functools import wraps

from vllm.logger import logger

# Scheduler-side fence trace (FIRST/OUT anchors -> /data/lyq_pypto/fence_trace.log).
# Kept separate from the worker-side ``VLLM_STEP5_PP_SHM_TRACE`` so the transition
# can be observed WITHOUT the per-step file I/O that suppresses run-ahead:
# ``VLLM_STEP5_SHMFENCE_TRACE=1`` alone leaves the worker trace off.  Unset keeps
# the historical behaviour (both traces share the PP_SHM_TRACE switch).
_FTRACE = (
    os.environ.get(
        "VLLM_STEP5_SHMFENCE_TRACE",
        os.environ.get("VLLM_STEP5_PP_SHM_TRACE", "0"),
    )
    == "1"
)
_FTRACE_LINES = 0
# Line budget (one line per FIRST/OUT event).  The 500 default is enough for the
# first round only; raise it when several rounds' transition anchors are wanted.
_FTRACE_N = int(os.environ.get("VLLM_STEP5_SHMFENCE_TRACE_N", "500"))


def _ftrace(msg: str) -> None:
    global _FTRACE_LINES
    if not _FTRACE or _FTRACE_LINES >= _FTRACE_N:
        return
    _FTRACE_LINES += 1
    try:
        with open("/data/lyq_pypto/fence_trace.log", "a") as fh:
            fh.write(f"{time.monotonic_ns()} {msg}\n")
    except Exception:
        _FTRACE_LINES = _FTRACE_N

_ENABLED = (
    os.environ.get("VLLM_STEP5_PP_DEV_TOKENS", "0") == "1"
    or os.environ.get("VLLM_STEP5_PP_SHM", "1") == "1"
)


def _phase_balance_enabled(pp_size: int) -> bool:
    """Spread first decodes across PP phase classes (2026-12-16).

    Default: on for PP4 (the unified 4-64 concurrency stack; 32 concurrent
    requests otherwise freeze into 16/8/4/4 phases -> mixed 64/32/16/16-token
    steps per cycle).  Env ``VLLM_STEP5_DECODE_PHASE_BALANCE``: 1/0 overrides;
    unset/auto keeps PP4 on and leaves PP2/PP1/DP2 untouched.
    """
    v = os.environ.get("VLLM_STEP5_DECODE_PHASE_BALANCE", "").strip().lower()
    if v in ("0", "false", "off", "no"):
        return False
    if v in ("1", "true", "on", "yes"):
        return True
    return int(pp_size) == 4


_APPLIED = False


def _pp_active(config) -> bool:
    try:
        return (
            _ENABLED
            and config is not None
            and int(getattr(config.parallel_config, "pipeline_parallel_size", 1)) > 1
            and not getattr(config, "use_v2_model_runner", False)
        )
    except Exception:
        return False


def _apply() -> None:
    global _APPLIED
    if not _ENABLED or _APPLIED:
        return
    _APPLIED = True

    from vllm.v1.core.sched.scheduler import Scheduler

    # ---- 1. fixed rotation fence ----------------------------------------
    orig_update_after_schedule = Scheduler._update_after_schedule
    if not getattr(orig_update_after_schedule, "_step5_dev_tok", False):

        @wraps(orig_update_after_schedule)
        def _update_after_schedule(self, scheduler_output):
            orig_update_after_schedule(self, scheduler_output)
            config = getattr(self, "vllm_config", None)
            if not _pp_active(config):
                return
            pp = int(self.parallel_config.pipeline_parallel_size)
            fence = int(self.current_step) + pp
            for req_id in scheduler_output.num_scheduled_tokens:
                request = self.requests.get(req_id)
                if request is None or getattr(request, "is_prefill_chunk", False):
                    continue
                if request.num_computed_tokens <= request.num_prompt_tokens:
                    # Final prefill chunk (it just flipped is_prefill_chunk):
                    # its sampled token is the first decode's input, and it is
                    # only produced when the prefill step itself finishes on the
                    # last stage -- which can be hundreds of ms for a 16K chunk.
                    # The engine must not dispatch the first decode before that
                    # token exists (a worker-side wait would then block the
                    # whole RPC queue), so keep the original "wait for the
                    # output" fence for this single boundary step only.
                    # ``patch_pp_mtp`` cleared it in update_from_output.
                    request.next_decode_eligible_step = 1 << 60
                    request._step5_dev_tok_fence = 0
                    request._step5_first_pending = True
                    _ftrace(
                        f"FIRST step={self.current_step} req={req_id[-6:]} "
                        f"nc={request.num_computed_tokens} "
                        f"pl={request.num_prompt_tokens} "
                        f"no={request.num_output_tokens} "
                        f"ph={request.num_output_placeholders}"
                    )
                    continue
                request.next_decode_eligible_step = fence
                request._step5_dev_tok_fence = fence

        _update_after_schedule._step5_dev_tok = True  # type: ignore[attr-defined]
        Scheduler._update_after_schedule = _update_after_schedule

    # ---- 2. update_from_output must not clear the fence ------------------
    orig_update_from_output = Scheduler.update_from_output
    if not getattr(orig_update_from_output, "_step5_dev_tok", False):

        @wraps(orig_update_from_output)
        def _update_from_output(self, scheduler_output, model_runner_output):
            engine_core_outputs = orig_update_from_output(
                self, scheduler_output, model_runner_output
            )
            config = getattr(self, "vllm_config", None)
            if not _pp_active(config):
                return engine_core_outputs
            # ``patch_pp_mtp`` unconditionally resets the fence to 0 here; put
            # the fixed-rotation value back (latest scheduled step + pp).
            for req_id in scheduler_output.num_scheduled_tokens:
                request = self.requests.get(req_id)
                if request is None:
                    continue
                if getattr(request, "_step5_first_pending", False):
                    # The final prefill chunk's fence must survive the *in
                    # flight* outputs of earlier prefill chunks: those carry no
                    # sampled token for this request and would otherwise clear
                    # the gate (dispatch the first decode ~500 ms before the
                    # token exists and force a worker-side wait).
                    sampled = None
                    if model_runner_output.sampled_token_ids:
                        idx = model_runner_output.req_id_to_index.get(req_id)
                        if idx is not None and idx < len(
                            model_runner_output.sampled_token_ids
                        ):
                            sampled = model_runner_output.sampled_token_ids[idx]
                    if sampled:
                        request._step5_first_pending = False
                        pp = max(1, int(self.parallel_config.pipeline_parallel_size))
                        if _phase_balance_enabled(pp):
                            # Round-robin phase assignment across PP phase
                            # classes (next_decode_eligible_step mod pp).  Every
                            # request enters decode through this branch exactly
                            # once, so assignments stay balanced (8/8/8/8 for
                            # cc32) regardless of prefill-completion bursts.
                            rr = int(getattr(self, "_step5_phase_rr", 0))
                            best = rr % pp
                            self._step5_phase_rr = rr + 1
                            base = int(self.current_step) + 1
                            target = base + ((best - base) % pp)
                            request.next_decode_eligible_step = target
                            request._step5_phase = best
                        else:
                            request.next_decode_eligible_step = 0
                    else:
                        request.next_decode_eligible_step = 1 << 60
                fence = getattr(request, "_step5_dev_tok_fence", 0)
                if fence:
                    request.next_decode_eligible_step = max(
                        int(request.next_decode_eligible_step), int(fence)
                    )
                if _FTRACE and self.current_step < 60:
                    _ftrace(
                        f"OUT step={self.current_step} req={req_id[-6:]} "
                        f"saved_fence={int(fence)} "
                        f"next={int(request.next_decode_eligible_step)}"
                    )
            return engine_core_outputs

        _update_from_output._step5_dev_tok = True  # type: ignore[attr-defined]
        Scheduler.update_from_output = _update_from_output

    # ---- 3. stale-payload fence off -------------------------------------
    # patch_pp_mtp gates that fence on ``VLLM_STEP5_PP_TOKEN_FENCE`` (read at
    # every schedule() call), so forcing the env var here is enough: the
    # workers no longer consume the payload's token *values*, only its request
    # identity/length bookkeeping.
    os.environ["VLLM_STEP5_PP_TOKEN_FENCE"] = "0"

    logger.info(
        "STEP5 PP device-side token delivery enabled "
        "(fixed pp-size rotation fence, stale-payload fence off, "
        "max_concurrent_batches=%s)",
        os.environ.get("VLLM_STEP5_MAX_CONCURRENT_BATCHES", "upstream"),
    )


_apply()
