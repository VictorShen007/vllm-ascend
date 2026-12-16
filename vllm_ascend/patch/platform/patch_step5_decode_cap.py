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
"""Cap the number of decode tokens scheduled per engine step (STEP5).

Why this exists
---------------
With V2 model runner + PP + async scheduling the scheduler already throttles
every request to one decode per ``pp_size`` engine steps
(``Request.next_decode_eligible_step``), but the *number of requests* that
become eligible on the same step is not bounded: after a prefill wave all
``max_num_seqs`` requests enter decode together and stay in lockstep, so a
decode step can carry ``max_num_seqs * (1 + K)`` tokens (16 * 4 = 64 for the
PP4 x TP4 / MTP K=3 deployment).

``FULL_DECODE_ONLY`` ACL graphs are captured for a fixed set of token counts.
A decode batch above the largest captured size silently falls back to eager,
which measured >1s per step on this build, and batches below it are padded up
to the captured size, so every step pays the full 64-slot compute even when
only one or two requests actually decode.

Fencing the excess requests for a single step turns the admission into a
round robin: the scheduled requests are re-throttled for ``pp_size`` steps, so
the next step admits the next batch. Steady state then carries
``ceil(max_num_seqs / pp_size)`` decodes per step (4 for cc=16), which fits a
much smaller capture size and removes the eager fallback cliff.

Activation: ``VLLM_STEP5_DECODE_TOKEN_CAP=<tokens>`` (default 16 = enabled,
matching the 60ms-tree shipped config; ``=0`` disables).
Fencing is per step only: the cap is enforced by raising
``next_decode_eligible_step`` for the excess requests before delegating to
``Scheduler.schedule()`` and restoring it afterwards, so no request is ever
delayed by more than one step and prefill requests are never fenced.

Measured note (2026-10-31, ``benchmark_result_pd/burst4k_*``): do **not** try
to batch admissions into a phase-aligned burst (one 64-token step followed by
``pp_size - 1`` empty steps).  On PP4 an empty engine step still costs ~38 ms
of pipeline handshake, so a burst round (4 steps) takes ~134 ms against ~81 ms
for the uniform round robin -- and cc4 (16-token burst) is just as slow, which
proves the empty steps, not the heavy step, are the cost.  Uniform admissions
that keep every step busy are the right shape for this stack.
"""

from __future__ import annotations

import os
from functools import wraps

from vllm.logger import logger

_PATCHED = False

# TEMP(12-15): per-step admission trace for the prefill->decode transition
# (diagnostic only).  ``VLLM_STEP5_DECODE_CAP_STEPS=1`` logs one line per engine
# step (step, eligible candidates, admitted, fenced ids, admitted tokens) until
# ``VLLM_STEP5_DECODE_CAP_STEPS_MAX`` lines (default 2000).  The 100-step
# ``_record_stats`` window is too coarse to see the one-step fence that starts
# the PP handshake phase (12-14 finding).
_STEPS = os.environ.get("VLLM_STEP5_DECODE_CAP_STEPS", "0") == "1"
_STEPS_MAX = int(os.environ.get("VLLM_STEP5_DECODE_CAP_STEPS_MAX", "2000"))
_STEPS_LOGGED = 0


def _log_step(step, candidates, admitted, fenced, cap, used) -> None:
    global _STEPS_LOGGED
    if not _STEPS or _STEPS_LOGGED >= _STEPS_MAX:
        return
    _STEPS_LOGGED += 1
    ids = " ".join(request.request_id[-6:] for request, _saved in fenced[:16])
    logger.info(
        "STEP5 cap step: step=%d cand=%d adm=%d fence=%d tokens=%d cap=%d "
        "fenced=[%s]",
        step,
        candidates,
        admitted,
        len(fenced),
        used,
        cap,
        ids,
    )


def _token_cap() -> int:
    try:
        return max(0, int(os.environ.get("VLLM_STEP5_DECODE_TOKEN_CAP", "16")))
    except ValueError:
        return 0


def _phase_balance_enabled(pp_size: int) -> bool:
    """Same switch as patch_step5_pp_dev_tokens: default on for PP4 only."""
    v = os.environ.get("VLLM_STEP5_DECODE_PHASE_BALANCE", "").strip().lower()
    if v in ("0", "false", "off", "no"):
        return False
    if v in ("1", "true", "on", "yes"):
        return True
    return int(pp_size) == 4


def _token_quantum() -> int:
    """EXPERIMENTAL(12-15): quantized admission, 0 = off (default).

    With a cap >= 32 the plain budget lets a 5-request step (20 tokens) through;
    the runner then replays the capture-32 graph even though bucket 16 is
    cheaper per token.  ``VLLM_STEP5_DECODE_QUANTUM_TOKENS=16`` admits only the
    largest FIFO prefix whose token total is a multiple of the quantum, so a
    step either stays at bucket 16 (4x4) or fills a larger bucket exactly.
    """
    try:
        return max(0, int(os.environ.get("VLLM_STEP5_DECODE_QUANTUM_TOKENS", "0")))
    except ValueError:
        return 0


def _decode_tokens_if_scheduled(scheduler, request) -> int:
    """Tokens this request would schedule now if it decoded, or -1 if it is
    not a pure decode (prefill tail / catch-up) and must stay schedulable."""
    if getattr(request, "is_prefill_chunk", False):
        return -1
    # Never defer the first decode after prefill.  On V2+PP the first
    # post-prefill step carries the token sampled at the end of prefill, and
    # skipping that step leaves the non-last PP ranks without
    # ``new_token_ids`` (they raise ``IndexError`` in
    # gpu_model_runner._update_states when the scheduler's cached entry is an
    # empty list).  A request only has tokens computed past its prompt once
    # that hand-off happened, so that is the safe fence boundary.
    if request.num_computed_tokens <= request.num_prompt_tokens:
        return -1
    num_new = (
        request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens
    )
    # Catch-up decodes (a decode that is behind its pending placeholders) are
    # counted like any other decode.  If a wave of them lands in one step the
    # batch grows past the captured graph size and the step falls back to
    # eager (>1 s per step on this build), which dominates the average latency;
    # fencing the excess keeps every decode step inside the capture.  The
    # prefill-tail guard above keeps real prefill out of this budget.
    return max(int(num_new), 0)


def _record_stats(scheduler, candidates: int, admitted: int, budget: int) -> None:
    """Periodic admission statistics (VLLM_STEP5_DECODE_CAP_DEBUG=1)."""
    if os.environ.get("VLLM_STEP5_DECODE_CAP_DEBUG", "0") != "1":
        return
    stats = getattr(scheduler, "_step5_cap_stats", None)
    if stats is None:
        stats = scheduler._step5_cap_stats = [0] * 4  # steps, candidates, admitted, tokens
    stats[0] += 1
    stats[1] += candidates
    stats[2] += admitted
    stats[3] += _token_cap() - budget
    if stats[0] % 100 == 0:
        n = stats[0]
        logger.info(
            "STEP5 decode cap: steps=%d avg_candidates=%.2f avg_admitted=%.2f "
            "avg_tokens=%d",
            n,
            stats[1] / n,
            stats[2] / n,
            stats[3] // n,
        )
        for i in range(4):
            stats[i] = 0


def _apply_patch() -> None:
    global _PATCHED
    if _PATCHED or _token_cap() <= 0:
        return
    _PATCHED = True

    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler.schedule, "_vllm_ascend_step5_decode_cap", False):
        return

    original_schedule = Scheduler.schedule

    @wraps(original_schedule)
    def _capped_schedule(self, *args, **kwargs):
        cap = _token_cap()
        if cap <= 0:
            return original_schedule(self, *args, **kwargs)

        # schedule() bumps current_step first; this is the step being built.
        step = self.current_step + 1
        try:
            pp = int(self.vllm_config.parallel_config.pipeline_parallel_size)
        except Exception:
            pp = 1
        phase_balance = _phase_balance_enabled(pp)
        # Keep each request's first decode on its phase-balanced residue
        # (assigned by patch_step5_pp_dev_tokens).  A prefill-heavy step can
        # exhaust the scheduler token budget and defer eligible first decodes;
        # without re-anchoring they all land on the first free step afterwards
        # and re-bunch into one phase.
        if phase_balance and pp > 1:
            for request in self.running:
                phase = getattr(request, "_step5_phase", None)
                if phase is None or int(phase) < 0:
                    continue
                if getattr(request, "_step5_first_pending", False):
                    continue
                if getattr(request, "is_prefill_chunk", False):
                    continue
                if request.num_computed_tokens > request.num_prompt_tokens:
                    continue
                if step % pp != int(phase) % pp:
                    target = step + ((int(phase) - step) % pp)
                    if target > step:
                        request.next_decode_eligible_step = max(
                            int(request.next_decode_eligible_step), target
                        )
        candidates: list[tuple[int, int, object, int]] = []
        for index, request in enumerate(self.running):
            num_new = _decode_tokens_if_scheduled(self, request)
            if num_new < 0:
                continue
            if step < request.next_decode_eligible_step:
                continue
            if (
                request.num_output_placeholders > 0
                and request.num_computed_tokens
                + 2
                - request.num_output_placeholders
                >= request.num_prompt_tokens + request.max_tokens
            ):
                # Async scheduling: request is provably done; it is skipped by
                # the scheduler itself, so it must not consume the budget.
                continue
            candidates.append(
                (request.next_decode_eligible_step, index, request, num_new)
            )

        budget = cap
        fenced: list[tuple[object, int]] = []
        ordered = sorted(candidates, key=lambda item: (item[0], item[1]))
        # Admit the most overdue requests first (FIFO by eligibility age) so a
        # deferral cannot let a freshly eligible request jump the queue.
        # With phase balancing on, keep plain greedy admission: quantized
        # admission fences 5-7 request partial phases during the decode ramp
        # and migrates requests across PP phases, defeating the balancing.
        # Once phases are balanced (N/pp each) every step is already a
        # quantum-aligned multiple anyway.
        quantum = 0 if phase_balance else _token_quantum()
        if quantum > 0:
            # Quantized admission (EXPERIMENTAL, default off): admit the largest
            # FIFO prefix whose token total is a multiple of ``quantum`` and fits
            # the cap.  A 5-request step (20 tokens) then fences the 5th and
            # stays on bucket 16 instead of replaying the capture-32 graph.
            admit_k = 0
            used = 0
            greedy_k = 0
            for _, _, _request, num_new in ordered:
                if used + num_new > cap:
                    if used == 0:
                        # Never starve: always admit the first decode of the step.
                        used += num_new
                        greedy_k = 1
                    break
                used += num_new
                greedy_k += 1
                if used % quantum == 0:
                    admit_k = greedy_k
            if admit_k == 0:
                # No aligned prefix (e.g. 3 x 4 = 12 tokens): keep the
                # unquantized shape and admit everything that fits.
                admit_k = greedy_k
            for _, _, request, _num_new in ordered[admit_k:]:
                fenced.append((request, request.next_decode_eligible_step))
                # `step` is current_step+1 at the eligibility check inside
                # schedule(); step+1 makes the request ineligible for that check.
                request.next_decode_eligible_step = step + 1
        else:
            for _, _, request, num_new in ordered:
                if num_new <= budget:
                    budget -= num_new
                    continue
                if budget == cap:
                    # Never starve: always admit the first decode of the step.
                    budget -= num_new
                    continue
                fenced.append((request, request.next_decode_eligible_step))
                # `step` is current_step+1 at the eligibility check inside
                # schedule(); step+1 makes the request ineligible for that check.
                request.next_decode_eligible_step = step + 1
            used = cap - budget

        if not fenced:
            _record_stats(self, len(candidates), len(candidates), cap - used)
            _log_step(step, len(candidates), len(candidates), fenced, cap, used)
            return original_schedule(self, *args, **kwargs)
        try:
            return original_schedule(self, *args, **kwargs)
        finally:
            for request, saved in fenced:
                request.next_decode_eligible_step = saved
            _record_stats(self, len(candidates), len(candidates) - len(fenced),
                          cap - used)
            _log_step(step, len(candidates), len(candidates) - len(fenced), fenced,
                      cap, used)

    _capped_schedule._vllm_ascend_step5_decode_cap = True  # type: ignore[attr-defined]
    Scheduler.schedule = _capped_schedule
    logger.info(
        "STEP5 decode admission cap enabled: %d tokens per engine step",
        _token_cap(),
    )


_apply_patch()
