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
"""STEP5: host shared-memory delivery of PP sampled/draft tokens (v2).

Why not a device collective
---------------------------
The natural way to hand the last rank's ``[sampled | drafts]`` to the other PP
stages is an HCCL broadcast on the PP group.  On this stack that is wrong:
every stage enqueues its receive right after its own forward, so the *compute
stream* stalls until the last rank catches up -- with a deep engine batch queue
the skew is several steps, and the whole pipeline serialises (measured:
1.8 s/engine step, ITL 228 ms).

Instead the last rank's async-output thread -- which already materialises
``output.sampled_token_ids`` and ``output.spec_token_ids`` on the host for the
engine -- publishes them into a small shared-memory ring, and each non-last
stage reads the entry it needs just before ``_prepare_input_ids``.
Zero device synchronisation and zero extra device work.

Protocol (v2, 2026-11-11)
-------------------------
v1 picked, per request, the *newest* entry in the ring.  When the writer had
not published the step's token yet (which is the normal pipeline boundary: pp3
finishes the request's previous step exactly when pp0 starts the next one) the
reader silently reused the previous entry -- the model then consumed the same
token twice (" Beijing Beijing.", phrase-level repeats, run-to-run variance).

v2 consumes the per-request token stream **in order**:

* the writer publishes one row per request *that actually sampled this step*
  (rows whose sample was discarded -- chunked-prefill-in-progress -- publish
  nothing), tagged with a monotonic ``seq``;
* the reader keeps a per-request ``last_seq`` and takes the oldest entry with a
  larger ``seq``; if none is visible yet it **waits** (bounded) for the writer,
  because that token is a true pipeline dependency -- batch ``b`` cannot run
  before step ``b - pp_size`` sampled it;
* the wait happens inside ``_prepare_input_ids`` (after all CPU-side metadata
  preparation, right before the input-id scatter) so the rest of the host
  preparation still overlaps with the previous forward;
* fallback order when the ring has nothing: scheduler payload token
  (``scheduled_cached_reqs.new_token_ids[-1]``) -> the worker's own token
  stream.  Every fallback is logged when tracing is on.

The reader only handles rows that are true decode rows of the current batch
(past prefill, at least one output placeholder): prefill chunks keep their
prompt payload and are never overwritten.

Layout (little endian): header 32B ``seq(i64) step(i64) n(i64) k(i64)``
then ``ROWS`` entries of ``4 int32`` (sample + up to 3 drafts) and a crc32 of
the request id at +16.  ``seq`` is written last, so a reader never sees a
half-written step.

Activation: ``VLLM_STEP5_PP_SHM`` (**default 1** on this tree; ``=0`` restores
the upstream payload path and also reverts the queue-depth overrides).  Pair it
with the same scheduler/engine knobs as the device path:
``VLLM_STEP5_MAX_CONCURRENT_BATCHES`` (default 5; 0 = upstream) and
``VLLM_STEP5_MQ_MAX_CHUNKS`` (default 16; 0 = upstream 10)
(the fixed ``current_step + pp_size`` rotation fence is installed by
``patch_step5_pp_dev_tokens`` which honours this flag too).

Knobs: ``VLLM_STEP5_PP_SHM_WAIT_MS`` (default 100, bounded reader wait),
``VLLM_STEP5_PP_SHM_WAIT_FIRST_MS`` (default 500, first-token wait),
``VLLM_STEP5_PP_SHM_TRACE=1`` (per-step resolve trace to
``/data/lyq_pypto/shm_trace_pp<rank>.log``).
"""

from __future__ import annotations

import collections
import os
import struct
import time
import zlib

from functools import wraps

from vllm.logger import logger

_ENABLED = os.environ.get("VLLM_STEP5_PP_SHM", "1") == "1"
_WAIT_S = max(0.0, float(os.environ.get("VLLM_STEP5_PP_SHM_WAIT_MS", "100")) / 1e3)
# First token of a request (the one sampled at the end of its prefill) is a
# true dependency on the prefill step itself finishing on the last stage, so
# it may take far longer than the steady-state rotation budget (a 16K-token
# prefill chunk runs for hundreds of ms on pp3).
_WAIT_FIRST_S = max(
    _WAIT_S, float(os.environ.get("VLLM_STEP5_PP_SHM_WAIT_FIRST_MS", "500")) / 1e3
)
_TRACE = os.environ.get("VLLM_STEP5_PP_SHM_TRACE", "0") == "1"
_TRACE_N = int(os.environ.get("VLLM_STEP5_PP_SHM_TRACE_N", "600"))
_APPLIED = False

_SHM_NAME = "step5_pp_tok_v1"
_ROWS = 32  # >= max_num_seqs
_RING = 8  # slots of history for the reader's scan-back
_HDR = 32
_ENTRY = 4 * 8  # 8 int32 per entry (+4 pad)
_SLOT = _HDR + _ROWS * _ENTRY
_SHM_SIZE = _SLOT * _RING
_MAX_DRAFTS = 3
# Publish the sampled token *before* the MTP draft graph.  The async-output
# D2H is enqueued after the draft proposal, so the token otherwise reaches the
# host only after the draft's ~2.6 ms device work -- that tail sits directly on
# the four-stage rotation chain (pp0 step N needs the token sampled at step
# N-pp_size, and ITL = chain latency).  The early path does its own D2H right
# after ``_bookkeeping_sync`` (target replay + sampler only) and publishes the
# row with ``k=0``; the async-output thread then patches the same slot with the
# draft ids once it materialises them.
_EARLY = os.environ.get("VLLM_STEP5_PP_SHM_EARLY", "1") == "1"

_PUB = {
    "q": None,
    "thread": None,
    "shm": None,
    "seq": 0,
    "pending": None,  # deque[(req_ids tuple, seq, invalid)]
    "buf": None,  # pinned (RING, ROWS, MAX_DRAFTS+1) int32
    "events": None,
    "stream": None,
    "idx": 0,
    "width": _MAX_DRAFTS + 1,
}

_TRACE_LINES = 0


def _timer(key: str):
    try:
        from vllm_ascend.worker.step5_host_timing import timer as _t

        return _t(key)
    except Exception:
        from contextlib import nullcontext

        return nullcontext()


def _trace(tag: str, msg: str) -> None:
    global _TRACE_LINES
    if not _TRACE or _TRACE_LINES >= _TRACE_N:
        return
    _TRACE_LINES += 1
    try:
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        pp_rank = get_pp_group().rank_in_group
        tp_rank = get_tp_group().rank_in_group
    except Exception:
        pp_rank, tp_rank = -1, -1
    if tp_rank not in (-1, 0):
        return
    try:
        with open(f"/data/lyq_pypto/shm_trace_pp{pp_rank}.log", "a") as fh:
            fh.write(f"{time.monotonic_ns()} {tag} {msg}\n")
    except Exception:
        _TRACE_LINES = _TRACE_N


def _attach():
    from multiprocessing import shared_memory

    try:
        return shared_memory.SharedMemory(name=_SHM_NAME, create=False)
    except FileNotFoundError:
        try:
            shm = shared_memory.SharedMemory(
                name=_SHM_NAME, create=True, size=_SHM_SIZE
            )
        except FileExistsError:
            return shared_memory.SharedMemory(name=_SHM_NAME, create=False)
        shm.buf[:] = bytes(_SHM_SIZE)
        return shm


def _rid_hash(req_id: str) -> int:
    return zlib.crc32(req_id.encode()) & 0x7FFFFFFF


def _slot_of(seq: int) -> int:
    return (seq % _RING) * _SLOT


def _publish(shm, seq: int, step: int, entries) -> None:
    """Writer (last PP rank, async-output thread).

    ``entries`` is a list of ``(req_id_hash, sample, drafts)`` for the requests
    that produced a real sampled token this step.  Discarded rows (chunked
    prefill still in progress) are skipped by the caller so the reader's
    ordered per-request stream stays one-token-per-decode.
    """
    base = _slot_of(seq)
    buf = shm.buf
    # invalidate the slot before filling it (seq is written last)
    struct.pack_into("<q", buf, base, -1)
    n = min(len(entries), _ROWS)
    k = 0
    for j in range(n):
        d = entries[j][2] or ()
        k = max(k, min(len(d), _MAX_DRAFTS))
    for j in range(n):
        h, s, d = entries[j]
        vals = [int(x) for x in (d or ())][:_MAX_DRAFTS]
        vals.extend([-1] * (_MAX_DRAFTS - len(vals)))
        off = base + _HDR + j * _ENTRY
        struct.pack_into("<4i", buf, off, int(s), vals[0], vals[1], vals[2])
        struct.pack_into("<I", buf, off + 16, int(h))
    struct.pack_into("<qqq", buf, base + 8, step, n, k)
    struct.pack_into("<q", buf, base, seq)


def _read_all(shm) -> dict:
    """Reader: all published entries, grouped by request id hash.

    Returns ``{hash: [(seq, step, sample, drafts), ...]}`` sorted by seq.
    Entries are ordered by the writer's monotonic ``seq`` instead of absolute
    step numbers: the per-stage step counters drift apart (empty steps are not
    processed identically everywhere).
    """
    out: dict[int, list] = {}
    buf = shm.buf
    for slot in range(_RING):
        base = slot * _SLOT
        try:
            seq, s_step, n, k = struct.unpack_from("<qqqq", buf, base)
        except Exception:
            continue
        if seq < 0 or n <= 0:
            continue
        k = max(0, min(int(k), _MAX_DRAFTS))
        for j in range(min(int(n), _ROWS)):
            off = base + _HDR + j * _ENTRY
            vals = struct.unpack_from("<4i", buf, off)
            h = struct.unpack_from("<I", buf, off + 16)[0]
            rec = (int(seq), int(s_step), int(vals[0]), list(vals[1 : 1 + k]))
            out.setdefault(h, []).append(rec)
    for recs in out.values():
        recs.sort(key=lambda r: r[0])
    return out


def _pub_loop() -> None:
    """Publisher thread: waits for the early D2H and publishes the samples."""
    import numpy as np

    while True:
        item = _PUB["q"].get()
        if item is None:
            return
        ev, buf, req_ids, invalid, seq, step, n, w, rec = item
        try:
            ev.synchronize()
            arr = np.asarray(buf.numpy())
            inv = set(int(i) for i in (invalid or ()))
            entries = []
            for i, rid in enumerate(req_ids):
                if i in inv or i >= n:
                    continue
                sample = -1
                for v in arr[i, :w][::-1].tolist():
                    if int(v) >= 0:
                        sample = int(v)
                        break
                if sample >= 0:
                    entries.append((_rid_hash(rid), sample, ()))
            shm = _PUB["shm"]
            if entries and shm is not None:
                _publish(shm, seq, step, entries)
                rec[4] = True
                if _TRACE:
                    msg = " ".join(f"{e[0] & 0xFFFF}:{e[1]}" for e in entries[:6])
                    _trace("W1", f"step={step} seq={seq} n={len(entries)} {msg}")
        except Exception:
            logger.exception("STEP5 shm early publish failed")


def _pub_init(device) -> None:
    if _PUB["buf"] is not None:
        return
    import queue
    import threading

    import torch

    _PUB["shm"] = _attach()
    _PUB["pending"] = collections.deque()
    _PUB["q"] = queue.Queue()
    _PUB["thread"] = threading.Thread(
        target=_pub_loop, name="step5-shm-pub", daemon=True
    )
    _PUB["thread"].start()
    _PUB["buf"] = torch.zeros(
        (_RING, _ROWS, _PUB["width"]), dtype=torch.int32, pin_memory=True
    )
    _PUB["events"] = [torch.npu.Event() for _ in range(_RING)]
    _PUB["stream"] = torch.npu.Stream()


def _take_pending(req_ids, step: int, wait_s: float = 0.020):
    pending = _PUB["pending"]
    if pending is None:
        return None
    key = tuple(req_ids)
    for i in range(len(pending)):
        if pending[i][0] == key and int(pending[i][1]) == int(step):
            rec = pending[i]
            for _ in range(i + 1):
                pending.popleft()
            # The publisher thread registers the slot asynchronously; wait for
            # it before patching the draft columns (normally already done).
            deadline = time.perf_counter() + wait_s
            while not rec[4] and time.perf_counter() < deadline:
                time.sleep(0.0002)
            return rec
    return None


def _update_drafts(shm, seq, req_ids, sampled, drafts, invalid) -> None:
    """Patch the draft columns of an entry already published by the early path."""
    base = _slot_of(seq)
    buf = shm.buf
    try:
        if struct.unpack_from("<q", buf, base)[0] != int(seq):
            # Slot was reused by a newer publish (stale pending record): leave
            # the newer entry untouched.
            return
    except Exception:
        return
    row = 0
    kmax = 0
    inv = set(int(i) for i in (invalid or ()))
    for i, rid in enumerate(req_ids):
        toks = sampled[i] if sampled and i < len(sampled) else []
        if i in inv or not toks:
            continue
        d = []
        if drafts and i < len(drafts) and drafts[i]:
            d = [int(x) for x in drafts[i] if int(x) >= 0][:_MAX_DRAFTS]
        if d:
            vals = (d + [-1] * _MAX_DRAFTS)[:_MAX_DRAFTS]
            off = base + _HDR + row * _ENTRY
            struct.pack_into("<3i", buf, off + 4, vals[0], vals[1], vals[2])
            kmax = max(kmax, len(d))
        row += 1
    if kmax:
        struct.pack_into("<q", buf, base + 24, kmax)


def _drafts_for_seq(shm, seq: int, rid_hash: int):
    """Current draft list for one request in a specific published slot."""
    base = _slot_of(seq)
    buf = shm.buf
    try:
        h_seq, _s_step, n, k = struct.unpack_from("<qqqq", buf, base)
    except Exception:
        return None
    if int(h_seq) != int(seq) or int(n) <= 0 or int(k) <= 0:
        return None
    k = max(0, min(int(k), _MAX_DRAFTS))
    for j in range(min(int(n), _ROWS)):
        off = base + _HDR + j * _ENTRY
        if struct.unpack_from("<I", buf, off + 16)[0] == rid_hash:
            vals = struct.unpack_from("<4i", buf, off)
            return list(vals[1 : 1 + k])
    return None


def _await_drafts(shm, seq: int, rid_hash: int, need: int, wait_s: float = 0.020):
    """Wait (bounded) for the writer to patch an entry's draft columns.

    The early publisher puts the sampled token in the ring before the MTP draft
    graph has run; the async-output thread then patches the draft columns of
    the same slot.  A reader that grabs the entry inside that window would run
    the target forward with placeholder drafts (``-1``) at the verify
    positions, which corrupts everything sampled from them.
    """
    deadline = time.perf_counter() + wait_s
    while True:
        drafts = _drafts_for_seq(shm, seq, rid_hash)
        if drafts is not None and len(drafts) >= need:
            return drafts
        if time.perf_counter() >= deadline:
            return drafts or []
        time.sleep(0.0002)


def _oldest_unconsumed(recs, last_seq: int):
    if not recs:
        return None
    if last_seq is None or last_seq < 0:
        last_seq = -1
    for rec in recs:
        if rec[0] > last_seq:
            return rec
    return None


def _max_seq(data) -> int:
    best = -1
    for recs in data.values():
        if recs and recs[-1][0] > best:
            best = recs[-1][0]
    return best


def _is_writer_rank() -> bool:
    """Exactly one rank per tensor-parallel group owns the ring.

    All TP ranks of the last PP stage run the same sampler and would publish
    the same tokens; with per-process seq counters that turns the ring into N
    interleaved duplicate streams (the reader then replays the same token N
    times, degenerating the output).
    """
    try:
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        return get_pp_group().is_last_rank and get_tp_group().rank_in_group == 0
    except Exception:
        return False


def _next_seq() -> int:
    if _PUB["seq"] <= 0:
        # Seed from the monotonic clock so an entry left in the shared block by
        # an earlier run can never win the "newest" comparison.
        _PUB["seq"] = time.monotonic_ns()
    _PUB["seq"] += 1
    return _PUB["seq"]


def _install_writer() -> None:
    """Async-output thread: publish (fallback) or complete the draft columns."""
    from vllm_ascend.worker.model_runner_v1 import _Step5AsyncGPUModelRunnerOutput

    orig = _Step5AsyncGPUModelRunnerOutput.get_output
    if getattr(orig, "_step5_shm", False):
        return

    @wraps(orig)
    def _get_output(self):
        out = orig(self)
        try:
            if not _is_writer_rank():
                return out
            if _PUB["shm"] is None:
                _PUB["shm"] = _attach()
            shm = _PUB["shm"]
            req_ids = list(getattr(out, "req_ids", []) or [])
            sampled = list(getattr(out, "sampled_token_ids", []) or [])
            drafts = list(getattr(out, "spec_token_ids", []) or [])
            step = int(getattr(self, "_step5_tl_step", 0) or 0)
            rec = _take_pending(req_ids, step) if _EARLY else None
            if rec is not None:
                # The sample is already (or soon) published; only fill the
                # draft columns.  Never publish a second copy of the same
                # sample: the reader consumes one ring entry per decode, so a
                # duplicate would shift its per-request token stream.
                seq, invalid = rec[2], rec[3]
                if rec[4]:
                    _update_drafts(shm, seq, req_ids, sampled, drafts, invalid)
                elif _TRACE:
                    _trace("W2", f"seq={seq} not published yet")
                if _TRACE:
                    msg = " ".join(
                        f"{rid[-6:]}:parsed={int(sampled[i][-1]) if (i < len(sampled) and sampled[i]) else -1}"
                        f":dr={list(drafts[i] or ())[:3] if i < len(drafts) else None}"
                        for i, rid in enumerate(req_ids[:6])
                    )
                    _trace("W2", f"seq={seq} {msg}")
            else:
                # Fallback (early path disabled or its record was lost).
                entries = []
                for i, rid in enumerate(req_ids):
                    if i >= len(sampled):
                        continue
                    toks = sampled[i]
                    if not toks:
                        continue
                    sample = int(toks[-1])
                    if sample < 0:
                        continue
                    d = drafts[i] if i < len(drafts) else ()
                    entries.append((_rid_hash(rid), sample, d))
                if entries:
                    seq = _next_seq()
                    _publish(shm, seq, step, entries)
                    if _TRACE:
                        msg = " ".join(
                            f"{e[0] & 0xFFFF}:{e[1]}:{list(e[2] or ())[:3]}"
                            for e in entries[:6]
                        )
                        _trace("W", f"step={step} seq={seq} n={len(entries)} {msg}")
        except Exception:
            logger.exception("STEP5 shm publish failed")
        return out

    _get_output._step5_shm = True  # type: ignore[attr-defined]
    _Step5AsyncGPUModelRunnerOutput.get_output = _get_output


def _install_early_publish() -> None:
    """Last rank: D2H + publish the sampled token right after bookkeeping.

    The async-output copy is enqueued after the MTP draft graph, so it can only
    complete ~2.6 ms later; this hook enqueues its own tiny copy right after
    ``_bookkeeping_sync`` (target replay + sampler are the only work ahead of
    it) and hands it to the publisher thread.
    """
    if not _EARLY:
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    orig = NPUModelRunner._bookkeeping_sync
    if getattr(orig, "_step5_shm_early", False):
        return

    @wraps(orig)
    def _bookkeeping_sync(self, scheduler_output, sampler_output, *args, **kwargs):
        result = orig(self, scheduler_output, sampler_output, *args, **kwargs)
        try:
            from vllm.distributed.parallel_state import get_pp_group

            if not get_pp_group().is_last_rank or not _is_writer_rank():
                return result
            sampled = getattr(sampler_output, "sampled_token_ids", None)
            if sampled is None or not hasattr(sampled, "shape"):
                return result
            req_ids = list(result[3])
            if not req_ids:
                return result
            n = len(req_ids)
            _pub_init(getattr(self, "device", None))
            w = min(int(sampled.shape[1]), _PUB["width"])
            if w <= 0:
                return result
            import torch

            idx = _PUB["idx"]
            _PUB["idx"] = (idx + 1) % _RING
            buf = _PUB["buf"][idx]
            ev = _PUB["events"][idx]
            # Copy on the *current* (compute) stream: the sampler output lives
            # in a reusable graph buffer, and a separate copy stream was
            # measured to drain it one sampling step late (the ring then
            # carried the next decode's token).
            cur = torch.npu.current_stream()
            buf[:n, :w].copy_(sampled[:n, :w], non_blocking=True)
            ev.record(cur)
            seq = _next_seq()
            step = int(getattr(self, "_step5_tl_step", 0) or 0)
            rec = [
                tuple(req_ids),
                int(step),
                int(seq),
                set(int(i) for i in (result[5] or ())),
                False,
            ]
            pending = _PUB["pending"]
            pending.append(rec)
            while len(pending) > 16:
                pending.popleft()
            _PUB["q"].put((ev, buf, req_ids, result[5], seq, step, n, w, rec))
        except Exception:
            logger.exception("STEP5 shm early publish hook failed")
        return result

    _bookkeeping_sync._step5_shm_early = True  # type: ignore[attr-defined]
    NPUModelRunner._bookkeeping_sync = _bookkeeping_sync


def _install_reader() -> None:
    """Install the per-request ordered token reader on every PP rank.

    The reader does not touch ``prev_sampled_token_ids`` / the previous-row
    bookkeeping (that machinery also drives the async spec-decode position
    corrections on the last rank, whose row mapping is in a different index
    space).  Instead it overwrites only the two correctness-critical slots of
    the current batch's ``input_ids`` buffer for each decode row, right after
    ``_prepare_input_ids`` has run:

    * the row's *sample* slot (``cu[row] - 1 - draft_len``), i.e. the token
      sampled at the request's previous decode -- this is what the payload
      path can leave stale when the engine runs ahead of the outputs;
    * the row's *draft* slots, with the drafts the last rank proposed at that
      same previous decode.  The scheduler payload only carries placeholders
      (``-1``) for them in that regime, so every PP stage must use the same
      ring values or the target model verifies tokens that were never in pp3's
      forward (measured: accept 2.4 -> 0.73).

    Rows without a ring entry keep their scheduler-payload values.
    """
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner

    orig_update = NPUModelRunner._update_states
    orig_prepare = NPUModelRunner._prepare_input_ids
    if getattr(orig_update, "_step5_shm_v2", False):
        return

    state = {
        "shm": None,
        "consumed": {},  # rid hash -> seq of the last consumed entry
        "seen": set(),  # rid hashes that have already consumed a token
        "step": None,  # per-step plan
    }

    def _decode_rows(self, scheduler_output):
        """Current-batch rows that consume a previous-step sampled token."""
        req_data = scheduler_output.scheduled_cached_reqs
        cached_idx = {rid: i for i, rid in enumerate(req_data.req_ids)}
        resumed = set(req_data.resumed_req_ids)
        rows: dict[str, int] = {}
        for row_i, rid in enumerate(self.input_batch.req_ids):
            ci = cached_idx.get(rid)
            if ci is None or rid in resumed:
                continue
            if int(req_data.num_output_tokens[ci]) <= 0:
                # first output token not even scheduled yet (fresh prefill /
                # fully cached prompt): its input comes from the payload
                continue
            st = self.requests.get(rid)
            if st is None:
                continue
            if int(req_data.num_computed_tokens[ci]) < len(st.prompt_token_ids):
                # still prefilling: the row is prompt tokens, never a sample
                continue
            rows[rid] = row_i
        return rows, cached_idx

    def _plan_step(self, scheduler_output):
        from vllm.distributed.parallel_state import get_pp_group

        pp = get_pp_group()
        if pp.world_size <= 1:
            state["step"] = None
            return
        if state["shm"] is None:
            state["shm"] = _attach()
        data = _read_all(state["shm"])
        req_data = scheduler_output.scheduled_cached_reqs
        # New / resumed requests start a fresh per-request token stream: ignore
        # every entry published before this scheduling step.
        base_seq = _max_seq(data)
        for nr in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
            h = _rid_hash(nr.req_id)
            state["consumed"][h] = base_seq
            state["seen"].discard(h)
        for rid in req_data.resumed_req_ids:
            h = _rid_hash(rid)
            state["consumed"][h] = base_seq
            state["seen"].discard(h)

        rows, cached_idx = _decode_rows(self, scheduler_output)
        if not rows:
            state["step"] = None
            return
        vals: dict[str, tuple] = {}
        pending: dict[str, int] = {}
        for rid, row_i in rows.items():
            h = _rid_hash(rid)
            rec = _oldest_unconsumed(data.get(h), state["consumed"].get(h, base_seq))
            if rec is not None:
                state["consumed"][h] = rec[0]
                state["seen"].add(h)
                vals[rid] = rec
            else:
                pending[rid] = row_i
        if _TRACE:
            desc = " ".join(
                f"{rid[-6:]}:nc={int(req_data.num_computed_tokens[cached_idx[rid]])}"
                f"/pl={len(self.requests[rid].prompt_token_ids)}"
                f"/no={int(req_data.num_output_tokens[cached_idx[rid]])}"
                f"/ns={int(scheduler_output.num_scheduled_tokens.get(rid, -1))}"
                f"/dl={len(scheduler_output.scheduled_spec_decode_tokens.get(rid) or ())}"
                for rid in list(rows)[:6]
            )
            _trace(
                "P",
                f"step={int(getattr(self, '_step5_tl_step', 0) or 0)} "
                f"rows={len(rows)} pend={len(pending)} {desc}",
            )
        state["step"] = {
            "step": int(getattr(self, "_step5_tl_step", 0) or 0),
            "rows": rows,
            "vals": vals,
            "pending": pending,
        }

    @wraps(orig_update)
    def _update_states(self, scheduler_output):
        with _timer("shm_plan"):
            result = orig_update(self, scheduler_output)
            try:
                _plan_step(self, scheduler_output)
            except Exception:
                logger.exception("STEP5 shm reader plan failed")
                state["step"] = None
        return result

    def _resolve(pending: dict, vals: dict) -> float:
        """Wait (bounded) for the pending requests' next ring entries."""
        if not pending:
            return 0.0
        t0 = time.perf_counter()
        # The first token of a request waits as long as the prefill step
        # itself needs on the last stage; steady-state rotation only needs
        # the ordinary pipeline budget.
        first = any(_rid_hash(rid) not in state["seen"] for rid in pending)
        budget = _WAIT_FIRST_S if first else _WAIT_S
        if budget <= 0.0:
            return 0.0
        deadline = t0 + budget
        data = _read_all(state["shm"])
        while True:
            for rid in list(pending):
                h = _rid_hash(rid)
                rec = _oldest_unconsumed(data.get(h), state["consumed"].get(h, -1))
                if rec is not None:
                    state["consumed"][h] = rec[0]
                    state["seen"].add(h)
                    vals[rid] = rec
                    del pending[rid]
            if not pending:
                break
            now = time.perf_counter()
            if now >= deadline:
                break
            time.sleep(0.0002)
            data = _read_all(state["shm"])
        return (time.perf_counter() - t0) * 1e3

    def _apply_tokens(self_, scheduler_output, num_reqs: int, cu_num_tokens) -> None:
        plan = state.get("step")
        if not plan or scheduler_output is None or cu_num_tokens is None:
            return
        state["step"] = None
        rows = plan["rows"]
        vals = plan["vals"]
        pending = plan["pending"]
        with _timer("shm_wait"):
            waited_ms = _resolve(pending, vals) if pending else 0.0
        if not vals:
            return
        spec_tokens = scheduler_output.scheduled_spec_decode_tokens
        flat: list[int] = []
        vals_out: list[int] = []
        sources = {}
        for rid, row_i in rows.items():
            if row_i >= num_reqs:
                continue
            rec = vals.get(rid)
            if rec is None:
                # No ring entry in time: keep the scheduler payload token that
                # _prepare_input_ids already placed (may be stale, but it is a
                # real token; logged below).
                sources[rid] = "payload"
                continue
            fi = int(cu_num_tokens[row_i]) - 1
            dl = len(spec_tokens.get(rid) or ())
            drafts = rec[3] or ()
            if dl > 0 and len(drafts) < dl:
                drafts = _await_drafts(
                    state["shm"], rec[0], _rid_hash(rid), min(dl, _MAX_DRAFTS)
                )
            flat.append(fi - dl)
            vals_out.append(int(rec[2]))
            for j, dv in enumerate(drafts[:dl]):
                if int(dv) < 0:
                    continue
                flat.append(fi - dl + 1 + j)
                vals_out.append(int(dv))
            sources[rid] = "shm"
        if flat:
            with _timer("shm_patch"):
                import torch

                cnt = len(flat)
                bufs = state.get("patch")
                if bufs is None:
                    cap = 128
                    bufs = (
                        torch.empty(cap, dtype=torch.int64, pin_memory=True),
                        torch.empty(cap, dtype=torch.int64, device=self_.device),
                        torch.empty(cap, dtype=torch.int32, pin_memory=True),
                        torch.empty(cap, dtype=torch.int32, device=self_.device),
                    )
                    state["patch"] = bufs
                idx_cpu, idx_gpu, val_cpu, val_gpu = bufs
                idx_cpu[:cnt] = torch.tensor(flat, dtype=torch.int64)
                val_cpu[:cnt] = torch.tensor(vals_out, dtype=torch.int32)
                idx_gpu[:cnt].copy_(idx_cpu[:cnt], non_blocking=True)
                val_gpu[:cnt].copy_(val_cpu[:cnt], non_blocking=True)
                self_.input_ids.gpu.scatter_(0, idx_gpu[:cnt], val_gpu[:cnt])
        if _TRACE:
            msg = " ".join(
                f"{rid[-6:]}:{sources.get(rid, '?')}:{(rec[2] if (rec := vals.get(rid)) else -1)}"
                f":seq{(rec[0] if rec else -1)}:dr{len(rec[3]) if rec else 0}"
                for rid in list(rows)[:6]
            )
            _trace(
                "R",
                f"step={plan['step']} n={len(rows)} wait_ms={waited_ms:.2f} "
                f"pending={len(pending)} {msg}",
            )
        if waited_ms > 5.0 or pending:
            logger.warning(
                "STEP5 shm reader: step=%s waited %.2f ms, %d token(s) fell "
                "back to the scheduler payload",
                plan["step"],
                waited_ms,
                len(pending),
            )

    @wraps(orig_prepare)
    def _prepare_input_ids(self, scheduler_output, num_reqs, total, cu_num_tokens):
        # Only remember the batch geometry here; the wait + input-id patch is
        # deferred to _calc_spec_decode_metadata / _model_forward so all the
        # host-side metadata work between them still overlaps with the previous
        # replay (the token is the last thing the step actually waits for).
        plan = state.get("step")
        if plan:
            plan["cu"] = cu_num_tokens
            plan["num_reqs"] = num_reqs
            plan["scheduler_output"] = scheduler_output
        return orig_prepare(self, scheduler_output, num_reqs, total, cu_num_tokens)

    if not getattr(orig_meta := NPUModelRunner._calc_spec_decode_metadata,
                   "_step5_shm_v2", False):

        @wraps(orig_meta)
        def _calc_spec_decode_metadata(self, num_draft_tokens, cu_num_scheduled_tokens):
            _flush_pending(self)
            return orig_meta(self, num_draft_tokens, cu_num_scheduled_tokens)

        _calc_spec_decode_metadata._step5_shm_v2 = True  # type: ignore[attr-defined]
        NPUModelRunner._calc_spec_decode_metadata = _calc_spec_decode_metadata

    if not getattr(orig_fwd := NPUModelRunner._model_forward, "_step5_shm_v2", False):

        @wraps(orig_fwd)
        def _model_forward(self, num_tokens_padded, *args, **kwargs):
            _flush_pending(self)
            return orig_fwd(self, num_tokens_padded, *args, **kwargs)

        _model_forward._step5_shm_v2 = True  # type: ignore[attr-defined]
        NPUModelRunner._model_forward = _model_forward

    def _flush_pending(self_) -> None:
        plan = state.get("step")
        if not plan:
            return
        try:
            _apply_tokens(
                self_,
                plan.get("scheduler_output"),
                int(plan.get("num_reqs", 0)),
                plan.get("cu"),
            )
        except Exception:
            logger.exception("STEP5 shm reader patch failed")

    _update_states._step5_shm_v2 = True  # type: ignore[attr-defined]
    NPUModelRunner._update_states = _update_states
    NPUModelRunner._prepare_input_ids = _prepare_input_ids


def install_hooks() -> None:
    """Idempotent; called from the end of ``model_runner_v1`` (the classes are
    not importable from here during ``vllm_ascend`` package init)."""
    if not _ENABLED:
        return
    global _APPLIED
    _APPLIED = True
    try:
        _install_writer()
        _install_reader()
        _install_early_publish()
    except Exception:
        logger.exception("STEP5 shm hook installation failed")


def _apply() -> None:
    global _APPLIED
    if not _ENABLED or _APPLIED:
        return
    try:
        _install_writer()
        _install_reader()
        _install_early_publish()
        _APPLIED = True
    except Exception:
        # model runner not importable yet; ``install_hooks`` retries at the
        # end of that module.
        pass
    logger.info(
        "STEP5 PP shm token delivery enabled (%s, wait<=%.1fms)",
        _SHM_NAME,
        _WAIT_S * 1e3,
    )


_apply()
