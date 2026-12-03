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

v2 consumed the per-request token stream **in order** (``seq`` > last consumed).
That silently shifted the whole stream by one chunk whenever a step could not
be patched (the reader waited out its budget, or the flush was skipped): every
later chunk then re-fed the previous chunk's tokens -- printed as every token
twice (``need need solve solve``) on long generations (2026-11-24).

v3 keys the entries on a per-request **decode-chunk counter** instead:

* the writer publishes one row per request *that actually sampled this step*
  (rows whose sample was discarded -- chunked-prefill-in-progress -- publish
  nothing), tagged with a 0-based chunk index it bumps once per sampled chunk
  (the prefill step that samples the first output token publishes chunk 0);
* the reader bumps its own counter once per scheduled decode chunk (at plan
  time, whether or not that chunk can be patched) and asks for that index, so
  a missed chunk cannot shift the stream: the next chunk simply asks for its
  own index.  The scheduler counters (``num_output_tokens``) cannot be used as
  the key: under async scheduling they carry optimistic placeholders and do not
  track the accepted-token count.  Both sides reset the counter for resumed
  requests;
* if the entry is not visible yet the reader **waits** (bounded) for the
  writer, because that token is a true pipeline dependency -- batch ``b``
  cannot run before step ``b - pp_size`` sampled it;
* the wait happens right before the input-id scatter (``_calc_spec_decode_metadata``
  / ``_model_forward``) so the rest of the host preparation still overlaps with
  the previous forward;
* only a dead publisher can make the reader fall back to the scheduler payload
  (which carries ``-1`` draft placeholders under async scheduling); every
  fallback is logged.

The reader only handles rows that are true decode rows of the current batch
(past prefill, at least one output placeholder): prefill chunks keep their
prompt payload and are never overwritten.

Layout (little endian): header 32B ``seq(i64) step(i64) n(i64) k(i64)``
then ``ROWS`` entries of ``4 int32`` (sample + up to 3 drafts), a crc32 of the
request id at +16, the per-request chunk index at +20 and the step's
valid-sampled-token count at +24.  ``seq`` is written last, so a reader never
sees a half-written step.

Accepted-token counts (v3.1, 2026-11-25)
----------------------------------------
The ITL gain of this path needs the engine to run *ahead* of the last stage's
outputs (``VLLM_STEP5_MAX_CONCURRENT_BATCHES`` > pp_size).  Under the 3.2.2
line the scheduler payload's ``num_computed_tokens`` is then optimistic (it
assumes every draft of the previous step was accepted).  The built-in
correction (``update_num_computed_tokens_for_batch_change``) can only fix rows
that were in the *immediately previous* batch, and with a deep queue a request
is scheduled roughly once every pp_size steps -- so the rows that skip a step
keep the optimistic value **on every rank, pp3 included**.  Same tokens then
land at different positions than the accepted history and long generations
degenerate (measured at bs16: 12/16 requests loop).

The ring now also carries each entry's valid-sampled-token count (the number of
tokens the step actually appended, i.e. 1 + accepted drafts).  Since a row's
verified entry is exactly its request's previous chunk, the reader keeps a
per-request shadow of the corrected counter and rebuilds it on every rank:

* first decode chunk: the payload value is the prompt length -- adopt it;
* later chunks: ``nc = shadow + nacc(entry)`` (works across scheduling gaps).

The rebuilt value replaces the batch's CPU counter mirror, and the upstream
kernel correction is bypassed for that step (its ``prev_req_id_to_index``
mapping cannot express the gap).  Rows whose entry could not be resolved keep
the payload value and drop their shadow.

Activation: ``VLLM_STEP5_PP_SHM`` (**default 1** on this tree; ``=0`` restores
the upstream payload path and the upstream queue depth).  The accepted-count
correction can be disabled for A/B with ``VLLM_STEP5_PP_SHM_ACCEPT=0``.

Pair it with the same scheduler/engine knobs as the device path:
``VLLM_STEP5_MAX_CONCURRENT_BATCHES`` (default 6 when enabled; 0 = upstream) and
``VLLM_STEP5_MQ_MAX_CHUNKS`` (default 16 when enabled; 0 = upstream 10)
(the fixed ``current_step + pp_size`` rotation fence is installed by
``patch_step5_pp_dev_tokens`` which honours this flag too).

Knobs: ``VLLM_STEP5_PP_SHM_WAIT_MS`` (default 500, deadlock guard for the
reader wait -- a timeout corrupts that chunk only, the next one re-aligns),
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
# The ring entry is a true pipeline dependency (a stage cannot run chunk N
# before the last stage sampled chunk N-pp), so the reader must never fall back
# to the scheduler payload: that payload carries ``-1`` draft placeholders
# under async scheduling, and feeding it corrupts the whole chunk.  The bound is
# only a deadlock guard; with the queue depth of this stack the real wait is
# ~pp-1 stage periods (measured up to ~99 ms with pp=4 at bs=1).
_WAIT_S = max(0.0, float(os.environ.get("VLLM_STEP5_PP_SHM_WAIT_MS", "500")) / 1e3)
# First token of a request (the one sampled at the end of its prefill) is a
# true dependency on the prefill step itself finishing on the last stage, so
# it may take far longer than the steady-state rotation budget (a 16K-token
# prefill chunk runs for hundreds of ms on pp3).
_WAIT_FIRST_S = max(
    _WAIT_S, float(os.environ.get("VLLM_STEP5_PP_SHM_WAIT_FIRST_MS", "500")) / 1e3
)
_TRACE = os.environ.get("VLLM_STEP5_PP_SHM_TRACE", "0") == "1"
_TRACE_N = int(os.environ.get("VLLM_STEP5_PP_SHM_TRACE_N", "600"))
# Diagnostic only: dump the full scheduled input-id chunk each decode step after
# the ring patch (D2H + sync, never on in production).  Used to diff what each
# PP stage actually feeds its forward.
_TRACE_IDS = os.environ.get("VLLM_STEP5_PP_SHM_TRACE_IDS", "0") == "1"
_APPLIED = False

_SHM_NAME = "step5_pp_tok_v1"
# Each DP replica has its own PP token stream; sharing one segment would
# interleave two independent request streams.  The rank is set from the
# parallel config on the first plan step (before any attach).
_DP_RANK = 0


def _shm_name() -> str:
    return f"{_SHM_NAME}_dp{_DP_RANK}"
_ROWS = 32  # >= max_num_seqs
_RING = 8  # slots of history for the reader's scan-back
_HDR = 32
_ENTRY = 4 * 8  # 8 int32 per entry (+4 pad)
# Entry row: sample(+0) drafts(+4..+12) | crc32(req_id)(+16) | chunk(+20).
# ``chunk`` is the request's 0-based index of the decode chunk this entry
# belongs to (the prefill step that samples the first output token publishes
# chunk 0).  Both sides increment it exactly once per scheduled chunk of the
# request -- writer on the rows it publishes, reader at plan time -- so the key
# is aligned by construction.  Unlike ordering by ``seq`` this cannot shift the
# stream when a step is not patched (timeout / skipped flush), which used to
# re-feed the previous chunk's tokens on long generations ("need need solve").
_CIDX_OFF = 20
# +24: the step's valid-sampled-token count for this request (1 + accepted
# drafts; the rejection sampler's count of non-negative ``sampled_token_ids``).
# The non-last stages use it to run the same ``num_computed_tokens`` correction
# as the sampler rank, so every stage feeds the same token at the same position
# even when the engine runs ahead of pp3's outputs.
_ACC_OFF = 24
# Enable the accepted-count correction on the non-last stages (default on; it is
# a no-op with ``MAX_CONCURRENT_BATCHES <= pp_size``, where the payload counters
# are already exact).
_ACCEPT = os.environ.get("VLLM_STEP5_PP_SHM_ACCEPT", "1") == "1"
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
    "pending": None,  # deque[(req_ids tuple, seq, invalid, published, cidxs)]
    "lock": None,  # guards ``pending`` (main thread append vs output thread take)
    "chunk": None,  # req_id hash -> index of the last published decode chunk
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

    name = _shm_name()
    try:
        return shared_memory.SharedMemory(name=name, create=False)
    except FileNotFoundError:
        try:
            shm = shared_memory.SharedMemory(
                name=name, create=True, size=_SHM_SIZE
            )
        except FileExistsError:
            return shared_memory.SharedMemory(name=name, create=False)
        shm.buf[:] = bytes(_SHM_SIZE)
        return shm


def _rid_hash(req_id: str) -> int:
    return zlib.crc32(req_id.encode()) & 0x7FFFFFFF


def _slot_of(seq: int) -> int:
    return (seq % _RING) * _SLOT


def _publish(shm, seq: int, step: int, entries) -> None:
    """Writer (last PP rank, async-output thread).

    ``entries`` is a list of ``(req_id_hash, sample, drafts, chunk, nacc)`` for
    the requests that produced a real sampled token this step (``nacc`` = the
    step's valid-sampled-token count = 1 + accepted drafts).  Discarded rows
    (chunked prefill still in progress) are skipped by the caller.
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
        h, s, d, cidx, nacc = entries[j][:5]
        vals = [int(x) for x in (d or ())][:_MAX_DRAFTS]
        vals.extend([-1] * (_MAX_DRAFTS - len(vals)))
        off = base + _HDR + j * _ENTRY
        struct.pack_into("<4i", buf, off, int(s), vals[0], vals[1], vals[2])
        struct.pack_into("<I", buf, off + 16, int(h))
        struct.pack_into("<i", buf, off + _CIDX_OFF, int(cidx))
        struct.pack_into("<i", buf, off + _ACC_OFF, int(nacc))
    struct.pack_into("<qqq", buf, base + 8, step, n, k)
    struct.pack_into("<q", buf, base, seq)


def _read_all(shm) -> dict:
    """Reader: all published entries, grouped by request id hash.

    Returns ``{hash: [(seq, step, sample, drafts, chunk, nacc), ...]}`` sorted
    by seq.  The request's token stream is matched on ``chunk`` (per-request
    decode-chunk index), not on seq order: seq only orders publishes, and the
    per-stage global step counters drift apart (empty steps are not processed
    identically everywhere).  ``nacc`` is the step's valid-sampled-token count
    (1 + accepted drafts), used by the non-last stages to mirror pp3's
    ``num_computed_tokens`` correction.
    """
    out: dict[int, list] = {}
    buf = shm.buf
    for slot in range(_RING):
        base = slot * _SLOT
        try:
            seq, s_step, n, k = struct.unpack_from("<qqqq", buf, base)
            if seq < 0 or n <= 0:
                continue
            k = max(0, min(int(k), _MAX_DRAFTS))
            recs = []
            for j in range(min(int(n), _ROWS)):
                off = base + _HDR + j * _ENTRY
                vals = struct.unpack_from("<4i", buf, off)
                h = struct.unpack_from("<I", buf, off + 16)[0]
                cidx = struct.unpack_from("<i", buf, off + _CIDX_OFF)[0]
                nacc = struct.unpack_from("<i", buf, off + _ACC_OFF)[0]
                recs.append(
                    (
                        int(seq),
                        int(s_step),
                        int(vals[0]),
                        list(vals[1 : 1 + k]),
                        int(cidx),
                        int(nacc),
                        int(h),
                    )
                )
            # ``seq`` is written last: if it changed while the rows were being
            # read, this slot is being refilled -- drop the torn snapshot.
            if int(struct.unpack_from("<q", buf, base)[0]) != int(seq):
                continue
        except Exception:
            continue
        for rec in recs:
            out.setdefault(rec[6], []).append(rec[:6])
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
        ev, buf, req_ids, invalid, seq, step, n, w, rec, cidxs, vis = item
        try:
            ev.synchronize()
            arr = np.asarray(buf.numpy())
            inv = set(int(i) for i in (invalid or ()))
            entries = []
            for i, rid in enumerate(req_ids):
                if i >= n:
                    continue
                if i in inv or (vis[i] and cidxs[i] is not None and
                                int(arr[i, :w].max()) < 0):
                    # Discarded/unusable sample on a chunk the reader counts:
                    # advance both sides with a tombstone (reader keeps the
                    # scheduler payload for this chunk).
                    if vis[i] and cidxs[i] is not None:
                        entries.append(
                            (_rid_hash(rid), -1, (), int(cidxs[i]), 0, rid[-6:])
                        )
                    continue
                row = [int(v) for v in arr[i, :w].tolist()]
                sample = -1
                for v in reversed(row):
                    if v >= 0:
                        sample = v
                        break
                if sample >= 0:
                    # Number of tokens this step actually appended to the
                    # sequence (1 + accepted drafts): rejected drafts are -1 in
                    # the rejection sampler's output, exactly what
                    # ``valid_sampled_tokens_count`` counts on pp3.
                    nacc = sum(1 for v in row if v >= 0)
                    entries.append(
                        (_rid_hash(rid), sample, (), int(cidxs[i]), nacc, rid[-6:])
                    )
            shm = _PUB["shm"]
            if entries and shm is not None:
                _publish(shm, seq, step, entries)
                rec[4] = True
                if _TRACE:
                    msg = " ".join(
                        f"{e[5] if len(e) > 5 else e[0] & 0xFFFF}:{e[1]}@{e[3]}"
                        for e in entries[:6]
                    )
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
    # Keep state the early hook may already have touched (chunk counters are
    # bumped before the first publish, from the same call that gets here).
    if _PUB["pending"] is None:
        _PUB["pending"] = collections.deque()
    if _PUB["lock"] is None:
        _PUB["lock"] = threading.Lock()
    if _PUB["chunk"] is None:
        _PUB["chunk"] = {}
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


def _take_pending(req_ids, step: int, wait_s: float = 2.0):
    pending = _PUB["pending"]
    if pending is None:
        return None
    key = tuple(req_ids)
    with _PUB["lock"]:
        rec = None
        for i in range(len(pending)):
            if pending[i][0] == key and int(pending[i][1]) == int(step):
                rec = pending[i]
                for _ in range(i + 1):
                    pending.popleft()
                break
    if rec is None:
        return None
    # The publisher thread registers the slot asynchronously; wait for it
    # before patching the draft columns.  This is a hard dependency (a draft
    # patch before the publish would be overwritten), so the bound is generous.
    deadline = time.perf_counter() + wait_s
    while not rec[4] and time.perf_counter() < deadline:
        time.sleep(0.0002)
    return rec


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


def _await_drafts(shm, rid_hash: int, chunk: int, need: int, wait_s: float = 0.500):
    """Wait (bounded) for the writer to patch an entry's draft columns.

    The early publisher puts the sampled token in the ring before the MTP draft
    graph has run; the async-output thread then patches the draft columns of
    the same slot.  A reader that grabs the entry inside that window would run
    the target forward with placeholder drafts (``-1``) at the verify
    positions, which corrupts everything sampled from them -- and only the
    early stages see the window, so the stages would disagree.

    Looked up by (request, chunk) over the whole ring instead of by slot: the
    entry may have been published in an older slot, and the chunk index is the
    stable name of this row.
    """
    deadline = time.perf_counter() + wait_s
    drafts: list = []
    while True:
        rec = _match_chunk(_read_all(shm).get(rid_hash), chunk)
        if rec is not None:
            drafts = rec[3] or []
            if len(drafts) >= need:
                return drafts
        if time.perf_counter() >= deadline:
            return drafts
        time.sleep(0.0002)


def _match_chunk(recs, need: int):
    """Entry published for the request's decode chunk ``need`` (0-based).

    Exact match on the per-request chunk index: a chunk the reader could not
    patch (waited out the budget / the flush was skipped) leaves the stream
    aligned, because the next chunk asks for its own index instead of "the next
    entry in seq order" (which used to shift every later chunk by one chunk and
    printed every token twice on long generations).
    """
    if not recs:
        return None
    for rec in reversed(recs):  # newest seq first
        if rec[4] == need:
            return rec
    return None


def _pp_active() -> bool:
    """The token ring only exists between PP stages; PP=1 must stay upstream."""
    try:
        from vllm.distributed.parallel_state import get_pp_group

        return get_pp_group().world_size > 1
    except Exception:
        return True


def _is_writer_rank() -> bool:
    """Exactly one rank per tensor-parallel group owns the ring.

    All TP ranks of the last PP stage run the same sampler and would publish
    the same tokens; with per-process seq counters that turns the ring into N
    interleaved duplicate streams (the reader then replays the same token N
    times, degenerating the output).
    """
    try:
        from vllm.distributed.parallel_state import get_pp_group, get_tp_group

        return (
            _pp_active()
            and get_pp_group().is_last_rank
            and get_tp_group().rank_in_group == 0
        )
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
                else:
                    # The early publisher never wrote the slot: this chunk has
                    # no sample in the ring (it will hit the reader's timeout).
                    logger.warning(
                        "STEP5 shm publisher: step=%s seq=%s slot not published "
                        "within the wait; chunk will fall back on the payload",
                        step,
                        seq,
                    )
                if _TRACE:
                    msg = " ".join(
                        f"{rid[-6:]}:parsed={int(sampled[i][-1]) if (i < len(sampled) and sampled[i]) else -1}"
                        f":dr={list(drafts[i] or ())[:3] if i < len(drafts) else None}"
                        for i, rid in enumerate(req_ids[:6])
                    )
                    _trace("W2", f"seq={seq} {msg}")
            else:
                # Fallback (early path disabled or its record was lost).
                if _PUB["chunk"] is None:
                    _PUB["chunk"] = {}
                chunks = _PUB["chunk"]
                if _EARLY:
                    # Not expected: the early hook always records the step.
                    logger.warning(
                        "STEP5 shm publisher: step=%s has no pending record "
                        "(early publish? %s)",
                        step,
                        _EARLY,
                    )
                entries = []
                invalid = set(
                    int(i) for i in (getattr(self, "_invalid_req_indices", []) or ())
                )
                for i, rid in enumerate(req_ids):
                    if i >= len(sampled) or i in invalid:
                        continue
                    h = _rid_hash(rid)
                    if _EARLY:
                        # The index was already assigned by the early hook.
                        cidx = chunks.get(h, -1)
                    else:
                        cidx = chunks.get(h, -1) + 1
                        chunks[h] = cidx
                    toks = sampled[i]
                    if not toks:
                        continue
                    sample = int(toks[-1])
                    if sample < 0:
                        continue
                    d = drafts[i] if i < len(drafts) else ()
                    # ``toks`` holds only the valid (non-placeholder) sampled
                    # ids, so its length is this step's accepted-token count.
                    entries.append((h, sample, d, cidx, len(toks)))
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

            if not _is_writer_rank():
                return result
            req_ids = list(result[3])
            if not req_ids:
                return result
            n = len(req_ids)
            inv = set(int(i) for i in (result[5] or ()))
            step = int(getattr(self, "_step5_tl_step", 0) or 0)
            # Per-request decode-chunk index, assigned once here (main thread)
            # so the publisher thread and the fallback publish path share it,
            # and assigned before any sample check: a chunk whose sample turns
            # out unusable must still advance the writer's side (the reader
            # advances on every scheduled chunk and then heals on the next).
            # Resumed requests restart their counter (the reader resets its
            # side on the same payload field).
            chunks = _PUB["chunk"]
            if chunks is None:
                chunks = _PUB["chunk"] = {}
            try:
                for rid in scheduler_output.scheduled_cached_reqs.resumed_req_ids or ():
                    chunks.pop(_rid_hash(rid), None)
            except Exception:
                pass
            # A row's chunk counter must advance exactly when the reader counts
            # a decode chunk for it (same predicate as ``_decode_rows``).  A
            # discarded sample on such a row still occupies a reader chunk, so
            # publish a tombstone for it instead of staying silent; otherwise
            # the reader asks for an entry the writer only produces on the next
            # step -- at pp=2 that is the same engine step and deadlocks (1 s
            # timeout, payload fallback, permanent one-chunk misalignment).
            req_data = scheduler_output.scheduled_cached_reqs
            cached_idx = {rid2: j for j, rid2 in enumerate(req_data.req_ids)}
            resumed = set(req_data.resumed_req_ids or ())

            def _reader_visible(rid) -> bool:
                ci = cached_idx.get(rid)
                if ci is None or rid in resumed:
                    return False
                if int(req_data.num_output_tokens[ci]) <= 0:
                    return False
                st = self.requests.get(rid)
                if st is None:
                    return False
                return int(req_data.num_computed_tokens[ci]) >= len(
                    st.prompt_token_ids
                )

            cidxs = [None] * n
            vis = [False] * n
            for i, rid in enumerate(req_ids):
                h = _rid_hash(rid)
                vis[i] = _reader_visible(rid)
                if i in inv and not vis[i]:
                    continue
                cidxs[i] = chunks.get(h, -1) + 1
                chunks[h] = cidxs[i]
            sampled = getattr(sampler_output, "sampled_token_ids", None)
            if sampled is None or not hasattr(sampled, "shape"):
                return result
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
            rec = [tuple(req_ids), int(step), int(seq), inv, False, cidxs]
            pending = _PUB["pending"]
            with _PUB["lock"]:
                pending.append(rec)
                while len(pending) > 16:
                    pending.popleft()
            _PUB["q"].put(
                (ev, buf, req_ids, result[5], seq, step, n, w, rec, cidxs, vis)
            )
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
        "seen": set(),  # rid hashes that have already resolved a token
        "chunk": {},  # rid hash -> index of the last planned decode chunk
        "step": None,  # per-step plan
        # Previous step's batch layout (input_batch row order after that step's
        # ``_update_states``) and the draft count scheduled on each row.  The
        # accepted-count correction needs the previous row indices: pp3's
        # ``prev_req_id_to_index`` comes from ``_bookkeeping_sync``, which the
        # non-last ranks never run.
        # Per-request corrected ``num_computed_tokens`` (the value before the
        # request's next chunk).  Maintained on every rank; see
        # ``_apply_accept_correction``.
        "shadow": {},
    }

    def _decode_rows(self, scheduler_output):
        """Current-batch rows that consume a previous-step sampled token.

        Returns ``({req_id: row_index}, cached_idx)``.  Rows in their prefill
        chunk (or with no output token yet) are excluded: their inputs are
        prompt tokens and always come from the scheduler payload.
        """
        req_data = scheduler_output.scheduled_cached_reqs
        cached_idx = {rid: i for i, rid in enumerate(req_data.req_ids)}
        resumed = set(req_data.resumed_req_ids)
        rows: dict[str, int] = {}
        for row_i, rid in enumerate(self.input_batch.req_ids):
            ci = cached_idx.get(rid)
            if ci is None or rid in resumed:
                continue
            no = int(req_data.num_output_tokens[ci])
            if no <= 0:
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
        global _DP_RANK
        try:
            _DP_RANK = int(
                self.vllm_config.parallel_config.data_parallel_rank or 0
            )
        except Exception:
            _DP_RANK = 0
        from vllm.distributed.parallel_state import get_pp_group

        pp = get_pp_group()
        if pp.world_size <= 1:
            state["step"] = None
            return
        if state["shm"] is None:
            state["shm"] = _attach()
        data = _read_all(state["shm"])
        req_data = scheduler_output.scheduled_cached_reqs
        # New / resumed requests restart their stream: forget the "first token"
        # state so the generous first-token budget applies again, restart the
        # per-request chunk counter (the writer resets on the same field) and
        # drop the corrected-counter shadow (the request recomputes from its
        # prompt).  Finished / preempted requests go away for good.
        shadow = state["shadow"]
        for rid in getattr(scheduler_output, "finished_req_ids", ()) or ():
            shadow.pop(rid, None)
        for rid in getattr(scheduler_output, "preempted_req_ids", ()) or ():
            shadow.pop(rid, None)
        for nr in getattr(scheduler_output, "scheduled_new_reqs", []) or []:
            h = _rid_hash(nr.req_id)
            state["seen"].discard(h)
            state["chunk"].pop(h, None)
            shadow.pop(nr.req_id, None)
        for rid in req_data.resumed_req_ids:
            h = _rid_hash(rid)
            state["seen"].discard(h)
            state["chunk"].pop(h, None)
            shadow.pop(rid, None)

        rows, cached_idx = _decode_rows(self, scheduler_output)
        if not rows:
            state["step"] = None
            return
        vals: dict[str, tuple] = {}
        pending: dict[str, int] = {}
        asks: dict[str, int] = {}
        chunks = state["chunk"]
        for rid, row_i in rows.items():
            h = _rid_hash(rid)
            # The prefill step that samples the first output token publishes
            # chunk 0, so the first decode chunk also asks for 0.
            cidx = chunks.get(h, -1) + 1
            chunks[h] = cidx
            asks[rid] = cidx
            rec = _match_chunk(data.get(h), cidx)
            if rec is not None:
                state["seen"].add(h)
                vals[rid] = rec
            else:
                pending[rid] = int(cidx)
        if _TRACE:
            desc = " ".join(
                f"{rid[-6:]}:c={chunks.get(_rid_hash(rid), -1)}"
                f"/nc={int(req_data.num_computed_tokens[cached_idx[rid]])}"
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
        if _TRACE and state.get("step") is not None:
            _trace(
                "D",
                f"step={int(getattr(self, '_step5_tl_step', 0) or 0)} "
                f"prev_step={state['step'].get('step')} unflushed=1",
            )
        state["step"] = {
            "step": int(getattr(self, "_step5_tl_step", 0) or 0),
            "rows": rows,
            "vals": vals,
            "pending": pending,
            "ask": asks,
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
        """Wait (bounded) for the pending requests' ring entries.

        ``pending`` maps req_id -> required output-token index.  A miss is a
        true dependency (the last stage has not sampled that chunk yet), so
        this blocks until it arrives; the bound only guards against a dead
        publisher.
        """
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
                rec = _match_chunk(data.get(h), pending[rid])
                if rec is not None:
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
            if _TRACE:
                _trace(
                    "X",
                    f"step={int(getattr(self_, '_step5_tl_step', 0) or 0)} "
                    f"plan={'y' if plan else 'n'} "
                    f"so={'y' if scheduler_output is not None else 'n'} "
                    f"cu={'y' if cu_num_tokens is not None else 'n'}",
                )
            return
        state["step"] = None
        rows = plan["rows"]
        vals = plan["vals"]
        pending = plan["pending"]
        # Non-last ranks already resolved (and timed) the wait at the top of
        # ``_prepare_inputs`` -- the accepted-count correction needs the
        # entries there; here ``pending`` is empty for them.
        waited_ms = float(plan.get("wait_ms", 0.0))
        with _timer("shm_wait"):
            waited_ms += _resolve(pending, vals) if pending else 0.0
        if not vals:
            # Nothing resolved at all (timeout / all rows skipped).  The rows
            # keep the scheduler-payload values; the stream stays aligned
            # because the next chunk matches on its own output index.
            logger.warning(
                "STEP5 shm reader: step=%s resolved no ring entry in %.1f ms "
                "(%d row(s) on the scheduler payload)",
                plan["step"],
                waited_ms,
                len(rows),
            )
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
            if int(rec[2]) < 0:
                # Tombstone: the writer discarded this chunk's sample (optimistic
                # position mismatch). The chunk counter advanced on both sides;
                # keep the scheduler payload input for this row.
                sources[rid] = "tomb"
                continue
            fi = int(cu_num_tokens[row_i]) - 1
            dl = len(spec_tokens.get(rid) or ())
            drafts = rec[3] or ()
            if dl > 0 and len(drafts) < dl:
                drafts = _await_drafts(
                    state["shm"], _rid_hash(rid), rec[4], min(dl, _MAX_DRAFTS)
                )
            flat.append(fi - dl)
            vals_out.append(int(rec[2]))
            nd = 0
            for j, dv in enumerate(drafts[:dl]):
                if int(dv) < 0:
                    continue
                flat.append(fi - dl + 1 + j)
                vals_out.append(int(dv))
                nd += 1
            sources[rid] = f"shm:{nd}/{dl}"
            if dl > 0 and nd < dl:
                # The draft columns were not patched in time: the verify slots
                # of this chunk disagree across stages.  Loud, rare, and the
                # only known way to corrupt a chunk with an aligned stream.
                logger.warning(
                    "STEP5 shm reader: step=%s req=%s drafts %d/%d not "
                    "delivered before the forward",
                    plan["step"],
                    rid[-8:],
                    nd,
                    dl,
                )
        if flat:
            if _TRACE_IDS:
                try:
                    _n = int(cu_num_tokens[-1]) if len(cu_num_tokens) else 0
                    _pre = self_.input_ids.gpu[:_n].to("cpu").tolist()
                    _trace(
                        "IB",
                        f"step={plan['step']} cu={[int(x) for x in cu_num_tokens[: num_reqs + 1]]} ids={_pre}",
                    )
                except Exception:
                    pass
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
        if _TRACE_IDS:
            try:
                _n = int(cu_num_tokens[-1]) if len(cu_num_tokens) else 0
                _post = self_.input_ids.gpu[:_n].to("cpu").tolist()
                _trace(
                    "IA",
                    f"step={plan['step']} flat={list(flat)} vals={list(vals_out)} ids={_post}",
                )
            except Exception:
                pass
        if _TRACE:
            ask = plan.get("ask", {})
            msg = " ".join(
                f"{rid[-6:]}:{sources.get(rid, '?')}:a{ask.get(rid, -1)}"
                f":r{(rec[4] if (rec := vals.get(rid)) else -1)}"
                f":{(rec[2] if rec else -1)}:seq{(rec[0] if rec else -1)}"
                f":dr{len(rec[3]) if rec else 0}"
                for rid in list(rows)[:6]
            )
            _trace(
                "R",
                f"step={plan['step']} n={len(rows)} wait_ms={waited_ms:.2f} "
                f"pending={len(pending)} {msg}",
            )
        if pending:
            logger.warning(
                "STEP5 shm reader: step=%s waited %.2f ms, %d token(s) fell "
                "back to the scheduler payload (out_idx %s)",
                plan["step"],
                waited_ms,
                len(pending),
                sorted(pending.values())[:4],
            )

    @wraps(orig_prepare)
    def _prepare_input_ids(self, scheduler_output, num_reqs, total, cu_num_tokens):
        # Only remember the batch geometry here; the wait + input-id patch is
        # deferred to _calc_spec_decode_metadata / _model_forward so all the
        # host-side metadata work between them still overlaps with the previous
        # replay (the token is the last thing the step actually waits for).
        plan = state.get("step")
        if _TRACE:
            _trace(
                "C",
                f"step={int(getattr(self, '_step5_tl_step', 0) or 0)} "
                f"plan={'y' if plan else 'n'} cu={-1 if cu_num_tokens is None else len(cu_num_tokens)}",
            )
        if plan:
            plan["cu"] = cu_num_tokens
            plan["num_reqs"] = num_reqs
            plan["scheduler_output"] = scheduler_output
        return orig_prepare(self, scheduler_output, num_reqs, total, cu_num_tokens)

    if not getattr(orig_meta := NPUModelRunner._calc_spec_decode_metadata,
                   "_step5_shm_v2", False):

        @wraps(orig_meta)
        def _calc_spec_decode_metadata(self, num_draft_tokens, cu_num_scheduled_tokens):
            if _TRACE:
                _trace("S", f"step={int(getattr(self, '_step5_tl_step', 0) or 0)}")
            _flush_pending(self)
            return orig_meta(self, num_draft_tokens, cu_num_scheduled_tokens)

        _calc_spec_decode_metadata._step5_shm_v2 = True  # type: ignore[attr-defined]
        NPUModelRunner._calc_spec_decode_metadata = _calc_spec_decode_metadata

    if not getattr(orig_fwd := NPUModelRunner._model_forward, "_step5_shm_v2", False):

        @wraps(orig_fwd)
        def _model_forward(self, num_tokens_padded, *args, **kwargs):
            if _TRACE:
                _trace("M", f"step={int(getattr(self, '_step5_tl_step', 0) or 0)}")
            _flush_pending(self)
            return orig_fwd(self, num_tokens_padded, *args, **kwargs)

        _model_forward._step5_shm_v2 = True  # type: ignore[attr-defined]
        NPUModelRunner._model_forward = _model_forward

    def _flush_pending(self_) -> None:
        plan = state.get("step")
        if _TRACE:
            _trace(
                "F",
                f"step={int(getattr(self_, '_step5_tl_step', 0) or 0)} "
                f"plan={'y' if plan else 'n'}",
            )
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

    def _apply_accept_correction(self_, plan) -> None:
        """Rebuild ``num_computed_tokens`` from the ring's accepted counts.

        Under run-ahead (``MAX_CONCURRENT_BATCHES > pp_size``) the scheduler
        payload's counters assume every draft was accepted.  The built-in
        correction (``update_num_computed_tokens_for_batch_change``) only sees
        rows that were in the *immediately previous* batch -- with a deep queue
        a request is scheduled roughly once every ``pp_size`` steps, so most
        rows skip it and keep the optimistic value **on every rank, pp3
        included**.  The ring entry a row verifies carries the number of tokens
        the request's previous chunk actually appended (``rec[5]``), so keep a
        per-request shadow of the corrected counter and advance it here:

        * first decode chunk of a request: the payload value is the prompt
          length (exact) -- adopt it as the shadow;
        * later chunks: ``nc = shadow + nacc(entry)``.

        The corrected value goes into the batch's CPU counter mirror (which the
        kernel path copies verbatim), and the upstream kernel correction is
        disabled for this step so the device counters come from these values.
        """
        rows = plan["rows"]
        vals = plan["vals"]
        shadow = state["shadow"]
        cpu_t = self_.input_batch.num_computed_tokens_cpu_tensor
        n_cap = int(cpu_t.shape[0])
        fixed = 0
        for rid, row_i in rows.items():
            if row_i >= n_cap:
                continue
            rec = vals.get(rid)
            if rec is None:
                # Lost this chunk's entry: restart from the payload next time.
                shadow.pop(rid, None)
                continue
            prev = shadow.get(rid)
            if prev is None:
                nc = int(cpu_t[row_i])
            else:
                nc = int(prev) + int(rec[5])
            cpu_t[row_i] = nc
            shadow[rid] = nc
            fixed += 1
        if _TRACE:
            _trace(
                "A",
                f"step={int(getattr(self_, '_step5_tl_step', 0) or 0)} "
                f"rows={len(rows)} fixed={fixed} "
                + " ".join(
                    f"{rid[-6:]}:{int(cpu_t[row_i])}"
                    for rid, row_i in list(rows.items())[:6]
                    if row_i < n_cap
                ),
            )
        # The kernel chain cannot see skipped batches and our values are final
        # for every row of this step; force the CPU->GPU copy branch.
        self_.valid_sampled_token_count_gpu = None

    orig_pi = NPUModelRunner._prepare_inputs
    if not getattr(orig_pi, "_step5_shm_accept", False):

        @wraps(orig_pi)
        def _prepare_inputs(self, scheduler_output, num_scheduled_tokens):
            # The correction block runs inside ``_prepare_inputs`` (before the
            # input-id scatter), so the ring entry has to be resolved here
            # rather than at ``_calc_spec_decode_metadata``; the wait is on the
            # same pipeline dependency, just earlier, so the critical path is
            # unchanged.  ``_apply_tokens`` then finds nothing pending.
            plan = state.get("step")
            if _ACCEPT and _pp_active() and self.use_async_spec_decode:
                # Our rebuilt counters are final for every row; keep the
                # upstream kernel (whose prev-row mapping misses requests that
                # skipped the previous batch) out of the way on every rank.
                # PP=1 must keep the upstream correction: there is no ring to
                # rebuild the counters, and clearing the GPU counts here was
                # measured to degenerate long generations (4/16 loops).
                self.valid_sampled_token_count_gpu = None
                if plan is not None:
                    try:
                        with _timer("shm_wait"):
                            plan["wait_ms"] = _resolve(plan["pending"], plan["vals"])
                        _apply_accept_correction(self, plan)
                    except Exception:
                        logger.exception("STEP5 shm accepted-count correction failed")
            out = orig_pi(self, scheduler_output, num_scheduled_tokens)
            if _TRACE_IDS:
                # Diagnostic: the *device* num_computed_tokens each stage is
                # about to feed the attention/RoPE path, plus the CPU token
                # high-water mark; diff pp0..pp3 on (req, no) to see whether the
                # stages agree.
                try:
                    nrs = int(self.input_batch.num_reqs)
                    nc = self.num_computed_tokens[:nrs].to("cpu").tolist()
                    nsn = self.input_batch.num_tokens_no_spec[:nrs]
                    _trace(
                        "NC",
                        f"step={int(getattr(self, '_step5_tl_step', 0) or 0)} "
                        + " ".join(
                            f"{self.input_batch.req_ids[i][-6:]}:{int(nc[i])}/{int(nsn[i])}"
                            for i in range(min(nrs, 8))
                        ),
                    )
                except Exception:
                    pass
            return out

        _prepare_inputs._step5_shm_accept = True  # type: ignore[attr-defined]
        NPUModelRunner._prepare_inputs = _prepare_inputs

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
        _shm_name(),
        _WAIT_S * 1e3,
    )


_apply()
