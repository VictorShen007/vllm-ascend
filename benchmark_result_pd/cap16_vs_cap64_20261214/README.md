# cap16 vs cap64 A/B/A/B (2026-12-14)

Clean verification of the decode admission cap on the current PP4xTP4 / MTP3 stack.

Protocol: every leg is a fresh service instance (`STEP5_START_COOLDOWN_SECS=120`:
stop -> wait for all venv python processes to exit -> clear `/dev/shm` -> 120 s
cooldown -> start), fixed seed prompts, 3 rounds per leg, median of the 3 ITL p50
values. A/B/A/B ordering (cap16 -> cap64 -> cap16 -> cap64) rules out order and
thermal bias. NPU temperature 33-35 C, idle 88 W, so no thermal throttling.

## Graph mode (FULL_DECODE_ONLY), 16 concurrent / 16K input / 1K output

| leg | tag | config | ITL p50 (3 rounds, ms) | median (ms) | TPS | prefill TPS |
|---|---|---:|---:|---:|---:|---:|
| 1 | `verA16_1214` | cap16 | 65.55 / 66.14 / 65.07 | 65.6 | 921.6 | 14,715 |
| 2 | `verB64_1214` | cap64 | 82.38 / 81.09 / 84.55 | 82.4 | 730.9 | 14,913 |
| 3 | `verA16b_1214` | cap16 | 64.39 / 65.90 / 64.78 | 64.8 | 933.1 | 14,253 |
| 4 | `verB64b_1214` | cap64 | 82.27 / 81.42 / 83.67 | 82.4 | 721.6 | 14,948 |

- cap16 vs cap64: **ITL -17.6 ms (-21%), TPS +28%**; both independent runs of each
  cap agree (65.6/64.8 vs 82.4/82.4).
- KV 380,808 tokens on all four graph legs; no `already been bound`; health 200 after
  `Application startup complete`.
- `prefill TPS` in this table is the decode run's aggregate prefill throughput; the
  dedicated 16K -> 1-token prefill gate was not re-run per leg.

## Admission statistics are identical

Every steady 100-step window on both caps reports:

```
STEP5 decode cap: steps=100 avg_candidates=4.00 avg_admitted=4.00 avg_tokens=16
```

No window exceeds 4 candidates or 16 tokens (full extraction in
`cap_stats_full.txt`). So cap64 is **not** slower because it admits more requests:
the steady-state admission is the same. The 17.6 ms difference must come from step
shape / graph bucket / batch-queue interaction, not from admission. The code default
is cap16 (`VLLM_STEP5_DECODE_TOKEN_CAP` default 16), so the production stack is the
65.6 / 64.8 ms leg.

## Eager 2x2

| mode | cap64 | cap16 |
|---|---:|---:|
| eager (`enforce_eager`, cudagraph none) | 370.5 ms / 162 TPS | 371.3 ms / 165 TPS |
| graph (FULL_DECODE_ONLY) | 82.4 ms / 726 TPS | 64.8 ms / 933 TPS |

Eager is cap-neutral (~0.8 ms, within run noise); KV 387,139 tokens on both eager legs
(eager frees the cudagraph pool). Eager rounds: 372.82/369.59/370.46 (cap64) and
368.40/372.09/372.62 (cap16).

## Current-stack attribution (16K/1K, ITL p50)

eager+cap64 370.5 ms -> graph+cap16 64.8 ms is -305.7 ms in total:

- **graph mode: -288.1 ms (94.2%)**;
- **cap16 increment under graph: -17.6 ms (5.8%)**;
- cap16 under eager: ~0.

## Historical 274 -> 186 note

The 11-16 -> 11-18 drop (eager 274 ms / 268 TPS -> graph+cap16 186 ms / 330 TPS)
has no isolated cap16 A/B at the 186 point. The only 16K cap A/B (11-19, 124 ms
point, cap0 vs cap16) was neutral. So the historical 88 ms is attributed to graph
mode (~100%), with cap16 acting as an **enabler** (prevents >16-token steps from
falling back to eager), not a measured performance win. Absolute numbers are not
comparable across stacks (current eager 370 != 11-16 eager 274; current graph 65
!= 11-18 graph 186).

## Files

- `results/` - six benchmark JSONs (4 graph + 2 eager);
- `serve_logs/` - the six clean serve logs (KV, startup, cap windows);
- `ab_logs/` - the six A/B driver logs;
- `cap_stats_full.txt` - KV / bound check / all decode-cap windows per serve log.

Two earlier legs (01:36/01:50) were discarded: they ran after a 1-minute restart and
carry a teardown/thermal confound. Their conclusions matched, but only the
02:06-02:30 clean four-leg block is used here.

The mechanism behind the remaining 17.6 ms is still open; candidate hypotheses are
capture-bucket selection, run-ahead / batch-queue interaction, and host step time.
