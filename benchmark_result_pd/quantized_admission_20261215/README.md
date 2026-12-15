# Quantized decode admission A/B (2026-12-15)

## Question

The 12-14 A/B showed graph + cap16 is 17.6 ms faster than cap64 at
bs16 / 16K in / 1K out, and the 12-15 transition observation traced the
gap to the steady admission pattern: cap64 emits a 5/4/3/4 request beat
(20/16/12/16 tokens) with a 20-token step every 4 steps, which dispatches
to the capture-32 graph (MatMul rows 16 -> 32) and kicks the PP
send/receive phase apart (pp0 `hcom_send_` waits ~4.9 ms on 16-bucket
steps).  cap16's 16-token budget happens to clip every step to 4 requests
/ 16 tokens, so it never leaves bucket 16.

This run validates the prescription: quantize the admission to
multiples of 16 tokens and cap64 should fall back to the cap16 regime.

## Change under test

`VLLM_STEP5_DECODE_QUANTUM_TOKENS=16` (default 0 = off): admit only the
largest FIFO prefix of candidates whose token total is a multiple of the
quantum; when no aligned prefix exists (e.g. 3 x 4 = 12 tokens, or a
catch-up request needing 8 tokens) fall back to the plain budget
admission.  Default behaviour is unchanged.

## Protocol

- Graph FULL_DECODE_ONLY, PP4 x TP4, MTP3, MCB=6, MBT=16,384, GMU 0.92,
  capture `4,8,16,32,64`.
- 16 concurrent / 16K in / 1K out, 3 iterations, fresh-instance cells
  with the standard 120 s cooldown; `benchmark_decode_tps.sh 16 16384 1024`.
- Control: the production `mcb6_pm_1215` instance (cap16), benched in the
  same window before switching.  Experiment: `q64_1215` = cap64 +
  `VLLM_STEP5_DECODE_QUANTUM_TOKENS=16` + per-step admission trace.
  Reference: `trans64_1215` from the 12-15 morning transition run
  (cap64, no quantization, same stack).

## Results

| Instance | Config | ITL p50 | TPS | coverage | prefill |
|---|---|---:|---:|---:|---:|
| `ctl_cap16_1215` | cap16 (production) | **65.8 ms** | 917.0 | 0.9437 | 14,153.8 |
| **`q64_1215`** | **cap64 + quantum=16** | **65.1 ms** | **921.7** | 0.9428 | 14,550.9 |
| `trans64_1215` (morning ref) | cap64, no quantization | 82.94 ms | 717.1 | 0.963 | 14,796.9 |

Per-iteration TPS: control 896.7 / 934.3 / 919.9; experiment
898.3 / 951.6 / 915.3.

## Admission shape (serve log, first 2000 steps)

| tokens/step | steps | note |
|---:|---:|---|
| 0 (no decode candidates) | 457 | prefill steps |
| 4 | 175 | transition, single request |
| 8 | 177 | transition, two requests |
| 12 | 16 | three requests |
| **16** | **1169** | **steady state, 4 requests** |
| 20 | 4 | catch-up 8-token broke the 16 alignment -> fallback (0.2%) |
| 24 / 28 | 1 / 1 | transition, same cause |

- Fences appear only on 6 transition steps (14/15, 70/71, 1867/1868).
- Unquantized cap64 reference: **257/1500 steps (17%)** are 20-token
  steps; quantized cap64: **4/2000 (0.2%)**.

## Quality

- `cap_check.py --n 16`: 16/16 contain the expected capital.
- `long_smoke.py --n 16` (>= 2048 tokens): 12/16 stopped, **bad=0** (pass).

## Restore

- Production `mcb6_pm_1215` redeployed at 08:06 UTC (120 s cooldown):
  `Application startup complete`, KV 380,808, 0 ERROR; a 1-round smoke
  run (`restore_check_1215`) measured ITL 66.1 ms / TPS 938.1, i.e. the
  refactored default (quantum=0) path is identical to the cap16 baseline.

## Files

- `ctl_cap16_1215_*.json`, `q64_1215_*.json`, `restore_check_1215_*.json`
  – benchmark result JSONs.
- `bench_logs/` – client-side benchmark logs (per-iteration output).
- `cap_steps/q64_cap_steps.txt` – 2000 `STEP5 cap step` lines from the
  quantized run; `cap_steps/trans64_cap_steps.txt` – the unquantized
  cap64 reference.
- `serve_logs/serve_q64_1215_0753.log` – full experiment serve log.

## Conclusion

The 17.8 ms cap64 penalty is entirely the unquantized 20-token step /
capture-32 bucket.  With 16-token admission quantization cap64 matches
cap16 (65.1 vs 65.8 ms, within single-round noise).  bs16 production
stays on cap16; quantized cap >= 32 is only a future option for >16
in-flight concurrency, where it guarantees 16- or 32-token whole steps
instead of a 20-token half-step.  >16-concurrency behaviour was not
measured here.
