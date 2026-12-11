# τ³-bench full run — 2026-12-11

## Run config

- PP4×TP4, MTP K=3, max_model_len 131072, max_num_seqs 32, capture 4/8/16/32/64, GMU 0.92.
- evalscope `tau3_bench`, `--repeats 8 --eval-batch-size 16 --use-cache` (supervisor resume cycles).
- generation: temperature 1.0 / top_p 0.95 / top_k 0 / max_tokens 8192; banking retrieval BM25.
- **user simulator = self-play on the same `step5-preview-b` endpoint; judge = local self-judge**
  (official τ³ judge is GPT-5.6 Luna) → not directly comparable to the official leaderboard.

## Metrics (evalscope report)

Primary metric = **pass^1** (`accuracy`, `pass_hat_k` with k=1); **pass^8** = strict all-8 attempts.

| subset | pass^1 | pass^8 |
|---|---:|---:|
| airline | **79.75%** (319/400) | **54.00%** (27/50) |
| retail | **84.87%** (774/912) | **50.00%** (57/114) |
| telecom | **97.15%** (886/912) | **85.96%** (98/114) |
| banking_knowledge | **21.26%** (165/776) | **5.15%** (5/97) |
| **overall** | **71.47%** (2,144/3,000) | **49.86%** (187/375) |

- pass^2 … pass^7 overall: **64.92 / 60.81 / 57.79 / 55.37 / 53.32 / 51.50%**.
- Execution: requested 3,000 / succeeded 3,000 / errored 0 / incomplete false; 375 tasks.

## Banking known limitation

- Final banking pass^1 = **21.26% (165/776)**.
- Failure decomposition on a 623-row snapshot: pass 23.9%; required assistant action never executed 29.9%;
  wrong argument/decision 27.3%; all golden actions matched but extra DB writes polluted the final state 5.1%;
  ACTION-only fail (DB ok) 4.7%; `max_steps` termination 4.3%; user simulator missed required action 1.8%;
  extra parameters 1.1%; other 1.9%.
- 45 tasks scored 0/8; only 5 tasks scored 8/8. Failures are stable across repeats (same policy path).
- Not service degradation; the task set is solvable (e.g. task_005's documented special support code).
- Full analysis: `banking_failure_analysis_1211.md`.

## Stability / 207001

- Two GBSA-metadata AICPU 507018 crashes (12-10 18:03 / 21:45, single-client batch-16 long banking dialogues)
  were auto-recovered by the supervisor; 48 error rows pruned/re-run each; service health 200.
- No 207001 recurrence across the full multi-cycle run; indexer scan variants bounded to ≤14.

## AA-LCR V1.1 (reference)

- **83.46% (323/387)**; valid-generation **88.98% (323/363)**; 24 generations rejected by the 131,072
  context limit and 13 judge parse errors excluded. Local self-judge; official judge is GPT-5.6 Luna.
