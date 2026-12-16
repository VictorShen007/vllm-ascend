# 2026-12-16 GBSA metadata 507018 根因修复 + 全 16K 并发矩阵

## 修复

`vllm_ascend/models/step5/dsa_attention.py` `AscendStep5DSAMetadataBuilder.build()`
decode 分支曾对任何 `graph_shape = num_input_tokens in {4,8,16,32,64}` 的步都把
`active_decodes` 扩到 capture 桶大小；eager 混合 batch 的总 token 数恰好等于桶时
（实测 `[decode q=4, catch-up q=12] = 16`）会把 12-token 请求吞进 decode metadata：
`cu_seqlens_q=[0,4,16]`（sum=16, max=12）与 `counts=[1,8]`（max_q=4）不符 →
`GenericBlockSparseAttentionMetadata` AICPU 校验失败 507018。

修复：仅当 `num_prefills==0`、所有 query_len==`decode_query_len`、且
`len(qsl_cpu)-1 == num_input_tokens//decode_query_len` 时才扩 `active_decodes`。
诊断开关 `VLLM_STEP5_GBSA_VALIDATE=1`（默认关）抓到失败行，见 `diag_repro/`。

## 结果（PP4×TP4 统一并发档：MAXSEQS=64 + cap64 + quantum16；GMU 0.92）

### 1. verify_pp4（干净起服 `fix64_1216`，PASS）

- prefill bs16/16K: **15,369.91 TPS**（门禁 15,078）
- decode bs16/16K/1K: **65.97ms / 913.21 TPS / coverage 0.943**
- accept mean_len 2.69（98.7 / 86.3 / 84.3%）
- cap_check 16/16；long_smoke 12/16 bad=0

### 2. 全 4/8/16/32/64 × 16K/1K 同实例连续 3 轮（`sweep_all16k/`，PASS，0 ERROR）

| cc | input/output | ITL p50 | decode TPS | coverage | complete |
|---:|---|---:|---:|---:|---:|
| 4  | 16384/1024 | 52.38ms | 270.9 | 0.897 | 4/4 |
| 8  | 16384/1024 | 63.70ms | 480.3 | 0.948 | 8/8 |
| 16 | 16384/1024 | 65.92ms | 917.2 | 0.918 | 16/16 |
| 32 | 16384/1024 | 111.80ms | 1061.5 | 0.937 | 32/32 |
| 64 | 16384/1024 | 135.19ms | 1773.1 | 0.898 | 64/64 |

### 3. 此前必崩场景单测（`single_32_64_16k/`）

- 32×16K 纯 decode：32/32 complete，ITL 107.55ms / 981.22 TPS / cov 0.885
- 64×16K 纯 decode：64/64 complete，ITL 131.23ms / 1815.35 TPS / cov 0.890（稳态 KV 83.8%）

### 4. 默认“每档重启”路径（`restart_cc8/`）

`STEP5_SWEEP_RESTART_EACH=1 STEP5_SWEEP_ITERS=1 bash bench_concurrency_sweep.sh 8`
→ deploy_pp4 自动重启 + cc8 16K：66.48ms / 449.4 TPS / cov 0.935 PASS。

## 5. 最终封版：32/64 并发 ITL 修复（`final_itl_fix_1216/`）

根因与修复见 `final_itl_fix_1216/README.md`：PP4 相位失衡（cc32 冻结成 16/8/4/4 相位，
混合 64/32/16/16 token 步）+ InputBatch 每步重拷 16K prompt（~0.48ms/req）。修复为
vllm `89fc615`（skip prompt copy）+ 本仓相位均衡/重新锚定（默认 PP4 开，env=0 可回退）。

| 场景 | 基线（本目录上表） | 最终封版（`fixprod_1216`） |
|---|---:|---:|
| cc32 ITL p50 / TPS | 111.80ms / 1061.5 | **83.57ms / 1436.3** |
| cc64 ITL p50 / TPS | 135.19ms / 1773.1 | **122.48ms / 2030.4** |
| bs16 verify decode | 65.97ms / 913.21 | **63.58ms / 913.37** |

`verify_pp4 fixprod_1216` PASS：prefill **15,416.64**（门禁 15,078）/ decode
**63.58ms / 913.37 TPS** / coverage 0.915 / complete 16/16 / cap_check 15/16 /
long_smoke 12/16 bad=0。cc64 仍 >100ms（bucket64 compute 下界 ~95ms），已记录为后续方向。

## 复现

```bash
# 启动（同一个实例，默认即并发档；需要已合入本仓修复）
bash scripts/start/deploy_pp4.sh conc
# 测试（默认每档重启；快速体检设 STEP5_SWEEP_RESTART_EACH=0）
bash scripts/benchmark/bench_concurrency_sweep.sh
```

KV 守卫：serve 日志 `GPU KV cache size`（≈379,663）按 131,072-token 请求粒度估算，
低估 16K 请求容量；sweep 默认 `STEP5_SWEEP_GUARD_KV=1300000`（实测有效容量 ~1.25M）。
