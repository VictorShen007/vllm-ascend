# 2026-12-16 最终封版：32/64 并发 ITL 诊断与修复

配套 vllm 提交：`89fc615`（`gpu_input_batch.py` skip prompt copy）；本仓提交见本次 commit。
服务标签 `fixprod_1216`（PP4×TP4 graph，MAXSEQS=64 + cap64 + quantum16 + MCB=6，
两个修复均为默认开；`VLLM_STEP5_DECODE_PHASE_BALANCE=0` / `VLLM_STEP5_SKIP_PROMPT_COPY=0` 可回退）。

## 根因

- PP4 固定 rotation fence（`next_decode_eligible_step = current + pp`）使每个请求每 4 个
  engine step 解码一次 ⇒ **ITL ≈ 4 × 单步周期**。
- **cc32 相位失衡**：prefill→decode 过渡把 32 个请求冻成 **16/8/4/4** 相位（每 4 步为
  64/32/16/16 token = bucket 64/32/16/16 混合步）。16-req 步的 host 准备与该相位错位
  形成 ~40ms 气泡（pp3 `hcom_receive` 等 ~21ms），cycle ~112ms。
- **InputBatch 每步重拷 prompt**：PP 相位每步调度互不相交的请求子集，其余请求被移出
  persistent batch，下一相位 `add_request()` 重新拷贝完整 16K prompt list（numpy 赋值
  ~0.48ms/请求）：cc64 `update_states` 9.8ms/step，cc32 ~4.7ms/step。
- **cc64 计算下界**：稳态 16/16/16/16 相位 = 每步 64 token（bucket64）；device kernel
  union pp0/1/2/3 = 22.2/22.7/23.7/21.8ms（pp2 GroupedMatmul M=512 ~8.9ms），4 步
  compute 下界 ~95ms；当前仍含 host/流水开销，ITL ~122ms。

## 修复

1. **vllm `gpu_input_batch.py`（89fc615）**：`num_computed_tokens >= num_prompt_tokens`
   的 re-add 跳过 prompt 整段拷贝（decode 只读 `>= num_prompt_tokens` 的位置）。
   `update_states`：cc64 9.8→~1.7ms，cc32 4.7→~0.9ms。
2. **vllm-ascend 相位均衡（PP4 默认开）**：
   - `patch_step5_pp_dev_tokens.py`：每个请求首个 decode 按 round-robin 分配 phase residue。
   - `patch_step5_decode_cap.py`：将因 token budget 延迟的首个 decode 重新锚定到目标
     residue；开启时关闭 quantum 对齐（否则过渡期 5–7 请求 partial phase 被 quantum
     fence 迁移，最终仍退化回 16/8/4/4）。
   - 稳态实测 cc32 准入 = `[8,8,8,8,...]`（每步 32 token，全 bucket32）。

## 结果（干净服务 `fixprod_1216`，无诊断开关，16K/1K）

### 1. verify_pp4（`verify_pp4/`，PASS）

- prefill bs16/16K：**15,416.64 TPS**（门禁 15,078）
- decode bs16/16K/1K：**63.58ms / 913.37 TPS / coverage 0.915 / complete 16/16**
- accept mean_len 2.61（98.6 / 82.2 / 80.2%）
- cap_check **15/16**；long_smoke **12/16 stopped, bad=0**

### 2. 并发（`clean_cc32/`、`clean_cc64/`，各自 1 iter 干净实测）

| cc | ITL p50（前 → 后） | decode TPS（前 → 后） | coverage | prefill TPS | accept |
|---:|---:|---:|---:|---:|---:|
| 32 | 111.80ms → **83.57ms**（−25.2%） | 1061.5 → **1436.3**（+35.3%） | 0.920 | 15,989.8 | 2.62 |
| 64 | 135.19ms → **122.48ms**（−9.4%） | 1773.1 → **2030.4**（+14.5%） | 0.910 | 14,502.8 | 2.80 |

- 基线 = `../sweep_all16k/`（12-16 `fix_all16k_1216` 3 轮，cap64+quantum16、无本修）。
- 自带脚本默认路径复验（`deploy_pp4.sh` 无额外 env + `STEP5_SWEEP_RESTART_EACH=0
  STEP5_SWEEP_ITERS=1 bash scripts/benchmark/bench_concurrency_sweep.sh 32,64`）：PASS，
  cc32 **86.19ms / 1443.2 TPS / cov 0.949**，cc64 **125.44ms / 1985.0 TPS / cov 0.910**
  （轮间噪声 ~2–3ms；`deploy_pp4.sh` 已显式传 `VLLM_STEP5_DECODE_PHASE_BALANCE=1` /
  `VLLM_STEP5_SKIP_PROMPT_COPY=1`）。
- 注：benchmark 的 ITL 是 chunk 间隔（MTP 下一个 chunk 平均 ~3.6–3.8 token）；
  折算每 token：cc32 ~22–23ms、cc64 ~32ms。
- cc32 已 <100ms；cc64 仍 >100ms：bucket64 device compute 下界 ~95ms，需继续优化
  MoE GroupedMatmul/小 kernel、stage 均衡或换拓扑/MTP 取舍才能进一步压到 100ms 以下。

## 复现

```bash
# 起服（deploy_pp4.sh 显式传 VLLM_STEP5_DECODE_PHASE_BALANCE=1 /
# VLLM_STEP5_SKIP_PROMPT_COPY=1；代码默认也开；=0 可回退）
bash scripts/start/deploy_pp4.sh final
STEP5_NUM_KV_CACHE=1300000 STEP5_BENCH_ITERS=1 \
  bash scripts/benchmark/benchmark_decode_tps.sh 32 16384 1024
STEP5_NUM_KV_CACHE=1300000 STEP5_BENCH_ITERS=1 \
  bash scripts/benchmark/benchmark_decode_tps.sh 64 16384 1024
bash scripts/verify/verify_pp4.sh final
# 或用自带并发扫描脚本（默认 guard=1300000）：
# STEP5_SWEEP_RESTART_EACH=0 STEP5_SWEEP_ITERS=1 \
#   bash scripts/benchmark/bench_concurrency_sweep.sh 32,64
```
