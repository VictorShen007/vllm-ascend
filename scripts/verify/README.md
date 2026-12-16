# Step5 四形态部署 / 验收脚本

同一套代码（`vllm-ascend` @ `liuyuqing/step5-decode-merge`（封版代码/结果 `d4624b1` 起），
`vllm` @ `89fc615`，工作区干净），四种部署形态只靠启动参数区分。
本目录提供四个薄封装，方便同事一键起服 + 一键验收。

> 12-01 的 PP2 tombstone / PP≠4 MCB 回退 / serve 的 DP + `STEP5_DEVICE_IDS`
> 以及 12-16 的 PP4 phase balance / skip prompt copy 均已提交进上述分支快照，
> 直接按 §0.1 配对 checkout 即可，不要再用旧提交 + 工作区补丁的方式。

## 快速开始

16 卡上一次只能跑一种形态：`deploy_*` 会先按进程组停掉当前服务，再起新形态。

```bash
# 起服（默认 tag = profile 名；KEEP_TRITON_CACHE=1 已内置，避免冷 cache 首轮误判）
bash scripts/start/deploy_pp4.sh                # TP4×PP4（默认形态）
bash scripts/start/deploy_pp2.sh                # TP8×PP2，TPS 优先档（decode cap32）
bash scripts/start/deploy_pp1.sh                # TP16×PP1，TPS 优先档（decode cap64）
bash scripts/start/deploy_dp2.sh                # DP2×PP2×TP4（EP8 + 拓扑重排）

# 低时延替代档（decode cap16，TPS 低但 ITL 最低）
bash scripts/start/deploy_pp2_lat.sh            # PP2 ITL ~58.8ms / TPS ~513
bash scripts/start/deploy_pp1_lat.sh            # PP1 ITL ~57.5ms / TPS ~261

# 验收（服务保持在跑；脚本只读 + 压测，不会重启）
bash scripts/verify/verify_pp4.sh               # 依次: 指纹 -> KV -> prefill -> decode -> accept -> cap -> long_smoke
bash scripts/verify/verify_pp2.sh               # 对应 deploy_pp2.sh（cap32）
bash scripts/verify/verify_pp1.sh               # 对应 deploy_pp1.sh（cap64）
bash scripts/verify/verify_dp2.sh
bash scripts/verify/verify_pp2_lat.sh           # 对应 deploy_pp2_lat.sh
bash scripts/verify/verify_pp1_lat.sh           # 对应 deploy_pp1_lat.sh
```

自定义 tag / 覆盖参数（KEY=VAL 必须放在 tag 之后，export 会被 `start_only` 的硬编码默认覆盖）：

```bash
bash scripts/start/deploy_pp4.sh my_tag GMU=0.95 MAXSEQS=64
bash scripts/verify/verify_pp4.sh my_tag
```

只想看某形态会用什么参数、不启停服务：

```bash
DRY_RUN=1 bash scripts/start/deploy_dp2.sh
```

验收产物在 `benchmark_result_pd/verify_<profile>_<tag>_<时间>/`，汇总在 `report.txt`。
每个形态约 4–6 分钟（PP1/DP2 慢一些）。

## 四形态定版配置与参考值（2026-12-16 封版；PP4 并发档 + phase balance/skip prompt copy 默认开）

统一口径：MAXLEN=131072、capture=4,8,16,32,64、MTP K=3、图模式；
PP4 为并发档 **MAXSEQS=64 + cap64 + quantum16**，其余 profile MAXSEQS=32；
decode = bs16 / in 16K / out 1K × 3 轮；prefill = bs16 / 16K / out 1 token。

| profile | 拓扑 / decode cap | GMU | KV（tokens） | prefill | decode ITL p50 | decode TPS | coverage | accept mean_len |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pp4` | TP=4 PP=4， partition 26,24,23,19，MCB=6，**cap64+quantum16，MAXSEQS=64** | 0.92 | 379,663 | 15,417 | 63.6ms | 913.4 | 0.915 | 2.61 |
| `pp2` | TP=8 PP=2，shm=0，**cap32**，capture 4,8,16,32,64 | 0.92 | 507,271 | 11,231 | **74.94ms** | **806.7** | **0.930** | 2.68 |
| `pp2_lat` | 同上，cap16，capture 4,8,16,32,64 | 0.92 | 507,271 | 11,024 | 59.51ms | 495.5 | 0.466 | 2.68 |
| `pp1` | TP=16 PP=1，partition 92，**cap64**，capture 含 64 | 0.92 | 296,683 | 6,565 | **78.78ms** | **792.2** | **0.930** | 2.84 |
| `pp1_lat` | 同上，cap16 | 0.92 | 296,746 | 6,572 | 56.88ms | 253.1 | 0.214 | 2.82 |
| `dp2` | DP=2 PP=2 TP=4，EP=1，`--device-ids` 重排，cap16 | 0.90 | 481,208（聚合） | ~10,700（方差 8.4–10.9k） | 69.5–70.1ms | 831–881 | 0.958 | 2.74 |

prefill 门禁：PP4=15,078（标准），PP2=10,500，PP1=6,370，DP2=9,000（DP2 低轮
8.4k 是已知方差，门禁按低包络取）。cap16 的 PP2/PP1 coverage 只有 0.466/0.214，
说明 bs16 并不是真 16 并发；TPS 档 cap32/cap64 的 coverage 0.930–0.936 才是真 bs16。

### decode admission cap 档位（保 TPS 牺牲 ITL）

`VLLM_STEP5_DECODE_TOKEN_CAP` 控制每 engine step 的 decode token 预算（默认 16）：

- 每 step 请求数 ≈ cap/4（MTP K=3 时每请求 ~4 token），在飞解码请求 ≈ (cap/4) × pp；
- cap 提高 → 并发提高 → TPS 升、ITL 升；16 并发下 PP2 的最优是 **cap32**（cap64 预测
  128ms/464 TPS，反而更差）；PP1 的最优是 **cap64**（16 请求全在飞）。
- **桶 32 图曾数值退化（12-03 已修）**：router gate 的 Triton kernel 允许 m≤32 但
  `BLOCK_M` 固定 16 且无 M 循环，m=32 时后 16 行不写 → 长生成循环；16/40/64 桶不受
  影响（40/64 走 vendor fallback）。修复后 capture 统一回标准档 `4,8,16,32,64`，
  PP2 cap32 质量过（long_smoke 12/16 bad=0）且 TPS 806.7/ITL 74.9ms。PP1 提 TPS 仍用
  **cap64**（cap32 只有 ~440 TPS，8 请求在飞）。
- 默认 `deploy_pp2.sh`/`deploy_pp1.sh` 已切到 TPS 优先档；要最低 ITL 用 `*_lat`。

### 指标说明

- **`cap_check`（首都问答短答）** = `scripts/accuracy/cap_check.py`：16 并发
  "The capital of X is"、32 tokens，答案包含首都即通过；基线 15–16/16。它是图模式
  短答正确性门禁，**不是** decode admission cap=16 那个 cap。
- **`accept`（采信率）** = MTP 投机解码接受情况，取自 `/metrics` 的
  `vllm:spec_decode_num_drafts_total` 与 `vllm:spec_decode_num_accepted_tokens_total`
  在 decode 3 轮前后的差值：`mean_len` = 每个 draft step 平均接受的 token 数（K=3），
  括号内 `pos0/pos1/pos2` = 逐位置接受率；`mean_len/K` = 整体采信率。
- **`coverage`** = `decode_window_tokens / total_decode_candidate_tokens`（0–1）。
  cap16 时 PP2/PP1 的 coverage 只有 ~0.47/~0.22，说明 bs16 实际只有 8/4 个请求在飞，
  **测到的不是真 bs16 吞吐**；TPS 档 cap32/cap64 的 coverage 应 ~0.90。

### 各形态的坑（脚本已处理，手工改参数时注意）

- **PP2**：性能档固定 `VLLM_STEP5_PP_SHM=0`；ring 打开是功能档（ITL 会差 ~1ms、KV 少一半）。
  capture 64 < MTP 潜在 128 的 warning 是已知 issue #8240，不影响正确性。
- **PP1**：`capture` 必须含 64，否则 AICPU 崩。GMU 必须 ≥0.92 才能过 16×16K 的物理容量；
  stock harness 的 `0.9×KV` 保守 guard 会误判 skip，所以 `verify_pp1.sh` 用 guard=1.0 的
  harness 副本（`/tmp` 外的只读副本，落在验收 outdir 里）。PP1 的 decode 容量本身是过线的。
  另外 PP1 服务运行 ~7 分钟后可能 AICPU 崩（12-01 §11.5 的已知不稳定），长测/正确性尽量
  放在刚起服的实例上；必要时先跑 `cap_check`/`long_smoke` 再跑 decode。
- **DP2**：`--device-ids 0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15` 不能省（否则 EP/DP 跨两个
  8 卡 HCCS 岛，ITL +14ms）。`--data-parallel-size` 依赖本分支已提交的 serve 脚本 DP/DEVICE_IDS 支持。
  验收时 KV 守卫用聚合值（`verify_common.sh` 已按日志多行求和）。
- **PP2 cap32**：桶 32 图 12-03 已修复（router gate BLOCK_M 行覆盖），capture 用标准档
  `4,8,16,32,64` 即可；TPS ~807 / ITL ~74.9ms / coverage 0.930。低时延仍用 `pp2_lat`。
- **冷 cache**：不设 `STEP5_KEEP_TRITON_CACHE=1` 时首个 16K prefill 只有 ~10k TPS，
  是冷态不是回归；deploy 脚本默认已设。
- **换形态间隔**：连续 kill/起服后服务可能数分钟后 AICPU 崩（`stream is invalid` 族）；
  重要验收尽量放在干净起服的实例上，两次起服之间留 ≥1–2 分钟。
- 起服前先看 `df -h /data/lyq_pypto`：`/data` 写满会伪装成起服挂死。

## 一键跑完四形态（顺序执行，约 30–40 分钟）

```bash
for p in pp4 pp2 pp1 dp2; do
  bash scripts/start/deploy_${p}.sh sweep_${p} && \
  bash scripts/verify/verify_${p}.sh sweep_${p}
  echo "---- $p done rc=$? ----"
done
```

> 注意：`deploy_*` 返回 0 只代表 health 200 + KV 打印成功；验收结论看 verify 的
> `VERDICT=PASS/FAIL` 与 `report.txt`。
