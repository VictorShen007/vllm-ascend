# Step5 四形态部署 / 验收脚本

同一套代码（`vllm-ascend` @ `5cf6a2d` + 工作区 3 个未提交文件，`vllm` @ `3827661`），
四种部署形态只靠启动参数区分。本目录提供四个薄封装，方便同事一键起服 + 一键验收。

> **不要 `git checkout` 工作区的 3 个未提交文件**（12-01 的 PP2 tombstone / PP≠4 MCB
> 回退 / serve 的 DP + `STEP5_DEVICE_IDS`）。PP2/PP1/DP2 都依赖它们，DP2 没有就直接起不来。

## 快速开始

16 卡上一次只能跑一种形态：`deploy_*` 会先按进程组停掉当前服务，再起新形态。

```bash
# 起服（默认 tag = profile 名；KEEP_TRITON_CACHE=1 已内置，避免冷 cache 首轮误判）
bash scripts/start/deploy_pp4.sh                # TP4×PP4（默认形态）
bash scripts/start/deploy_pp2.sh                # TP8×PP2（shm=0 性能档）
bash scripts/start/deploy_pp1.sh                # TP16×PP1（131K 长上下文）
bash scripts/start/deploy_dp2.sh                # DP2×PP2×TP4（EP8 + 拓扑重排）

# 验收（服务保持在跑；脚本只读 + 压测，不会重启）
bash scripts/verify/verify_pp4.sh               # 依次: 指纹 -> KV -> prefill -> decode -> cap -> long_smoke
bash scripts/verify/verify_pp2.sh
bash scripts/verify/verify_pp1.sh
bash scripts/verify/verify_dp2.sh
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

## 四形态定版配置与参考值（2026-12-02）

统一口径：MAXLEN=131072、MAXSEQS=32、capture=4,8,16,32,64、MTP K=3、图模式；
decode = bs16 / in 16K / out 1K × 3 轮；prefill = bs16 / 16K / out 1 token。

| profile | 拓扑 / 关键参数 | GMU | KV（tokens） | prefill | decode ITL p50 | decode TPS | accept mean_len |
|---|---|---:|---:|---:|---:|---:|---:|
| `pp4` | TP=4 PP=4，partition 26,24,23,19，MCB=6 | 0.92 | 380,808 | 15,429 | 65.9ms | 908 | 2.82 |
| `pp2` | TP=8 PP=2，partition 46,46，**shm=0** | 0.92 | 507,271 | 11,292 | 58.8ms | 513（cap16） | 2.71 |
| `pp1` | TP=16 PP=1，partition 92，capture 必含 64 | 0.92 | 296,683 | 6,571 | 57.5ms | 261（bs16） | 2.82 |
| `dp2` | DP=2 PP=2 TP=4，EP=1，`--device-ids` 重排 | 0.90 | 481,144（聚合） | ~10,700（方差 8.4–10.9k） | 69.5–70.1ms | 849–881 | 2.60 |

prefill 门禁：PP4=15,078（标准），PP2=10,500，PP1=6,370，DP2=9,000（DP2 低轮
8.4k 是已知方差，门禁按低包络取）。

### 指标说明

- **`cap_check`（首都问答短答）** = `scripts/accuracy/cap_check.py`：16 并发
  "The capital of X is"、32 tokens，答案包含首都即通过；基线 15–16/16。它是图模式
  短答正确性门禁，**不是** decode admission cap=16 那个 cap。
- **`accept`（采信率）** = MTP 投机解码接受情况，取自 `/metrics` 的
  `vllm:spec_decode_num_drafts_total` 与 `vllm:spec_decode_num_accepted_tokens_total`
  在 decode 3 轮前后的差值：`mean_len` = 每个 draft step 平均接受的 token 数（K=3），
  括号内 `pos0/pos1/pos2` = 逐位置接受率；`mean_len/K` = 整体采信率。

### 各形态的坑（脚本已处理，手工改参数时注意）

- **PP2**：性能档固定 `VLLM_STEP5_PP_SHM=0`；ring 打开是功能档（ITL 会差 ~1ms、KV 少一半）。
  capture 64 < MTP 潜在 128 的 warning 是已知 issue #8240，不影响正确性。
- **PP1**：`capture` 必须含 64，否则 AICPU 崩。GMU 必须 ≥0.92 才能过 16×16K 的物理容量；
  stock harness 的 `0.9×KV` 保守 guard 会误判 skip，所以 `verify_pp1.sh` 用 guard=1.0 的
  harness 副本（`/tmp` 外的只读副本，落在验收 outdir 里）。PP1 的 decode 容量本身是过线的。
  另外 PP1 服务运行 ~7 分钟后可能 AICPU 崩（12-01 §11.5 的已知不稳定），长测/正确性尽量
  放在刚起服的实例上；必要时先跑 `cap_check`/`long_smoke` 再跑 decode。
- **DP2**：`--device-ids 0,1,2,3,8,9,10,11,4,5,6,7,12,13,14,15` 不能省（否则 EP/DP 跨两个
  8 卡 HCCS 岛，ITL +14ms）。`--data-parallel-size` 依赖工作区未提交的 serve 脚本改动。
  验收时 KV 守卫用聚合值（`verify_common.sh` 已按日志多行求和）。
- **PP2 cap32 实验**：TPS 可到 ~736，但 capture 里的 **32 桶本身有数值退化**，必须换成
  `4,8,16,40,64`（12-02 §12）。默认验收是 cap16 基线，不动这个。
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
