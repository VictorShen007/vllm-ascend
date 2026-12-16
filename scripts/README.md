# Step5 910B2C 复现脚本集（vllm + vllm-ascend）

本目录是 Step5 在 **910B2C ×16（TP4 × PP4）** 上的标准启动与压测脚本，目标是让同事
拿同一份代码 / 同一个 config 直接复现我们的数字。

- 适用代码：`vllm-ascend` 本仓 + 配套 `vllm` 的 `liuyuqing/step5-decode-merge` 分支
  （含 `STEP5_PP_PARTITION_FILE` 文件通道）。**两仓必须成对使用**：团队
  `dev_0.27.0_step5` 还没有这个提交，只换 vllm 会让分区文件被忽略、退回均分。
- 适用版本：**triton-ascend 3.2.2**（定版；3.6.0 已弃用）。本仓的 3.2.2 捕获修复在
  `vllm_ascend/patch/platform/patch_step5_triton_capture.py`（3.6 下自动 no-op，
  回退开关 `VLLM_STEP5_TRITON_CAPTURE_PATCH=0`）。
- 标准口径：**bs16 / input 16K / output 1K / MTP K=3 / FULL_DECODE_ONLY 图模式**；
  每轮之间必须重启服务（服务老化明显，单轮噪声 ±1.5 ms）。
- **最终封版（2026-12-16，`fixprod_1216`）**：bs16/16K/1K ITL **63.6 ms** / TPS 913.4，
  prefill **15,416.6 TPS**（门禁 15,078）；cc32 **83.57 ms / 1436.3 TPS**、
  cc64 **122.48 ms / 2030.4 TPS**；`cap_check` 15/16、`long_smoke` 12/16 bad=0。
  完整结果见 `benchmark_result_pd/concurrency_16k_fix_20261216/`。
- 历史基线（2026-11-26，11-26 五项改动后）：ITL p50 69.6 ms（4 轮中位
  68.90/69.30/69.92/70.23）、prefill 15,195–15,210 TPS、`cap_check --n 16` 16/16、KV 356,161。
- 3.2.2 合入点（2026-11-23）：prefill 15,177、ITL 72/72/74/89、decode 860、
  accept 2.88、KV 360,157；3.6 对照 71/71/73/89、876 TPS、15,095 TPS。

## 0. 前置条件

1. **CANN 9.1.0 + Step5 自定义算子 vendor**（仓库 `scripts/setup/` 内有
   `cann-ops-transformer-step5_910B_linux-x86_64.run` 与 wheel；装到
   `/usr/local/Ascend/cann-9.1.0/opp/vendors/step5_910B_transformer`）。
2. **Python venv**：`triton 3.2.0` + `triton-ascend 3.2.2`，并以 editable 方式装好
   两仓（`pip install -e vllm --no-deps --no-build-isolation` 等）。
3. **模型权重**（`step5-preview-b-int8`）与 **hf-config**：仓内
   `scripts/start/hf-config/config.json` 就是标准 config，无需外部路径。
4. 目录布局（默认假设，可用环境变量覆盖）：

   ```
   <workdir>/vllm-ascend     本仓
   <workdir>/vllm            vllm
   <workdir>/venv            python 环境
   ```

   机器相关路径覆盖：
   `STEP5_MODEL`（权重）、`STEP5_VENDOR`/`STEP5_ASCEND_HOME`（CANN）、`STEP5_VENV`、
   `STEP5_HF_CONFIG`、`STEP5_LOG_DIR`、`STEP5_OUT_DIR`。

### 0.1 两仓配对（同事验证时按这个快照）

| 仓 | 分支 | 验证快照 |
|---|---|---|
| vllm-ascend | `liuyuqing/step5-decode-merge` | 本分支 head（封版代码/结果 `d4624b1` 起，PR #18） |
| vllm | `liuyuqing/step5-decode-merge` | `89fc615`（PP 分区文件通道 + summary-layout tile + skip prompt copy，PR #3） |

只换其中一边会出现：vllm 侧缺 `STEP5_PP_PARTITION_FILE` ⇒ 分区文件被忽略、退回均分；
vllm 侧缺 `89fc615` ⇒ 已 prefill 请求每步重拷 16K prompt，cc32/64 ITL 退回 ~112/135ms；
vllm-ascend 侧缺 11-26 改动 ⇒ indexer prep / mask / pad 仍是旧路径，ITL 回到约 72.6 ms。

本目录的 serve 脚本用 venv 里的 editable 安装（`pip install -e` 会生成
`vllm/_version.py`，版本按 dev 串走）。如果改用 `PYTHONPATH` 直接注入源码、没有
`_version.py`，必须 `export VLLM_VERSION=0.27.0`，否则版本分派会落到错误分支；
两种装法二选一，不要混用。

## 1. 目录结构

```
scripts/
  step5_env.sh                 公共默认值（所有脚本 source 它，勿直接执行）
  start/
    serve_step5_mtp3.sh        ★ 标准起服（MODE=graph|eager|piecewise；TP/PP/MTP/env 可覆盖）
    start_only.sh              只起服 + 等 health（自己控请求）
    start_gate.sh              起服 + 只跑 prefill 门禁（快速判回归）
    dp2_pp2_tp4_full_decode_only.sh
                               上游 3.2.2 新增：PP2×DP2×TP4 形态（EP8）
    hf-config/config.json      标准 hf-config
  benchmark/
    clean_round.sh             ★ 干净停服 + 标准全量轮（起服→n=16→prefill+decode bs16）
    round_runner.sh            全量轮本体（被 clean_round 调用）
    bench_baseline_mtp3.sh     prefill + decode 全量（warmup + 3 轮 + accept 交叉校验）
    benchmark_decode_tps.sh    decode-only（A/B 用，~10 min）
    bench_concurrency_sweep.sh ★ 并发扫描 4/8/16/32/64（默认矩阵全 16K/1K）
    bench_prefill_gate.sh      纯 prefill 门禁（bs16/bs32）
    benchmark_prefill_tps.sh   上游 3.2.2 新增：prefill 批量扫描
    step5_benchmark_pd_tps.py  压测 harness（流式 + return_token_ids 精确计数）
    step5_flops_calculator.py  MFU 计算器
  accuracy/
    cap_check.py               16 并发首都问答（服务是否真活 + 粗精度）
    decode_output_check_pb.py  16 用例 decode 输出检查
    dump_greedy_outputs.py     逐条贪心输出落盘（16 条）
    compare_greedy_outputs.py  两次 dump 逐条对比
  setup/                       CANN 自定义算子安装包、skill.md
```

### 1.1 上游 3.2.2 新增脚本

- `scripts/start/dp2_pp2_tp4_full_decode_only.sh`：PP=2 / DP=2 / TP=4，EP=8，
  `VLLM_PP_LAYER_PARTITION=46,46`，`GMU` 默认 0.90；是上游 25_pp2_tp4_dp2 战场的
  decode ITL 优化口径。本轮 16 卡标准验收仍以 `serve_step5_mtp3.sh`（PP4×TP4）为准，
  这个形态没有在本轮重新跑过全量门禁。脚本里的 `/workspace/...` 和模型路径是上游
  机器写法，换机要改 `MODEL_PATH` 和 `PYTHONPATH`。
- `scripts/benchmark/benchmark_prefill_tps.sh`：上游 prefill 批量扫描脚本。本目录的
  prefill 门禁仍用 `bench_prefill_gate.sh`（bs16 / 门禁 15,078），两者口径不同，不要混用。
- `scripts/setup/`：CANN 自定义算子安装包与环境组装 skill。`skill.md` 是**上游
  3.2.2 线**的说明（`tzg_full_decode_only` / `/workspace` / PYTHONPATH 注入），
  与本分支的 editable venv + `serve_step5_mtp3.sh` 是两种装法；按本 README 走时
  不要照抄其中的分支名和路径，二选一，不要混用。

## 2. 快速开始

```bash
# (1) 标准全量轮（停服→起服→n=16→prefill bs16 + decode bs16，约 20 分钟）
bash scripts/benchmark/clean_round.sh t1
#   起服日志 logs/serve_t1_<HHMM>.log；压测日志 logs/bench_t1.log；结果 benchmark_result_pd/

# (2) 只起服（调试自己发请求）
bash scripts/start/start_only.sh dev

# (3) 起服 + prefill 门禁（~8 分钟，判改动是否破坏 prefill）
bash scripts/start/start_gate.sh gate1

# (4) decode-only A/B（~10 分钟）
STEP5_BENCH_ITERS=3 bash scripts/benchmark/benchmark_decode_tps.sh 16 16384 1024

# (5) 精度
python3 scripts/accuracy/cap_check.py --port 8000 --n 16 --tokens 32
python3 scripts/accuracy/dump_greedy_outputs.py --out /tmp/a.json
python3 scripts/accuracy/dump_greedy_outputs.py --out /tmp/b.json
python3 scripts/accuracy/compare_greedy_outputs.py /tmp/a.json /tmp/b.json
```

> 注意：本栈 greedy 的**逐字输出跨运行不可复现**（MTP 投机路径放大数值差），同一服务连跑
> 两次也会不同。精度判定用 `cap_check` 通过率 + accept，不要用逐字 diff 下结论。

### 2.1 并发扫描（4/8/16/32/64，同一实例 + 同一个脚本，全部 16K/1K）

启动：`deploy_pp4.sh` 默认就是并发档（**MAXSEQS=64 + cap64 + 16-token 准入量化**，
12-16 封版默认带 **PP4 解码相位均衡**（vllm-ascend）与 **skip prompt copy**（vllm `89fc615`）；
bs16 参考 ~63.6ms / ~913 TPS；`deploy_pp4.sh` 显式传入
`VLLM_STEP5_DECODE_PHASE_BALANCE=1` / `VLLM_STEP5_SKIP_PROMPT_COPY=1`
（对应 env `=0` 可回退；代码默认对 PP4/已 prefill re-add 也开）。测试：

```bash
bash scripts/start/deploy_pp4.sh conc          # 16 卡同一实例，约 3–4 分钟
# 默认每档前重起（官方复现口径；约 +25 分钟）：
bash scripts/benchmark/bench_concurrency_sweep.sh
# 快速体检（同一实例连跑，约 14 分钟；已验证 4→64 连续全过）：
STEP5_SWEEP_RESTART_EACH=0 bash scripts/benchmark/bench_concurrency_sweep.sh
```

默认矩阵（4/8/16/32/64 全部统一 **16K 输入 / 1K 输出**，纯 decode 口径）：

| cc | input/output | ITL p50 | decode TPS | coverage |
|---:|---|---:|---:|---:|
| 4  | 16384/1024 | 52.38ms | 270.9 | 0.897 |
| 8  | 16384/1024 | 63.70ms | 480.3 | 0.948 |
| 16 | 16384/1024 | 65.92ms（修复后 63.58ms） | 917.2（913.4） | 0.918 |
| 32 | 16384/1024 | **83.57ms**（基线 111.80） | **1436.3**（1061.5） | 0.920 |
| 64 | 16384/1024 | **122.48ms**（基线 135.19） | **2030.4**（1773.1） | 0.910 |

（4/8/16 行=12-16 `fix_all16k_1216` 3 轮基线；32/64 行=12-16 最终封版 `fixprod_1216`
干净实测（vllm `89fc615` + 本仓相位均衡，默认 PP4 开，`VLLM_STEP5_DECODE_PHASE_BALANCE=0` /
`VLLM_STEP5_SKIP_PROMPT_COPY=0` 可回退）。该修复把 cc32 过 trim 到 8/8/8/8 相位
（每步 32 token）并去掉 InputBatch 每步重拷 16K prompt（~0.48ms/req）；
`verify_pp4 fixprod_1216` PASS：prefill 15,416.6 / decode 63.58ms / 913.4 TPS /
cap_check 15/16 / long_smoke 12/16 bad=0。cc64 仍 >100ms（bucket64 compute 下界 ~95ms）。
轮间/服务老化有 ±1.5ms 噪声。详见
`benchmark_result_pd/concurrency_16k_fix_20261216/final_itl_fix_1216/`。）

**16K×32/64 的 507018 已于 12-16 根因修复**（详见 §5）：`build()` 把总 token 数恰等于
capture 桶的 eager 混合 batch（如 `[decode q=4, catch-up q=12] = 16`）误当 padded
uniform decode，导致 decode metadata 的 `cu_seqlens_q` 与 `counts` 不符。修复前 32 个
16K 请求会崩服（因此 12-15 曾把 cc32/64 缩成 8K/4K）；修复后实测 32×16K 稳态 KV 占用
41.8%、64×16K 83.8%，全 16K 矩阵通过。

**KV 守卫**：serve 日志的 `GPU KV cache size`（≈379,695）按 131,072-token 请求粒度
估算，对 16K 请求显著低估（实测有效容量 ~1.25M tokens）。harness 的
`--num-kv-cache` 只做 0.9× 跳过判断、不影响实测；sweep 默认 `STEP5_SWEEP_GUARD_KV=1300000`。
若某档 `cc*(in+out) > 0.9×GUARD_KV` 默认跳过并提示；`STEP5_SWEEP_ALLOW_SERVING=1`
可改走端到端 serving 口径（接受排队）。

## 3. 口径与阈值

- prefill：`--output-len 1`，input 16384；先 warmup 1 轮，再测 3 轮取后 2 轮。
- decode：input 16384 / output 1024；先 warmup 1 轮，再测 3 轮取后 2 轮；ITL 是客户端
  观测的 chunk 间隔（MTP 下一个 chunk 可含多个 token）。
- prefill 门禁线：**bs16 ≥ 15,078 TPS**；变化 < −2% 视为回归（±1.5% 属噪声）。
- accept 用服务日志 `SpecDecoding metrics` 做交叉校验（`bench_baseline_mtp3.sh` 自动算）。
- 标准 decode 仍以 bs16 为准；并发扫描见 §2.1（4/8/16/32/64 全 16K/1K 纯 decode；
  16K×32/64 的 GBSA metadata 507018 已于 12-16 修复，见 §5）。
- 脚本里的 `STEP5_NUM_KV_CACHE` 默认 **1,595,511** 只作容量守卫，不是实际 KV；换机后
  按启动日志的 `GPU KV cache size` 覆盖，否则可能误判容量或让 harness 分波。
  注意：对 **16K 请求**，日志的 `GPU KV cache size`（≈379,695）按 131,072-token 请求
  粒度估算、会明显低估（实测 64×16K 稳态占用 83.8% ⇒ 有效容量 ~1.25M tokens）；
  并发扫描用 `STEP5_SWEEP_GUARD_KV=1300000`（见 §2.1）。

## 4. 默认开关与实测负结果

**默认开**：vllm `apply_step5_rms_norm` 融合、gluon import 探测、CSA flush 屏障、
reject_sample OOB/MTP=1 修复、CSA prefill 两件（prefill 门禁的唯一来源）、rope 行分块、
我们自己的 S1–S8 移植（默认值在代码里，起服脚本不需要额外 env）；12-16 封版新增
vllm `VLLM_STEP5_SKIP_PROMPT_COPY`（默认 1）与 PP4 `VLLM_STEP5_DECODE_PHASE_BALANCE`
（默认 PP4 开，其余 PP 不变；env=0 回退）。

**默认关（本栈实测负收益，代码保留）**：

| 开关 | 结果 |
|---|---|
| `VLLM_ASCEND_MM_ALL_REDUCE_FUSION=1`（o_proj MM+AR） | prefill −2.2%、ITL +2 ms、accept −0.14；其配套 DSA 尾部置零仅在该 env 开时执行 |
| `VLLM_STEP5_INDEXER_FUSED_RW=1`（indexer norm+rope 重写） | decode 中性、prefill −4.3%（grid 随 token 数放大） |
| `VLLM_STEP5_IDX_V2=1` | 上游默认关；且缺我们的 dead-tile/seg-aligned 优化，勿开 |

## 5. 已知坑（务必遵守）

- **轮与轮之间必须重启服务**；停服用进程组杀（`clean_round.sh` 已处理），否则会触发
  vLLM worker respawn 风暴。
- **起服前等 HCCL 端口（60000-60009）释放**：残留会让 prefill 崩在 GBSA metadata AICPU
  （假“代码崩溃”）。`clean_round.sh` 会等。
- **health 200 不代表服务可用**：图捕获失败/首个请求挂死时 health 仍可能 200。
  判定要用真实请求（`cap_check.py --n 2 --tokens 32`）。
- **GBSA metadata AICPU 507018（12-16 已修根因）**：`dsa_attention.py` 的
  `AscendStep5DSAMetadataBuilder.build()` 曾把“总 token 数恰等于 capture 桶”的 eager
  混合 batch（如 `[decode q=4, catch-up q=12] = 16`）误当 padded uniform decode，把
  非 decode 请求吞进 decode metadata，导致 `cu_seqlens_q` 与 `counts` 行数不符、内核
  校验失败 → 507018。现已限定只有真 padded uniform decode 步才扩 `active_decodes`；
  诊断开关 `VLLM_STEP5_GBSA_VALIDATE=1`（默认关，写 `/tmp/gbsa_validate_<pid>.log`）
  可复现/自查任何 507018 的非法输入。
- **切换 triton 版本/大改代码后清 `~/.triton/cache`**（起服脚本默认会清；
  `STEP5_KEEP_TRITON_CACHE=1` 可保留）。kill -9 打断 capture 也会污染 cache。
- **图捕获期间（health 200 之前）不要改源码或 `.pp_partition`**。
- **PP 分区走文件通道**：`VLLM_*` env 不保证到达 worker；起服脚本写
  `<repo>/.pp_partition`（默认 `26,24,23,19`，空文件 = 上游均分），
  用 `STEP5_PP_PARTITION=` 回退。
- **确认 worker 是否收到某个 env**：用起服日志里的哨兵
  `[STEP5_INDEXER] fused_rw=...`、`[STEP5_MMAR] ... enabled`、`[TRITON_CAPTURE_UPPICK] ...`；
  `setproctitle` 会让 `/proc/<pid>/environ` 不可读，别用 /proc 判断。
- **图模式脚本不能当 eager 用**：`CAPTURE_RELAXED` / `PATCH_TRITON_CAPTURE` 只在
  `serve_step5_mtp3.sh` 的 graph 模式里携带；要 eager 口径用 `MODE=eager`，不要手工拼 env。
- 32 并发短 prompt 的崩溃（PP intermediate copy）已由上游 `799ed2d` 修复（MTP scratch
  按 `1+K` 扩容），本仓已含等价实现。

## 6. 历史参考

- 团队 3.2.2 线的融合终验（2026-11-17）：eager prefill bs32 mtp0=15,426 / mtp3=15,119；
  FDO mtp3 decode ITL p50=108.8 ms。那是他们启动配置的口径，与本目录的标准脚本不同，
  数字不可直接对比。
- 上游 dp2/pp2/tp4 形态（2026-11-26）：FDO 图模式 KV 实测 655,317 tokens；
  bs32×16K/out1K 需 557,056 tokens，可单波容纳。该口径与本目录的 PP4×TP4 标准轮
  不可直接互比。
