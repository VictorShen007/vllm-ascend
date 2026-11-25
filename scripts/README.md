# Step5 NPU 适配脚本集（vllm-ascend）

本目录存放 Step5 模型在昇腾 910B2C（16 卡）上的**环境组装产物**、启动脚本与 benchmark 压测脚本，
全部使用本仓相对路径，环境组装零外部路径依赖。

- 适用代码：`/workspace/vllm` + `/workspace/vllm-ascend` 双仓（`tzg_full_decode_only` 分支）
- 适用版本：triton-ascend **3.2.2**（定版，勿用 3.6.0）
- 验证状态：
  - 2026-11-16：三模式 × mtp{0,1,3} 九宫格功能测试 18/18 PASS（文本+图片双用例）
  - **2026-11-17 融合终验**（FUSE-FINAL/F3，exp_dev 逐件移植基线已同步本分支）：
    eager Prefill bs32/in16K mtp0=15426.33 / mtp3=15119.46（验收线 ≥15K 达标）；
    FDO mtp3 Decode bs16/in16K/out1K TPS=398.81、ITL p50=108.82ms、
    Accept mean_len=2.89；FDO prefill bs32=11929.13；
    eager/FDO 文本+图片精度双用例全 PASS。详报：
    `ai/team-debug/22_dev_step5/results/full_decode_only/pp4/20261117-024553_fusefinal_summary.md`
- **环境组装完整指导：`setup/skill.md`**（GBSA 算子安装、验证清单、排坑，首次使用必读）

## 目录结构

```
scripts/
├── setup/                              # 环境组装产物（随仓保存，直接可用）
│   ├── skill.md                        # 环境组装 skill（安装步骤/验证清单/排坑）
│   ├── cann_ops_transformer_custom-1.0.0-py3-none-any.whl   # GBSA Python 包（pip install）
│   └── cann-ops-transformer-step5_910B_linux-x86_64.run     # GBSA vendor（CANN opp 安装）
├── start/                              # 启动脚本
│   ├── hf-config/config.json           # --hf-config-path 模型配置（已入库）
│   ├── pp4_eager.sh                    # eager 模式（无图）
│   ├── pp4_piecewise.sh                # PIECEWISE 图模式
│   ├── pp4_full_decode_only.sh         # FULL_DECODE_ONLY 图模式 PP=4/TP=4（decode 全图，性能推荐）
│   └── dp2_pp2_tp4_full_decode_only.sh # FULL_DECODE_ONLY 图模式 PP=2/DP=2/TP=4（EP=8，
│                                       #   25_pp2_tp4_dp2 战场定版口径，Decode ITL 优化主战场）
└── benchmark/
    ├── benchmark_prefill_tps.sh        # Prefill 吞吐压测
    ├── benchmark_decode_tps.sh         # Decode ITL/TPS 压测
    ├── step5_benchmark_pd_tps.py       # 压测主体（被上面两个脚本调用）
    └── step5_flops_calculator.py       # FLOPS/MFU 计算（py 依赖）
```

## 环境组装（首次使用，按 setup/skill.md 执行）

```bash
# ① GBSA Python 包（pip 装仓内 wheel）
python3 -m pip install scripts/setup/cann_ops_transformer_custom-1.0.0-py3-none-any.whl

# ② GBSA vendor（.run 免编译安装，~秒级；CANN 版本不同时按实际 /usr/local/Ascend/ 调整）
bash scripts/setup/cann-ops-transformer-step5_910B_linux-x86_64.run \
  --quiet --install-path=/usr/local/Ascend/cann-9.1.0/opp --force

# ③ 验证清单（import/架构注册/GBSA/真机冒烟）见 setup/skill.md §3
```

vllm/vllm-ascend 本体**无需 pip 安装**（PYTHONPATH 前缀注入模型）。

## 环境适配（脚本顶部适配区，环境变量覆盖即可，无需改脚本）

| 变量 | 默认值 | 说明 |
|---|---|---|
| `MODEL_PATH` | `/mnt/hw910test-jfs/models/step5-preview-b-int8` | 模型权重路径（compressed-tensors W8A8 int8） |
| `LOG_DIR` | `/tmp/step5_logs` | 服务日志输出目录 |
| `HF_CONFIG_DIR` | 仓内 `scripts/start/hf-config/` | 模型 hf-config（config.json 已入库；兼容旧布局可设 `STEP5_ROOT`，则用 `$STEP5_ROOT/docs/start`） |

依赖前提：
1. `/workspace/vllm`、`/workspace/vllm-ascend` 双仓在位（脚本内 PYTHONPATH 固定指向此处，如仓库路径不同请改脚本对应行）
2. GBSA 算子两件套已装（Python wheel + vendor，见上；`ASCEND_CUSTOM_OPP_PATH` 脚本已内置）
3. `VLLM_VERSION=0.27.0`（脚本已内置；dev 源码必须手动设，否则版本分派错签名 boot 崩，详见 setup/skill.md 排坑 #1）
4. triton-ascend 3.2.2 已安装

## 启动服务

```bash
# eager 模式
bash scripts/start/pp4_eager.sh

# 图模式（推荐 FULL_DECODE_ONLY：decode 阶段整图回放，性能最优）
bash scripts/start/pp4_full_decode_only.sh
bash scripts/start/pp4_piecewise.sh

# 开 MTP 投机推理（0=关 / 1=K1 / 3=K3）
MTP=3 bash scripts/start/pp4_full_decode_only.sh

# PP=2/DP=2/TP=4 形态（EP=8，25_pp2_tp4_dp2 战场 Decode ITL 优化口径）
MTP=3 bash scripts/start/dp2_pp2_tp4_full_decode_only.sh

# 可覆盖参数
PORT=8000 GMU=0.95 MBT=16384 MAXLEN=131072 MTP=3 bash scripts/start/pp4_full_decode_only.sh
```

- 服务就绪标志：日志出现 `Application startup complete` / `HTTP server started`
- 停止服务：`pkill -f "vllm serve"; pkill -f "VLLM::"`（脚本重跑时也会自动清理）
- 日志：`$LOG_DIR/step5_pp4tp4_<mode>_ws_mtp<N>_<时间戳>.log`；
  dp2_pp2_tp4 形态为 `$LOG_DIR/step5_pp2dp2_fdo_mtp<N>_<时间戳>.log`

## 功能验证用例（启动后）

```bash
# 文本用例
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"step5-preview-b","messages":[{"role":"user","content":"请介绍下自己"}],"max_tokens":256,"temperature":0}'

# 图片用例（判据：正确读出图中时间戳与"S1主控室"标识，无乱码）
curl -s http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d @<图片请求json>   # 图片请求体: OpenAI chat 格式,content 为 image_url(base64 或本地路径)
```

## Benchmark 压测

服务启动后执行（脚本自动探测自身目录，结果落 `scripts/benchmark/` 下）：

```bash
# Prefill 吞吐（output-len=1 纯 prefill；默认 bs=1,2,4,8,16,32 / in16K）
bash scripts/benchmark/benchmark_prefill_tps.sh "16" 16384

# Decode ITL/TPS（定版口径 bs16 / in16K / out1K）
bash scripts/benchmark/benchmark_decode_tps.sh 16 16384 1024

# Prefill 带 1K 输出口径（decode 口径脚本传 bs=32，同时产出 Prefill TPS + Decode TPS）
bash scripts/benchmark/benchmark_decode_tps.sh 32 16384 1024
```

- Prefill 性能对比须区分 boot 模式：eager boot（纯 eager prefill，15426/15119 @bs32）
  与 FDO boot（图运行时环境 prefill，11929 @bs32）口径不同，不可互比

- Decode 关键指标：ITL avg / p50(Median) / p90 / p99、Decode TPS(E2E Window)、Prefill TPS(混合期)
- Prefill 关键指标：Prefill TPS、时延、MFU
- 结果文件：`benchmark/result/result.json`、`benchmark/benchmark_result/result.json` 及 tee 日志

## 已知注意事项

1. **KV 容量约束**：KV 由显存自动推导（启动脚本均未设 `--num-kv-cache`）。
   FDO 图模式实测 **655,317 tokens**（9.87 GiB，boot 日志 `GPU KV cache size` 行）；
   eager 模式容量以 boot 日志为准。`bs × (input_len + output_len)` 超出可用 KV 时
   vLLM 自动分波/抢占，报告为聚合吞吐口径（如 bs32×16K/out1K 需 557,056 tokens，
   FDO 实测容量下可单波容纳）
2. **图模式脚本不可用于 eager**：`CAPTURE_RELAXED`/`PATCH_TRITON_CAPTURE` 等图模式配方仅三个图模式脚本携带；`pp4_eager.sh` 为纯净 eager 配置（dp2_pp2_tp4 脚本带 `EAGER=1` 覆盖可临时切 eager 口径，但 env 配方仍为图模式口径）
2a. **dp2_pp2_tp4 形态专项**：`VLLM_PP_LAYER_PARTITION=46,46`（92 层对半切）；`GMU` 默认 0.90（tp4 KV/rank 比 tp8 紧，OOM 则降 0.85）；`MM_FUSION=1` 可开 MM allReduce 融合（EXP13/14 A/B 有 Decode TPS 收益但 Accept 波动未归因，暂默认关）；`PROFILE_DIR=<dir>` 可挂 torch profiler（EXP11 trace 抓取链路）
3. **融合核开关固定为 0**（INDEXER/QK_NORM_ROPE/SWIGLU_BLOCK_M）：3.2.2 定版口径全部走非融合路径，勿随意打开（历史上有乱码/崩溃前科，详见 vllm-ascend 内注释）
4. **max-num-batched-tokens=16384**：Prefill 分块粒度，与 benchmark 脚本内 `MAX_NUM_BATCHED_TOKENS` 保持一致
5. benchmark 脚本内的 `NUM_KV_CACHE` 为 KV 守卫用的容量估计（Ascend 无 /server_info
   端点）：`benchmark_prefill_tps.sh` 硬编码 1595511、`benchmark_decode_tps.sh` 硬编码
   316738（**过时**——FDO 实测 655317，bs32/in16K/out1K 会被该守卫误跳过）。换机或
   报 KV 守卫错误时，按启动日志 `GPU KV cache size` 实测值修正对应脚本
