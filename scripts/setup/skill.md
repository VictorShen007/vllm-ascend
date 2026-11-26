---
name: step5-env-setup
description: 从零组装 Step5 vLLM 运行环境（2026-11-16 仓内自包含版）：/workspace/vllm 与 /workspace/vllm-ascend 双仓 + PYTHONPATH 前缀注入（无需 pip editable 安装），GBSA 算子两件套（wheel + vendor .run）已随仓保存在 scripts/setup/，启动/benchmark 脚本全部仓内相对路径。适用于新机器环境组装、修复、切换运行源。
---

# Step5 环境组装 Skill（vllm-ascend 仓内自包含版）

> 本文件由 workspace 版安装指导（envs_skill_workspace.md，2026-11-16）改造而来，
> 差异：**所有部署产物已随 vllm-ascend 仓保存**（GBSA 算子、hf-config），
> 启动/benchmark 脚本全部使用仓相对路径，组装环境零外部路径依赖。
> 仓根目录约定：`/workspace/vllm-ascend`（下文 `$REPO`）。详细战役档案见原文档。
>
> **适用性说明（2026-11-26）**：本文件是**上游 3.2.2 线**（`tzg_full_decode_only`）的
> 环境组装说明，使用 `/workspace` 双仓 + `PYTHONPATH` 注入。本分支
> `liuyuqing/step5-decode-merge` 的标准起服/压测走 `scripts/README.md` 的 editable
> venv 路径；两仓必须成对，vllm 侧要带 `STEP5_PP_PARTITION_FILE` 提交。不要把这里的
> 分支名和 `/workspace` 路径直接套到本分支。

## 0. 结论速览

跑通 Step5 需满足 **四条**，缺一不可：

1. **双仓在位且分支正确**：`/workspace/vllm` 与 `/workspace/vllm-ascend` 都在
   `tzg_full_decode_only` 分支（vllm@3c214c8 × vllm-ascend@c39f58b，配套件，单边换分支会行为错位）；
2. **PYTHONPATH 前缀注入 + VLLM_VERSION**：运行时
   `PYTHONPATH=/workspace/vllm:/workspace/vllm-ascend` 排在 site-packages 之前
   **且必设 `export VLLM_VERSION=0.27.0`**（见排坑 #1，`scripts/start/` 三个启动脚本已内置）；
3. **GBSA 算子两件套已装**（本仓 `scripts/setup/` 自带，见 §2 步骤②③）；
4. **triton 定版 3.2.0 / triton-ascend 3.2.2**（安装备份见外部 README，3.6.0 已弃用）。

## 1. 软件栈要求

| 组件 | 版本 |
|---|---|
| Python | 3.12 |
| CANN | 9.1.0 |
| torch / torch-npu | 2.10.0 / 2.10.0.post4 |
| triton / triton-ascend | **3.2.0 / 3.2.2**（两者版本号不一致属正常：`triton.__version__`=3.2.0，`pip show triton-ascend`=3.2.2） |
| transformers | 5.14.1 |
| GBSA Python 包 | cann_ops_transformer_custom 1.0.0（**仓内 wheel**） |
| GBSA CANN vendor | step5_910B_transformer（**仓内 .run**） |

## 2. 部署步骤（新机器 / 环境重建）

### 前置检查

```bash
git -C /workspace/vllm        branch --show-current   # 预期 tzg_full_decode_only
git -C /workspace/vllm-ascend branch --show-current   # 预期 tzg_full_decode_only
test -f /workspace/vllm/vllm/models/step5/model.py && echo OK-vllm
test -f /workspace/vllm-ascend/vllm_ascend/models/step5/model.py && echo OK-ascend
python3 -c "import triton; print(triton.__version__)"    # 预期 3.2.0
ls /usr/local/Ascend/ascend-toolkit >/dev/null 2>&1 && echo CANN-OK
```

双仓缺失时从远端拉取：

```bash
git clone -b tzg_full_decode_only git@github.com:VictorShen007/vllm.git        /workspace/vllm
git clone -b tzg_full_decode_only git@github.com:VictorShen007/vllm-ascend.git /workspace/vllm-ascend
```

### 步骤①：GBSA Python 包（pip 装，仓内 wheel）

```bash
python3 -m pip install $REPO/scripts/setup/cann_ops_transformer_custom-1.0.0-py3-none-any.whl
```

- `vllm_ascend/models/step5/generic_block_sparse_attention.py` 的 import 链**硬依赖**此包
  （缺装则 `import vllm_ascend.models.step5` 报 `ModuleNotFoundError`）；
- **内置 `cann_ops_transformer`（CANN site-packages 自带）不可用**：import 即触发
  `already a kernel registered ... PrivateUse1` 二次注册冲突，必须用 custom 前缀包。

### 步骤②：GBSA CANN vendor（.run 免编译安装，~秒级）

```bash
bash $REPO/scripts/setup/cann-ops-transformer-step5_910B_linux-x86_64.run \
  --quiet --install-path=/usr/local/Ascend/cann-9.1.0/opp --force
# 装完验证：
ls /usr/local/Ascend/cann-9.1.0/opp/vendors/step5_910B_transformer/op_api/lib/libcust_opapi.so
```

- **为什么必装**：本机 CANN 9.1.0 内置 `libopapi.so` 只含 GBSA 主算子、**无
  `aclnnGenericBlockSparseAttentionMetadata` 符号**（metadata AICPU 调度算子只能由 vendor
  提供）。缺 vendor 时 worker init 直接失败：
  `aclnnGenericBlockSparseAttentionMetadata ... not in libopapi.so ... or libopapi_transformer.so not found`
  （2026-11-16 BOOT-FAIL 实证）。
- 符号解析链（`cann_ops_transformer_custom/common/aclnn_common.h`）：
  `libopapi.so → libopapi_transformer.so → libcust_opapi.so`，并支持从
  `ASCEND_CUSTOM_OPP_PATH` 加载 vendor 库——启动脚本已设
  `ASCEND_CUSTOM_OPP_PATH=.../vendors/step5_910B_transformer`，vendor 在位即可，
  无需额外 `LD_LIBRARY_PATH`（vendor `bin/set_env.bash` 有备用配方）。

### 步骤③：验证（见 §3）→ 步骤④：启动

```bash
bash $REPO/scripts/start/pp4_eager.sh                                     # eager
MTP=3 bash $REPO/scripts/start/pp4_full_decode_only.sh                    # FDO 图模式 + MTP3
MTP=3 bash $REPO/scripts/start/pp4_piecewise.sh                           # piecewise
```

启动脚本已内置（无需手工 export）：
- `PYTHONPATH=/workspace/vllm:/workspace/vllm-ascend` 前缀注入；
- `VLLM_VERSION=0.27.0`（dev 源码版本信号修复）；
- `ASCEND_CUSTOM_OPP_PATH` 指向 vendor；
- hf-config 默认取仓内 `scripts/start/hf-config/`（兼容旧 `STEP5_ROOT` 布局可覆盖）；
- `MODEL_PATH`/`LOG_DIR`/`PORT`/`GMU`/`MBT`/`CAPTURE` 均可环境变量覆盖。

裸跑/自写脚本务必带齐：

```bash
export PYTHONPATH=/workspace/vllm:/workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}
export VLLM_VERSION=0.27.0
```

**vllm/vllm-ascend 本体无需 pip 安装**。仅 pip 动作：GBSA wheel（步骤①）；
彻底清理旧 editable 见「回滚」节。

## 3. 验证清单（逐条跑，全过才算成功）

```bash
# ① import 指向 /workspace
python3 -c "import vllm; print(vllm.__file__)"                # /workspace/vllm/vllm/__init__.py
python3 -c "import vllm_ascend; print(vllm_ascend.__file__)"  # /workspace/vllm-ascend/vllm_ascend/__init__.py

# ② Step5 完整 import 链（含 GBSA Python 包）
python3 -c "import vllm_ascend.models.step5; print('step5 import OK')"

# ③ 架构注册
python3 - <<'EOF'
from vllm import ModelRegistry
import vllm_ascend
print([a for a in ModelRegistry.get_supported_archs() if "Step5" in a])
# 预期: ['Step5ForCausalLM', 'Step5ForConditionalGeneration', 'Step5MTP']
EOF

# ④ GBSA launcher
python3 -c "from vllm_ascend.models.step5.generic_block_sparse_attention import gbsa_sparse_attention; print('gbsa import OK')"

# ⑤ triton capture 补丁挂载（图模式脚本启动日志中应出现）
#   Step5 capture patch: applied 3.2.x template (generate_npu_wrapper_src)

# ⑥ 真机冒烟（bs1 文本用例，验证 vendor/版本分派全链路）
MTP=0 bash $REPO/scripts/start/pp4_full_decode_only.sh
```

> ①②③④ 请在**中立目录**（如 /tmp）跑，避免 cwd 遮蔽（排坑 #2）。

## 4. 排坑清单（每条都有实证）

1. **版本信号泄漏 → 33 处分派错签名（必设 VLLM_VERSION）**：/workspace/vllm 无
   `_version.py`（dev 形态），但 `vllm._version` 子模块解析会泄漏到旧 editable finder
   拿到旧树的 `_version.py`（0.27.1）→ `vllm.__version__` 误为 0.27.1 →
   `vllm_ascend` 33 处 `vllm_version_is("0.27.1")` 分派旧签名包装，而新源码
   kv_cache_manager 传新 kwarg → `TypeError: unexpected keyword argument
   'num_prefill_lookahead'`。修复=设 `VLLM_VERSION=0.27.0`（`vllm_ascend/utils.py`
   的 `vllm_version_is` 优先读此环境变量）。
2. **cwd 遮蔽**：在含 `vllm/` 子目录的仓库里跑 import，cwd 抢占 sys.path——
   验证一律去中立目录。
3. **PYTHONPATH 指向不存在目录会静默回落 editable**：启动前确认双仓真实在位
   （`git branch` + step5 源码实体检查），否则实际跑的是旧树。
4. **内置 cann_ops_transformer 不可用**（二次注册冲突），必须 custom 前缀包（步骤①）。
5. **GBSA vendor 是必装件**：内置 libopapi 无 metadata 符号，缺 vendor 时 worker init 报
   `aclnnGenericBlockSparseAttentionMetadata ... not found`（步骤②）。
6. **GBSA wrapper .so 为 torch JIT 构建**：首次 GBSA 调用时编译，缓存
   `~/.cache/torch_extensions/py312_cpu/generic_block_sparse_attention/`；
   被清后下次 boot 自动重建（1-2 分钟），属正常。
7. **机器清盘三件套**：/tmp、`~/.cache/torch_extensions`、CANN vendor 可能一起被清
   → boot 报 metadata 符号缺失 → 重跑步骤②即可。
8. **切换分支/内核代码后必清 triton cache**：`rm -rf ~/.triton/cache`，
   否则命中旧编译产物出现「修复了还崩」假象。
9. **pkill 自匹配自杀**：`pkill -f "vllm serve"` 会匹配工具自身命令行（exit 144），
   用 `pkill -f "[v]llm serve"` 方括号模式或按 PID kill。
10. **pip 查包**：包名小写 `triton_ascend`；权威验证用 python import 法（§3①）。

## 5. benchmark（仓内脚本，结果随仓落盘）

```bash
# 服务就绪后（另一终端）：
bash $REPO/scripts/benchmark/benchmark_prefill_tps.sh 16 16384    # Prefill: bs16 in16K out1
bash $REPO/scripts/benchmark/benchmark_decode_tps.sh 16 16384 1024 # Decode: bs16 in16K out1K
```

- 定版口径：bs=16 / in=16384 / out=1024 / temperature=0；
- 结果写入 `scripts/benchmark/result/result.json`；
- mtp 指标要求（Decode：Mean/Median/P99 ITL、TPOT、TPS、Total Token throughput；
  mtp 开时加 MAL）：脚本当前输出 TPS/ITL 分位/Accept，MAL 需专项插桩（已知缺口）。

## 6. 回滚（切回旧 editable 安装）

```bash
# 方式 A（临时）：仅本次会话切回
export PYTHONPATH=/vllm-workspace/vllm:/vllm-workspace/vllm-ascend${PYTHONPATH:+:$PYTHONPATH}
# 方式 B（彻底）：恢复 pip editable 登记
python3 -m pip uninstall -y vllm vllm-ascend
VLLM_TARGET_DEVICE=empty python3 -m pip install -e /vllm-workspace/vllm
python3 -m pip install --no-build-isolation -e /vllm-workspace/vllm-ascend
```

注意：/vllm-workspace 为旧树（exp_dev 线），行为与 /workspace 不同属预期；只读对待勿开发。

## 7. 本仓 setup 目录清单

```
scripts/setup/
├── skill.md                                   # 本文件
├── cann_ops_transformer_custom-1.0.0-py3-none-any.whl   # GBSA Python 包（pip install）
└── cann-ops-transformer-step5_910B_linux-x86_64.run     # GBSA vendor（CANN opp 安装）
scripts/start/
├── hf-config/config.json                      # --hf-config-path 模型配置（已入库）
├── pp4_eager.sh / pp4_piecewise.sh / pp4_full_decode_only.sh
└── README.md
scripts/benchmark/
├── benchmark_prefill_tps.sh / benchmark_decode_tps.sh
└── step5_benchmark_pd_tps.py
```

---
*整理日期 2026-11-16。定版状态：triton 3.2.0/3.2.2，fdo+eager+piecewise 九宫格 18/18 PASS，
mtp3 Decode TPS 421.39（/workspace 双仓首验）。3.6.0 已弃用（代码留档 exp_dev3.6.0 分支）。*
