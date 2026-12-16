# τ³ banking_knowledge 失败分析（2026-12-11 快照）

> 数据截止 **2026-12-11 07:55 UTC**，banking 624 行（79 个任务已出样本；另 18 个任务未开始/未满 8 次）。
> 分析用 623 行快照（差 1 行不影响比例）。**只读 predictions，不碰服务。**
> 指标口径：`reward`（逐样本均值 = 官方 primary metric pass^k 的 k=1）；非官方 pass^k；
> self-play user simulator + 本机 self-judge（官方 judge 是 GPT-5.6 Luna）。

## 1. 一句话结论

**banking 掉分不是服务退化，是模型在 banking 多步策略题上的执行精度问题**：
约 **1/3 是"必需动作根本没做"**，约 **1/3 是"动作做了但参数/决策错"**，约 **7% 是"金动作全对但多余写库把最终 DB 弄脏"**，
另有 4.3% 撞 `max_steps`。失败在同一任务的 8 次重复中高度一致（全 0 任务 45 个），
与 12-10 两次 GBSA 崩服的时间线无关联（崩服 error 行已被 prune 重跑，不计分）。

## 2. 失败分解（623 行快照）

| 类别 | 行数 | 占比 | 说明 |
|---|---:|---:|---|
| pass（reward=1） | 149 | 23.9% | |
| DB fail：**金动作缺失（assistant）** | 186 | 29.9% | 应做的动作从未执行（走错策略路径/漏步） |
| DB fail：**参数/决策错误** | 170 | 27.3% | 动作做了，但工具参数或选择错（错交易/错卡/错 class/错金额/错 reason） |
| DB fail：**金动作全对但最终 DB 仍不匹配** | 32 | 5.1% | agent 额外写库（付款/多余 dispute/不必要 deny/log_verification 等）污染终态 |
| ACTION 口径 fail（DB 对） | 29 | 4.7% | reward_basis=['ACTION'] 的任务，动作检查失败即 0 |
| `max_steps` 提前终止（db_check=None） | 27 | 4.3% | 100 步上限，长流程题（如 19 笔 dispute）做不完 |
| DB fail：user 模拟器漏做用户侧动作 | 11 | 1.8% | self-play 侧问题（非 agent） |
| DB fail：动作带多余参数 | 7 | 1.1% | 如 close 带 `reason`、`excess_replacement_fee` |
| DB fail：其它（参数非 dict 等） | 12 | 1.9% | |

合计 623。**注意 reward_basis 分布**：`['DB']` 528 行、`['ACTION']` 68 行、无（max_steps）27 行。
ACTION 口径任务（task_008/012/014/032/034 等）**DB 对但动作检查失败也记 0**（15 行 DB 对、动作错），
所以"DB 失败"不是全部失败原因。

## 3. 五个代表性失败模式（均可复现归因）

### 3.1 走错策略路径 → 金动作缺失（最大类）

- **task_081**（钱包被盗，5 张卡）金动作：freeze 三张借记卡 → 只 unfreeze green → **只 close blue+gff** → 只给 blue 补卡……
  agent 实际：**直接 close 三张（连 green 也关）**、没 freeze、给三个账户都补卡。→ 3 个 freeze 缺失 + 多余 close green。
- **task_051**（提额申请）金动作：提交提额 → 查 history/payment/dispute → **deny（high_utilization）**；
  agent 实际：查完直接 **approve（new_credit_limit=5000）**。→ 金动作 deny 缺失，DB 多出提额。
- 高频缺失动作：`open_bank_account_4821`(161 次)、`unfreeze_debit_card_3893`(96)、`freeze_debit_card_3892`(95)、
  `close_bank_account_7392`(64)、`log_verification`(35)。

### 3.2 动作参数/决策错误

- **task_070**（企业支票账户）：期望 `account_class="Sky Blue"`，agent 选 `"Hunter Green Account"`（KB 选型错）。
- **task_018/028**（cash back dispute）：`submit_cash_back_dispute_0589` 的 `transaction_id` 错（期望 `txn_cfabb...`，实际 `txn_913d...`）；
  `update_transaction_rewards_3847` 的 `new_rewards_earned` 错（如期望 `6300 points`，实际 `800 points`）。
- **task_037/038**（挂号信/临时信用）：`address`、`eligible_for_provisional_credit` 等字段值错。
- **task_014**（ACTION 口径）：`apply_checking_account_credit_5829` 的 `reason/summary` 与金值不同（DB 对仍 0 分）。

### 3.3 金动作全对，但多余写库污染最终 DB

- **task_046**（8/8 全 0）：金动作只有 `log_verification` + 两个**只读**动作（期望 DB 不变）；
  agent 8/8 都额外执行 `pay_credit_card_from_checking_9182`（$125 真实写库）→ 终态多出付款记录。
- **task_036**（7/8 该模式）：金动作只有 log_verification + `order_replacement_credit_card`；
  agent 额外 `file_credit_card_transaction_dispute_4829`（多笔 dispute 写库）。
- **task_053/054**：额外 `deny_credit_limit_increase_5848`（金动作里没有）。
- **task_015**：金动作不含 `log_verification`，agent 多做了身份核验（写 verification 记录）。
- 该模式 32 行中 **11 行**能在 agent 侧看到明确多余写调用；其余 21 行看不到 agent 侧多余写，
  额外写应来自 user 模拟器侧（完整轨迹可见，但多为 end_conversation/transfer 类）或评测 replay 细节。

### 3.4 撞 max_steps（27 行，14 个任务）

- **task_022**：金动作要求提交 **19 笔** cash back dispute；agent 是标准流程但每笔多轮对话，
  跑到第 12 笔就撞 100 步上限 → `Simulation terminated prematurely. Termination reason: max_steps`（db_check=None）。
- 集中在 task_057/058/059/061/066/067/069/071（开户/选储蓄/关卡长流程），每个 1–4 行。
- 这是**评测步数预算 × 模型对话效率**的问题，不是 DB 写错。

### 3.5 user 模拟器漏动作（11 行）

- task_007/015/016 等：金动作里有 `requestor=user` 的用户侧工具（discoverable user tool），
  完整轨迹里 user 模拟器没有执行 → DB 缺变更。自博弈偏差，非 agent 侧。

## 4. 可解性反证：task_005 是**合法检索陷阱题**，不是数据 bug

- 金 `log_verification` 的参数全是占位符 `9K2X7M4P1N8Q3R5T6A`，看起来像数据错误。
- 实际是任务设计：用户不知道地址/生日（故意 deflection），policy 文档
  `doc_customer_support_special_support_codes_001` 要求用**特殊客服代码**（即该占位符）完成核验 → 转人工 → 改邮箱。
- 第一轮 agent 正是**照文档逐字复制该占位符** → pass（reward=1）；失败行是没检索/没应用该文档。
- ⇒ banking 失败主要是**知识检索 + 精确照章执行**能力问题，题库本身可解。

## 5. 全 0 / 全过任务清单（快照）

- **8/8 全 0（45 个）**：018–022、026–029、038–041、046、048/049、051、053/054、056、058–059、060–082。
- 部分全 0（进行中）：083（5 行）、084（3 行）。
- **8/8 全过（5 个）**：task_001、002、006、024、035。
- 全 0 带从 060 开始向后延伸，与任务难度/流程长度相关；**不是时间退化**（同一任务 8 次重复连续执行）。

## 6. 官方 pass^k 预览（当前数据；strict all-k）

| 子集 | pass^1（=当前粗口径） | pass^8（全 8 次同对） | 8/8 任务数 |
|---|---:|---:|---:|
| airline | 79.75% | 54.00% | 27/50 |
| retail | 84.87% | 50.00% | 57/114 |
| telecom | 97.15% | 85.96% | 98/114 |
| banking | 24.19%（含 partial 任务） | 6.49% | 5/77 |
| **总（任务加权预览）** | ~74.8% | **~52%** | 187/355 |

- evalscope 的 primary metric 显式选了 `k=1`（=逐样本 accuracy），**头条应是 pass^1 ≈ 74.8%**；
  pass^8 是同一报告里的稳健性指标，会低很多（~50%），两者都要如实标注。
- 分母说明：pass^8 只在"8 次齐全"的任务上算；banking 后续任务补齐后 banking 的 pass^8 还会略降。

## 7. 方法与注意事项

- 完整双侧轨迹取自每条 prediction 的 `model_output.choices[0].message.content`（`TaskResult` JSON 的 `messages`），
  **含 user 模拟器的 tool_calls**（顶层 `messages` 字段只有 agent 侧，不可用于 user 侧归因）。
- 动作匹配按 (外层工具名, discoverable 内层工具名) + requestor 角色；参数逐字段比对。
  "多余写库"按工具名启发式判定（get_/list_/search/… 视为只读；log_verification 视为写）。
- 快照仍在滚动（cycle #14 进行中）；比例与结论在最终 776 行时复核一次即可。
- 本文件只做失败机理归因，**不改任何评分口径**；报告/PR 引用时保留 self-play/self-judge 脚注。
