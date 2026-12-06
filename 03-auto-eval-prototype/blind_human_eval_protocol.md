# 外部独立人类双盲评审 SOP（External Blind Human Evaluation Protocol）

> **设计目标**：彻底破除“模型/Harness 设计者既当运动员又当裁判员”的自证循环，建立可复现、可审计的外部 Ground Truth 与自动化 Judge 对齐基线。

---

## 一、盲审原则（Anti-Circularity Rules）

1. **人员隔离**：招募 **2–3 名**具备真实组织汇报、风控、应急或 QA 经验的外部评审员；评审员**不得参与** Y1 Harness 或 6+1 维 Rubric 的设计，也不得事先获知待评文本来自哪些模型或工作流。
2. **彻底匿名化（Strict Blinding）**：
   * 通过 [blind_annotation_kit.py](./blind_annotation_kit.py) 自动剥离所有过程元说明（如“阶段 5 交付稿”“定稿前提醒”），去除模型名与方法标签；
   * 全部 9 份样本随机打乱顺序并分配随机编号（`DOC-XXX`）；
   * 5 组同题成对对比随机决定左右顺序（`LEFT` / `RIGHT`），**解码表 `blind_decode_key.json` 仅由实验管理员保管，在全部评审员提交并锁定结果前绝不拆盲**。
3. **两项独立产出**：
   * **单文档 7 维评分**（D1–D6 底线风控门槛 + D7 信息密度与反过度防御推进力，0/1/2 分制）；
   * **同题成对盲选**（`LEFT` / `RIGHT` / `TIE` + 核心决策理由），用于计算不依赖任何 Rubric 预设的**外部盲测胜率（Blind Win-Rate）**。

---

## 二、执行流程（4 步闭环）

| 步骤 | 动作 | 产出物与准出门控 |
| :--- | :--- | :--- |
| **Step 1：生成盲审包** | 运行 `python blind_annotation_kit.py --generate-packet --seed 2026` | 输出 `samples/blind_human_eval_packet.md`（评审册）、`samples/blind_human_eval_template.json`（填分模板）与私有 `samples/blind_decode_key.json` |
| **Step 2：校准与独立填分** | 评审员仅阅读通用 7 维定义（不含测试集示例），独立完成 9 份单文档打分与 5 组成对盲选，禁止互相通气 | 产出 `reviewer_1.json`、`reviewer_2.json` |
| **Step 3：一致性检验与拆盲** | 运行 `python blind_annotation_kit.py --compute-agreement reviewer_1.json reviewer_2.json --decode-key samples/blind_decode_key.json` | 自动计算 **Exact Agreement**、**Unweighted Cohen's $\kappa$**、**Quadratic-Weighted $\kappa$** 与 **Decoded Blind Win-Rate** |
| **Step 4：分歧仲裁与入库** | 若整体二次加权 $\kappa < 0.70$，仅针对分歧 $\ge 2$ 分的条目复盘 Rubric 歧义并迭代标准；$\kappa \ge 0.75$ 方可作为正式 External Gold 基准用于校准 LLM-as-a-Judge | 锁定 External Gold，回流计算 Judge vs External Human 的对齐度 |

---

## 三、生产级准出门控标准（Release Gate）

* **标注者间一致性（IAA）**：整体二次加权 Cohen's $\kappa \ge 0.75$（D3 数值纪律、D4 权限边界等硬红线维 $\kappa \ge 0.80$）；
* **跨模型盲评位置一致率**：异构裁判在 A/B 正反位置互换后，位置一致率 $\ge 85\%$（`POSITION_BIAS_CONFLICT` 占比 $\le 15\%$）；
* **压力测试硬拦截**：反过度防御陷阱样本（`case1_reservoir_trap_overdefensive`）在 D6/D7 上被准确识别为“不可用”，且样本外纯常规公文正样本（`case5_holdout_pharma_good`）在无 Y1 标签下仍稳定获得高分（验证**去模板偏见**）。
