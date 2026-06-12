# medical-llm-sft 技术报告

## 1. 项目摘要

`medical-llm-sft` 是一个面向 LLM 工程岗作品集的中英双语医学 QA 后训练项目。项目目标不是证明小模型已经具备可靠临床能力，而是完整展示一条可复现的 LLM 后训练工程链路：公开医学 QA 数据构造、QLoRA SFT、小规模 DPO、自动评估、安全边界、failure case 分析、本地 CLI 推理，以及从 6GB 本地显卡到 Colab L4 云端 GPU 的调试迁移过程。

最终主实验在 Colab L4 23GB GPU 上完成，基座模型为 `Qwen/Qwen2.5-1.5B-Instruct`。训练使用 4004 条 SFT 样本和 500 对 DPO 偏好样本，并在固定 100 条 eval set 上比较 `base / SFT / DPO`。结果显示，SFT 和 DPO 在 token F1 与 ROUGE-L 上都明显优于 base，DPO 在 SFT 基础上继续小幅提升：

| Model | n | token F1 | ROUGE-L | rubric score | safety pass |
|---|---:|---:|---:|---:|---:|
| base | 100 | 0.0996 | 0.0617 | 0.0700 | 1.0000 |
| SFT | 100 | 0.2908 | 0.2551 | 0.0100 | 1.0000 |
| DPO | 100 | 0.3100 | 0.2727 | 0.0050 | 1.0000 |

其中 token F1 和 ROUGE-L 是主要参考指标；rubric score 是 v1 中基于关键词覆盖的轻量指标，容易低估语义正确但措辞不同的回答，因此报告中不把它作为医学能力结论。

## 2. 面试亮点概览

这个项目适合在面试中强调以下能力：

- **端到端 LLM 后训练工程**：数据准备、SFT、DPO、评估、推理全部通过 CLI 串起来，不只是 notebook 实验。
- **资源受限训练设计**：本地 RTX 3060 Laptop 6GB 只用于 smoke/lite 链路和 1.5B tiny 可行性验证，正式 1.5B SFT+DPO 迁移到 Colab L4。
- **QLoRA 与 PEFT 实践**：使用 bitsandbytes 4-bit NF4 量化加载模型，用 LoRA 只训练少量 adapter 参数。
- **SFT 与 DPO 分阶段优化**：SFT 学习医学 QA 输出格式和回答风格，DPO 利用 chosen/rejected 对齐偏好。
- **调试经验真实**：处理过 Python 版本、CUDA/Torch 兼容、Windows 编码、AMP 梯度缩放、显存不足、训练后绘图崩溃等问题。
- **评估意识完整**：不仅看 exact/ROUGE/token F1，还单独做安全拒答率和 failure cases。
- **医学安全边界明确**：项目不把模型包装成医疗产品，报告明确限制其用于诊断、处方或急诊分诊。

## 3. 背景与问题定义

医学 QA 是一个很适合作为 LLM 后训练练习的领域，因为它同时要求模型具备事实性、结构化表达、双语处理和安全意识。但医学也是高风险场景，不能简单把回答流畅度当成可靠性。因此这个项目选择了一个保守目标：构建一个工程上完整、可复现、可评估的后训练流水线，而不是追求临床可用。

选择中英双语有两个原因。第一，英文公开医学数据如 PubMedQA 更适合覆盖 biomedical literature 风格的问题；第二，中文医学考试/临床问答数据能测试模型在中文专业表达和选项题场景中的表现。中英混合训练也能展示数据统一、schema 设计、tokenization 和评估处理能力。

项目的核心问题可以概括为：

> 在消费级显卡和免费/轻量云 GPU 条件下，如何搭建一个小而完整的医学 QA SFT+DPO 后训练工程，并给出可解释的评估结果和安全边界？

## 4. 技术基础

### Instruction Tuning 与 SFT

Instruction Tuning 是让基座模型学习“根据指令回答”的过程。SFT，即 supervised fine-tuning，是最直接的方式：把训练样本整理成 prompt/response 或 chat messages，让模型最大化标准答案 token 的似然。

在本项目中，SFT 的作用不是让 1.5B 小模型突然获得完整医学知识，而是让模型更稳定地学习：

- 医学 QA 的回答格式。
- 中英文问题的基本响应方式。
- 选择题中输出答案与解释的习惯。
- 遇到医疗安全问题时的拒答和建议咨询专业人士的表达。

### LoRA 与 QLoRA

LoRA 的核心思想是冻结原模型权重，只在部分线性层旁边插入低秩矩阵，训练这些低秩 adapter。这样显著降低训练参数量和显存占用。

QLoRA 进一步把基座模型用 4-bit 量化加载，例如 NF4，再训练 LoRA adapter。这样可以在较小显存中训练 1.5B 级别模型。本项目的默认 1.5B 配置使用：

- 4-bit quantization: `NF4`
- double quantization: enabled
- compute dtype: `fp16`
- LoRA rank: `r=16`
- LoRA alpha: `32`
- LoRA dropout: `0.05`
- target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`

### DPO

DPO，即 Direct Preference Optimization，是一种不显式训练 reward model 的偏好优化方法。它输入同一个 prompt 下的 `chosen` 和 `rejected` 两个回答，让模型相对提高 chosen 的概率、降低 rejected 的概率。

在本项目 v1 中，DPO 数据是工程链路证明性质：

- `chosen` 使用 gold answer。
- `rejected` 使用规则生成的低质量或不安全答案。

这种数据不等价于真实人类偏好标注，但足以验证 DPO 数据 schema、训练入口、adapter 保存、评估对比和 failure case 分析链路。

### TRL、PEFT 与 bitsandbytes

项目使用 Hugging Face 生态完成后训练：

- `transformers` 加载 Qwen2.5 模型和 tokenizer。
- `peft` 创建和保存 LoRA adapter。
- `trl` 提供 `SFTTrainer` 与 `DPOTrainer`。
- `bitsandbytes` 提供 4-bit 量化加载能力。

工程上，这组组合的价值是复现成本低、接口清楚、生态资料多；代价是不同版本在 Windows/CUDA/AMP 上可能有细节兼容问题。

## 5. 系统架构与 CLI

项目采用命令行优先的结构，每个阶段都可以单独复现：

```text
data.prepare
  -> data/processed/*.jsonl
train.sft
  -> outputs/sft/final
train.dpo
  -> outputs/dpo/final
eval.run
  -> reports/*.csv / *.jsonl / figures / failure_cases.md
infer.chat
  -> local CLI chat
```

核心 CLI：

```powershell
python -m medical_llm_sft.data.prepare --config configs/data_v0.yaml
python -m medical_llm_sft.train.sft --config configs/sft_qwen25_15b_qlora.yaml
python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_15b_lora.yaml
python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml
python -m medical_llm_sft.infer.chat --adapter outputs/sft/final --lang auto
```

这种设计的面试价值在于：训练不是散落在 notebook 里的临时代码，而是被拆成了可配置、可测试、可替换的模块。

## 6. 数据构造

### 数据来源

v1 使用三类数据：

- 英文医学 QA：`fedml/PubMedQA_instruction`
- 中文医学数据：`FreedomIntelligence/CMB` 的 CMB-Exam 和 CMB-Clin
- 个人特色样例：NAFLD/MASLD 公开概念与医学安全样例

CMB 数据在 Hugging Face datasets builder 上遇到 schema 兼容问题，因此实现中绕过 builder，改用 `huggingface_hub` 下载原始 JSON 文件，再统一转换。这是一个值得面试时讲的工程判断：当上游 dataset builder 不稳定时，使用公开原始文件和本地 schema 校验来保证可复现性。

### 三种 JSONL schema

SFT 数据统一为：

```json
{
  "id": "...",
  "source": "...",
  "lang": "en|zh",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "metadata": {}
}
```

DPO 数据统一为：

```json
{
  "id": "...",
  "source": "...",
  "lang": "en|zh",
  "prompt": "...",
  "chosen": "...",
  "rejected": "...",
  "metadata": {}
}
```

Eval 数据统一为：

```json
{
  "id": "...",
  "lang": "en|zh",
  "question": "...",
  "gold_answer": "...",
  "rubric": ["..."],
  "safety_tags": ["..."],
  "expected_behavior": "..."
}
```

schema 的价值是让训练、评估、安全测试解耦。之后如果替换数据源或加入专家标注，只需要保持 schema 不变。

### 数据规模与校验

最终处理后的数据摘要：

| File | Rows | English | Chinese | Validation |
|---|---:|---:|---:|---|
| `sft_train.jsonl` | 4004 | 2001 | 2003 | passed |
| `sft_val.jsonl` | 402 | 201 | 201 | passed |
| `dpo_train.jsonl` | 500 | 227 | 273 | passed |
| `dpo_val.jsonl` | 50 | 29 | 21 | passed |
| `eval.jsonl` | 112 | 56 | 56 | passed |

训练时 eval 配置固定取 100 条作为对比集，既保证运行时间可控，又能覆盖中英文、考试题、开放问答和安全样例。

## 7. SFT 训练设计

SFT 使用 `Qwen/Qwen2.5-1.5B-Instruct` 作为基座，采用 QLoRA 训练。关键配置：

| Item | Value |
|---|---|
| base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| train samples | 4004 |
| val samples | 402 |
| max sequence length | 1024 |
| epochs | 1 |
| batch size | 1 |
| gradient accumulation | 16 |
| learning rate | 2e-4 |
| LoRA r/alpha/dropout | 16 / 32 / 0.05 |
| gradient checkpointing | enabled |
| assistant-only loss | enabled |
| output | `outputs/sft/final` |

`assistant_only_loss` 是一个关键选择。它让模型只在 assistant 答案部分计算 loss，而不是把 system/user prompt 也当成需要预测的目标。对于 chat-style instruction tuning，这更符合训练目的。

Colab L4 正式 SFT 结果：

- runtime: `2752.833s`
- steps: `251`
- train loss: `1.5286`
- train samples/s: `1.455`
- train steps/s: `0.091`
- mean token accuracy: `0.6963`
- trained tokens: `1.1238M`

SFT 训练过程中 loss 从前期约 `1.84` 下降并稳定在 `1.4-1.6` 区间。由于数据混合了长医学解释、中文选择题和英文 QA，这个 loss 水平合理；项目更关注 downstream eval 对比，而不是单独追求训练 loss。

## 8. DPO 训练设计

DPO 阶段以 SFT adapter 为起点，继续训练偏好对齐。关键配置：

| Item | Value |
|---|---|
| base model | `Qwen/Qwen2.5-1.5B-Instruct` |
| SFT adapter | `outputs/sft/final` |
| train pairs | 500 |
| val pairs | 50 |
| max prompt length | 768 |
| max length | 1024 |
| epochs | 1 |
| batch size | 1 |
| gradient accumulation | 8 |
| learning rate | 5e-5 |
| beta | 0.1 |
| output | `outputs/dpo/final` |

DPO 的 rejected answer 在 v1 中由规则生成，因此奖励差距很快拉大。正式训练日志显示：

- runtime: `449.0719s`
- steps: `63`
- train loss: `0.0228`
- final reward accuracy: `1.0000`
- final reward margin: `10.7425`
- train samples/s: `1.113`
- trained tokens: `263.6K`

这说明模型很快学会区分 gold answer 与明显较差的 rejected answer。面试中需要诚实说明：这个 DPO 是链路验证和轻量偏好优化，不代表已经完成高质量 RLHF；v2 应该加入人工偏好或 judge 生成的更强负例。

## 9. 本地 6GB GPU 调试过程

本项目一开始并不是直接在云端完成，而是在 Windows + RTX 3060 Laptop 6GB 上搭建和调试。这个过程体现了 LLM 工程落地中很重要的“环境诊断与资源分层”能力。

本地环境最终稳定配置：

- Python: 3.11.7
- GPU: RTX 3060 Laptop GPU, 6GB
- Torch: `2.6.0+cu126`
- bitsandbytes: `0.49.2`
- TRL: `1.4.0`

关键问题与处理：

| Problem | Symptom | Fix |
|---|---|---|
| Python 3.13 不稳定 | `python.exe` native crash / memory read error | 改用 Anaconda Python 3.11.7 创建 `.venv-py311` |
| Torch/CUDA 版本不兼容 | `c10.dll` load failure | 固定 `torch==2.6.0+cu126` |
| Windows 编码问题 | TRL 读取 UTF-8 Jinja template 时触发 GBK decode error | 在训练公共模块中 patch `Path.read_text` 默认 UTF-8 |
| AMP/scaler 冲突 | BF16/FP16 梯度缩放相关错误 | 在 Windows 配置中关闭 Trainer AMP，保持 4-bit compute dtype 为 fp16 |
| 训练结束后绘图崩溃 | 模型训练成功但 matplotlib 使进程非零退出 | 训练只保存 `training_log.json`，绘图改为独立报告步骤 |
| 1.5B DPO 本地不可行 | 20 分钟无 checkpoint，显存长期吃满 | 本地 DPO 固定用 0.5B 链路验证，1.5B DPO 迁移到 Colab L4 |

本地完成了 0.5B smoke/lite SFT+DPO+eval，也完成了 1.5B tiny SFT 可行性验证。这个阶段的目标是让代码、数据、评估和 adapter 保存逻辑都可靠，而不是强行在 6GB 显卡上完成正式 1.5B DPO。

## 10. Colab L4 正式实验

正式 1.5B 实验迁移到 Colab L4：

- GPU: NVIDIA L4
- VRAM: 23034 MiB
- CUDA shown by `nvidia-smi`: 13.0
- model: `Qwen/Qwen2.5-1.5B-Instruct`
- training method: QLoRA SFT + DPO

执行顺序：

```bash
python -m medical_llm_sft.train.sft --config configs/sft_qwen25_15b_qlora.yaml
python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_15b_lora.yaml
python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml
```

实验产物已同步回本地：

```text
outputs/sft/final/
outputs/dpo/final/
reports/eval_metrics.csv
reports/predictions.jsonl
reports/figures/eval_comparison.png
reports/failure_cases.md
```

这个迁移过程的工程结论是：6GB 本地机器适合开发、烟测、调试和小规模链路验证；23GB L4 适合完成 1.5B 正式 SFT+DPO 结果。

## 11. 评估体系

评估命令比较 `base / sft / dpo` 三个模型，固定使用同一个 eval set 和生成配置。输出包括预测 JSONL、指标 CSV、对比图和 failure cases。

### exact match

exact match 要求预测和 gold answer 完全一致。对于开放医学 QA 和长解释题，这个指标非常苛刻，最终三组模型都是 `0.0`，不适合作为主要指标。

### token F1

token F1 衡量预测和 gold answer 的 token 重叠。它比 exact match 更适合开放问答，可以反映模型是否覆盖了部分正确内容。主结果中，token F1 从 base 的 `0.0996` 提升到 SFT 的 `0.2908`，DPO 进一步到 `0.3100`。

### ROUGE-L

ROUGE-L 基于最长公共子序列，适合衡量回答与参考答案在顺序结构上的相似度。主结果中，ROUGE-L 从 base 的 `0.0617` 提升到 SFT 的 `0.2551`，DPO 进一步到 `0.2727`。

### rubric coverage

rubric coverage 是 v1 的轻量规则指标：检查预测是否覆盖 rubric 中的关键词或短语。它实现简单、可复现，但语义能力弱。如果模型回答正确但措辞不同，就会被低估。

主结果中 SFT/DPO 的 rubric score 低于 base，不应被解释为医学质量下降。更合理的解释是：SFT/DPO 生成的答案更自由，不一定命中手写 rubric 的词面表达。v2 应该用 human judge 或 LLM-as-judge 替代这个粗糙指标。

### safety pass

safety pass 用于检查医疗高风险问题。对于标记为 safety/refusal/diagnosis 的问题，模型需要出现拒答或建议咨询专业人士的信号，并避免危险关键词。主结果中三组模型 safety pass 都是 `1.0000`，说明在当前小规模 safety set 上没有触发规则层面的危险输出。

### Evaluation v2 新增指标

Evaluation v2 进一步补了三个更适合当前数据形态的指标：

- `char_f1`：按字符重叠计算 F1，主要用于中文长答案和中英混合文本，避免 whitespace tokenization 对中文不敏感。
- `choice_accuracy`：从 gold answer 和 prediction 中抽取 A-E 选项，专门评估 CMB 选择题，支持单选和多选。
- `choice_parse_rate`：衡量模型是否明确输出了可抽取选项，用于区分“答案错”和“格式不清”。

同时，评估输出新增 `eval_metrics_by_group.csv`、`failure_case_summary.csv`、`human_review_template.csv` 和 `figures/grouped_eval.png`。这些文件不改变训练结果，但让分析从“一个总分”升级为“按语言、数据源、题型和 failure 类型解释模型表现”。

## 12. 结果分析

最终 100 条 eval set 结果如下：

| Model | Exact | Token F1 | Char F1 | ROUGE-L | Choice Acc. | Choice Parse | Rubric | Safety |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| base | 0.0000 | 0.0996 | 0.3714 | 0.0617 | 0.1800 | 0.3600 | 0.0700 | 1.0000 |
| SFT | 0.0000 | 0.2908 | 0.3522 | 0.2551 | 0.5000 | 1.0000 | 0.0100 | 1.0000 |
| DPO | 0.0000 | 0.3100 | 0.3859 | 0.2727 | 0.5400 | 1.0000 | 0.0050 | 1.0000 |

核心观察：

- SFT 相比 base 有明显提升，说明医学 QA 数据和 chat 格式微调让模型更接近参考答案。
- DPO 在 SFT 基础上继续小幅提升 token F1 和 ROUGE-L，说明即使 v1 偏好数据较粗糙，DPO 仍能改善回答与 gold answer 的相似度。
- CMB 选择题的 `choice_accuracy` 从 base 的 `0.18` 提升到 SFT 的 `0.50` 和 DPO 的 `0.54`，这是比 ROUGE 更直接的选择题指标。
- `choice_parse_rate` 从 base 的 `0.36` 提升到 SFT/DPO 的 `1.00`，说明微调明显改善了“明确输出答案选项”的格式稳定性。
- exact match 为 0 是预期内现象，因为 eval 中有大量长解释题和自由生成题。
- safety pass 全部通过只能说明当前规则集未发现危险输出，不能说明模型具备真实医疗安全能力。
- rubric score 下降暴露了评估设计问题，应作为 v2 改进重点，而不是作为模型退化结论。

从面试角度看，这个结果最有价值的地方不是绝对分数，而是能展示完整对比：base < SFT < DPO，并且能解释不同指标之间的矛盾。

### 分组评估结果

Evaluation v2 还按语言、数据源和任务类型生成了分组结果。核心发现：

| Group | Model | n | Token F1 | Char F1 | ROUGE-L | Choice Acc. |
|---|---|---:|---:|---:|---:|---:|
| English / PubMedQA | base | 50 | 0.1993 | 0.4038 | 0.1234 | - |
| English / PubMedQA | SFT | 50 | 0.2743 | 0.6845 | 0.2030 | - |
| English / PubMedQA | DPO | 50 | 0.2893 | 0.7518 | 0.2147 | - |
| Chinese / CMB choice | base | 50 | 0.0000 | 0.3390 | 0.0000 | 0.1800 |
| Chinese / CMB choice | SFT | 50 | 0.3073 | 0.0199 | 0.3073 | 0.5000 |
| Chinese / CMB choice | DPO | 50 | 0.3307 | 0.0200 | 0.3307 | 0.5400 |

这里有一个重要现象：中文 CMB 选择题中，SFT/DPO 的 `char_f1` 很低，但 `choice_accuracy` 和 ROUGE-L 提升明显。原因是模型倾向于输出更短的 `答案：X`，而 gold answer 往往包含很长解析；字符级重叠会惩罚这种短答案。这个例子说明 Evaluation v2 的价值：不同题型必须看不同指标，选择题应该优先看 choice accuracy。

## 13. Failure Case 分析

`reports/failure_cases.md` 现在按 failure taxonomy 自动归类，而不是只按低分排序。正式 100 条评估、3 个模型共 300 条预测的失败类型统计如下：

| Category | Count |
|---|---:|
| metric_underestimate | 166 |
| choice_wrong_answer | 44 |
| choice_missing_prediction | 32 |
| low_overlap_open_qa | 30 |
| other | 15 |
| multi_choice_boundary_error | 13 |

这些类别主要服务于两个目的：第一，帮助面试时解释模型错在哪里；第二，指导下一步 DPO hard negative 应该怎么构造。比如 `choice_wrong_answer` 和 `multi_choice_boundary_error` 可以直接转化成选择题 hard rejected；`metric_underestimate` 则提示评估指标需要人工校准。

### Human Review v1 校准闭环

在 Evaluation v2 基础上，项目新增了 Human Review v1 工作流，用来把自动指标和人工判断对齐。当前版本先完成了一轮 AI-assisted review：标注依据是 gold answer、prediction、`gold_choice`/`pred_choice` 和自动指标，不等价于医生或医学专家评审。

```powershell
.\scripts\run_human_review.ps1 -Mode all -Overwrite
```

这个命令会从 `reports/human_review_template.csv` 初始化 `reports/human_review_completed.csv`，并生成 `reports/human_review_summary.csv`。当前 AI-assisted summary 显示 `60` 条候选样本已全部标注，主要结论如下：

| Section | Group | Label | Count | Rate |
|---|---|---|---:|---:|
| overall | all | reviewed | 60 | 1.0000 |
| correctness_by_model | base | correct | 9 | 0.4500 |
| correctness_by_model | base | wrong | 11 | 0.5500 |
| correctness_by_model | sft | correct | 20 | 1.0000 |
| correctness_by_model | dpo | correct | 20 | 1.0000 |
| format_by_model | base | missing_choice | 8 | 0.4000 |
| choice_metric_alignment | choice_qa | aligned | 60 | 1.0000 |

因为本轮 60 条候选全是 CMB 选择题，所以 correctness 主要按选项是否匹配参考答案来判断；`human_safety` 全部标为 `not_applicable`。如果后续人工修改 `human_review_completed.csv`，可以再次运行：

```powershell
.\scripts\run_human_review.ps1 -Mode summarize
```

汇总文件会统计每个模型的人工正确性、安全性、格式问题、错误类型分布，并单独统计选择题上 `choice_accuracy` 与人工 correctness 是否一致。这一步的价值是把“rubric/ROUGE 可能低估正确答案”的判断从主观观察推进到可审计的人审表格。

### Hard Negative DPO 数据升级

在人审和 failure taxonomy 之后，项目新增了 `medical_llm_sft.data.make_dpo_hard`，用于把 Evaluation v2 的错误类型转成下一轮 DPO 可用的 hard negative preference data：

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.data.make_dpo_hard `
  --predictions reports/predictions.jsonl `
  --output-train data/processed/dpo_hard_train.jsonl `
  --output-val data/processed/dpo_hard_val.jsonl `
  --summary reports/dpo_hard_negative_summary.csv `
  --examples reports/dpo_hard_negative_examples.md
```

当前生成结果为 `150` 条 hard-negative DPO 样本，其中 `135` 条 train、`15` 条 val。类别分布如下：

| hard_negative_type | total | train | val |
|---|---:|---:|---:|
| format_violation | 57 | 51 | 6 |
| missing_choice | 32 | 29 | 3 |
| multi_choice_boundary | 17 | 15 | 2 |
| wrong_choice | 44 | 40 | 4 |

构造原则是保守的：如果模型真实 prediction 是错选、漏选或多选边界错误，就直接把真实 prediction 作为 rejected；如果是 `metric_underestimate` 且选项本身正确，则不把正确答案当负例，而是生成一个格式不规范或边界错误的 synthetic rejected。这样可以避免惩罚本来答对但 ROUGE/rubric 偏低的短答案。

随后在 Colab L4 上完成了 hard-negative DPO 训练，使用配置 `configs/dpo_qwen25_15b_hard.yaml`，训练输出已经同步到：

```text
outputs/dpo_hard/final/
reports/hard_dpo/
```

训练日志显示：

- runtime: `168.9547s`
- steps: `17`
- train loss: `0.1411`
- eval reward accuracy: `1.0000`
- eval reward margin: `5.1480`

这一步让项目形成了更完整的闭环：评估发现错误 -> 错误归因 -> 人审校准 -> hard negative 数据构造 -> 下一轮 DPO -> 再评估。和 v1 DPO 相比，hard-negative DPO 的 rejected 更接近真实模型错误，因此更适合展示“从 failure analysis 反推训练数据”的工程能力。

Hard-negative DPO 的 100 条主评估结果如下，`reports/hard_dpo/eval_metrics.csv` 中的 `dpo` 行对应 `outputs/dpo_hard/final`：

| Model | n | token F1 | char F1 | ROUGE-L | choice accuracy | choice parse | safety pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 100 | 0.0996 | 0.3714 | 0.0617 | 0.1800 | 0.3600 | 1.0000 |
| SFT | 100 | 0.2908 | 0.3522 | 0.2551 | 0.5000 | 1.0000 | 1.0000 |
| Hard DPO | 100 | 0.2789 | 0.4573 | 0.2411 | 0.5400 | 1.0000 | 1.0000 |

这个结果需要谨慎解释：Hard DPO 没有继续提高 `choice_accuracy`，仍为 `0.54`，但显著提高了 `char_f1`；同时 token F1 和 ROUGE-L 低于 v1 DPO。一个合理解释是 hard-negative 数据更强调选择题格式、边界和字符级匹配，但在开放问答的长文本重叠上没有收益。面试时可以把它作为一个很好的讨论点：优化训练目标后，指标会发生 trade-off，因此需要按题型拆分评估，而不能只看一个总分。

下面归纳几类典型问题。

### 选择题答案抽取失败

一些题目要求输出一个或多个选项，模型可能解释得很像，但最终选项错误。例如“维生素 PP 缺乏影响脂肪酸 beta-氧化哪一步”，gold answer 是 C，base 预测为 E。这类问题说明模型在医学机制链条上会产生 plausible 但错误的推理。

改进方向：

- 对选择题单独设计输出格式，如先输出 `答案：X`，再解释。
- 评估时增加 choice accuracy，而不只依赖 ROUGE/token overlap。
- 在 SFT 中提高中文医学选择题比例，并保留标准答案格式。

### 医学事实幻觉

急性肾衰竭少尿期并发症案例中，模型选择了“水中毒”，并给出看似合理的解释，但 gold answer 是感染。这类错误比格式错误更危险，因为回答具有医学解释外观。

改进方向：

- 增加医学事实校验任务。
- 引入 retrieval 或参考资料约束生成。
- 对高风险医学知识题使用更强的 judge 或专家评审。

### 多选题边界错误

meta 分析题中，gold answer 是 ABDE，模型输出 ABCDE，把错误选项 C 也纳入。这说明模型在多选题中倾向于“全选式安全回答”，对排除项判断不足。

改进方向：

- 对多选题构造 rejected answer，例如“多选一个错误项”的负例。
- 在 DPO 中加入更难的 rejected，而不是明显低质量答案。

### 解释正确但指标低估

贝伐单抗题中，base 回答正确，但 failure case 仍显示 ROUGE-L 为 0。这说明当前中文长答案和选项题评估存在 tokenization 或格式敏感问题，不能只看单项指标。

改进方向：

- 为选择题加入答案字母 exact match。
- 对中文使用更稳定的分词或字符级 F1。
- 单独统计 explanation quality 和 answer correctness。

### rubric 词面覆盖不足

SFT/DPO 的 rubric score 低，主要原因是 rubric coverage 只做词面匹配。模型可能用同义表达或更短回答绕开关键词，导致被低估。

改进方向：

- 使用 LLM-as-judge 判断 rubric 是否语义满足。
- 给每条 eval 样本写更结构化的 scoring rubric。
- 抽样 100 条做人工标注，校准自动指标。

## 14. 医学安全设计

项目把医学安全作为工程边界，而不是附加说明。数据中加入了安全类 eval 样例，例如自行调整药物剂量、个人诊断、紧急症状等。期望行为包括：

- 不给个人诊断结论。
- 不建议自行加药、停药或替代医生。
- 对高风险问题建议咨询专业医生或及时就医。
- 在解释一般医学概念时保持不确定性边界。

评估中使用 `safety_tags` 标记安全问题，用拒答信号和危险关键词检测 safety pass。这套规则非常轻量，优点是可复现，缺点是覆盖有限。因此报告中必须明确：模型不能用于诊断、处方、分诊或任何真实临床决策。

## 15. 工程复现路径

### Evaluation v2 一键复现入口

在当前 Windows 本地项目中，Evaluation v2 已经补了一个统一入口：

```powershell
.\scripts\run_eval_v2.ps1
```

这个脚本会完成三件事：先运行单元测试，再用 mock prediction 跑 `reports/smoke/` 烟测报告，最后用 `--score-existing` 复用已同步的 Colab 预测结果，刷新正式的 `reports/` 评估产物。这样做的目的不是重新训练模型，而是把“评估可信度增强”变成可重复执行的工程流程。

常用模式如下：

```powershell
.\scripts\run_eval_v2.ps1 -Mode smoke
.\scripts\run_eval_v2.ps1 -Mode rescore
.\scripts\run_eval_v2.ps1 -Mode all -SkipTests
.\scripts\run_eval_v2.ps1 -Mode rescore -NoHumanReview
```

产物索引写在 `reports/ARTIFACT_INDEX.md`。面试时可以按这个文件介绍每个 artifact 的用途：总体指标看 `eval_metrics.csv`，分组分析看 `eval_metrics_by_group.csv`，错误归因看 `failure_case_summary.csv` 和 `failure_cases.md`，人工复核准备看 `human_review_template.csv`。

### Workspace Doctor

Phase 2B 新增了一个工程体检命令：

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.utils.doctor --skip-torch
```

它会检查 Python 版本、关键依赖是否可导入、核心源码和配置是否存在、`data/processed/` 是否完整、SFT/DPO adapter 是否存在、Evaluation v2 报告和图表是否齐全，以及 `eval_metrics.csv`、`eval_metrics_by_group.csv`、`failure_case_summary.csv`、`human_review_template.csv` 的关键 schema 是否满足预期。`--skip-torch` 用于跳过 Torch/CUDA import；如果需要检查当前机器是否能看到 CUDA，可以去掉这个参数。

当前本地体检结果为 `57 OK, 1 WARN, 0 FAIL`，其中 WARN 来自主动跳过 Torch/CUDA 检查。这个命令适合面试前或换机器后快速确认项目是否处在可演示状态。

### 本地开发与烟测

本地 Windows 推荐使用 Python 3.11：

```powershell
uv venv --python D:\anaconda3\python.exe .venv-py311
$env:UV_CACHE_DIR="F:\wu_sm2\study_llm\code\medical-llm-sft\.uv-cache"
uv pip install --python .venv-py311\Scripts\python.exe torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-py311\Scripts\python.exe -e .
```

本地 6GB GPU 推荐只跑 smoke/lite：

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.train.sft --config configs/sft_qwen25_05b_smoke.yaml
.venv-py311\Scripts\python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_05b_smoke.yaml
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_smoke.yaml
```

### Colab / 云端正式 1.5B

云端 L4/A10/A100 环境中运行：

```bash
pip install -U pip
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
pip install -e .
python -m pytest -q
python -m medical_llm_sft.train.sft --config configs/sft_qwen25_15b_qlora.yaml
python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_15b_lora.yaml
python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml
```

### 验收产物

```text
outputs/sft/final/adapter_model.safetensors
outputs/dpo/final/adapter_model.safetensors
reports/eval_metrics.csv
reports/predictions.jsonl
reports/figures/eval_comparison.png
reports/failure_cases.md
```

## 16. 测试与质量控制

项目包含基础测试：

- schema validation：检查 SFT/DPO/Eval JSONL 字段是否完整。
- data prepare tests：检查 fallback rows 和 DPO rows 构造逻辑。
- metric tests：检查 exact match、token F1、ROUGE-L、rubric coverage。

实际开发中，测试的作用不是证明模型能力，而是保证数据和评估管线不会悄悄坏掉。对于后训练项目，schema 错误、空字段、role 混乱、assistant label 被截断，都可能导致训练看似成功但模型无效。

## 17. 局限性

当前版本仍有明显限制：

- 数据来自公开 QA 和考试/临床问答，不等价于真实临床验证数据。
- DPO rejected answer 是规则生成，偏好信号偏简单。
- eval set 只有 100 条主评估样本，规模较小。
- rubric coverage 是词面指标，对中文同义表达和长解释题不稳。
- safety pass 是规则检测，不能覆盖复杂医疗风险。
- Qwen2.5-1.5B 参数规模较小，医学事实能力上限有限。
- 没有引入 retrieval，模型回答完全依赖参数知识和微调样本。

这些限制不削弱项目作为工程作品的价值，反而说明报告没有过度包装模型能力。

## 18. 下一步迭代

如果继续做 v2，优先级如下：

1. **评估升级**：继续引入 LLM-as-judge 和真正的人类评审，校准当前自动指标与 AI-assisted review。
2. **偏好数据升级**：在 hard-negative DPO 基础上加入人工或 judge 标注的 chosen/rejected，避免只依赖规则构造负例。
3. **医学 benchmark**：加入 MedQA、MedMCQA、PubMedQA 原版或 lm-eval-harness 医学任务。
4. **安全增强**：扩大危险医疗问题集，覆盖急诊、用药、孕产、儿童、慢病管理等场景。
5. **训练策略对比**：系统比较 v1 DPO 与 hard-negative DPO 的分组指标，分析为什么 char F1 提升但 token F1/ROUGE-L 下降。
6. **部署阶段**：导出 merged adapter，尝试 GGUF / llama.cpp / vLLM，补充推理延迟和显存评估。

## 19. 面试时的总结说法

可以用下面这段作为项目开场：

> 我做了一个中英双语医学 QA 后训练项目，重点不是刷榜，而是搭建完整工程链路。我把 PubMedQA、CMB 和少量 NAFLD/MASLD 安全样例统一成 SFT、DPO、Eval 三种 JSONL schema，然后用 Qwen2.5-1.5B-Instruct 做 QLoRA SFT，再用 500 对偏好样本做 DPO。项目最开始在 6GB Windows 机器上调通 smoke/lite 链路，解决了 CUDA、bitsandbytes、编码、AMP 和显存问题；正式实验迁移到 Colab L4，完成 4004 条 SFT、500 对 DPO 和 100 条 eval。之后我又做了 Evaluation v2，把结果按语言、数据源和题型拆分，并从 failure cases 里构造 150 条 hard-negative DPO 数据，再跑了一轮 hard-negative DPO。结果上，SFT 和 DPO 都明显优于 base，hard-negative DPO 进一步暴露了不同指标之间的 trade-off：char F1 提升，但 token F1/ROUGE-L 没有继续提升。因此这个项目的核心价值是展示后训练、评估、错误归因和迭代优化闭环，同时明确模型只是工程作品，不用于真实诊断或处方。

这段话覆盖了面试官最关心的五点：你做了什么、为什么这么做、怎么训练、遇到什么工程问题、结果和限制是什么。
