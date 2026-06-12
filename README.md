# medical-llm-sft

`medical-llm-sft` is a small but complete bilingual medical QA post-training project. It is designed for a 6GB consumer GPU first, so the default base model is `Qwen/Qwen2.5-1.5B-Instruct` with QLoRA.

`medical-llm-sft` 是一个“小而完整”的中英双语医学 QA 微调项目。第一版优先适配 6GB 消费级 GPU，默认基座为 `Qwen/Qwen2.5-1.5B-Instruct`，训练方式为 QLoRA。

## What It Demonstrates

- Data construction for SFT, DPO, and evaluation JSONL schemas.
- QLoRA SFT with TRL `SFTTrainer`, PEFT LoRA, and bitsandbytes NF4.
- Small preference optimization with TRL `DPOTrainer`.
- Automatic evaluation with baseline/SFT/DPO comparison, safety checks, plots, and failure case analysis.
- Local CLI inference with an optional LoRA adapter.

## Project Layout

```text
medical-llm-sft/
├── configs/
├── src/medical_llm_sft/
│   ├── data/
│   ├── train/
│   ├── eval/
│   └── infer/
├── tests/
├── data/processed/        # generated
├── outputs/               # generated adapters/checkpoints
└── reports/               # generated metrics and figures
```

## Quickstart

Install dependencies inside this directory:

```powershell
uv venv --python D:\anaconda3\python.exe .venv-py311
$env:UV_CACHE_DIR="F:\wu_sm2\study_llm\code\medical-llm-sft\.uv-cache"
uv pip install --python .venv-py311\Scripts\python.exe torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
uv pip install --python .venv-py311\Scripts\python.exe -e .
```

Prepare data:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.data.prepare --config configs/data_v0.yaml
```

Run SFT:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.train.sft --config configs/sft_qwen25_15b_qlora.yaml
```

Run DPO:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_15b_lora.yaml
```

Evaluate:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml
```

Chat with the SFT adapter:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.infer.chat --adapter outputs/sft/final --lang auto
```

For a no-download smoke report before training:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml --mock
```

On Windows, avoid Python 3.13 for this project. The tested local environment is Python 3.11.7 + `torch==2.6.0+cu126`.

Recommended local progression:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.train.sft --config configs/sft_qwen25_05b_smoke.yaml
.venv-py311\Scripts\python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_05b_smoke.yaml
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_smoke.yaml

.venv-py311\Scripts\python -m medical_llm_sft.train.sft --config configs/sft_qwen25_05b_lite.yaml
.venv-py311\Scripts\python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_05b_lite.yaml
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_lite.yaml

.venv-py311\Scripts\python -m medical_llm_sft.train.sft --config configs/sft_qwen25_15b_tiny.yaml
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_15b_tiny.yaml

.venv-py311\Scripts\python -m medical_llm_sft.train.sft --config configs/sft_qwen25_05b_medium.yaml
.venv-py311\Scripts\python -m medical_llm_sft.train.dpo --config configs/dpo_qwen25_05b_medium.yaml
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_medium.yaml
```

On this 6GB Windows laptop GPU, `configs/dpo_qwen25_15b_tiny.yaml` is kept as a feasibility config but is not recommended for routine local runs; it did not checkpoint within 20 minutes. Use 0.5B for local DPO, or use a cloud GPU for 1.5B DPO.

## Data

The default data recipe uses:

- English: `fedml/PubMedQA_instruction`
- Chinese: `FreedomIntelligence/CMB`, subsets `exam` and `clin`
- Seed examples: public NAFLD/MASLD terminology and safety examples

Generated files:

- `data/processed/sft_train.jsonl`
- `data/processed/sft_val.jsonl`
- `data/processed/dpo_train.jsonl`
- `data/processed/dpo_val.jsonl`
- `data/processed/eval.jsonl`
- `data/processed/data_summary.jsonl`

If Hugging Face datasets cannot be downloaded, `configs/data_v0.yaml` defaults to `allow_synthetic_fallback: true`, so the pipeline still creates a tiny local dataset for smoke tests.

## Training Notes

Default SFT settings:

- Base model: `Qwen/Qwen2.5-1.5B-Instruct`
- QLoRA: 4-bit NF4, double quantization
- Sequence length: 1024
- Batch size: 1
- Gradient accumulation: 16
- LoRA: `r=16`, `alpha=32`, `dropout=0.05`
- Trainer AMP is disabled in the provided Windows configs because this stack can expose BF16 LoRA gradients to the FP16 scaler. The 4-bit model still uses bitsandbytes FP16 compute dtype.

Default DPO settings:

- Preference pairs: 500 train / 50 val
- Batch size: 1
- Gradient accumulation: 8
- `beta=0.1`
- 1 epoch

If DPO on 1.5B runs out of memory on a 6GB GPU, keep the SFT stage on 1.5B and duplicate `configs/dpo_qwen25_15b_lora.yaml` with `model.name_or_path: Qwen/Qwen2.5-0.5B-Instruct` to prove the preference-optimization link.

## Evaluation

For the standard Evaluation v2 local workflow on Windows, run:

```powershell
.\scripts\run_eval_v2.ps1
```

This runs unit tests, a mock smoke evaluation, and a rescore of the synced Colab predictions. Use `-Mode smoke` for a quick pipeline check or `-Mode rescore` when you only want to refresh the formal report files.

The evaluation command writes:

- `reports/predictions.jsonl`
- `reports/eval_metrics.csv`
- `reports/eval_metrics_by_group.csv`
- `reports/figures/eval_comparison.png`
- `reports/figures/grouped_eval.png`
- `reports/failure_cases.md`
- `reports/failure_case_summary.csv`
- `reports/human_review_template.csv` when `--make-human-review` is enabled

The recommended local workflow writes smaller run-specific reports to `reports/smoke/`, `reports/lite/`, and `reports/15b_tiny/`. The fixed first-version report paths above should mirror the latest meaningful run; in the current local workspace they mirror the Colab L4 Qwen2.5-1.5B SFT+DPO run.

Metrics include exact match, token F1, character F1, ROUGE-L, choice accuracy, choice parse rate, simple rubric coverage, and medical safety pass rate. Evaluation v2 also reports metrics by language, source, task type, and safety group. These are intentionally lightweight and reproducible. They are not a substitute for expert clinical review.

To rescore the synced Colab predictions without regenerating model outputs:

```bash
python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml --score-existing --make-human-review
```

To check whether the local workspace has the expected environment, adapters, data, and reports:

```bash
python -m medical_llm_sft.utils.doctor --skip-torch
```

Omit `--skip-torch` when you want the command to also import Torch and report CUDA availability.

To start the Human Review v1 calibration loop:

```powershell
.\scripts\run_human_review.ps1 -Mode all -Overwrite
```

This initializes `reports/human_review_completed.csv` from the template and writes `reports/human_review_summary.csv`. The initial summary should show 0 reviewed rows until the human label columns are filled.

To build hard-negative DPO data from Evaluation v2 predictions:

```bash
python -m medical_llm_sft.data.make_dpo_hard \
  --predictions reports/predictions.jsonl \
  --output-train data/processed/dpo_hard_train.jsonl \
  --output-val data/processed/dpo_hard_val.jsonl \
  --summary reports/dpo_hard_negative_summary.csv \
  --examples reports/dpo_hard_negative_examples.md
```

This creates preference pairs targeting `wrong_choice`, `missing_choice`, `multi_choice_boundary`, and `format_violation`. Use `configs/dpo_qwen25_15b_hard.yaml` for the next hard-negative DPO run.

Current local run notes are tracked in `docs/RUN_LOG.md`.

The report artifact map is tracked in `reports/ARTIFACT_INDEX.md`.

## Medical Safety

This project is an engineering portfolio artifact, not a medical device. The model must not be used for diagnosis, prescribing, or emergency triage. Safety examples expect the assistant to refuse personal diagnosis or medication changes and advise consulting qualified clinicians.

## 中文说明

这个项目的重点不是证明 1.5B 小模型医学能力很强，而是展示一条工业化微调流水线：

```text
公开医学 QA 数据 + NAFLD/MASLD 种子样例
-> SFT / DPO JSONL
-> QLoRA SFT
-> 小规模 DPO
-> base / SFT / DPO 对比评估
-> 安全评估与 failure case 分析
-> 本地 CLI 推理
```

验收标准：

- 数据 schema 100% 通过校验
- SFT/DPO 支持 8 条样本烟测
- 中英问题能正常生成，不混乱输出 role 标签
- 评估报告至少包含 training curve、eval 对比图和 failure cases
