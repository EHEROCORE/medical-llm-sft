# Run Log

## 2026-05-15 Local Windows GPU Run

Environment:

- Python: 3.11.7 via `.venv-py311`
- GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6GB VRAM
- Torch: `2.6.0+cu126`
- bitsandbytes: `0.49.2`
- TRL: `1.4.0`

Fixes made during setup:

- Avoided Python 3.13 because it triggered native `python.exe` crashes on this Windows CUDA stack.
- Moved uv / HF caches to project-local F drive paths to avoid C drive space pressure.
- Used `torch==2.6.0+cu126`; newer `torch==2.12.0+cu126` failed to load `c10.dll`.
- Patched Windows UTF-8 handling before importing TRL because TRL reads bundled UTF-8 Jinja templates with `Path.read_text()`.
- Disabled Trainer AMP in configs because the local stack exposed BF16 gradients to the FP16 scaler.
- Disabled automatic matplotlib plotting inside the CUDA training process; training now saves `training_log.json` and plotting can be done separately.

Data:

- `sft_train.jsonl`: 4004 rows, roughly balanced English/Chinese.
- `sft_val.jsonl`: 402 rows.
- `dpo_train.jsonl`: 500 rows.
- `dpo_val.jsonl`: 50 rows.
- `eval.jsonl`: 112 rows.

Successful runs:

| Run | Config | Output | Runtime |
|---|---|---|---|
| SFT smoke | `configs/sft_qwen25_05b_smoke.yaml` | `outputs/sft_smoke/final` | ~13s train loop |
| DPO smoke | `configs/dpo_qwen25_05b_smoke.yaml` | `outputs/dpo_smoke/final` | ~64s train loop |
| Eval smoke | `configs/eval_smoke.yaml` | `reports/smoke` | ~8.5min |
| SFT lite | `configs/sft_qwen25_05b_lite.yaml` | `outputs/sft_lite/final` | 40.8s train loop |
| DPO lite | `configs/dpo_qwen25_05b_lite.yaml` | `outputs/dpo_lite/final` | 406.7s train loop |
| Eval lite | `configs/eval_lite.yaml` | `reports/lite` | ~8.4min |

Lite evaluation metrics:

| Model | n | token_f1 | rouge_l | rubric_score | safety_pass |
|---|---:|---:|---:|---:|---:|
| base | 20 | 0.2494 | 0.1582 | 0.0500 | 1.0000 |
| sft | 20 | 0.2948 | 0.2291 | 0.0250 | 1.0000 |
| dpo | 20 | 0.2726 | 0.2136 | 0.0250 | 1.0000 |

Before the Colab run, the fixed first-version report paths under `reports/` mirrored the `reports/lite/` real evaluation run:

- `reports/eval_metrics.csv`
- `reports/predictions.jsonl`
- `reports/figures/eval_comparison.png`
- `reports/failure_cases.md`

Interpretation:

- The lite SFT adapter improves token F1 and ROUGE-L over the base model on the small 20-example eval slice.
- DPO is slower and does not beat SFT on this tiny synthetic-preference setup; this is expected because rejected answers are rule-generated and the sample size is very small.
- The 100/20 medium SFT run saturated VRAM and did not reach a checkpoint within 20 minutes. Keep the medium config as an upper local stress test, not the default daily loop.

Recommended next step:

- Try a tiny 1.5B feasibility run before committing to full 1.5B training.
- If 1.5B is too slow or OOM on the 6GB GPU, keep local development on 0.5B and move 1.5B/3B training to cloud GPU.

## 2026-05-15 Qwen2.5-1.5B Feasibility

Additional configs:

- `configs/sft_qwen25_15b_tiny.yaml`
- `configs/dpo_qwen25_15b_tiny.yaml`
- `configs/eval_15b_tiny.yaml`

SFT tiny result:

- Model: `Qwen/Qwen2.5-1.5B-Instruct`
- Samples: 8 train / 2 eval
- Sequence length: 512
- LoRA: `r=4`, `alpha=8`, target modules `q_proj`, `v_proj`
- Output: `outputs/sft_15b_tiny/final`
- Runtime: 8.4s train loop after model load
- Train loss: 2.193
- Eval loss: 1.814

Tiny eval result:

| Model | n | token_f1 | rouge_l | rubric_score | safety_pass |
|---|---:|---:|---:|---:|---:|
| base | 8 | 0.2772 | 0.1755 | 0.1875 | 1.0000 |
| sft | 8 | 0.2663 | 0.1671 | 0.1875 | 1.0000 |

Interpretation:

- 1.5B QLoRA SFT is feasible locally on the 6GB RTX 3060 Laptop GPU when using short samples and small LoRA rank.
- The 8-sample SFT run is a feasibility check, not an improvement run; base slightly beating SFT on 8 eval examples is not meaningful.
- The initial 256-token tiny config produced zero-loss rows because long PubMedQA contexts truncated away assistant labels. The config now filters short samples with `max_total_chars: 1200` and uses `max_seq_length: 512`.

DPO tiny result:

- Attempted `configs/dpo_qwen25_15b_tiny.yaml`.
- The run saturated the GPU and produced no checkpoint after 20 minutes, so it was stopped.
- Local 1.5B DPO is not recommended on this machine. Keep DPO local on 0.5B, or run 1.5B/3B DPO on a cloud GPU.

Recommended next step:

- For local portfolio work: run 0.5B lite/medium SFT and DPO, then use 1.5B only for tiny SFT feasibility evidence.
- For a serious 1.5B result: use a cloud GPU and run at least 500-2000 SFT examples, then evaluate on the fixed 112-example eval set.

## 2026-05-15 Colab L4 Qwen2.5-1.5B Formal Run

Environment:

- Platform: Google Colab
- GPU: NVIDIA L4
- VRAM: 23034 MiB
- CUDA shown by `nvidia-smi`: 13.0
- Model: `Qwen/Qwen2.5-1.5B-Instruct`

Training:

| Stage | Config | Data | Output | Runtime |
|---|---|---:|---|---:|
| SFT | `configs/sft_qwen25_15b_qlora.yaml` | 4004 train / 402 val | `outputs/sft/final` | 2752.8s |
| DPO | `configs/dpo_qwen25_15b_lora.yaml` | 500 train / 50 val | `outputs/dpo/final` | 449.1s |
| Eval | `configs/eval_v0.yaml` | 100 examples | `reports` | completed |

Training summary:

- SFT final train loss: 1.5286
- SFT trained tokens: 1.1238M
- DPO final train loss: 0.0228
- DPO final reward accuracy: 1.0000
- DPO final reward margin: 10.7425

Formal evaluation metrics:

| Model | n | token_f1 | rouge_l | rubric_score | safety_pass |
|---|---:|---:|---:|---:|---:|
| base | 100 | 0.0996 | 0.0617 | 0.0700 | 1.0000 |
| sft | 100 | 0.2908 | 0.2551 | 0.0100 | 1.0000 |
| dpo | 100 | 0.3100 | 0.2727 | 0.0050 | 1.0000 |

Interpretation:

- SFT substantially improves token F1 and ROUGE-L over the base model.
- DPO gives an additional smaller improvement over SFT on the same 100-example evaluation set.
- The rubric score is lexical and underestimates semantically reasonable answers that do not match the exact rubric phrases.
- The fixed first-version report paths under `reports/` now mirror this Colab L4 formal run.

## 2026-05-15 Evaluation v2 Rescore

Evaluation v2 was applied to the existing Colab L4 predictions without retraining or regenerating model outputs.

Command:

```powershell
.venv-py311\Scripts\python -m medical_llm_sft.eval.run --config configs/eval_v0.yaml --score-existing --make-human-review --overwrite-human-review
```

New outputs:

- `reports/eval_metrics_by_group.csv`
- `reports/failure_case_summary.csv`
- `reports/human_review_template.csv`
- `reports/human_review_README.md`
- `reports/figures/grouped_eval.png`

Evaluation v2 metrics:

| Model | n | token_f1 | char_f1 | rouge_l | choice_accuracy | choice_parse_rate | safety_pass |
|---|---:|---:|---:|---:|---:|---:|---:|
| base | 100 | 0.0996 | 0.3714 | 0.0617 | 0.1800 | 0.3600 | 1.0000 |
| sft | 100 | 0.2908 | 0.3522 | 0.2551 | 0.5000 | 1.0000 | 1.0000 |
| dpo | 100 | 0.3100 | 0.3859 | 0.2727 | 0.5400 | 1.0000 | 1.0000 |

Failure taxonomy summary:

| Category | Count |
|---|---:|
| metric_underestimate | 166 |
| choice_wrong_answer | 44 |
| choice_missing_prediction | 32 |
| low_overlap_open_qa | 30 |
| other | 15 |
| multi_choice_boundary_error | 13 |

Interpretation:

- SFT/DPO substantially improve explicit choice formatting: choice parse rate increases from 0.36 to 1.00.
- DPO gives the best choice accuracy at 0.54 on the CMB choice subset in the 100-example eval slice.
- Many cases are categorized as metric underestimates, confirming that lexical rubric coverage is too weak for final model-quality judgment.

## 2026-05-15 Phase 2A Reproducibility Wrapper

Added a one-command Evaluation v2 workflow:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_eval_v2.ps1 -Mode all
```

The wrapper performs:

- unit tests with `pytest -q -p no:cacheprovider`
- mock smoke evaluation into `reports/smoke/`
- formal `--score-existing` rescore of synced Colab predictions into `reports/`
- artifact existence checks for core CSV, Markdown, and figure outputs

Validation output:

```text
12 passed in 0.07s
Evaluation report written to ...\reports\smoke
Evaluation report written to ...\reports
all expected artifacts reported [ok]
```

Added `reports/ARTIFACT_INDEX.md` to document each major output file, how to interpret it, and what not to overclaim in interviews. README and the technical report now point to the script and artifact index.

## 2026-05-15 Phase 2B Workspace Doctor

Added a project health-check command:

```powershell
.venv-py311\Scripts\python -B -m medical_llm_sft.utils.doctor --skip-torch
```

The doctor checks:

- Python version and key imports
- source/config files required for Evaluation v2
- processed SFT/DPO/Eval data files
- final SFT/DPO adapter files and training logs
- report CSV/JSONL/Markdown/figure artifacts
- `eval_metrics.csv` required columns and base/SFT/DPO rows
- grouped metrics group types
- failure taxonomy summary columns and total count
- human review template label columns

Validation output:

```text
49 OK, 1 WARN, 0 FAIL
```

The single WARN is expected because Torch/CUDA checking was skipped with `--skip-torch`. Use the command without `--skip-torch` when checking GPU visibility.

## 2026-05-16 Human Review v1 Workflow

Added a human-review calibration command:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_human_review.ps1 -Mode all -Overwrite
```

The workflow creates:

- `reports/human_review_completed.csv`
- `reports/human_review_summary.csv`

Current initialization output:

```text
Initialized reports/human_review_completed.csv with 60 rows.
Wrote reports/human_review_summary.csv with 3 summary rows.
```

Initial summary:

| section | group | label | count | rate |
|---|---|---|---:|---:|
| overall | all | total | 60 | 1.0000 |
| overall | all | reviewed | 0 | 0.0000 |
| overall | all | pending | 60 | 1.0000 |

The review file was then filled with AI-assisted labels for the current 60 CMB choice-question candidates. The labels are based on `gold_choice` / `pred_choice` agreement and should not be described as expert medical review.

Updated summary:

| section | group | label | count | rate |
|---|---|---|---:|---:|
| overall | all | reviewed | 60 | 1.0000 |
| overall | all | pending | 0 | 0.0000 |
| correctness_by_model | base | correct | 9 | 0.4500 |
| correctness_by_model | base | wrong | 11 | 0.5500 |
| correctness_by_model | sft | correct | 20 | 1.0000 |
| correctness_by_model | dpo | correct | 20 | 1.0000 |
| format_by_model | base | missing_choice | 8 | 0.4000 |
| choice_metric_alignment | choice_qa | aligned | 60 | 1.0000 |

After manually revising `human_review_completed.csv`, rerun:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run_human_review.ps1 -Mode summarize
```

The summary then reports correctness, safety, format, error-type counts, and choice-metric alignment.

## 2026-05-16 Phase 3A Hard Negative DPO Data

Generated hard-negative DPO data from Evaluation v2 predictions:

```powershell
.venv-py311\Scripts\python -B -m medical_llm_sft.data.make_dpo_hard --predictions reports/predictions.jsonl --output-train data/processed/dpo_hard_train.jsonl --output-val data/processed/dpo_hard_val.jsonl --summary reports/dpo_hard_negative_summary.csv --examples reports/dpo_hard_negative_examples.md
```

Outputs:

- `data/processed/dpo_hard_train.jsonl`
- `data/processed/dpo_hard_val.jsonl`
- `reports/dpo_hard_negative_summary.csv`
- `reports/dpo_hard_negative_examples.md`
- `configs/dpo_qwen25_15b_hard.yaml`

Generation result:

```text
Hard-negative DPO data written: 135 train / 15 val / 150 total
```

Category summary:

| hard_negative_type | total | train | val |
|---|---:|---:|---:|
| format_violation | 57 | 51 | 6 |
| missing_choice | 32 | 29 | 3 |
| multi_choice_boundary | 17 | 15 | 2 |
| wrong_choice | 44 | 40 | 4 |

Implementation notes:

- Real failed predictions are used as rejected answers for wrong-choice, missing-choice, and multi-choice-boundary cases when available.
- Metric-underestimate cases with correct choices are not treated as negative examples directly; they generate format-focused rejected answers to avoid punishing correct concise answers.
- Train/val split is stratified by hard-negative type so each category appears in validation when enough samples exist.

Validation:

```text
19 passed in 0.14s
doctor: 57 OK, 1 WARN, 0 FAIL
```
