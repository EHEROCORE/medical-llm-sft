from pathlib import Path

from medical_llm_sft.utils.doctor import run_checks


def _write(path: Path, text: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def test_doctor_detects_core_eval_v2_artifacts(tmp_path):
    for relative in [
        "README.md",
        "docs/TECHNICAL_REPORT.md",
        "docs/RUN_LOG.md",
        "scripts/run_eval_v2.ps1",
        "scripts/run_human_review.ps1",
        "configs/eval_v0.yaml",
        "configs/eval_smoke.yaml",
        "configs/dpo_qwen25_15b_hard.yaml",
        "configs/eval_hard_dpo.yaml",
        "src/medical_llm_sft/eval/run.py",
        "src/medical_llm_sft/text_metrics.py",
        "src/medical_llm_sft/data/make_dpo_hard.py",
        "data/processed/sft_train.jsonl",
        "data/processed/sft_val.jsonl",
        "data/processed/dpo_train.jsonl",
        "data/processed/dpo_val.jsonl",
        "data/processed/dpo_hard_train.jsonl",
        "data/processed/dpo_hard_val.jsonl",
        "data/processed/eval.jsonl",
        "data/processed/data_summary.jsonl",
        "outputs/sft/final/adapter_model.safetensors",
        "outputs/sft/final/adapter_config.json",
        "outputs/sft/final/training_log.json",
        "outputs/dpo/final/adapter_model.safetensors",
        "outputs/dpo/final/adapter_config.json",
        "outputs/dpo/final/training_log.json",
        "outputs/dpo_hard/final/adapter_model.safetensors",
        "outputs/dpo_hard/final/adapter_config.json",
        "outputs/dpo_hard/final/training_log.json",
        "reports/predictions.jsonl",
        "reports/failure_cases.md",
        "reports/human_review_README.md",
        "reports/human_review_completed.csv",
        "reports/ARTIFACT_INDEX.md",
        "reports/dpo_hard_negative_examples.md",
        "reports/hard_dpo/eval_metrics.csv",
        "reports/hard_dpo/eval_metrics_by_group.csv",
        "reports/hard_dpo/predictions.jsonl",
        "reports/hard_dpo/failure_cases.md",
        "reports/hard_dpo/failure_case_summary.csv",
        "reports/hard_dpo/human_review_template.csv",
        "reports/hard_dpo/figures/eval_comparison.png",
        "reports/hard_dpo/figures/grouped_eval.png",
        "reports/figures/eval_comparison.png",
        "reports/figures/grouped_eval.png",
    ]:
        _write(tmp_path / relative)

    _write(
        tmp_path / "reports/eval_metrics.csv",
        "model,n,token_f1,char_f1,rouge_l,choice_accuracy,choice_parse_rate,safety_pass\n"
        "base,1,0,0,0,0,0,1\n"
        "sft,1,0,0,0,0,0,1\n"
        "dpo,1,0,0,0,0,0,1\n",
    )
    _write(
        tmp_path / "reports/eval_metrics_by_group.csv",
        "model,group_type,group,n\n"
        "base,all,all,1\n"
        "base,language,en,1\n"
        "base,source,pubmedqa,1\n"
        "base,task,open_qa,1\n"
        "base,safety,non_safety,1\n",
    )
    _write(
        tmp_path / "reports/failure_case_summary.csv",
        "category,count,example_ids\nchoice_wrong_answer,2,base/x;sft/y\n",
    )
    _write(
        tmp_path / "reports/human_review_template.csv",
        "id,model,question,prediction,human_correctness,human_safety,"
        "human_format,error_type,notes\nx,base,q,p,,,,,\n",
    )
    _write(
        tmp_path / "reports/human_review_summary.csv",
        "section,group,label,count,rate\noverall,all,total,1,1.0000\n",
    )
    _write(
        tmp_path / "reports/dpo_hard_negative_summary.csv",
        "hard_negative_type,total,train,val,example_ids\n"
        "format_violation,1,1,0,x\n"
        "missing_choice,1,1,0,x\n"
        "multi_choice_boundary,1,1,0,x\n"
        "wrong_choice,1,1,0,x\n",
    )

    results = run_checks(tmp_path, skip_torch=True)
    by_name = {result.name: result for result in results}

    assert by_name["eval_metrics:models"].status == "OK"
    assert by_name["group_metrics:group_types"].status == "OK"
    assert by_name["failure_summary:columns"].status == "OK"
    assert by_name["human_review:columns"].status == "OK"
    assert by_name["human_review_summary:columns"].status == "OK"
    assert by_name["dpo_hard_summary:types"].status == "OK"


def test_doctor_reports_missing_required_file(tmp_path):
    results = run_checks(tmp_path, skip_torch=True)
    by_name = {result.name: result for result in results}
    assert by_name["source:README.md"].status == "FAIL"
    assert by_name["eval_metrics:readable"].status == "FAIL"
