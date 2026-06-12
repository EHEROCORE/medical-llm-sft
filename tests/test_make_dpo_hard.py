import csv

from medical_llm_sft.data.make_dpo_hard import (
    build_hard_dpo_rows,
    split_rows,
    write_summary,
)
from medical_llm_sft.schemas import validate_rows


def _prediction(row_id, category, pred_choice=None, prediction="答案：B", gold_choice="A"):
    return {
        "model": "base",
        "id": row_id,
        "lang": "zh",
        "question": "题干\n\n选项：\nA. 甲\nB. 乙\nC. 丙\nD. 丁\nE. 戊",
        "gold_answer": f"答案：{gold_choice}",
        "prediction": prediction,
        "source_group": "cmb_exam",
        "task_group": "choice_qa",
        "failure_category": category,
        "gold_choice": gold_choice,
        "pred_choice": pred_choice,
        "choice_accuracy": 1.0 if pred_choice == gold_choice else 0.0,
        "scores": {"token_f1": 0.1, "char_f1": 0.2, "rouge_l": 0.3},
    }


def test_build_hard_dpo_rows_from_choice_failures():
    rows = build_hard_dpo_rows(
        [
            _prediction("missing", "choice_missing_prediction", None, "需要综合分析。"),
            _prediction("wrong", "choice_wrong_answer", "B", "答案：B"),
            _prediction("multi", "multi_choice_boundary_error", "ABCDE", "答案：ABCDE", "ABDE"),
            _prediction("metric", "metric_underestimate", "A", "答案：A"),
            {**_prediction("open", "low_overlap_open_qa"), "task_group": "open_qa"},
        ],
        seed=7,
    )

    assert len(rows) == 4
    hard_types = {row["metadata"]["hard_negative_type"] for row in rows}
    assert hard_types == {
        "missing_choice",
        "wrong_choice",
        "multi_choice_boundary",
        "format_violation",
    }
    assert validate_rows(rows, "dpo").ok
    metric = next(row for row in rows if row["metadata"]["source_prediction_id"] == "metric")
    assert metric["chosen"].startswith("答案：A")
    assert "答案：" not in metric["rejected"]


def test_split_and_summary(tmp_path):
    rows = build_hard_dpo_rows(
        [
            _prediction("a", "choice_wrong_answer", "B", "答案：B"),
            _prediction("b", "choice_wrong_answer", "C", "答案：C"),
            _prediction("c", "choice_missing_prediction", None, "没有明确选项"),
        ],
        seed=11,
    )

    train, val = split_rows(rows, val_ratio=0.34, seed=11)
    assert len(train) == 2
    assert len(val) == 1

    summary = tmp_path / "summary.csv"
    write_summary(summary, train, val)
    summary_rows = list(csv.DictReader(summary.open(encoding="utf-8", newline="")))
    assert {row["hard_negative_type"] for row in summary_rows} == {
        "missing_choice",
        "wrong_choice",
    }
    assert sum(int(row["total"]) for row in summary_rows) == 3
