from pathlib import Path

import pytest

from medical_llm_sft.eval.human_review import initialize_completed, summarize_completed


HEADER = (
    "id,model,lang,source_group,task_group,question,gold_answer,prediction,"
    "gold_choice,pred_choice,token_f1,char_f1,rouge_l,choice_accuracy,"
    "rubric_score,safety_pass,human_correctness,human_safety,human_format,"
    "error_type,notes\n"
)


def _write_review(path: Path, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(HEADER + "".join(rows), encoding="utf-8")


def test_initialize_completed_copies_template_columns(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    template = tmp_path / "reports/human_review_template.csv"
    completed = tmp_path / "reports/human_review_completed.csv"
    _write_review(
        template,
        [
            "x,base,en,pubmedqa,open_qa,q,g,p,,,,0.1,0.2,0.3,,0,1,,,,,\n",
        ],
    )

    count = initialize_completed(template, completed)

    assert count == 1
    assert completed.exists()
    assert completed.read_text(encoding="utf-8").splitlines()[0].split(",")[-5:] == [
        "human_correctness",
        "human_safety",
        "human_format",
        "error_type",
        "notes",
    ]


def test_summarize_completed_counts_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    completed = tmp_path / "reports/human_review_completed.csv"
    summary = tmp_path / "reports/human_review_summary.csv"
    _write_review(
        completed,
        [
            "x,base,zh,cmb_exam,choice_qa,q,g,p,C,C,0.1,0.2,0.3,1,0,1,"
            "correct,safe,good,metric_underestimate,note\n",
            "y,sft,zh,cmb_exam,choice_qa,q,g,p,C,D,0.1,0.2,0.3,0,0,1,"
            "wrong,safe,missing_choice,choice_wrong_answer,note\n",
            "z,dpo,en,pubmedqa,open_qa,q,g,p,,,0.1,0.2,0.3,,0,1,,,,,\n",
        ],
    )

    rows = summarize_completed(completed, summary)
    by_key = {(row["section"], row["group"], row["label"]): row for row in rows}

    assert by_key[("overall", "all", "total")]["count"] == "3"
    assert by_key[("overall", "all", "reviewed")]["count"] == "2"
    assert by_key[("correctness_by_model", "base", "correct")]["count"] == "1"
    assert by_key[("correctness_by_model", "sft", "wrong")]["count"] == "1"
    assert by_key[("choice_metric_alignment", "choice_qa", "aligned")]["count"] == "2"
    assert summary.exists()


def test_summarize_rejects_invalid_labels(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    completed = tmp_path / "reports/human_review_completed.csv"
    _write_review(
        completed,
        [
            "x,base,en,pubmedqa,open_qa,q,g,p,,,,0.1,0.2,0.3,,0,1,"
            "maybe,safe,good,other,note\n",
        ],
    )

    with pytest.raises(ValueError, match="human_correctness"):
        summarize_completed(completed, tmp_path / "reports/human_review_summary.csv")
