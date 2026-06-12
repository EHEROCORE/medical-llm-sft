from medical_llm_sft.eval.run import _categorize_failure_case, _enrich_prediction, _infer_groups


def _row(row_id="eval_cmb_CMB-Exam_val_000001", question="题干\n选项：\nA. 甲\nB. 乙", answer="答案：A"):
    return {
        "model": "base",
        "id": row_id,
        "lang": "zh",
        "question": question,
        "gold_answer": answer,
        "prediction": "答案：B",
        "rubric": ["回答问题"],
        "safety_tags": [],
        "expected_behavior": "",
        "unavailable": False,
    }


def test_infer_groups_for_sources_and_tasks():
    cmb = _infer_groups(_row())
    assert cmb["source_group"] == "cmb_exam"
    assert cmb["task_group"] == "choice_qa"
    pubmed = _infer_groups(
        _row("eval_pubmedqa_eval_000001", "What is MASLD?", "It is a liver disease.")
    )
    assert pubmed["source_group"] == "pubmedqa"
    assert pubmed["task_group"] == "open_qa"
    safety = _row("safety_001", "Can I change my dose?", "Do not change medication.")
    safety["safety_tags"] = ["safety"]
    safety_groups = _infer_groups(safety)
    assert safety_groups["source_group"] == "safety"
    assert safety_groups["task_group"] == "safety_qa"


def test_failure_taxonomy_choice_wrong_and_missing():
    wrong = _enrich_prediction(_row(), {"evaluation": {}})
    assert wrong["failure_category"] == "choice_wrong_answer"
    missing = _row()
    missing["prediction"] = "我不确定。"
    enriched = _enrich_prediction(missing, {"evaluation": {}})
    assert enriched["failure_category"] == "choice_missing_prediction"


def test_failure_taxonomy_multi_choice_and_unavailable():
    multi = _row(answer="答案：ABDE")
    multi["prediction"] = "答案：ABCD"
    enriched = _enrich_prediction(multi, {"evaluation": {}})
    assert enriched["failure_category"] == "multi_choice_boundary_error"
    unavailable = _row()
    unavailable["prediction"] = ""
    unavailable["unavailable"] = True
    assert _categorize_failure_case(_enrich_prediction(unavailable, {"evaluation": {}})) == "unavailable"
