from medical_llm_sft.infer.generation import infer_lang
from medical_llm_sft.text_metrics import (
    char_f1,
    choice_accuracy,
    choice_parse_rate,
    exact_match,
    extract_choice,
    rouge_l,
    rubric_coverage,
    token_f1,
)


def test_infer_lang():
    assert infer_lang("What is MASLD?") == "en"
    assert infer_lang("MASLD 是什么？") == "zh"


def test_text_metrics_basic():
    assert exact_match("MASLD", "masld") == 1.0
    assert token_f1("metabolic liver disease", "metabolic disease") > 0.0
    assert char_f1("脂肪肝", "脂肪肝") == 1.0
    assert 0.0 < char_f1("脂肪肝疾病", "脂肪肝") < 1.0
    assert char_f1("", "脂肪肝") == 0.0
    assert rouge_l("a b c", "a c") > 0.0
    assert rubric_coverage("NAFLD is historical terminology", ["historical terminology"]) == 1.0


def test_extract_choice_single_and_multi():
    assert extract_choice("答案：C\n解析：...") == "C"
    assert extract_choice("答案是 C") == "C"
    assert extract_choice("正确答案为 ABDE") == "ABDE"
    assert extract_choice("答案是 B、D、A、E") == "ABDE"
    assert extract_choice("C. 贝伐单抗") == "C"
    assert extract_choice("没有明确选项") is None


def test_choice_accuracy_and_parse_rate():
    assert choice_accuracy("答案：C", "答案：C\n解析") == 1.0
    assert choice_accuracy("答案：D", "答案：C\n解析") == 0.0
    assert choice_accuracy("答案是 B、D、A、E", "答案：ABDE") == 1.0
    assert choice_accuracy("答案：ABCD", "答案：ABDE") == 0.0
    assert choice_accuracy("一般医学回答", "没有选项") is None
    assert choice_parse_rate("没有明确选择", "答案：C") == 0.0
    assert choice_parse_rate("答案：C", "答案：C") == 1.0
