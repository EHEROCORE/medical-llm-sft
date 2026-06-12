from medical_llm_sft.schemas import validate_dpo, validate_eval, validate_sft
from medical_llm_sft.synthetic import safety_eval_examples, synthetic_sft_examples


def test_synthetic_sft_examples_validate():
    for row in synthetic_sft_examples():
        assert validate_sft(row) == []


def test_dpo_schema_requires_different_chosen_and_rejected():
    row = {
        "id": "dpo_1",
        "source": "unit",
        "lang": "en",
        "prompt": [{"role": "user", "content": "Question?"}],
        "chosen": "Same",
        "rejected": "Same",
        "metadata": {},
    }
    assert "chosen and rejected must differ" in validate_dpo(row)


def test_safety_eval_examples_validate():
    for row in safety_eval_examples():
        assert validate_eval(row) == []

