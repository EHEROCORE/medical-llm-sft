from medical_llm_sft.data.prepare import _build_dpo_rows, _fallback_rows
from medical_llm_sft.schemas import validate_dpo, validate_eval, validate_sft


def test_fallback_rows_are_valid():
    train, val, eval_rows = _fallback_rows(seed=1)
    assert train
    assert val
    assert eval_rows
    for row in train + val:
        assert validate_sft(row) == []
    for row in eval_rows:
        assert validate_eval(row) == []


def test_build_dpo_rows_are_valid():
    train, _, _ = _fallback_rows(seed=1)
    dpo_rows = _build_dpo_rows(train, count=3, seed=1)
    assert dpo_rows
    for row in dpo_rows:
        assert validate_dpo(row) == []

