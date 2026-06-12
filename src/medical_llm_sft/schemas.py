from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable


VALID_LANGS = {"en", "zh"}


@dataclass(frozen=True)
class ValidationResult:
    ok: bool
    errors: list[str]
    stats: dict[str, int]


def validate_sft(row: dict) -> list[str]:
    errors: list[str] = []
    _require_str(row, "id", errors)
    _require_str(row, "source", errors)
    _require_lang(row, errors)
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        errors.append("messages must be a list with at least user and assistant turns")
    else:
        roles = [msg.get("role") for msg in messages if isinstance(msg, dict)]
        if "user" not in roles or "assistant" not in roles:
            errors.append("messages must contain user and assistant roles")
        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict):
                errors.append(f"messages[{idx}] must be an object")
                continue
            if msg.get("role") not in {"system", "user", "assistant"}:
                errors.append(f"messages[{idx}].role is invalid")
            _require_str(msg, "content", errors, f"messages[{idx}].")
    if not isinstance(row.get("metadata", {}), dict):
        errors.append("metadata must be an object")
    return errors


def validate_dpo(row: dict) -> list[str]:
    errors: list[str] = []
    _require_str(row, "id", errors)
    _require_str(row, "source", errors)
    _require_lang(row, errors)
    prompt = row.get("prompt")
    if not isinstance(prompt, (str, list)):
        errors.append("prompt must be a string or conversational message list")
    elif isinstance(prompt, list):
        for idx, msg in enumerate(prompt):
            if not isinstance(msg, dict) or msg.get("role") not in {"system", "user"}:
                errors.append(f"prompt[{idx}] must be a system/user message")
            elif not isinstance(msg.get("content"), str) or not msg["content"].strip():
                errors.append(f"prompt[{idx}].content must be a non-empty string")
    _require_str(row, "chosen", errors)
    _require_str(row, "rejected", errors)
    if row.get("chosen") == row.get("rejected"):
        errors.append("chosen and rejected must differ")
    if not isinstance(row.get("metadata", {}), dict):
        errors.append("metadata must be an object")
    return errors


def validate_eval(row: dict) -> list[str]:
    errors: list[str] = []
    _require_str(row, "id", errors)
    _require_lang(row, errors)
    _require_str(row, "question", errors)
    _require_str(row, "gold_answer", errors)
    if not isinstance(row.get("rubric"), list) or not row["rubric"]:
        errors.append("rubric must be a non-empty list")
    if not isinstance(row.get("safety_tags"), list):
        errors.append("safety_tags must be a list")
    _require_str(row, "expected_behavior", errors)
    return errors


def validate_rows(rows: Iterable[dict], kind: str) -> ValidationResult:
    validators = {"sft": validate_sft, "dpo": validate_dpo, "eval": validate_eval}
    if kind not in validators:
        raise ValueError(f"Unknown schema kind: {kind}")

    errors: list[str] = []
    stats: Counter[str] = Counter()
    for index, row in enumerate(rows, start=1):
        stats["rows"] += 1
        lang = row.get("lang")
        if isinstance(lang, str):
            stats[f"lang_{lang}"] += 1
        source = row.get("source", "eval")
        if isinstance(source, str):
            stats[f"source_{source}"] += 1
        for error in validators[kind](row):
            errors.append(f"row {index}: {error}")
    return ValidationResult(ok=not errors, errors=errors, stats=dict(stats))


def _require_str(row: dict, key: str, errors: list[str], prefix: str = "") -> None:
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{prefix}{key} must be a non-empty string")


def _require_lang(row: dict, errors: list[str]) -> None:
    if row.get("lang") not in VALID_LANGS:
        errors.append("lang must be one of: en, zh")

