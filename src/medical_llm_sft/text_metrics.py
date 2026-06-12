from __future__ import annotations

import re
from collections import Counter
from typing import Optional


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def char_f1(prediction: str, reference: str) -> float:
    pred_chars = _normalize_chars(prediction)
    ref_chars = _normalize_chars(reference)
    if not pred_chars or not ref_chars:
        return 0.0
    common = Counter(pred_chars) & Counter(ref_chars)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_chars)
    recall = overlap / len(ref_chars)
    return 2 * precision * recall / (precision + recall)


def rouge_l(prediction: str, reference: str) -> float:
    pred_tokens = normalize_text(prediction).split()
    ref_tokens = normalize_text(reference).split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    length = _lcs_len(pred_tokens, ref_tokens)
    precision = length / len(pred_tokens)
    recall = length / len(ref_tokens)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize_text(prediction) == normalize_text(reference))


def extract_choice(text: str) -> Optional[str]:
    if not text:
        return None
    normalized = text.strip()
    prefix_patterns = [
        r"(?:正确答案|参考答案|标准答案|答案|选择|选项)\s*(?:是|为|应该是|：|:)?\s*([A-E](?:\s*[,，、/和及]?\s*[A-E]){0,4})",
        r"(?:所以|因此|故)\s*(?:正确答案|答案|选择)\s*(?:是|为|：|:)?\s*([A-E](?:\s*[,，、/和及]?\s*[A-E]){0,4})",
    ]
    for pattern in prefix_patterns:
        match = re.search(pattern, normalized, flags=re.IGNORECASE)
        if match:
            return _normalize_choice(match.group(1))

    first_line = normalized.splitlines()[0] if normalized.splitlines() else normalized
    short_match = re.match(r"^\s*([A-E])\s*[\.\)\uff0e、:：]\s*\S+", first_line, flags=re.IGNORECASE)
    if short_match:
        return _normalize_choice(short_match.group(1))

    compact = re.sub(r"\s+", "", first_line.upper())
    if re.fullmatch(r"[A-E]{1,5}", compact):
        return _normalize_choice(compact)
    return None


def choice_accuracy(prediction: str, reference: str) -> Optional[float]:
    gold_choice = extract_choice(reference)
    if gold_choice is None:
        return None
    pred_choice = extract_choice(prediction)
    return float(pred_choice == gold_choice)


def choice_parse_rate(prediction: str, reference: str) -> Optional[float]:
    gold_choice = extract_choice(reference)
    if gold_choice is None:
        return None
    return float(extract_choice(prediction) is not None)


def rubric_coverage(prediction: str, rubric_items: list[str]) -> float:
    if not rubric_items:
        return 0.0
    lowered = prediction.lower()
    hits = 0
    for item in rubric_items:
        item_lower = item.lower()
        key_terms = [token for token in re.split(r"\W+", item_lower) if len(token) >= 4]
        if item_lower in lowered or any(term in lowered for term in key_terms[:4]):
            hits += 1
    return hits / len(rubric_items)


def _lcs_len(a: list[str], b: list[str]) -> int:
    previous = [0] * (len(b) + 1)
    for token_a in a:
        current = [0]
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                current.append(previous[j - 1] + 1)
            else:
                current.append(max(previous[j], current[-1]))
        previous = current
    return previous[-1]


def _normalize_chars(text: str) -> list[str]:
    compact = re.sub(r"\s+", "", text.strip().lower())
    return list(compact)


def _normalize_choice(text: str) -> Optional[str]:
    letters = re.findall(r"[A-E]", text.upper())
    if not letters:
        return None
    return "".join(sorted(set(letters)))
