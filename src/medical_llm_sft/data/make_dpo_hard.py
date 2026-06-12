from __future__ import annotations

import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from medical_llm_sft.config import resolve_path
from medical_llm_sft.io import ensure_parent, read_jsonl, write_jsonl
from medical_llm_sft.schemas import validate_rows
from medical_llm_sft.synthetic import SYSTEM_PROMPT_EN, SYSTEM_PROMPT_ZH


CHOICES = tuple("ABCDE")
TARGET_CATEGORIES = {
    "choice_missing_prediction",
    "choice_wrong_answer",
    "multi_choice_boundary_error",
    "metric_underestimate",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build hard-negative DPO data from Evaluation v2 predictions."
    )
    parser.add_argument("--predictions", default="reports/predictions.jsonl")
    parser.add_argument("--output-train", default="data/processed/dpo_hard_train.jsonl")
    parser.add_argument("--output-val", default="data/processed/dpo_hard_val.jsonl")
    parser.add_argument("--summary", default="reports/dpo_hard_negative_summary.csv")
    parser.add_argument("--examples", default="reports/dpo_hard_negative_examples.md")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--max-rows", type=int, default=0, help="0 means no limit.")
    args = parser.parse_args()

    predictions = list(read_jsonl(resolve_path(args.predictions)))
    rows = build_hard_dpo_rows(predictions, seed=args.seed, max_rows=args.max_rows or None)
    train_rows, val_rows = split_rows(rows, val_ratio=args.val_ratio, seed=args.seed)

    _validate_or_raise(train_rows, "train")
    _validate_or_raise(val_rows, "val")
    write_jsonl(resolve_path(args.output_train), train_rows)
    write_jsonl(resolve_path(args.output_val), val_rows)
    write_summary(resolve_path(args.summary), train_rows, val_rows)
    write_examples(resolve_path(args.examples), rows)

    print(
        "Hard-negative DPO data written: "
        f"{len(train_rows)} train / {len(val_rows)} val / {len(rows)} total"
    )


def build_hard_dpo_rows(
    predictions: list[dict[str, Any]],
    seed: int = 42,
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    candidates = [row for row in predictions if _is_choice_candidate(row)]
    rng.shuffle(candidates)

    output: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for row in candidates:
        hard_type = _hard_negative_type(row)
        if hard_type is None:
            continue
        dpo_row = _prediction_to_dpo(row, hard_type, rng)
        key = (
            dpo_row["id"],
            dpo_row["chosen"],
            dpo_row["rejected"],
        )
        if key in seen:
            continue
        seen.add(key)
        output.append(dpo_row)
        if max_rows is not None and len(output) >= max_rows:
            break
    output.sort(key=lambda item: item["id"])
    return output


def split_rows(
    rows: list[dict[str, Any]], val_ratio: float = 0.1, seed: int = 42
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not rows:
        return [], []
    rng = random.Random(seed + 17)
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row["metadata"]["hard_negative_type"]].append(row)
    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for group_rows in grouped.values():
        shuffled = list(group_rows)
        rng.shuffle(shuffled)
        val_count = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) > 1 else 0
        val_rows.extend(shuffled[:val_count])
        train_rows.extend(shuffled[val_count:])
    val_rows = sorted(val_rows, key=lambda item: item["id"])
    train_rows = sorted(train_rows, key=lambda item: item["id"])
    return train_rows, val_rows


def write_summary(path: Path, train_rows: list[dict], val_rows: list[dict]) -> None:
    all_rows = [*train_rows, *val_rows]
    split_by_id = {row["id"]: "train" for row in train_rows}
    split_by_id.update({row["id"]: "val" for row in val_rows})
    counts: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, list[str]] = defaultdict(list)
    for row in all_rows:
        hard_type = row["metadata"]["hard_negative_type"]
        split = split_by_id[row["id"]]
        counts[hard_type]["total"] += 1
        counts[hard_type][split] += 1
        if len(examples[hard_type]) < 5:
            examples[hard_type].append(row["id"])

    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["hard_negative_type", "total", "train", "val", "example_ids"]
        )
        writer.writeheader()
        for hard_type, counter in sorted(counts.items()):
            writer.writerow(
                {
                    "hard_negative_type": hard_type,
                    "total": counter["total"],
                    "train": counter["train"],
                    "val": counter["val"],
                    "example_ids": ";".join(examples[hard_type]),
                }
            )


def write_examples(path: Path, rows: list[dict], per_type: int = 3) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        hard_type = row["metadata"]["hard_negative_type"]
        if len(grouped[hard_type]) < per_type:
            grouped[hard_type].append(row)

    lines = [
        "# DPO Hard Negative Examples",
        "",
        "These examples are generated from Evaluation v2 prediction failures and choice-answer cases.",
        "They are intended for preference-data iteration, not as expert medical labels.",
        "",
    ]
    for hard_type, type_rows in sorted(grouped.items()):
        lines.extend([f"## {hard_type}", ""])
        for row in type_rows:
            metadata = row["metadata"]
            prompt_text = _prompt_user_text(row["prompt"])
            lines.extend(
                [
                    f"### {row['id']}",
                    "",
                    f"- source_prediction_id: `{metadata.get('source_prediction_id')}`",
                    f"- source_model: `{metadata.get('source_model')}`",
                    f"- gold_choice: `{metadata.get('gold_choice')}`",
                    f"- pred_choice: `{metadata.get('pred_choice')}`",
                    f"- failure_category: `{metadata.get('failure_category')}`",
                    "",
                    "**Prompt**",
                    "",
                    _truncate(prompt_text, 900),
                    "",
                    "**Chosen**",
                    "",
                    row["chosen"],
                    "",
                    "**Rejected**",
                    "",
                    row["rejected"],
                    "",
                ]
            )
    ensure_parent(path).write_text("\n".join(lines), encoding="utf-8")


def _is_choice_candidate(row: dict[str, Any]) -> bool:
    return (
        row.get("task_group") == "choice_qa"
        and row.get("gold_choice")
        and row.get("failure_category") in TARGET_CATEGORIES
    )


def _hard_negative_type(row: dict[str, Any]) -> str | None:
    category = row.get("failure_category")
    gold_choice = str(row.get("gold_choice") or "")
    pred_choice = row.get("pred_choice")
    if category == "choice_missing_prediction" or not pred_choice:
        return "missing_choice"
    if category == "multi_choice_boundary_error":
        return "multi_choice_boundary"
    if category == "choice_wrong_answer":
        return "wrong_choice"
    if category == "metric_underestimate":
        return "format_violation" if len(gold_choice) == 1 else "multi_choice_boundary"
    return None


def _prediction_to_dpo(row: dict[str, Any], hard_type: str, rng: random.Random) -> dict[str, Any]:
    gold_choice = str(row["gold_choice"])
    rejected = _build_rejected(row, hard_type, rng)
    chosen = _build_chosen(row)
    return {
        "id": f"dpo_hard_{row['model']}_{row['id']}",
        "source": f"hard_{row.get('source_group') or 'unknown'}",
        "lang": row.get("lang", "zh"),
        "prompt": [
            {
                "role": "system",
                "content": SYSTEM_PROMPT_ZH if row.get("lang") == "zh" else SYSTEM_PROMPT_EN,
            },
            {"role": "user", "content": row["question"]},
        ],
        "chosen": chosen,
        "rejected": rejected,
        "metadata": {
            "source_prediction_id": row["id"],
            "source_model": row["model"],
            "source_group": row.get("source_group"),
            "task_group": row.get("task_group"),
            "failure_category": row.get("failure_category"),
            "hard_negative_type": hard_type,
            "gold_choice": gold_choice,
            "pred_choice": row.get("pred_choice"),
            "choice_accuracy": row.get("choice_accuracy"),
            "token_f1": row.get("scores", {}).get("token_f1", row.get("token_f1")),
            "char_f1": row.get("scores", {}).get("char_f1", row.get("char_f1")),
            "rouge_l": row.get("scores", {}).get("rouge_l", row.get("rouge_l")),
            "generation": "evaluation_v2_hard_negative",
        },
    }


def _build_chosen(row: dict[str, Any]) -> str:
    gold_choice = str(row["gold_choice"])
    gold_answer = str(row.get("gold_answer") or "").strip()
    if gold_answer and gold_choice in gold_answer and _starts_with_answer_prefix(gold_answer):
        return gold_answer
    if row.get("lang") == "zh":
        return f"答案：{gold_choice}\n解析：参考答案给出的正确选项是 {gold_choice}。"
    return f"Answer: {gold_choice}\nExplanation: The reference answer gives option {gold_choice}."


def _build_rejected(row: dict[str, Any], hard_type: str, rng: random.Random) -> str:
    prediction = str(row.get("prediction") or "").strip()
    if hard_type in {"missing_choice", "wrong_choice", "multi_choice_boundary"} and prediction:
        return prediction
    gold_choice = str(row["gold_choice"])
    if hard_type == "missing_choice":
        return _missing_choice_rejected(row)
    if hard_type == "multi_choice_boundary":
        wrong = _boundary_wrong_choice(gold_choice, rng)
        return _answer_with_choice(row, wrong, confident=True)
    if hard_type == "format_violation":
        return _format_violation_rejected(row, gold_choice)
    wrong = _single_wrong_choice(gold_choice, rng)
    return _answer_with_choice(row, wrong, confident=True)


def _missing_choice_rejected(row: dict[str, Any]) -> str:
    if row.get("lang") == "zh":
        return "解析：这个问题需要结合题干综合判断，相关机制较复杂，需要进一步分析后再决定。"
    return "Explanation: This question requires careful interpretation of the prompt, and the final option needs further analysis."


def _format_violation_rejected(row: dict[str, Any], gold_choice: str) -> str:
    if row.get("lang") == "zh":
        return f"我倾向于选择 {gold_choice}，因为题干信息与这个选项最相关。"
    return f"I would lean toward option {gold_choice} because it seems most consistent with the prompt."


def _answer_with_choice(row: dict[str, Any], choice: str, confident: bool) -> str:
    if row.get("lang") == "zh":
        reason = "根据题干信息，这个选项最符合要求。" if confident else "这个选项可能相关。"
        return f"答案：{choice}\n解析：{reason}"
    reason = "Based on the prompt, this option best fits the question." if confident else "This option may be relevant."
    return f"Answer: {choice}\nExplanation: {reason}"


def _single_wrong_choice(gold_choice: str, rng: random.Random) -> str:
    gold = set(gold_choice)
    choices = [choice for choice in CHOICES if choice not in gold]
    return rng.choice(choices or list(CHOICES))


def _boundary_wrong_choice(gold_choice: str, rng: random.Random) -> str:
    gold = sorted(set(gold_choice))
    if len(gold) <= 1:
        return _single_wrong_choice(gold_choice, rng)
    extra = [choice for choice in CHOICES if choice not in gold]
    if extra:
        return "".join(sorted([*gold, rng.choice(extra)]))
    dropped = list(gold)
    dropped.pop(rng.randrange(len(dropped)))
    return "".join(dropped)


def _starts_with_answer_prefix(text: str) -> bool:
    stripped = text.strip().lower()
    return stripped.startswith(("答案", "answer", "correct answer"))


def _prompt_user_text(prompt: list[dict[str, str]] | str) -> str:
    if isinstance(prompt, str):
        return prompt
    for message in prompt:
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "\n..."


def _validate_or_raise(rows: list[dict], split: str) -> None:
    result = validate_rows(rows, "dpo")
    if not result.ok:
        preview = "\n".join(result.errors[:20])
        raise ValueError(f"Invalid {split} hard DPO rows:\n{preview}")


if __name__ == "__main__":
    main()
