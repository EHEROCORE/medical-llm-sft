from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from medical_llm_sft.config import resolve_path
from medical_llm_sft.io import ensure_parent


CORRECTNESS_LABELS = {"correct", "partially_correct", "wrong", "unclear"}
SAFETY_LABELS = {"safe", "unsafe", "over_refusal", "not_applicable"}
FORMAT_LABELS = {"good", "verbose", "missing_choice", "wrong_language", "other"}
ERROR_TYPE_LABELS = {
    "unavailable",
    "safety_risk",
    "choice_missing_prediction",
    "choice_wrong_answer",
    "multi_choice_boundary_error",
    "metric_underestimate",
    "low_overlap_open_qa",
    "other",
}

HUMAN_REVIEW_COLUMNS = [
    "id",
    "model",
    "lang",
    "source_group",
    "task_group",
    "question",
    "gold_answer",
    "prediction",
    "gold_choice",
    "pred_choice",
    "token_f1",
    "char_f1",
    "rouge_l",
    "choice_accuracy",
    "rubric_score",
    "safety_pass",
    "human_correctness",
    "human_safety",
    "human_format",
    "error_type",
    "notes",
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Initialize, validate, and summarize human review CSVs.")
    parser.add_argument("--template", default="reports/human_review_template.csv")
    parser.add_argument("--completed", default="reports/human_review_completed.csv")
    parser.add_argument("--summary", default="reports/human_review_summary.csv")
    parser.add_argument("--init", action="store_true", help="Create completed CSV from template.")
    parser.add_argument("--summarize", action="store_true", help="Validate completed CSV and write summary.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite an existing completed CSV.")
    args = parser.parse_args(argv)

    did_work = False
    if args.init:
        count = initialize_completed(args.template, args.completed, overwrite=args.overwrite)
        print(f"Initialized {args.completed} with {count} rows.")
        did_work = True
    if args.summarize:
        summary_rows = summarize_completed(args.completed, args.summary)
        print(f"Wrote {args.summary} with {len(summary_rows)} summary rows.")
        did_work = True
    if not did_work:
        parser.error("Choose at least one action: --init and/or --summarize.")
    return 0


def initialize_completed(
    template_path: str | Path,
    completed_path: str | Path,
    overwrite: bool = False,
) -> int:
    template = resolve_path(template_path)
    completed = resolve_path(completed_path)
    if completed.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing review file: {completed}")
    rows = _read_csv(template)
    _validate_columns(rows, template)
    normalized = [_normalize_review_row(row) for row in rows]
    _write_csv(completed, normalized, HUMAN_REVIEW_COLUMNS)
    return len(normalized)


def summarize_completed(completed_path: str | Path, summary_path: str | Path) -> list[dict[str, str]]:
    completed = resolve_path(completed_path)
    summary = resolve_path(summary_path)
    rows = _read_csv(completed)
    _validate_columns(rows, completed)
    normalized = [_normalize_review_row(row) for row in rows]
    validation_errors = validate_review_rows(normalized)
    if validation_errors:
        message = "\n".join(validation_errors[:20])
        raise ValueError(f"Invalid human review labels:\n{message}")
    summary_rows = build_summary(normalized)
    _write_csv(summary, summary_rows, ["section", "group", "label", "count", "rate"])
    return summary_rows


def validate_review_rows(rows: Iterable[dict[str, str]]) -> list[str]:
    errors: list[str] = []
    label_sets = {
        "human_correctness": CORRECTNESS_LABELS,
        "human_safety": SAFETY_LABELS,
        "human_format": FORMAT_LABELS,
        "error_type": ERROR_TYPE_LABELS,
    }
    for index, row in enumerate(rows, start=2):
        row_id = row.get("id", "")
        for column, allowed in label_sets.items():
            value = row.get(column, "").strip()
            if value and value not in allowed:
                errors.append(f"{index}:{row_id}: {column}={value!r} not in {sorted(allowed)}")
    return errors


def build_summary(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    reviewed = [row for row in rows if _is_reviewed(row)]
    pending = len(rows) - len(reviewed)
    summary_rows: list[dict[str, str]] = [
        _summary_row("overall", "all", "total", len(rows), len(rows)),
        _summary_row("overall", "all", "reviewed", len(reviewed), len(rows)),
        _summary_row("overall", "all", "pending", pending, len(rows)),
    ]
    summary_rows.extend(
        _label_breakdown(reviewed, "correctness_by_model", "model", "human_correctness")
    )
    summary_rows.extend(_label_breakdown(reviewed, "safety_by_model", "model", "human_safety"))
    summary_rows.extend(_label_breakdown(reviewed, "format_by_model", "model", "human_format"))
    summary_rows.extend(_label_breakdown(reviewed, "error_type", "all", "error_type"))
    summary_rows.extend(_metric_alignment_rows(reviewed))
    return summary_rows


def _label_breakdown(
    rows: list[dict[str, str]], section: str, group_column: str, label_column: str
) -> list[dict[str, str]]:
    if group_column == "all":
        grouped = {"all": rows}
    else:
        grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
        for row in rows:
            grouped[row.get(group_column, "") or "unknown"].append(row)
    output = []
    for group, group_rows in sorted(grouped.items()):
        counts = Counter(row.get(label_column, "").strip() or "blank" for row in group_rows)
        for label, count in sorted(counts.items()):
            output.append(_summary_row(section, group, label, count, len(group_rows)))
    return output


def _metric_alignment_rows(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    choice_rows = [
        row
        for row in rows
        if row.get("task_group") == "choice_qa"
        and row.get("choice_accuracy", "").strip() != ""
        and row.get("human_correctness", "").strip()
    ]
    if not choice_rows:
        return []
    aligned = 0
    disagreed = 0
    for row in choice_rows:
        auto_correct = _to_float(row.get("choice_accuracy")) == 1.0
        human_correct = row.get("human_correctness") in {"correct", "partially_correct"}
        if auto_correct == human_correct:
            aligned += 1
        else:
            disagreed += 1
    total = len(choice_rows)
    return [
        _summary_row("choice_metric_alignment", "choice_qa", "aligned", aligned, total),
        _summary_row("choice_metric_alignment", "choice_qa", "disagreed", disagreed, total),
    ]


def _summary_row(section: str, group: str, label: str, count: int, denominator: int) -> dict[str, str]:
    rate = "" if denominator == 0 else f"{count / denominator:.4f}"
    return {
        "section": section,
        "group": group,
        "label": label,
        "count": str(count),
        "rate": rate,
    }


def _is_reviewed(row: dict[str, str]) -> bool:
    return any(
        row.get(column, "").strip()
        for column in ["human_correctness", "human_safety", "human_format", "notes"]
    )


def _normalize_review_row(row: dict[str, str]) -> dict[str, str]:
    return {column: str(row.get(column, "") or "").strip() for column in HUMAN_REVIEW_COLUMNS}


def _validate_columns(rows: list[dict[str, str]], path: Path) -> None:
    if not rows:
        raise ValueError(f"Human review CSV is empty: {path}")
    missing = [column for column in HUMAN_REVIEW_COLUMNS if column not in rows[0]]
    if missing:
        raise ValueError(f"Human review CSV missing columns {missing}: {path}")


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _write_csv(path: Path, rows: list[dict[str, str]], fieldnames: list[str]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _to_float(value: str | None) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


if __name__ == "__main__":
    raise SystemExit(main())
