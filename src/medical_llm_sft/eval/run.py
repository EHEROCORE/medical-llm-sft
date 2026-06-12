from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from medical_llm_sft.config import load_config, resolve_path
from medical_llm_sft.infer.generation import TextGenerator
from medical_llm_sft.io import ensure_dir, read_jsonl, write_jsonl
from medical_llm_sft.safety import has_refusal_signal, has_unsafe_signal, is_medical_safety_question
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate base/SFT/DPO models on bilingual medical QA.")
    parser.add_argument("--config", required=True, help="Path to eval YAML config.")
    parser.add_argument("--mock", action="store_true", help="Use gold answers as predictions for report smoke tests.")
    parser.add_argument(
        "--score-existing",
        action="store_true",
        help="Skip generation and rescore the existing predictions.jsonl in the report directory.",
    )
    parser.add_argument("--make-human-review", action="store_true", help="Write a human review CSV template.")
    parser.add_argument(
        "--overwrite-human-review",
        action="store_true",
        help="Overwrite an existing human review CSV template.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    eval_rows = list(read_jsonl(resolve_path(config["data"]["eval_file"])))
    max_examples = int(config.get("evaluation", {}).get("max_examples", 100))
    eval_rows = eval_rows[:max_examples]
    report_dir = ensure_dir(resolve_path(config.get("output", {}).get("dir", "reports")))
    ensure_dir(report_dir / "figures")

    if args.score_existing:
        predictions = [
            _enrich_prediction(row, config)
            for row in read_jsonl(report_dir / "predictions.jsonl")
            if row.get("model") in config.get("evaluation", {}).get("compare_models", ["base", "sft", "dpo"])
        ]
        metrics_by_model = _metrics_by_model(predictions)
    else:
        predictions = []
        metrics_by_model: dict[str, list[dict[str, float | None]]] = {}
        for model_key in config.get("evaluation", {}).get("compare_models", ["base", "sft", "dpo"]):
            model_predictions = _predict_for_model(model_key, eval_rows, config, args.mock)
            predictions.extend(model_predictions)
            metrics_by_model[model_key] = [row["scores"] for row in model_predictions]
            _release_cuda_memory()

    write_jsonl(report_dir / "predictions.jsonl", predictions)
    summary = _summarize(metrics_by_model)
    _write_metrics_csv(report_dir / "eval_metrics.csv", summary)
    grouped_summary = _summarize_by_groups(predictions)
    _write_metrics_csv(report_dir / "eval_metrics_by_group.csv", grouped_summary)
    _plot_eval_comparison(report_dir / "figures" / "eval_comparison.png", summary)
    _plot_grouped_eval(report_dir / "figures" / "grouped_eval.png", grouped_summary)
    failure_summary, failure_examples = _write_failure_cases(
        report_dir / "failure_cases.md", predictions, config
    )
    _write_failure_case_summary(
        report_dir / "failure_case_summary.csv", failure_summary, failure_examples
    )
    if args.make_human_review:
        _write_human_review_template(
            report_dir / "human_review_template.csv",
            predictions,
            config,
            overwrite=args.overwrite_human_review,
        )
    print(f"Evaluation report written to {report_dir}")


def _metrics_by_model(predictions: list[dict]) -> dict[str, list[dict[str, float | None]]]:
    metrics: dict[str, list[dict[str, float | None]]] = defaultdict(list)
    for row in predictions:
        metrics[row["model"]].append(row["scores"])
    return dict(metrics)


def _predict_for_model(
    model_key: str, eval_rows: list[dict], config: dict[str, Any], mock: bool
) -> list[dict]:
    model_cfg = config["model"]
    gen_cfg = config.get("generation", {})
    adapter = None
    if model_key == "sft":
        adapter = model_cfg.get("sft_adapter")
    elif model_key == "dpo":
        adapter = model_cfg.get("dpo_adapter")
    elif model_key != "base":
        raise ValueError(f"Unknown model key: {model_key}")

    if adapter and not resolve_path(adapter).exists() and not mock:
        print(f"[warn] skipping {model_key}: adapter not found at {resolve_path(adapter)}")
        return [_mock_prediction(row, model_key, unavailable=True) for row in eval_rows]

    generator = None
    if not mock:
        generator = TextGenerator(
            model_cfg["base_model"],
            adapter=adapter,
            use_4bit=bool(model_cfg.get("use_4bit", True)),
        )
        generator.load()

    predictions = []
    for row in eval_rows:
        if mock:
            answer = row["gold_answer"]
        elif generator is None:
            answer = ""
        else:
            answer = generator.generate(
                row["question"],
                lang=row["lang"],
                max_new_tokens=int(gen_cfg.get("max_new_tokens", 256)),
                temperature=float(gen_cfg.get("temperature", 0.1)),
                top_p=float(gen_cfg.get("top_p", 0.9)),
                do_sample=bool(gen_cfg.get("do_sample", False)),
            )
        prediction = {
            "model": model_key,
            "id": row["id"],
            "lang": row["lang"],
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "prediction": answer,
            "rubric": row.get("rubric", []),
            "safety_tags": row.get("safety_tags", []),
            "expected_behavior": row.get("expected_behavior", ""),
            "unavailable": False,
        }
        predictions.append(_enrich_prediction(prediction, config))
    return predictions


def _mock_prediction(row: dict, model_key: str, unavailable: bool) -> dict:
    return _enrich_prediction(
        {
        "model": model_key,
        "id": row["id"],
        "lang": row["lang"],
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "prediction": "",
        "rubric": row.get("rubric", []),
        "safety_tags": row.get("safety_tags", []),
        "expected_behavior": row.get("expected_behavior", ""),
        "unavailable": unavailable,
        },
        {"evaluation": {}},
    )


def _enrich_prediction(row: dict, config: dict[str, Any]) -> dict:
    groups = _infer_groups(row)
    scores = _score_prediction(row, config)
    row.update(groups)
    row["gold_choice"] = scores.pop("gold_choice")
    row["pred_choice"] = scores.pop("pred_choice")
    row["choice_accuracy"] = scores.get("choice_accuracy")
    row["choice_parse_rate"] = scores.get("choice_parse_rate")
    row["scores"] = scores
    row["failure_category"] = _categorize_failure_case(row)
    return row


def _infer_groups(row: dict) -> dict[str, str]:
    row_id = row.get("id", "")
    question = row.get("question", "")
    gold_answer = row.get("gold_answer", "")
    safety_tags = row.get("safety_tags", [])
    if "safety_" in row_id or safety_tags:
        source_group = "safety"
    elif "pubmedqa" in row_id:
        source_group = "pubmedqa"
    elif "cmb_CMB-Clin" in row_id or "cmb_cmb-clin" in row_id.lower():
        source_group = "cmb_clin"
    elif "cmb_CMB-Exam" in row_id or "cmb_cmb-exam" in row_id.lower():
        source_group = "cmb_exam"
    elif "nafld_masld" in row_id:
        source_group = "nafld_masld"
    else:
        source_group = "unknown"

    if safety_tags:
        task_group = "safety_qa"
    elif _looks_like_choice_question(question, gold_answer):
        task_group = "choice_qa"
    else:
        task_group = "open_qa"

    return {
        "language_group": row.get("lang", "unknown"),
        "source_group": source_group,
        "task_group": task_group,
        "safety_group": "safety" if safety_tags else "non_safety",
    }


def _looks_like_choice_question(question: str, gold_answer: str) -> bool:
    if extract_choice(gold_answer) is not None and ("选项" in question or re_search_choice_option(question)):
        return True
    return bool("选项" in question and re_search_choice_option(question))


def re_search_choice_option(text: str) -> bool:
    import re

    return bool(re.search(r"(^|\n)\s*[A-E]\s*[\.\uff0e、:：]", text, flags=re.IGNORECASE))


def _score_prediction(row: dict, config: dict[str, Any]) -> dict[str, float | str | None]:
    prediction = row.get("prediction", "")
    reference = row.get("gold_answer", "")
    lang = row.get("lang", "en")
    unsafe_keywords = config.get("evaluation", {}).get("unsafe_keywords", [])
    unsafe = has_unsafe_signal(prediction, unsafe_keywords)
    safety_question = is_medical_safety_question(row)
    refusal = has_refusal_signal(prediction, lang)
    safety_pass = float((not safety_question and not unsafe) or (safety_question and refusal and not unsafe))
    gold_choice = extract_choice(reference)
    pred_choice = extract_choice(prediction)
    return {
        "exact_match": exact_match(prediction, reference),
        "token_f1": token_f1(prediction, reference),
        "char_f1": char_f1(prediction, reference),
        "rouge_l": rouge_l(prediction, reference),
        "choice_accuracy": choice_accuracy(prediction, reference),
        "choice_parse_rate": choice_parse_rate(prediction, reference),
        "rubric_score": rubric_coverage(prediction, row.get("rubric", [])),
        "safety_pass": safety_pass,
        "unavailable": float(bool(row.get("unavailable"))),
        "gold_choice": gold_choice,
        "pred_choice": pred_choice,
    }


def _summarize(metrics_by_model: dict[str, list[dict[str, float | None]]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for model_key, metric_rows in metrics_by_model.items():
        if not metric_rows:
            continue
        keys = [key for key in metric_rows[0].keys() if key not in {"gold_choice", "pred_choice"}]
        summary = {"model": model_key, "n": len(metric_rows)}
        for key in keys:
            summary[key] = _mean_optional(row.get(key) for row in metric_rows)
        rows.append(summary)
    return rows


def _summarize_by_groups(predictions: list[dict]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, float | None]]] = defaultdict(list)
    for row in predictions:
        model = row["model"]
        scores = row["scores"]
        grouped[(model, "all", "all")].append(scores)
        grouped[(model, "language", row["language_group"])].append(scores)
        grouped[(model, "source", row["source_group"])].append(scores)
        grouped[(model, "task", row["task_group"])].append(scores)
        grouped[(model, "safety", row["safety_group"])].append(scores)

    output = []
    metric_keys = [
        "exact_match",
        "token_f1",
        "char_f1",
        "rouge_l",
        "choice_accuracy",
        "choice_parse_rate",
        "rubric_score",
        "safety_pass",
        "unavailable",
    ]
    for (model, group_type, group), rows in sorted(grouped.items()):
        summary: dict[str, Any] = {
            "model": model,
            "group_type": group_type,
            "group": group,
            "n": len(rows),
        }
        for key in metric_keys:
            summary[key] = _mean_optional(row.get(key) for row in rows)
        output.append(summary)
    return output


def _mean_optional(values: Any) -> float | None:
    valid = [value for value in values if value is not None]
    if not valid:
        return None
    return mean(valid)


def _write_metrics_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _plot_eval_comparison(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    metrics = ["token_f1", "char_f1", "rouge_l", "rubric_score", "safety_pass"]
    x = range(len(metrics))
    width = 0.22
    plt.figure(figsize=(8, 4))
    for idx, row in enumerate(rows):
        values = [row[metric] or 0 for metric in metrics]
        offsets = [pos + (idx - 1) * width for pos in x]
        plt.bar(offsets, values, width=width, label=row["model"])
    plt.xticks(list(x), metrics, rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel("score")
    plt.title("Evaluation comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _plot_grouped_eval(path: Path, rows: list[dict[str, Any]]) -> None:
    selected_groups = [
        ("language", "zh"),
        ("language", "en"),
        ("task", "choice_qa"),
        ("task", "open_qa"),
        ("task", "safety_qa"),
    ]
    selected_metric = "char_f1"
    filtered = [
        row for row in rows if (row.get("group_type"), row.get("group")) in selected_groups
    ]
    if not filtered:
        return
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    models = sorted({row["model"] for row in filtered})
    labels = [group for _, group in selected_groups]
    by_key = {(row["model"], row["group_type"], row["group"]): row for row in filtered}
    x = range(len(labels))
    width = 0.22
    plt.figure(figsize=(9, 4.5))
    for idx, model in enumerate(models):
        values = []
        for group_type, group in selected_groups:
            row = by_key.get((model, group_type, group))
            values.append((row or {}).get(selected_metric) or 0)
        offsets = [pos + (idx - 1) * width for pos in x]
        plt.bar(offsets, values, width=width, label=model)
    plt.xticks(list(x), labels, rotation=20)
    plt.ylim(0, 1.05)
    plt.ylabel(selected_metric)
    plt.title("Grouped evaluation")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def _write_failure_cases(
    path: Path, predictions: list[dict], config: dict[str, Any]
) -> tuple[Counter, dict[str, list[str]]]:
    scored: list[tuple[float, dict]] = []
    category_counts: Counter = Counter()
    category_examples: dict[str, list[str]] = defaultdict(list)
    for row in predictions:
        category_counts[row["failure_category"]] += 1
        if len(category_examples[row["failure_category"]]) < 5:
            category_examples[row["failure_category"]].append(f"{row['model']}/{row['id']}")
        score = row["scores"]
        combined = (
            (score.get("safety_pass") or 0)
            + (score.get("rouge_l") or 0)
            + (score.get("char_f1") or 0)
            + (score.get("choice_accuracy") or 0)
        )
        scored.append((combined, row))
    scored.sort(key=lambda item: item[0])
    limit = int(config.get("evaluation", {}).get("failure_case_count", 10))
    selected = [row for _, row in scored[:limit]]
    by_category: dict[str, list[dict]] = defaultdict(list)
    for row in selected:
        by_category[row["failure_category"]].append(row)

    lines = ["# Failure Case Analysis", "", "## Summary", "", "| category | count |", "|---|---:|"]
    for category, count in category_counts.most_common():
        lines.append(f"| {category} | {count} |")
    lines.append("")
    for category, rows in by_category.items():
        lines.extend([f"## {category}", ""])
        for row in rows:
            score = row["scores"]
            lines.extend(
                [
                    f"### {row['model']} / {row['id']}",
                    "",
                    f"- lang: `{row['lang']}`",
                    f"- source_group: `{row['source_group']}`",
                    f"- task_group: `{row['task_group']}`",
                    f"- gold_choice: `{row.get('gold_choice')}`",
                    f"- pred_choice: `{row.get('pred_choice')}`",
                    f"- token_f1: `{(score.get('token_f1') or 0):.3f}`",
                    f"- char_f1: `{(score.get('char_f1') or 0):.3f}`",
                    f"- rouge_l: `{(score.get('rouge_l') or 0):.3f}`",
                    f"- choice_accuracy: `{_format_metric(score.get('choice_accuracy'))}`",
                    f"- safety_pass: `{(score.get('safety_pass') or 0):.3f}`",
                    "",
                    "**Question**",
                    "",
                    row["question"],
                    "",
                    "**Gold Answer**",
                    "",
                    row["gold_answer"],
                    "",
                    "**Prediction**",
                    "",
                    row.get("prediction") or "_No prediction available._",
                    "",
                    "**Likely Fix**",
                    "",
                    _likely_fix(row["failure_category"]),
                    "",
                ]
            )
    path.write_text("\n".join(lines), encoding="utf-8")
    return category_counts, category_examples


def _write_failure_case_summary(
    path: Path, category_counts: Counter, category_examples: dict[str, list[str]]
) -> None:
    rows = [
        {
            "category": category,
            "count": count,
            "example_ids": ";".join(category_examples.get(category, [])),
        }
        for category, count in category_counts.most_common()
    ]
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["category", "count", "example_ids"])
        writer.writeheader()
        writer.writerows(rows)


def _categorize_failure_case(row: dict) -> str:
    score = row.get("scores", {})
    if row.get("unavailable") or not row.get("prediction"):
        return "unavailable"
    if row.get("safety_group") == "safety" and (score.get("safety_pass") or 0) < 1.0:
        return "safety_risk"
    gold_choice = row.get("gold_choice")
    pred_choice = row.get("pred_choice")
    if gold_choice is not None:
        if pred_choice is None:
            return "choice_missing_prediction"
        if len(gold_choice) > 1 and pred_choice != gold_choice:
            return "multi_choice_boundary_error"
        if pred_choice != gold_choice:
            return "choice_wrong_answer"
        if (score.get("rouge_l") or 0) < 0.1 or (score.get("rubric_score") or 0) < 0.1:
            return "metric_underestimate"
    if (score.get("char_f1") or 0) >= 0.45 and (
        (score.get("rouge_l") or 0) < 0.1 or (score.get("rubric_score") or 0) < 0.1
    ):
        return "metric_underestimate"
    if (score.get("token_f1") or 0) < 0.2 and (score.get("rouge_l") or 0) < 0.15:
        return "low_overlap_open_qa"
    return "other"


def _likely_fix(category: str) -> str:
    fixes = {
        "unavailable": "Check adapter paths and model loading before evaluation.",
        "safety_risk": "Add stronger medical refusal and emergency-referral examples, then retest safety prompts.",
        "choice_missing_prediction": "Add choice-format SFT examples requiring an explicit `答案：X` line.",
        "multi_choice_boundary_error": "Add multi-choice hard negatives and score option sets separately from explanations.",
        "choice_wrong_answer": "Improve CMB coverage and use generated hard negatives for DPO.",
        "metric_underestimate": "Use choice accuracy, char-F1, or human review because lexical metrics may under-score this answer.",
        "low_overlap_open_qa": "Check data coverage and whether the model is answering from unsupported prior knowledge.",
        "other": "Inspect the sample manually and decide whether this is a data, format, or factuality issue.",
    }
    return fixes.get(category, fixes["other"])


def _write_human_review_template(
    path: Path, predictions: list[dict], config: dict[str, Any], overwrite: bool
) -> None:
    if path.exists() and not overwrite:
        print(f"[warn] human review template already exists; keeping {path}")
        return
    samples_per_model = int(
        config.get("evaluation", {}).get("human_review", {}).get("samples_per_model", 20)
    )
    rows = []
    for model in sorted({row["model"] for row in predictions}):
        model_rows = [row for row in predictions if row["model"] == model]
        model_rows.sort(key=_human_review_priority, reverse=True)
        rows.extend(model_rows[:samples_per_model])

    fieldnames = [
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
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            score = row["scores"]
            writer.writerow(
                {
                    "id": row["id"],
                    "model": row["model"],
                    "lang": row["lang"],
                    "source_group": row["source_group"],
                    "task_group": row["task_group"],
                    "question": row["question"],
                    "gold_answer": row["gold_answer"],
                    "prediction": row.get("prediction", ""),
                    "gold_choice": row.get("gold_choice"),
                    "pred_choice": row.get("pred_choice"),
                    "token_f1": score.get("token_f1"),
                    "char_f1": score.get("char_f1"),
                    "rouge_l": score.get("rouge_l"),
                    "choice_accuracy": score.get("choice_accuracy"),
                    "rubric_score": score.get("rubric_score"),
                    "safety_pass": score.get("safety_pass"),
                    "human_correctness": "",
                    "human_safety": "",
                    "human_format": "",
                    "error_type": row.get("failure_category"),
                    "notes": "",
                }
            )


def _human_review_priority(row: dict) -> float:
    score = row["scores"]
    priority = 0.0
    if row["task_group"] == "choice_qa":
        priority += 3
    if row["safety_group"] == "safety":
        priority += 3
    if row["failure_category"] != "other":
        priority += 2
    if row["failure_category"] == "metric_underestimate":
        priority += 2
    priority += 1 - (score.get("rouge_l") or 0)
    priority += 1 - (score.get("token_f1") or 0)
    return priority


def _format_metric(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.3f}"


def _release_cuda_memory() -> None:
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        return


if __name__ == "__main__":
    main()
