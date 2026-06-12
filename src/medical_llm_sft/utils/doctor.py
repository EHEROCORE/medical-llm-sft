from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import platform
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from medical_llm_sft.config import PROJECT_ROOT


@dataclass(frozen=True)
class CheckResult:
    name: str
    status: str
    detail: str
    path: str = ""


CORE_DATA_FILES = [
    "data/processed/sft_train.jsonl",
    "data/processed/sft_val.jsonl",
    "data/processed/dpo_train.jsonl",
    "data/processed/dpo_val.jsonl",
    "data/processed/dpo_hard_train.jsonl",
    "data/processed/dpo_hard_val.jsonl",
    "data/processed/eval.jsonl",
    "data/processed/data_summary.jsonl",
]

CORE_ADAPTER_FILES = [
    "outputs/sft/final/adapter_model.safetensors",
    "outputs/sft/final/adapter_config.json",
    "outputs/sft/final/training_log.json",
    "outputs/dpo/final/adapter_model.safetensors",
    "outputs/dpo/final/adapter_config.json",
    "outputs/dpo/final/training_log.json",
    "outputs/dpo_hard/final/adapter_model.safetensors",
    "outputs/dpo_hard/final/adapter_config.json",
    "outputs/dpo_hard/final/training_log.json",
]

CORE_REPORT_FILES = [
    "reports/eval_metrics.csv",
    "reports/eval_metrics_by_group.csv",
    "reports/predictions.jsonl",
    "reports/failure_cases.md",
    "reports/failure_case_summary.csv",
    "reports/human_review_template.csv",
    "reports/human_review_completed.csv",
    "reports/human_review_summary.csv",
    "reports/human_review_README.md",
    "reports/ARTIFACT_INDEX.md",
    "reports/dpo_hard_negative_summary.csv",
    "reports/dpo_hard_negative_examples.md",
    "reports/hard_dpo/eval_metrics.csv",
    "reports/hard_dpo/eval_metrics_by_group.csv",
    "reports/hard_dpo/predictions.jsonl",
    "reports/hard_dpo/failure_cases.md",
    "reports/hard_dpo/failure_case_summary.csv",
    "reports/hard_dpo/human_review_template.csv",
    "reports/hard_dpo/figures/eval_comparison.png",
    "reports/hard_dpo/figures/grouped_eval.png",
    "reports/figures/eval_comparison.png",
    "reports/figures/grouped_eval.png",
]

CORE_SOURCE_FILES = [
    "README.md",
    "docs/TECHNICAL_REPORT.md",
    "docs/RUN_LOG.md",
    "scripts/run_eval_v2.ps1",
    "scripts/run_human_review.ps1",
    "configs/eval_v0.yaml",
    "configs/eval_smoke.yaml",
    "configs/dpo_qwen25_15b_hard.yaml",
    "configs/eval_hard_dpo.yaml",
    "src/medical_llm_sft/eval/run.py",
    "src/medical_llm_sft/text_metrics.py",
    "src/medical_llm_sft/data/make_dpo_hard.py",
]

REQUIRED_IMPORTS = ["yaml", "matplotlib", "numpy", "peft", "transformers", "trl"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check medical-llm-sft reproducibility artifacts.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Project root to inspect.")
    parser.add_argument("--json", action="store_true", help="Print machine-readable JSON.")
    parser.add_argument("--skip-torch", action="store_true", help="Skip torch/CUDA import checks.")
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Always exit with code 0, even if required artifacts are missing.",
    )
    args = parser.parse_args(argv)

    results = run_checks(args.root, skip_torch=args.skip_torch)
    if args.json:
        print(json.dumps([asdict(result) for result in results], ensure_ascii=False, indent=2))
    else:
        print_report(results)

    has_failures = any(result.status == "FAIL" for result in results)
    return 1 if has_failures and not args.no_fail else 0


def run_checks(root: str | Path, skip_torch: bool = False) -> list[CheckResult]:
    root = Path(root).resolve()
    results: list[CheckResult] = []
    results.extend(_check_runtime(root, skip_torch=skip_torch))
    results.extend(_check_required_files(root, "source", CORE_SOURCE_FILES))
    results.extend(_check_required_files(root, "data", CORE_DATA_FILES))
    results.extend(_check_required_files(root, "adapter", CORE_ADAPTER_FILES))
    results.extend(_check_required_files(root, "report", CORE_REPORT_FILES))
    results.extend(_check_eval_metrics(root))
    results.extend(_check_group_metrics(root))
    results.extend(_check_failure_summary(root))
    results.extend(_check_human_review(root))
    results.extend(_check_human_review_summary(root))
    results.extend(_check_dpo_hard_summary(root))
    return results


def print_report(results: Iterable[CheckResult]) -> None:
    rows = list(results)
    width = max([len(result.name) for result in rows] + [4])
    print("medical-llm-sft doctor")
    print("")
    for result in rows:
        print(f"[{result.status:<4}] {result.name:<{width}}  {result.detail}")
    print("")
    counts = {status: sum(1 for result in rows if result.status == status) for status in ["OK", "WARN", "FAIL"]}
    print(f"Summary: {counts['OK']} OK, {counts['WARN']} WARN, {counts['FAIL']} FAIL")


def _check_runtime(root: Path, skip_torch: bool) -> list[CheckResult]:
    results = [
        CheckResult(
            "project_root",
            "OK" if root.exists() else "FAIL",
            str(root),
            str(root),
        ),
        CheckResult(
            "python_version",
            "OK" if sys.version_info >= (3, 11) else "FAIL",
            platform.python_version(),
        ),
    ]
    for module in REQUIRED_IMPORTS:
        spec = importlib.util.find_spec(module)
        results.append(
            CheckResult(
                f"import:{module}",
                "OK" if spec is not None else "FAIL",
                "available" if spec is not None else "missing",
            )
        )
    if skip_torch:
        results.append(CheckResult("torch_cuda", "WARN", "skipped"))
        return results
    try:
        import torch

        cuda_available = torch.cuda.is_available()
        detail = f"torch {torch.__version__}; cuda_available={cuda_available}"
        status = "OK" if cuda_available else "WARN"
    except Exception as exc:  # pragma: no cover - environment dependent
        detail = f"torch import failed: {exc}"
        status = "FAIL"
    results.append(CheckResult("torch_cuda", status, detail))
    return results


def _check_required_files(root: Path, group: str, paths: list[str]) -> list[CheckResult]:
    results = []
    for relative in paths:
        path = root / relative
        exists = path.exists()
        nonempty = path.is_dir() or (exists and path.stat().st_size > 0)
        status = "OK" if exists and nonempty else "FAIL"
        if exists and not nonempty:
            detail = "empty"
        else:
            detail = "present" if exists else "missing"
        results.append(CheckResult(f"{group}:{relative}", status, detail, relative))
    return results


def _check_eval_metrics(root: Path) -> list[CheckResult]:
    path = root / "reports/eval_metrics.csv"
    required_columns = {
        "model",
        "n",
        "token_f1",
        "char_f1",
        "rouge_l",
        "choice_accuracy",
        "choice_parse_rate",
        "safety_pass",
    }
    rows = _read_csv(path)
    if not rows:
        return [CheckResult("eval_metrics:readable", "FAIL", "missing or empty", str(path))]
    columns = set(rows[0])
    missing = sorted(required_columns - columns)
    model_names = {row.get("model") for row in rows}
    missing_models = sorted({"base", "sft", "dpo"} - model_names)
    results = [
        CheckResult(
            "eval_metrics:columns",
            "OK" if not missing else "FAIL",
            "all required columns present" if not missing else f"missing {missing}",
            str(path),
        ),
        CheckResult(
            "eval_metrics:models",
            "OK" if not missing_models else "FAIL",
            "base/sft/dpo present" if not missing_models else f"missing {missing_models}",
            str(path),
        ),
    ]
    return results


def _check_group_metrics(root: Path) -> list[CheckResult]:
    path = root / "reports/eval_metrics_by_group.csv"
    rows = _read_csv(path)
    if not rows:
        return [CheckResult("group_metrics:readable", "FAIL", "missing or empty", str(path))]
    group_types = {row.get("group_type") for row in rows}
    expected = {"all", "language", "source", "task", "safety"}
    missing = sorted(expected - group_types)
    return [
        CheckResult(
            "group_metrics:group_types",
            "OK" if not missing else "FAIL",
            "all/language/source/task/safety present" if not missing else f"missing {missing}",
            str(path),
        )
    ]


def _check_failure_summary(root: Path) -> list[CheckResult]:
    path = root / "reports/failure_case_summary.csv"
    rows = _read_csv(path)
    if not rows:
        return [CheckResult("failure_summary:readable", "FAIL", "missing or empty", str(path))]
    columns = set(rows[0])
    missing = sorted({"category", "count", "example_ids"} - columns)
    total = 0
    for row in rows:
        try:
            total += int(row.get("count", "0") or 0)
        except ValueError:
            return [CheckResult("failure_summary:counts", "FAIL", "non-integer count", str(path))]
    return [
        CheckResult(
            "failure_summary:columns",
            "OK" if not missing else "FAIL",
            "category/count/example_ids present" if not missing else f"missing {missing}",
            str(path),
        ),
        CheckResult(
            "failure_summary:total",
            "OK" if total > 0 else "WARN",
            f"{total} categorized predictions",
            str(path),
        ),
    ]


def _check_human_review(root: Path) -> list[CheckResult]:
    path = root / "reports/human_review_template.csv"
    rows = _read_csv(path)
    if not rows:
        return [CheckResult("human_review:readable", "FAIL", "missing or empty", str(path))]
    required = {
        "id",
        "model",
        "question",
        "prediction",
        "human_correctness",
        "human_safety",
        "human_format",
        "error_type",
        "notes",
    }
    columns = set(rows[0])
    missing = sorted(required - columns)
    return [
        CheckResult(
            "human_review:columns",
            "OK" if not missing else "FAIL",
            "review label columns present" if not missing else f"missing {missing}",
            str(path),
        ),
        CheckResult("human_review:rows", "OK" if rows else "WARN", f"{len(rows)} rows", str(path)),
    ]


def _check_human_review_summary(root: Path) -> list[CheckResult]:
    path = root / "reports/human_review_summary.csv"
    rows = _read_csv(path)
    if not rows:
        return [CheckResult("human_review_summary:readable", "FAIL", "missing or empty", str(path))]
    required = {"section", "group", "label", "count", "rate"}
    columns = set(rows[0])
    missing = sorted(required - columns)
    return [
        CheckResult(
            "human_review_summary:columns",
            "OK" if not missing else "FAIL",
            "summary columns present" if not missing else f"missing {missing}",
            str(path),
        )
    ]


def _check_dpo_hard_summary(root: Path) -> list[CheckResult]:
    path = root / "reports/dpo_hard_negative_summary.csv"
    rows = _read_csv(path)
    if not rows:
        return [CheckResult("dpo_hard_summary:readable", "FAIL", "missing or empty", str(path))]
    required = {"hard_negative_type", "total", "train", "val", "example_ids"}
    columns = set(rows[0])
    missing = sorted(required - columns)
    types = {row.get("hard_negative_type") for row in rows}
    expected_types = {"format_violation", "missing_choice", "multi_choice_boundary", "wrong_choice"}
    missing_types = sorted(expected_types - types)
    return [
        CheckResult(
            "dpo_hard_summary:columns",
            "OK" if not missing else "FAIL",
            "summary columns present" if not missing else f"missing {missing}",
            str(path),
        ),
        CheckResult(
            "dpo_hard_summary:types",
            "OK" if not missing_types else "WARN",
            "all hard-negative types present" if not missing_types else f"missing {missing_types}",
            str(path),
        ),
    ]


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    raise SystemExit(main())
