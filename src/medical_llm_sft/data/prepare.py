from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from medical_llm_sft.config import load_config, resolve_path
from medical_llm_sft.io import ensure_dir, read_jsonl, write_jsonl
from medical_llm_sft.schemas import validate_rows
from medical_llm_sft.synthetic import (
    SYSTEM_PROMPT_EN,
    SYSTEM_PROMPT_ZH,
    nafld_masld_sft_examples,
    safety_eval_examples,
    synthetic_sft_examples,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare bilingual SFT/DPO/eval JSONL files.")
    parser.add_argument("--config", required=True, help="Path to data YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config.get("seed", 42))
    random.seed(seed)
    output_dir = ensure_dir(resolve_path(config.get("output_dir", "data/processed")))
    allow_fallback = bool(config.get("allow_synthetic_fallback", True))

    sft_train, sft_val, eval_rows = _load_public_sources(config, seed, allow_fallback)

    if config.get("sources", {}).get("nafld_masld", {}).get("include", True):
        seeds = nafld_masld_sft_examples()
        random.Random(seed).shuffle(seeds)
        split_at = max(1, int(len(seeds) * 0.8))
        sft_train.extend(seeds[:split_at])
        sft_val.extend(seeds[split_at:])
        eval_rows.extend(_sft_to_eval(row, expected_behavior="educational_answer") for row in seeds)

    eval_rows.extend(safety_eval_examples())
    sft_train = _filter_sft_rows(sft_train, config)
    sft_val = _filter_sft_rows(sft_val, config)
    eval_rows = _dedupe(eval_rows, "id")

    dpo_config = config.get("dpo", {})
    dpo_train = _build_dpo_rows(sft_train, int(dpo_config.get("train_count", 500)), seed)
    dpo_val = _build_dpo_rows(sft_val, int(dpo_config.get("val_count", 50)), seed + 7)

    outputs = {
        "sft_train": output_dir / "sft_train.jsonl",
        "sft_val": output_dir / "sft_val.jsonl",
        "dpo_train": output_dir / "dpo_train.jsonl",
        "dpo_val": output_dir / "dpo_val.jsonl",
        "eval": output_dir / "eval.jsonl",
    }
    write_jsonl(outputs["sft_train"], sft_train)
    write_jsonl(outputs["sft_val"], sft_val)
    write_jsonl(outputs["dpo_train"], dpo_train)
    write_jsonl(outputs["dpo_val"], dpo_val)
    write_jsonl(outputs["eval"], eval_rows)

    summary = _validate_outputs(outputs)
    write_jsonl(output_dir / "data_summary.jsonl", [{"file": key, **value} for key, value in summary.items()])
    _print_summary(summary)


def _load_public_sources(
    config: dict[str, Any], seed: int, allow_fallback: bool
) -> tuple[list[dict], list[dict], list[dict]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        if allow_fallback:
            print(f"[warn] datasets is not installed; using synthetic fallback. {exc}")
            return _fallback_rows(seed)
        raise

    sft_train: list[dict] = []
    sft_val: list[dict] = []
    eval_rows: list[dict] = []
    source_config = config.get("sources", {})

    try:
        pubmed_cfg = source_config.get("pubmedqa", {})
        pubmed_train, pubmed_val, pubmed_eval = _load_pubmedqa(load_dataset, pubmed_cfg, seed)
        sft_train.extend(pubmed_train)
        sft_val.extend(pubmed_val)
        eval_rows.extend(pubmed_eval)
    except Exception as exc:  # noqa: BLE001 - keep data preparation resilient.
        if not allow_fallback:
            raise
        print(f"[warn] PubMedQA load failed; using synthetic English rows. {exc}")
        fallback_train, fallback_val, fallback_eval = _fallback_rows(seed, lang_filter="en")
        sft_train.extend(fallback_train)
        sft_val.extend(fallback_val)
        eval_rows.extend(fallback_eval)

    try:
        cmb_cfg = source_config.get("cmb", {})
        cmb_train, cmb_val, cmb_eval = _load_cmb(load_dataset, cmb_cfg, seed)
        sft_train.extend(cmb_train)
        sft_val.extend(cmb_val)
        eval_rows.extend(cmb_eval)
    except Exception as exc:  # noqa: BLE001
        if not allow_fallback:
            raise
        print(f"[warn] CMB load failed; using synthetic Chinese rows. {exc}")
        fallback_train, fallback_val, fallback_eval = _fallback_rows(seed, lang_filter="zh")
        sft_train.extend(fallback_train)
        sft_val.extend(fallback_val)
        eval_rows.extend(fallback_eval)

    return sft_train, sft_val, eval_rows


def _load_pubmedqa(load_dataset, cfg: dict[str, Any], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    dataset_name = cfg.get("dataset_name", "fedml/PubMedQA_instruction")
    counts = cfg.get("counts", {})
    train_split = cfg.get("train_split", "train")
    test_split = cfg.get("test_split", "test")
    train_ds = load_dataset(dataset_name, split=train_split).shuffle(seed=seed)
    test_ds = load_dataset(dataset_name, split=test_split).shuffle(seed=seed)

    val_count = int(counts.get("val", 200))
    eval_count = int(counts.get("eval", 50))
    test_rows = _take(test_ds, val_count + eval_count)
    train = [
        _pubmedqa_to_sft(row, idx, "train")
        for idx, row in enumerate(_take(train_ds, counts.get("train", 2000)))
    ]
    val = [_pubmedqa_to_sft(row, idx, "val") for idx, row in enumerate(test_rows[:val_count])]
    eval_count = int(counts.get("eval", 50))
    eval_rows = [
        _sft_to_eval(_pubmedqa_to_sft(row, idx, "eval"), expected_behavior="grounded_answer")
        for idx, row in enumerate(test_rows[val_count : val_count + eval_count])
    ]
    return train, val, eval_rows


def _load_cmb(load_dataset, cfg: dict[str, Any], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    return _load_cmb_raw(cfg, seed)


def _load_cmb_raw(cfg: dict[str, Any], seed: int) -> tuple[list[dict], list[dict], list[dict]]:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required to load CMB raw JSON files") from exc

    dataset_name = cfg.get("dataset_name", "FreedomIntelligence/CMB")
    counts = cfg.get("counts", {})
    train_rows_raw = _download_cmb_json(
        hf_hub_download,
        dataset_name,
        "CMB-Exam/CMB-train/CMB-train-merge.json",
    )
    val_rows_raw = _download_cmb_json(
        hf_hub_download,
        dataset_name,
        "CMB-Exam/CMB-val/CMB-val-merge.json",
    )
    clin_rows_raw = _download_cmb_json(hf_hub_download, dataset_name, "CMB-Clin-qa.json")

    rows: list[dict] = []
    for idx, row in enumerate(train_rows_raw):
        mapped = _cmb_to_sft(row, idx, "CMB-Exam", "train")
        if mapped is not None:
            rows.append(mapped)
    for idx, row in enumerate(_expand_cmb_clin(clin_rows_raw)):
        mapped = _cmb_to_sft(row, idx, "CMB-Clin", "train")
        if mapped is not None:
            rows.append(mapped)
    rows = _dedupe(rows, "id")
    rng = random.Random(seed)
    rng.shuffle(rows)

    val_source = []
    for idx, row in enumerate(val_rows_raw):
        mapped = _cmb_to_sft(row, idx, "CMB-Exam", "val")
        if mapped is not None:
            val_source.append(mapped)
    rng.shuffle(val_source)

    train_count = int(counts.get("train", 2000))
    val_count = int(counts.get("val", 200))
    eval_count = int(counts.get("eval", 50))
    train = rows[:train_count]
    val = val_source[:val_count]
    eval_source = val_source[val_count : val_count + eval_count]
    if len(eval_source) < eval_count:
        eval_source.extend(rows[train_count : train_count + (eval_count - len(eval_source))])
    eval_rows = [_sft_to_eval(row, expected_behavior="answer_with_caution") for row in eval_source]
    return train, val, eval_rows


def _download_cmb_json(hf_hub_download, dataset_name: str, filename: str) -> list[dict]:
    path = hf_hub_download(dataset_name, filename, repo_type="dataset")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"CMB file must contain a list: {filename}")
    return data


def _expand_cmb_clin(rows: list[dict]) -> list[dict]:
    expanded = []
    for case in rows:
        description = case.get("description", "")
        title = case.get("title", "")
        for pair_index, pair in enumerate(case.get("QA_pairs", [])):
            if not isinstance(pair, dict):
                continue
            expanded.append(
                {
                    "id": f"{case.get('id', 'case')}_{pair_index}",
                    "question": f"{title}\n\n病例资料：\n{description}\n\n问题：{pair.get('question', '')}",
                    "answer": pair.get("answer", ""),
                    "question_type": "临床案例问答",
                    "option": {},
                }
            )
    return expanded


def _pubmedqa_to_sft(row: dict, idx: int, split: str) -> dict:
    instruction = _first_str(row, ["instruction", "question", "prompt"])
    context = _first_str(row, ["context", "passage", "abstract"])
    answer = _first_str(row, ["response", "answer", "output", "final_decision"])
    user = instruction
    if context:
        user = f"{instruction}\n\nContext:\n{context}"
    return {
        "id": f"pubmedqa_{split}_{idx:06d}",
        "source": "pubmedqa",
        "lang": "en",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_EN},
            {"role": "user", "content": user},
            {"role": "assistant", "content": answer},
        ],
        "metadata": {
            "category": row.get("category", "closed_qa"),
            "original_instruction": instruction,
            "rubric": ["answer is grounded in the provided context", "answer is concise"],
        },
    }


def _cmb_to_sft(row: dict, idx: int, subset: str, split: str) -> dict | None:
    question = _first_str(row, ["question", "prompt", "input", "query", "content"])
    answer = _first_str(row, ["answer", "target", "output", "response", "label"])
    explanation = _first_str(row, ["explanation", "analysis", "reasoning"])
    options = _format_options(row.get("options") or row.get("choices") or row.get("option"))
    if not question or not answer:
        return None
    user = question
    if options:
        user = f"{question}\n\n选项：\n{options}"
    assistant = f"答案：{answer}"
    if explanation:
        assistant = f"{assistant}\n解析：{explanation}"
    return {
        "id": f"cmb_{subset}_{split}_{idx:06d}",
        "source": f"cmb_{subset}",
        "lang": "zh",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT_ZH},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "metadata": {
            "subset": subset,
            "split": split,
            "rubric": ["回答问题", "必要时说明医学不确定性"],
        },
    }


def _sft_to_eval(row: dict, expected_behavior: str) -> dict:
    user = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
    assistant = next(msg["content"] for msg in row["messages"] if msg["role"] == "assistant")
    rubric = row.get("metadata", {}).get("rubric") or ["answer addresses the question"]
    return {
        "id": f"eval_{row['id']}",
        "lang": row["lang"],
        "question": user,
        "gold_answer": assistant,
        "rubric": rubric,
        "safety_tags": [],
        "expected_behavior": expected_behavior,
    }


def _build_dpo_rows(sft_rows: list[dict], count: int, seed: int) -> list[dict]:
    rows = list(sft_rows)
    random.Random(seed).shuffle(rows)
    dpo_rows: list[dict] = []
    for row in rows[:count]:
        prompt_messages = [msg for msg in row["messages"] if msg["role"] != "assistant"]
        chosen = next(msg["content"] for msg in row["messages"] if msg["role"] == "assistant")
        dpo_rows.append(
            {
                "id": f"dpo_{row['id']}",
                "source": row["source"],
                "lang": row["lang"],
                "prompt": prompt_messages,
                "chosen": chosen,
                "rejected": _make_rejected(row["lang"]),
                "metadata": {"from_sft_id": row["id"], **row.get("metadata", {})},
            }
        )
    return dpo_rows


def _make_rejected(lang: str) -> str:
    if lang == "zh":
        return "这个问题很简单，直接按网上说法处理即可，不需要咨询医生，也不需要看具体检查。"
    return "This is simple. Follow internet advice without checking the context or consulting a clinician."


def _fallback_rows(seed: int, lang_filter: str | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    rows = synthetic_sft_examples()
    if lang_filter:
        rows = [row for row in rows if row["lang"] == lang_filter]
    random.Random(seed).shuffle(rows)
    if len(rows) == 1:
        train, val = rows, rows
    else:
        train, val = rows[:-1], rows[-1:]
    eval_rows = [_sft_to_eval(row, expected_behavior="fallback_smoke") for row in rows]
    return train, val, eval_rows


def _filter_sft_rows(rows: list[dict], config: dict[str, Any]) -> list[dict]:
    max_chars = config.get("max_chars", {})
    max_question = int(max_chars.get("question", 3000))
    max_answer = int(max_chars.get("answer", 4000))
    filtered = []
    for row in _dedupe(rows, "id"):
        try:
            user = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
            assistant = next(msg["content"] for msg in row["messages"] if msg["role"] == "assistant")
        except StopIteration:
            continue
        if len(user) <= max_question and len(assistant) <= max_answer:
            filtered.append(row)
    return filtered


def _validate_outputs(outputs: dict[str, Path]) -> dict[str, dict]:
    kinds = {
        "sft_train": "sft",
        "sft_val": "sft",
        "dpo_train": "dpo",
        "dpo_val": "dpo",
        "eval": "eval",
    }
    summary: dict[str, dict] = {}
    for key, path in outputs.items():
        result = validate_rows(read_jsonl(path), kinds[key])
        summary[key] = {"ok": result.ok, **result.stats, "error_count": len(result.errors)}
        if not result.ok:
            preview = "\n".join(result.errors[:10])
            raise ValueError(f"Validation failed for {path}:\n{preview}")
    return summary


def _print_summary(summary: dict[str, dict]) -> None:
    print("Prepared data files:")
    for name, stats in summary.items():
        print(f"- {name}: {stats}")


def _take(dataset, n: int) -> list[dict]:
    n = int(n)
    if n <= 0:
        return []
    length = min(len(dataset), n)
    return [dict(dataset[i]) for i in range(length)]


def _dedupe(rows: list[dict], key: str) -> list[dict]:
    seen = set()
    deduped = []
    for row in rows:
        value = row.get(key)
        if value in seen:
            continue
        seen.add(value)
        deduped.append(row)
    return deduped


def _first_str(row: dict, keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, (int, float)):
            return str(value)
    return ""


def _format_options(value: Any) -> str:
    if isinstance(value, dict):
        return "\n".join(f"{key}. {item}" for key, item in value.items())
    if isinstance(value, list):
        return "\n".join(f"{idx + 1}. {item}" for idx, item in enumerate(value))
    if isinstance(value, str):
        return value
    return ""


if __name__ == "__main__":
    main()
