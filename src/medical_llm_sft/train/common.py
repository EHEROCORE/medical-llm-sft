from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

from medical_llm_sft.config import resolve_path
from medical_llm_sft.io import ensure_dir, ensure_parent, read_jsonl


def patch_path_read_text_default_utf8() -> None:
    """Work around Windows GBK locale when libraries read UTF-8 templates."""
    if getattr(Path, "_medical_llm_sft_utf8_patch", False):
        return
    original_read_text = Path.read_text

    def read_text_utf8(self, encoding=None, errors=None):
        if encoding is None:
            encoding = "utf-8"
        return original_read_text(self, encoding=encoding, errors=errors)

    Path.read_text = read_text_utf8
    Path._medical_llm_sft_utf8_patch = True


def import_training_stack():
    try:
        import torch
        from datasets import Dataset
        from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except ImportError as exc:  # pragma: no cover - depends on optional heavy stack.
        raise SystemExit(
            "Training dependencies are missing. Install them with `uv sync` or "
            "`pip install -e .` inside code/medical-llm-sft."
        ) from exc

    return {
        "torch": torch,
        "Dataset": Dataset,
        "LoraConfig": LoraConfig,
        "PeftModel": PeftModel,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
    }


def build_quantization_config(model_cfg: dict[str, Any], stack: dict[str, Any]):
    if not model_cfg.get("use_4bit", False):
        return None
    torch = stack["torch"]
    dtype_name = model_cfg.get("bnb_4bit_compute_dtype", "fp16")
    compute_dtype = _torch_dtype(torch, dtype_name)
    return stack["BitsAndBytesConfig"](
        load_in_4bit=True,
        bnb_4bit_quant_type=model_cfg.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=bool(model_cfg.get("bnb_4bit_use_double_quant", True)),
        bnb_4bit_compute_dtype=compute_dtype,
    )


def load_base_model_and_tokenizer(model_cfg: dict[str, Any], stack: dict[str, Any]):
    torch = stack["torch"]
    model_name = model_cfg["name_or_path"]
    quant_config = build_quantization_config(model_cfg, stack)
    model_kwargs = {
        "device_map": "auto",
        "torch_dtype": _torch_dtype(torch, model_cfg.get("torch_dtype", "auto")),
    }
    if quant_config is not None:
        model_kwargs["quantization_config"] = quant_config

    tokenizer = stack["AutoTokenizer"].from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    model = stack["AutoModelForCausalLM"].from_pretrained(
        model_name,
        trust_remote_code=True,
        **model_kwargs,
    )
    if model_cfg.get("use_4bit", False):
        model = stack["prepare_model_for_kbit_training"](model)
    return model, tokenizer


def build_lora_config(lora_cfg: dict[str, Any], stack: dict[str, Any]):
    return stack["LoraConfig"](
        r=int(lora_cfg.get("r", 16)),
        lora_alpha=int(lora_cfg.get("alpha", 32)),
        lora_dropout=float(lora_cfg.get("dropout", 0.05)),
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(lora_cfg.get("target_modules", ["q_proj", "v_proj"])),
    )


def load_dataset_from_jsonl(
    path: str | Path,
    stack: dict[str, Any],
    max_rows: int | None = None,
    max_total_chars: int | None = None,
):
    rows = list(read_jsonl(resolve_path(path)))
    if max_total_chars is not None and max_total_chars > 0:
        rows = [row for row in rows if _row_text_length(row) <= max_total_chars]
    if max_rows is not None and max_rows > 0:
        rows = rows[:max_rows]
    return stack["Dataset"].from_list(rows)


def _row_text_length(row: dict[str, Any]) -> int:
    total = 0
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict):
                total += len(str(message.get("content", "")))
    prompt = row.get("prompt")
    if isinstance(prompt, list):
        for message in prompt:
            if isinstance(message, dict):
                total += len(str(message.get("content", "")))
    elif prompt is not None:
        total += len(str(prompt))
    total += len(str(row.get("chosen", "")))
    total += len(str(row.get("rejected", "")))
    return total


def filter_supported_kwargs(cls_or_func, kwargs: dict[str, Any]) -> dict[str, Any]:
    parameters = inspect.signature(cls_or_func).parameters
    if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
        return kwargs
    return {key: value for key, value in kwargs.items() if key in parameters}


def save_log_history(log_history: list[dict[str, Any]], output_path: str | Path) -> None:
    output = ensure_parent(resolve_path(output_path))
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(log_history, handle, ensure_ascii=False, indent=2)


def save_training_curve(log_history: list[dict[str, Any]], output_path: str | Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    try:
        train_steps, train_loss = _metric_series(log_history, "loss")
        eval_steps, eval_loss = _metric_series(log_history, "eval_loss")
        if not train_steps and not eval_steps:
            return

        output = resolve_path(output_path)
        ensure_dir(output.parent)
        plt.figure(figsize=(7, 4))
        if train_steps:
            plt.plot(train_steps, train_loss, label="train loss")
        if eval_steps:
            plt.plot(eval_steps, eval_loss, label="eval loss")
        plt.xlabel("step")
        plt.ylabel("loss")
        plt.title("Training curve")
        plt.legend()
        plt.tight_layout()
        plt.savefig(output, dpi=160)
        plt.close()
    except Exception as exc:  # noqa: BLE001 - reporting should not fail training.
        print(f"[warn] failed to save training curve: {exc}")


def _metric_series(log_history: list[dict[str, Any]], metric: str) -> tuple[list[float], list[float]]:
    steps: list[float] = []
    values: list[float] = []
    for row in log_history:
        if metric not in row or "step" not in row:
            continue
        try:
            steps.append(float(row["step"]))
            values.append(float(row[metric]))
        except (TypeError, ValueError):
            continue
    return steps, values


def _torch_dtype(torch, dtype_name: str):
    mapping = {
        "auto": "auto",
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {dtype_name}")
    return mapping[dtype_name]
