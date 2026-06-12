from __future__ import annotations

import argparse

from medical_llm_sft.config import load_config, resolve_path
from medical_llm_sft.train.common import (
    build_lora_config,
    filter_supported_kwargs,
    import_training_stack,
    load_base_model_and_tokenizer,
    load_dataset_from_jsonl,
    patch_path_read_text_default_utf8,
    save_log_history,
    save_training_curve,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run small-scale DPO for bilingual medical QA.")
    parser.add_argument("--config", required=True, help="Path to DPO YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    stack = import_training_stack()
    patch_path_read_text_default_utf8()
    try:
        from trl import DPOConfig, DPOTrainer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("TRL is required for DPO. Install with `uv sync`.") from exc

    model, tokenizer = load_base_model_and_tokenizer(config["model"], stack)
    lora_config = None
    sft_adapter = resolve_path(config["model"].get("sft_adapter", "outputs/sft/final"))
    if sft_adapter.exists():
        model = stack["PeftModel"].from_pretrained(model, str(sft_adapter), is_trainable=True)
    else:
        print(f"[warn] SFT adapter not found at {sft_adapter}; training a fresh DPO adapter.")
        lora_config = build_lora_config(config.get("lora", {}), stack)

    train_dataset = _standardize_dpo_dataset(
        load_dataset_from_jsonl(
            config["data"]["train_file"],
            stack,
            max_rows=config["data"].get("max_train_samples"),
            max_total_chars=config["data"].get("max_total_chars"),
        ),
        tokenizer,
    )
    eval_dataset = _standardize_dpo_dataset(
        load_dataset_from_jsonl(
            config["data"]["val_file"],
            stack,
            max_rows=config["data"].get("max_eval_samples"),
            max_total_chars=config["data"].get("max_total_chars"),
        ),
        tokenizer,
    )
    training_cfg = config["training"]

    dpo_kwargs = {
        "output_dir": str(resolve_path(training_cfg["output_dir"])),
        "max_prompt_length": int(training_cfg.get("max_prompt_length", 768)),
        "max_length": int(training_cfg.get("max_length", 1024)),
        "num_train_epochs": float(training_cfg.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(training_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(training_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(training_cfg.get("gradient_accumulation_steps", 8)),
        "learning_rate": float(training_cfg.get("learning_rate", 5e-5)),
        "beta": float(training_cfg.get("beta", 0.1)),
        "logging_steps": int(training_cfg.get("logging_steps", 10)),
        "eval_steps": int(training_cfg.get("eval_steps", 100)),
        "save_steps": int(training_cfg.get("save_steps", 100)),
        "save_total_limit": int(training_cfg.get("save_total_limit", 2)),
        "fp16": bool(training_cfg.get("fp16", True)),
        "bf16": bool(training_cfg.get("bf16", False)),
        "gradient_checkpointing": bool(training_cfg.get("gradient_checkpointing", True)),
        "eval_strategy": "steps",
        "evaluation_strategy": "steps",
        "save_strategy": "steps",
        "report_to": "none",
    }
    dpo_args = DPOConfig(**filter_supported_kwargs(DPOConfig, dpo_kwargs))

    trainer_kwargs = {
        "model": model,
        "args": dpo_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "processing_class": tokenizer,
    }
    if lora_config is not None:
        trainer_kwargs["peft_config"] = lora_config
    try:
        trainer = DPOTrainer(**trainer_kwargs)
    except TypeError:
        trainer_kwargs.pop("processing_class", None)
        trainer_kwargs["tokenizer"] = tokenizer
        trainer = DPOTrainer(**trainer_kwargs)

    try:
        trainer.train()
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower():
            fallback = config["model"].get("fallback_model_for_oom")
            raise RuntimeError(
                "DPO ran out of memory. Re-run with a config using "
                f"`model.name_or_path: {fallback}` as documented in README."
            ) from exc
        raise

    final_dir = resolve_path(training_cfg.get("final_dir", "outputs/dpo/final"))
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    save_log_history(trainer.state.log_history, final_dir / "training_log.json")
    if bool(training_cfg.get("plot_curve", False)):
        save_training_curve(trainer.state.log_history, "reports/figures/dpo_training_curve.png")
    print(f"DPO adapter saved to {final_dir}")


def _standardize_dpo_dataset(dataset, tokenizer):
    def convert(row):
        prompt = row.get("prompt")
        if isinstance(prompt, list):
            row["prompt"] = tokenizer.apply_chat_template(
                prompt,
                tokenize=False,
                add_generation_prompt=True,
            )
        return row

    return dataset.map(convert)


if __name__ == "__main__":
    main()
