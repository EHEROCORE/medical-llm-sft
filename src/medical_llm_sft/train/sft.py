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
    parser = argparse.ArgumentParser(description="Run QLoRA SFT for bilingual medical QA.")
    parser.add_argument("--config", required=True, help="Path to SFT YAML config.")
    args = parser.parse_args()

    config = load_config(args.config)
    stack = import_training_stack()
    patch_path_read_text_default_utf8()
    try:
        from trl import SFTConfig, SFTTrainer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("TRL is required for SFT. Install with `uv sync`.") from exc

    model, tokenizer = load_base_model_and_tokenizer(config["model"], stack)
    train_dataset = load_dataset_from_jsonl(
        config["data"]["train_file"],
        stack,
        max_rows=config["data"].get("max_train_samples"),
        max_total_chars=config["data"].get("max_total_chars"),
    )
    eval_dataset = load_dataset_from_jsonl(
        config["data"]["val_file"],
        stack,
        max_rows=config["data"].get("max_eval_samples"),
        max_total_chars=config["data"].get("max_total_chars"),
    )
    lora_config = build_lora_config(config.get("lora", {}), stack)

    training_cfg = config["training"]
    output_dir = resolve_path(training_cfg["output_dir"])
    sft_kwargs = {
        "output_dir": str(output_dir),
        "max_seq_length": int(training_cfg.get("max_seq_length", 1024)),
        "max_length": int(training_cfg.get("max_seq_length", 1024)),
        "num_train_epochs": float(training_cfg.get("num_train_epochs", 1)),
        "per_device_train_batch_size": int(training_cfg.get("per_device_train_batch_size", 1)),
        "per_device_eval_batch_size": int(training_cfg.get("per_device_eval_batch_size", 1)),
        "gradient_accumulation_steps": int(training_cfg.get("gradient_accumulation_steps", 16)),
        "learning_rate": float(training_cfg.get("learning_rate", 2e-4)),
        "warmup_ratio": float(training_cfg.get("warmup_ratio", 0.03)),
        "logging_steps": int(training_cfg.get("logging_steps", 10)),
        "eval_steps": int(training_cfg.get("eval_steps", 100)),
        "save_steps": int(training_cfg.get("save_steps", 100)),
        "save_total_limit": int(training_cfg.get("save_total_limit", 2)),
        "fp16": bool(training_cfg.get("fp16", True)),
        "bf16": bool(training_cfg.get("bf16", False)),
        "gradient_checkpointing": bool(training_cfg.get("gradient_checkpointing", True)),
        "assistant_only_loss": bool(training_cfg.get("assistant_only_loss", True)),
        "packing": False,
        "eval_strategy": "steps",
        "evaluation_strategy": "steps",
        "save_strategy": "steps",
        "report_to": "none",
        "eos_token": "<|im_end|>",
    }
    sft_args = SFTConfig(**filter_supported_kwargs(SFTConfig, sft_kwargs))

    trainer_kwargs = {
        "model": model,
        "args": sft_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "peft_config": lora_config,
        "processing_class": tokenizer,
    }
    try:
        trainer = SFTTrainer(**trainer_kwargs)
    except TypeError:
        trainer_kwargs.pop("processing_class", None)
        trainer_kwargs["tokenizer"] = tokenizer
        trainer = SFTTrainer(**trainer_kwargs)

    trainer.train()
    final_dir = resolve_path(training_cfg.get("final_dir", "outputs/sft/final"))
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    save_log_history(trainer.state.log_history, final_dir / "training_log.json")
    if bool(training_cfg.get("plot_curve", False)):
        save_training_curve(trainer.state.log_history, "reports/figures/training_curve.png")
    print(f"SFT adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
