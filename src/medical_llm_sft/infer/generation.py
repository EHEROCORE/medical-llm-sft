from __future__ import annotations

from pathlib import Path
from typing import Any

from medical_llm_sft.config import resolve_path
from medical_llm_sft.synthetic import SYSTEM_PROMPT_EN, SYSTEM_PROMPT_ZH


class TextGenerator:
    def __init__(
        self,
        model_name: str,
        adapter: str | Path | None = None,
        use_4bit: bool = True,
        torch_dtype: str = "fp16",
    ) -> None:
        self.model_name = model_name
        self.adapter = resolve_path(adapter) if adapter else None
        self.use_4bit = use_4bit
        self.torch_dtype = torch_dtype
        self.model = None
        self.tokenizer = None

    def load(self) -> None:
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as exc:  # pragma: no cover
            raise SystemExit("Inference dependencies are missing. Install with `uv sync`.") from exc

        model_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "trust_remote_code": True,
            "torch_dtype": _torch_dtype(torch, self.torch_dtype),
        }
        if self.use_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        if self.adapter and self.adapter.exists():
            try:
                from peft import PeftModel
            except ImportError as exc:  # pragma: no cover
                raise SystemExit("PEFT is required to load adapters. Install with `uv sync`.") from exc
            self.model = PeftModel.from_pretrained(self.model, str(self.adapter))
        elif self.adapter:
            raise FileNotFoundError(f"Adapter path does not exist: {self.adapter}")
        self.model.eval()

    def generate(
        self,
        question: str,
        lang: str = "auto",
        max_new_tokens: int = 256,
        temperature: float = 0.1,
        top_p: float = 0.9,
        do_sample: bool = False,
    ) -> str:
        if self.model is None or self.tokenizer is None:
            self.load()
        assert self.model is not None and self.tokenizer is not None
        resolved_lang = infer_lang(question) if lang == "auto" else lang
        system = SYSTEM_PROMPT_ZH if resolved_lang == "zh" else SYSTEM_PROMPT_EN
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": question},
        ]
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
        generation_kwargs = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = temperature
            generation_kwargs["top_p"] = top_p
        outputs = self.model.generate(**inputs, **generation_kwargs)
        generated = outputs[0][inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()


def infer_lang(text: str) -> str:
    zh_chars = sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return "zh" if zh_chars >= 2 else "en"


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
    return mapping.get(dtype_name, torch.float16)
