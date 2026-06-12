from __future__ import annotations

import argparse

from medical_llm_sft.infer.generation import TextGenerator


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with a base model plus optional LoRA adapter.")
    parser.add_argument("--adapter", default=None, help="Path to LoRA adapter, e.g. outputs/sft/final.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lang", default="auto", choices=["auto", "en", "zh"])
    parser.add_argument("--no-4bit", action="store_true", help="Disable 4-bit loading.")
    args = parser.parse_args()

    generator = TextGenerator(args.model, adapter=args.adapter, use_4bit=not args.no_4bit)
    generator.load()
    print("Medical LLM SFT chat. Type `exit` to quit.")
    while True:
        question = input("\nuser> ").strip()
        if question.lower() in {"exit", "quit"}:
            break
        if not question:
            continue
        answer = generator.generate(question, lang=args.lang)
        print(f"assistant> {answer}")


if __name__ == "__main__":
    main()

