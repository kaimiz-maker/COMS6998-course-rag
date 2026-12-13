"""Fit a 4-bit QLoRA adapter on cited course-tutor examples."""

import argparse
import math
from pathlib import Path

from local_tutor import BASE_MODEL, BASE_REVISION, load_base, prompt_messages
from rag import read_jsonl

MAX_TOKENS = 1024


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--cache", type=Path, default=Path(".rag-cache/models"))
    args = parser.parse_args()
    if args.epochs < 1 or args.output.exists():
        parser.error("Use a positive epoch count and a new output directory")

    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

    torch.manual_seed(42)
    tokenizer, model = load_base(args.cache, quantized=True)
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(
        model,
        LoraConfig(
            r=8,
            lora_alpha=16,
            lora_dropout=0.05,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
    )
    model.config.use_cache = False
    model.print_trainable_parameters()
    examples = []
    for item in read_jsonl(args.data):
        prompt = tokenizer.apply_chat_template(
            prompt_messages(item["question"], item["sources"]),
            tokenize=False,
            add_generation_prompt=True,
        )
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        response_ids = tokenizer.encode(item["answer"], add_special_tokens=False) + [
            tokenizer.eos_token_id
        ]
        if len(prompt_ids) + len(response_ids) > MAX_TOKENS:
            parser.error(f"Training example exceeds {MAX_TOKENS:,} tokens")
        examples.append((prompt_ids, response_ids))
    if not examples:
        parser.error("Supply at least one training example")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=2e-4)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for index in torch.randperm(len(examples)).tolist():
            prompt_ids, response_ids = examples[index]
            tokens = torch.tensor([prompt_ids + response_ids], device="cuda")
            # -100 masks the prompt, so the loss covers only the answer tokens.
            labels = torch.tensor([[-100] * len(prompt_ids) + response_ids], device="cuda")
            loss = model(input_ids=tokens, labels=labels).loss
            if not math.isfinite(loss.item()):
                raise RuntimeError("Training produced a non-finite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total += loss.item()
        print(f"epoch={epoch + 1} mean_training_loss={total / len(examples):.4f}", flush=True)
    model.peft_config["default"].base_model_name_or_path = BASE_MODEL
    model.peft_config["default"].revision = BASE_REVISION
    model.save_pretrained(args.output, save_embedding_layers=False)
    tokenizer.save_pretrained(args.output)


if __name__ == "__main__":
    main()
