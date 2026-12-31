"""LoRA fine-tuning with assistant-only loss and held-out evaluation."""
from __future__ import annotations

import math
import random
from pathlib import Path
from threading import Event

from models.loader import LOADING
from training import exam
from training.data import Example, split_examples


class TrainingCancelled(Exception):
    pass


def encode_example(tokenizer, example: Example, max_length: int):
    user = {"role": "user", "content": example.prompt}
    prefix = tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(
        [user, {"role": "assistant", "content": example.answer}], tokenize=False, add_generation_prompt=False,
    )
    if not full.startswith(prefix):
        raise ValueError("This model's chat template does not support the training format.")
    encoded = tokenizer(
        full, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_length + 1,
    )
    ids = encoded["input_ids"]
    if len(ids) > max_length:
        return None
    labels = [
        token if start >= len(prefix) and end > start else -100
        for token, (start, end) in zip(ids, encoded["offset_mapping"])
    ]
    return (ids, labels) if any(token != -100 for token in labels) else None


def train_adapter(base: str, rows: list[Example], output: Path, job, cancel: Event, update) -> dict:
    with LOADING:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model
        from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

    def check_cancel():
        if cancel.is_set():
            raise TrainingCancelled

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() and job.device != "cpu" else "cpu"
    if device == "cuda":
        available, _ = torch.cuda.mem_get_info()
        if available < 2 * 1024**3:
            raise ValueError("CUDA needs at least 2 GiB of free VRAM for these training jobs. Try CPU or free GPU memory.")
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    update(phase="preparing", device=device)
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, trust_remote_code=False)
    if not tokenizer.chat_template or not tokenizer.is_fast:
        raise ValueError("Choose a supported instruction model with a fast chat tokenizer.")
    train, validation = split_examples(rows)
    train_tokens = [item for row in train if (item := encode_example(tokenizer, row, job.sequence_length)) is not None]
    eval_tokens = [item for row in validation if (item := encode_example(tokenizer, row, job.sequence_length)) is not None]
    if not train_tokens or not eval_tokens:
        raise ValueError("Increase sequence length or choose shorter examples. Both splits need usable rows.")
    check_cancel()
    options = {"torch_dtype": dtype}
    if hasattr(PreTrainedModel, "set_use_kernels"):
        options["use_kernels"] = False
    with LOADING:
        model = AutoModelForCausalLM.from_pretrained(
            base, local_files_only=True, trust_remote_code=False, use_safetensors=True, **options,
        ).to(device)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q_proj", "v_proj"],
    ))
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=job.learning_rate)

    def loss(example):
        ids, labels = example
        value = model(
            input_ids=torch.tensor([ids], device=device),
            labels=torch.tensor([labels], device=device),
        ).loss
        if not math.isfinite(value.item()):
            raise ValueError("Training produced a non-finite loss. Try a lower learning rate.")
        return value

    def evaluate():
        model.eval()
        total = tokens = 0
        with torch.no_grad():
            for example in eval_tokens:
                check_cancel()
                count = sum(label != -100 for label in example[1])
                total += loss(example).item() * count
                tokens += count
        return total / tokens

    def answer(prompt: str) -> str:
        check_cancel()
        text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, add_special_tokens=False, return_tensors="pt").to(device)
        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=48, do_sample=False, use_cache=True,
                                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id)
        return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    steps = min(job.max_steps, job.epochs * len(train_tokens))
    update(phase="evaluating", steps=steps, step=0)
    before = evaluate()
    exam_before = exam.sit(answer, validation)
    randomizer = random.Random(42)
    order = list(range(len(train_tokens)))
    model.train()
    for step in range(1, steps + 1):
        check_cancel()
        if (step - 1) % len(order) == 0:
            randomizer.shuffle(order)
        value = loss(train_tokens[order[(step - 1) % len(order)]])
        value.backward()
        torch.nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        update(phase="training", step=step, training_loss=round(value.item(), 5))
    update(phase="evaluating")
    after = evaluate()
    exam_after = exam.sit(answer, validation)
    check_cancel()
    model.save_pretrained(output, safe_serialization=True)
    return {
        "steps": steps, "training_rows": len(train_tokens), "evaluation_rows": len(eval_tokens),
        "skipped_overlength": len(rows) - len(train_tokens) - len(eval_tokens),
        "evaluation_loss_before": round(before, 5), "evaluation_loss_after": round(after, 5),
        "exam_before": exam_before, "exam_after": exam_after, "verdict": exam.verdict(exam_before, exam_after),
    }
