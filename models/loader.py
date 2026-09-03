"""Model-agnostic local LLM interface.

The rest of the app talks to `LocalLLM`, not to transformers/PEFT/llama.cpp
directly. This is what makes it possible to swap LLaMA-3 for Qwen/Mistral,
or switch to a GGUF/llama.cpp CPU backend, without touching pipeline code.
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from core.config import ModelConfig

logger = logging.getLogger(__name__)


class LocalLLM(ABC):
    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        ...

    @abstractmethod
    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float):
        ...


class TransformersLLM(LocalLLM):
    """QLoRA/PEFT-adapted transformers backend (GPU, 4-bit)."""

    def __init__(self, cfg: ModelConfig):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        self.cfg = cfg
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
        self.tokenizer.pad_token = self.tokenizer.eos_token

        quant_kwargs = {}
        if cfg.quantization == "4bit":
            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model, device_map=cfg.device, **quant_kwargs
        )

        self.adapter_loaded = False
        try:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, cfg.adapter_dir)
            self.adapter_loaded = True
        except Exception as e:
            # IMPORTANT: report this loudly, don't silently serve the base
            # model while the UI implies a fine-tuned legal assistant.
            logger.warning(
                "LoRA adapter NOT loaded from %s (%s). Serving BASE model only. "
                "Legal-specific behavior/citation discipline from fine-tuning "
                "will be absent.",
                cfg.adapter_dir,
                e,
            )
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        import torch

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(
            self.model.device
        )
        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        return self.tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float):
        from transformers import TextIteratorStreamer
        import torch
        import threading

        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=4096).to(
            self.model.device
        )
        streamer = TextIteratorStreamer(self.tokenizer, skip_special_tokens=True)
        kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )
        thread = threading.Thread(target=self.model.generate, kwargs=kwargs)
        thread.start()
        for token in streamer:
            yield token


class LlamaCppLLM(LocalLLM):
    """CPU-friendly GGUF backend via llama-cpp-python. Portability path for
    users without a CUDA GPU. Not benchmarked here -- do that before making
    performance claims about it."""

    def __init__(self, cfg: ModelConfig):
        from llama_cpp import Llama

        if not cfg.gguf_path:
            raise ValueError("ModelConfig.gguf_path must be set for the llama.cpp backend")
        self.llm = Llama(model_path=cfg.gguf_path, n_ctx=4096)

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        out = self.llm(prompt, max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        return out["choices"][0]["text"].strip()

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float):
        for chunk in self.llm(
            prompt, max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stream=True
        ):
            yield chunk["choices"][0]["text"]


def load_llm(cfg: ModelConfig) -> LocalLLM:
    if cfg.gguf_path:
        return LlamaCppLLM(cfg)
    return TransformersLLM(cfg)
