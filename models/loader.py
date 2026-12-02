"""Model-agnostic local LLM interface.

The rest of the app talks to `LocalLLM`, not to transformers/PEFT/llama.cpp
directly. This is what makes it possible to swap LLaMA-3 for Qwen/Mistral,
or switch to a GGUF/llama.cpp CPU backend, without touching pipeline code.
"""
from __future__ import annotations

import logging
import threading
from abc import ABC, abstractmethod
from pathlib import Path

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
    """Transformers backend with optional CUDA quantization and a PEFT adapter."""

    def __init__(self, cfg: ModelConfig):
        self.cfg = cfg
        try:
            import torch
            import transformers
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Install compatible PyTorch and Transformers builds with `pip install torch transformers`. "
                f"Details: {exc}"
            ) from exc

        if cfg.device not in ("auto", "cuda", "mps", "cpu"):
            raise ValueError(f"Invalid model.device {cfg.device!r}. Use auto, cuda, mps, or cpu.")
        if cfg.quantization not in ("4bit", "8bit", "none"):
            raise ValueError(f"Invalid model.quantization {cfg.quantization!r}. Use 4bit, 8bit, or none.")

        device = cfg.device
        cuda_available = torch.cuda.is_available()
        mps = getattr(torch.backends, "mps", None)
        mps_available = mps is not None and mps.is_available()
        if device == "auto":
            device = "cuda" if cuda_available else "mps" if mps_available else "cpu"
        if (device == "cuda" and not cuda_available) or (device == "mps" and not mps_available):
            raise RuntimeError(
                f"PyTorch cannot use the requested {device} device. Check your PyTorch build and hardware, "
                "or set model.device to auto or cpu."
            )

        quantization = cfg.quantization
        if device != "cuda" and quantization != "none":
            logger.warning(
                "Using unquantized inference on %s. Requested %s quantization requires CUDA in this loader.",
                device,
                quantization,
            )
            quantization = "none"

        load_kwargs = {"torch_dtype": torch.float32 if device == "cpu" else torch.float16}
        if hasattr(getattr(transformers, "PreTrainedModel", None), "set_use_kernels"):
            # Recent Transformers releases can try to fetch optional Hub kernels on CUDA.
            load_kwargs["use_kernels"] = False
        if quantization != "none":
            try:
                from transformers import BitsAndBytesConfig

                if quantization == "4bit":
                    quant_config = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                else:
                    quant_config = BitsAndBytesConfig(load_in_8bit=True)
            except (ImportError, ValueError) as exc:
                raise RuntimeError(
                    "Install CUDA-compatible bitsandbytes and accelerate, or set model.quantization to none."
                ) from exc
            load_kwargs.update(quantization_config=quant_config, device_map={"": device})

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **load_kwargs)
            if quantization == "none":
                self.model.to(device)
        except Exception as exc:
            hint = "Check the local model path or Hugging Face model ID, access, and available memory."
            if quantization != "none":
                hint += " Check CUDA, bitsandbytes, and accelerate compatibility or set model.quantization to none."
            raise RuntimeError(f"Could not load {cfg.base_model!r} on {device}. {hint} Details: {exc}") from exc

        self.adapter_loaded = False
        if cfg.adapter_dir and Path(cfg.adapter_dir).is_dir():
            try:
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(self.model, cfg.adapter_dir)
                self.adapter_loaded = True
            except Exception as exc:
                raise RuntimeError(f"Could not load the LoRA adapter at {cfg.adapter_dir!r}: {exc}") from exc
        elif cfg.adapter_dir and cfg.adapter_dir != ModelConfig().adapter_dir:
            raise FileNotFoundError(f"LoRA adapter directory {cfg.adapter_dir!r} was not found.")
        self.model.eval()

    def _generation_inputs(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float):
        is_chat_model = bool(self.tokenizer.chat_template)
        if is_chat_model:
            prompt = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True,
            )
        else:
            prompt += "\nAssistant:"
        context_window = getattr(self.model.config, "max_position_embeddings", 4096)
        prompt_limit = min(4096, context_window - max_new_tokens)
        if prompt_limit < 1:
            raise ValueError("model.max_new_tokens must be smaller than the model context window.")
        self.tokenizer.truncation_side = "left"
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=True, max_length=prompt_limit,
            add_special_tokens=not is_chat_model,
        ).to(self.model.device)
        kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=top_p)
        return inputs, kwargs

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        import torch

        inputs, kwargs = self._generation_inputs(prompt, max_new_tokens, temperature, top_p)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        return self.tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float):
        from transformers import TextIteratorStreamer
        import torch

        inputs, kwargs = self._generation_inputs(prompt, max_new_tokens, temperature, top_p)
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        generation_error = None

        def generate_in_thread():
            nonlocal generation_error
            try:
                with torch.no_grad():
                    self.model.generate(**inputs, **kwargs, streamer=streamer)
            except Exception as exc:
                generation_error = exc
                streamer.on_finalized_text("", stream_end=True)

        thread = threading.Thread(target=generate_in_thread)
        thread.start()
        yield from streamer
        thread.join()
        if generation_error is not None:
            raise generation_error


class LlamaCppLLM(LocalLLM):
    """CPU-friendly GGUF backend via llama-cpp-python."""

    def __init__(self, cfg: ModelConfig):
        if not cfg.gguf_path:
            raise ValueError("Set model.gguf_path to a local GGUF model file.")
        path = Path(cfg.gguf_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model file {str(path)!r} was not found. Check model.gguf_path.")
        try:
            from llama_cpp import Llama
        except (ImportError, OSError) as exc:
            raise RuntimeError("Install a compatible `llama-cpp-python` build to use model.gguf_path.") from exc
        try:
            self.llm = Llama(model_path=str(path), n_ctx=4096)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load GGUF model {str(path)!r}. Check GGUF compatibility. Details: {exc}"
            ) from exc

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float) -> str:
        out = self.llm(prompt + "\nAssistant:", max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        return out["choices"][0]["text"].strip()

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float):
        for chunk in self.llm(
            prompt + "\nAssistant:", max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stream=True
        ):
            yield chunk["choices"][0]["text"]


def load_llm(cfg: ModelConfig) -> LocalLLM:
    if cfg.gguf_path:
        return LlamaCppLLM(cfg)
    return TransformersLLM(cfg)
