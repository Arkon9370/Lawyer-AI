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
from typing import Callable

from core.config import ModelConfig

logger = logging.getLogger(__name__)
# Transformers changes PyTorch's default number type while it loads a model, and that setting is
# shared by every thread. Two models loading at once can end up with each other's type and fail.
# Importing Transformers from two threads at once can fail too, so hold this for both.
LOADING = threading.Lock()


class ModelContextError(ValueError):
    pass


class LocalLLM(ABC):
    runs_locally = True

    @abstractmethod
    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None) -> str:
        ...

    @abstractmethod
    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None):
        ...


class LazyLLM(LocalLLM):
    """Resolve a model only when a request actually needs generation."""

    def __init__(self, load: Callable[[], LocalLLM]):
        self.load = load

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None) -> str:
        return self.load().generate(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, system=system,
        )

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None):
        yield from self.load().stream(
            prompt, max_new_tokens=max_new_tokens, temperature=temperature, top_p=top_p, system=system,
        )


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

    def _generation_inputs(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, system: str | None):
        is_chat_model = bool(self.tokenizer.chat_template)
        if is_chat_model:
            from jinja2 import TemplateError

            user = {"role": "user", "content": prompt}
            messages = [{"role": "system", "content": system}, user] if system else [user]
            try:
                prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except TemplateError:
                if not system:
                    raise
                user["content"] = f"{system}\n\n{prompt}"
                prompt = self.tokenizer.apply_chat_template([user], tokenize=False, add_generation_prompt=True)
        else:
            if system:
                prompt = f"{system}\n\n{prompt}"
            prompt += "\nAssistant:"
        context_window = getattr(self.model.config, "max_position_embeddings", 4096)
        prompt_limit = context_window - max_new_tokens
        if prompt_limit < 1:
            raise ModelContextError("model.max_new_tokens must be smaller than the model context window.")
        inputs = self.tokenizer(
            prompt, return_tensors="pt", truncation=False,
            add_special_tokens=not is_chat_model,
        )
        if inputs.input_ids.shape[1] > prompt_limit:
            raise ModelContextError(
                "The prompt and requested output exceed this model’s context window. "
                "Reduce retrieved passages, shorten the question, or lower Max output tokens."
            )
        inputs = inputs.to(self.model.device)
        kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            repetition_penalty=1.1,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=top_p)
        return inputs, kwargs

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None) -> str:
        import torch

        inputs, kwargs = self._generation_inputs(prompt, max_new_tokens, temperature, top_p, system)
        with torch.no_grad():
            out = self.model.generate(**inputs, **kwargs)
        return self.tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None):
        from transformers import TextIteratorStreamer
        import torch

        inputs, kwargs = self._generation_inputs(prompt, max_new_tokens, temperature, top_p, system)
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


def import_llama_cpp():
    """Import llama-cpp-python. A CUDA build needs the CUDA libraries, which PyTorch
    ships but the system may not, so load PyTorch and retry when the first import fails."""
    try:
        import llama_cpp
    except (OSError, RuntimeError):
        import torch  # noqa: F401
        import llama_cpp
    return llama_cpp


class LlamaCppLLM(LocalLLM):
    """Run local GGUF models with the checkpoint's chat template when provided."""

    def __init__(self, cfg: ModelConfig):
        if not cfg.gguf_path:
            raise ValueError("Set model.gguf_path to a local GGUF model file.")
        path = Path(cfg.gguf_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"GGUF model file {str(path)!r} was not found. Check model.gguf_path.")
        try:
            llama_cpp = import_llama_cpp()
        except (ImportError, OSError, RuntimeError) as exc:
            raise RuntimeError(
                "Install a compatible llama-cpp-python build and its runtime libraries to use model.gguf_path."
            ) from exc
        offload = cfg.device != "cpu" and llama_cpp.llama_supports_gpu_offload()
        if cfg.device in {"cuda", "mps"} and not offload:
            raise RuntimeError("This llama-cpp-python build cannot offload to a GPU. Install a GPU build or select CPU.")
        try:
            self.llm = llama_cpp.Llama(model_path=str(path), n_ctx=4096, n_gpu_layers=-1 if offload else 0, verbose=False)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load GGUF model {str(path)!r}. Check GGUF compatibility. Details: {exc}"
            ) from exc
        metadata = self.llm.metadata
        self.chat_template = bool(metadata.get("tokenizer.chat_template"))
        self.disable_thinking = self.chat_template and metadata.get("general.architecture") == "qwen3"

    def _messages(self, prompt: str, system: str | None) -> list[dict[str, str]]:
        if self.disable_thinking:
            prompt += "\n/no_think"
        messages = [{"role": "system", "content": system}] if system else []
        return [*messages, {"role": "user", "content": prompt}]

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None) -> str:
        if self.chat_template:
            result = self.llm.create_chat_completion(
                messages=self._messages(prompt, system), max_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p,
            )
            answer = result["choices"][0]["message"].get("content") or ""
            if self.disable_thinking and "</think>" in answer:
                answer = answer.split("</think>", 1)[1]
            return answer.strip() if not (self.disable_thinking and answer.lstrip().startswith("<think>")) else ""
        if system:
            prompt = f"{system}\n\n{prompt}"
        out = self.llm(prompt + "\nAssistant:", max_tokens=max_new_tokens, temperature=temperature, top_p=top_p)
        return out["choices"][0]["text"].strip()

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None):
        if self.disable_thinking:
            yield self.generate(prompt, max_new_tokens, temperature, top_p, system=system)
            return
        if self.chat_template:
            for chunk in self.llm.create_chat_completion(
                messages=self._messages(prompt, system), max_tokens=max_new_tokens,
                temperature=temperature, top_p=top_p, stream=True,
            ):
                if text := chunk["choices"][0]["delta"].get("content"):
                    yield text
            return
        if system:
            prompt = f"{system}\n\n{prompt}"
        for chunk in self.llm(
            prompt + "\nAssistant:", max_tokens=max_new_tokens, temperature=temperature, top_p=top_p, stream=True
        ):
            yield chunk["choices"][0]["text"]


def load_llm(cfg: ModelConfig) -> LocalLLM:
    if cfg.gguf_path:
        return LlamaCppLLM(cfg)
    with LOADING:
        return TransformersLLM(cfg)
