"""Text generation and model discovery through supported provider APIs."""
from __future__ import annotations

import re
from typing import Literal

import httpx
from pydantic import BaseModel, Field, SecretStr

from models.loader import LocalLLM

Provider = Literal["openai", "anthropic", "gemini"]
PROVIDER_LABELS = {"openai": "OpenAI", "anthropic": "Anthropic", "gemini": "Gemini"}
BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
}
# Current models think before they answer, and that counts towards the output limit.
# Without extra room a short limit is used up before any answer text appears.
THINKING_ROOM = 4000
MODEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9._:-]{0,159}")


class ProviderCredentials(BaseModel):
    provider: Provider
    api_key: SecretStr = Field(min_length=1, max_length=2048)


class OnlineModel(ProviderCredentials):
    model: str = Field(min_length=1, max_length=160)
    share_uploads: bool = False


class ProviderError(Exception):
    def __init__(self, message: str, status: int = 502):
        super().__init__(message)
        self.status = status


def _request(credentials: ProviderCredentials, path: str, *, body=None, params=None) -> dict:
    provider = credentials.provider
    label = PROVIDER_LABELS[provider]
    key = credentials.api_key.get_secret_value().strip()
    if not key or not key.isascii() or any(char.isspace() or not char.isprintable() for char in key):
        raise ProviderError(f"Enter a valid {label} API key.", 422)
    headers = {"Authorization": f"Bearer {key}"} if provider == "openai" else {"x-api-key": key}
    if provider == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    if provider == "gemini":
        headers = {"x-goog-api-key": key}
    try:
        # Fixed HTTPS hosts. Redirects stay disabled so credentials cannot be forwarded.
        with httpx.Client(timeout=httpx.Timeout(75, connect=10), follow_redirects=False) as client:
            response = client.request(
                "POST" if body is not None else "GET", BASE_URLS[provider] + path,
                headers=headers, json=body, params=params,
            )
    except httpx.RequestError:
        raise ProviderError(f"Could not reach {label}. Check your connection and retry.") from None

    status = response.status_code
    if status in {401, 403}:
        raise ProviderError(f"{label} rejected the key or its permissions.", 422)
    if status in {402, 429}:
        raise ProviderError(f"Check your {label} API quota, billing, or rate limit.", status)
    if status == 400 and "API_KEY_INVALID" in response.text:  # Gemini reports a wrong key as a bad request
        raise ProviderError(f"{label} rejected the key or its permissions.", 422)
    if status in {400, 404, 422}:
        raise ProviderError(f"{label} could not accept this request. Check the model ID and generation settings.", 422)
    if not response.is_success:
        raise ProviderError(f"{label} is unavailable. Retry in a moment.")
    try:
        data = response.json()
    except ValueError:
        raise ProviderError(f"{label} returned an unreadable response.") from None
    if not isinstance(data, dict):
        raise ProviderError(f"{label} returned an unreadable response.")
    return data


def list_models(credentials: ProviderCredentials) -> list[dict]:
    provider = credentials.provider
    params = {"limit": 100} if provider == "anthropic" else {"pageSize": 100} if provider == "gemini" else None
    payload = _request(credentials, "/models", params=params)
    raw = payload.get("models" if provider == "gemini" else "data", [])
    models = []
    for entry in raw if isinstance(raw, list) else []:
        if not isinstance(entry, dict):
            continue
        if provider == "gemini":
            if "generateContent" not in entry.get("supportedGenerationMethods", []):
                continue
            name = entry.get("name")
            identifier = name.removeprefix("models/") if isinstance(name, str) else None
            label = entry.get("displayName")
        else:
            identifier = entry.get("id")
            label = entry.get("display_name")
        if not isinstance(identifier, str) or not MODEL_ID.fullmatch(identifier):
            continue
        if provider == "openai" and (
            not re.match(r"^(gpt-[4-9]|o[1-9])", identifier)
            or any(suffix in identifier for suffix in ("audio", "realtime", "transcribe", "search", "image", "tts"))
        ):
            continue
        if provider == "gemini" and any(suffix in identifier for suffix in ("tts", "-image", "robotics", "computer-use", "-live")):
            continue
        models.append({"id": identifier, "label": label if isinstance(label, str) and label else identifier})
    return models


class CloudLLM(LocalLLM):
    """One request's provider credentials and model selection."""

    runs_locally = False

    def __init__(self, config: OnlineModel):
        if not MODEL_ID.fullmatch(config.model):
            raise ProviderError("Enter a valid text model ID.", 422)
        self.config = config

    def generate(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None) -> str:
        config = self.config
        if config.provider == "openai":
            response = _request(config, "/responses", body={
                "model": config.model, "input": prompt, "max_output_tokens": max_new_tokens + THINKING_ROOM, "store": False,
                **({"instructions": system} if system else {}),
            })
            parts = [
                item.get("text", "")
                for message in response.get("output", []) if message.get("type") == "message"
                for item in message.get("content", []) if item.get("type") == "output_text"
            ]
        elif config.provider == "anthropic":
            # Current Claude models reject a request that sets temperature.
            response = _request(config, "/messages", body={
                "model": config.model, "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_new_tokens + THINKING_ROOM,
                **({"system": system} if system else {}),
            })
            if response.get("stop_reason") == "refusal":
                raise ProviderError("Claude declined to answer this question. Try different wording or read the passages directly.", 422)
            parts = [item.get("text", "") for item in response.get("content", []) if item.get("type") == "text"]
        else:
            response = _request(config, f"/models/{config.model}:generateContent", body={
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"maxOutputTokens": max_new_tokens + THINKING_ROOM, "temperature": temperature},
                **({"systemInstruction": {"parts": [{"text": system}]}} if system else {}),
            })
            candidates = response.get("candidates") or []
            parts = [
                item.get("text", "") for item in candidates[0].get("content", {}).get("parts", [])
                if not item.get("thought")
            ] if candidates else []
        answer = "\n".join(part for part in parts if isinstance(part, str) and part).strip()
        if not answer:
            raise ProviderError(
                f"{PROVIDER_LABELS[config.provider]} returned no answer text. Try a different model or a larger output limit."
            )
        return answer

    def stream(self, prompt: str, max_new_tokens: int, temperature: float, top_p: float, *, system: str | None = None):
        yield self.generate(prompt, max_new_tokens, temperature, top_p, system=system)
