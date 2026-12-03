"""Opt-in web search for displaying external research links."""
from __future__ import annotations

import os
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, Field, SecretStr

from core.schemas import WebHit, WebSearchResult

ENDPOINT = "https://api.langsearch.com/v1/web-search"
RESULT_LIMIT = 5


class WebSearchOptions(BaseModel):
    api_key: SecretStr | None = Field(default=None, max_length=2048)
    query: str | None = Field(default=None, max_length=600)


class WebSearchInputError(ValueError):
    pass


def has_configured_key() -> bool:
    return bool(os.environ.get("LANGSEARCH_API_KEY", "").strip())


def search_web(question: str, options: WebSearchOptions) -> WebSearchResult:
    query = (options.query or "").strip() or question
    if len(query) > 600:
        raise WebSearchInputError("Enter web search terms of at most 600 characters.")
    key = options.api_key.get_secret_value() if options.api_key else os.environ.get("LANGSEARCH_API_KEY", "")
    key = key.strip()
    if not key or not key.isascii() or not key.isprintable() or any(char.isspace() for char in key):
        raise WebSearchInputError("Enter a valid LangSearch API key.")

    try:
        with httpx.Client(timeout=10, follow_redirects=False) as client:
            response = client.post(ENDPOINT, headers={"Authorization": f"Bearer {key}"}, json={
                "query": query, "count": RESULT_LIMIT,
            })
    except httpx.RequestError:
        return WebSearchResult(error="Could not reach LangSearch. Check your connection and try again.")
    if response.status_code in (401, 403):
        return WebSearchResult(error="LangSearch rejected the API key or its permissions.")
    if response.status_code == 429:
        return WebSearchResult(error="LangSearch reached its rate limit. Try again later.")
    if not response.is_success:
        return WebSearchResult(error="LangSearch could not complete this request.")

    try:
        payload = response.json()
    except ValueError:
        return WebSearchResult(error="LangSearch returned an unreadable response.")
    if not isinstance(payload, dict):
        return WebSearchResult(error="LangSearch returned an unreadable response.")
    code = str(payload.get("code"))
    if code in ("401", "403"):
        return WebSearchResult(error="LangSearch rejected the API key or its permissions.")
    if code == "429":
        return WebSearchResult(error="LangSearch reached its rate limit. Try again later.")
    if code != "200":
        return WebSearchResult(error="LangSearch could not complete this request.")
    data = payload.get("data")
    web = data.get("webPages") if isinstance(data, dict) else None
    items = web.get("value", []) if isinstance(web, dict) else []
    hits = []
    seen = set()
    for item in items if isinstance(items, list) else []:
        if not isinstance(item, dict):
            continue
        title, url, snippet = (item.get(field) for field in ("name", "url", "snippet"))
        if not isinstance(title, str) or not title.strip() or not isinstance(url, str) or len(url) > 2048:
            continue
        try:
            target = urlsplit(url)
            if target.scheme not in {"http", "https"} or not target.hostname or target.username is not None:
                continue
        except ValueError:
            continue
        if url in seen:
            continue
        seen.add(url)
        hits.append(WebHit(title=title.strip()[:300], url=url, snippet=snippet[:1000] if isinstance(snippet, str) else ""))
        if len(hits) == RESULT_LIMIT:
            break
    return WebSearchResult(hits=hits)
