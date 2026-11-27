"""Minimal OpenAI-compatible JSON client for map-only planning requests."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


class OpenAICompatibleMapClient:
    def __init__(self, base_url: str, model: str, api_key: str = "", timeout_s: float = 60.0):
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("base_url must be an HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query, or fragment")
        if not model.strip() or timeout_s <= 0:
            raise ValueError("model and positive timeout_s are required")
        self.url = _chat_url(base_url)
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)

    @classmethod
    def from_env(cls) -> "OpenAICompatibleMapClient":
        base_url = os.environ.get("CGPSN_LLM_BASE_URL", "").strip()
        model = os.environ.get("CGPSN_LLM_MODEL", "").strip()
        if not base_url or not model:
            raise ValueError("set CGPSN_LLM_BASE_URL and CGPSN_LLM_MODEL; API key is optional")
        return cls(base_url, model, os.environ.get("CGPSN_LLM_API_KEY", ""),
                   float(os.environ.get("CGPSN_LLM_TIMEOUT_S", "60")))

    def __call__(self, payload: dict) -> str:
        body = json.dumps({
            "model": self.model,
            "temperature": 0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": "Select a grounded navigation skill from the supplied map. Return JSON only."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Connection": "close"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.url, data=body, headers=headers, method="POST")
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                decoded = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            raise RuntimeError(f"LLM HTTP error {exc.code}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise RuntimeError("LLM connection failed") from exc
        try:
            content = decoded["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError("LLM response did not contain chat completion content") from exc
        if not isinstance(content, str):
            raise RuntimeError("LLM response content must be text")
        return content


def _chat_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/chat/completions"):
        return value
    if value.endswith("/v1"):
        return value + "/chat/completions"
    return value + "/v1/chat/completions"
