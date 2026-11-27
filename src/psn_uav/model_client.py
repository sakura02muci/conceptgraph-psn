"""Credential-free OpenAI-compatible HTTP client.

The caller provides the endpoint, model, and optional key through environment
variables or a local JSON config. This module never logs headers or secrets.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import math
import os
from pathlib import Path
import re
import time
from http.client import RemoteDisconnected
from typing import Any, Callable, Mapping, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from urllib.parse import urlsplit
from .prompts import NAVIGATION_PROMPT, SYNTHESIS_PROMPT


class TransientModelError(RuntimeError):
    """A provider response that is safe to retry."""


class ModelRequestError(RuntimeError):
    """Transport has already applied its retry policy; do not retry in planners."""

    def __init__(self, message: str, *, retryable: bool, status_code: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelClientConfig:
    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout_s: Optional[float] = None
    max_tokens: Optional[int] = None
    json_mode: bool = False
    max_retries: Optional[int] = None
    retry_backoff_s: float = 1.5
    token_param: str = "max_tokens"
    reasoning: Optional[bool] = None
    user_agent: str = "conceptgraph-psn/0.1"

    def __post_init__(self):
        parsed = urlsplit(self.base_url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise ValueError("base_url must be an HTTP(S) URL")
        if parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError("base_url must not contain credentials, query parameters or fragments")
        if not self.model.strip():
            raise ValueError("model must not be empty")
        if self.timeout_s is not None and (not math.isfinite(self.timeout_s) or self.timeout_s <= 0):
            raise ValueError("timeout_s must be positive and finite")
        if self.max_tokens is not None and (isinstance(self.max_tokens, bool) or not isinstance(self.max_tokens, int) or self.max_tokens <= 0):
            raise ValueError("max_tokens must be a positive integer")
        if not isinstance(self.json_mode, bool):
            raise ValueError("json_mode must be a boolean")
        if self.max_retries is not None and (isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0):
            raise ValueError("max_retries must be a non-negative integer")
        if not math.isfinite(self.retry_backoff_s) or self.retry_backoff_s < 0:
            raise ValueError("retry_backoff_s must be non-negative and finite")
        if self.token_param not in ("max_tokens", "max_completion_tokens"):
            raise ValueError("token_param must be max_tokens or max_completion_tokens")
        if self.reasoning is not None and not isinstance(self.reasoning, bool):
            raise ValueError("reasoning must be a boolean")
        if (not isinstance(self.user_agent, str) or not self.user_agent.strip()
                or any(ord(char) < 32 or ord(char) > 126 for char in self.user_agent)):
            raise ValueError("user_agent must be a non-empty printable ASCII header value")

    @classmethod
    def from_env(cls) -> "ModelClientConfig":
        base_url = os.environ.get("PSN_UAV_LLM_BASE_URL", "").strip()
        model = os.environ.get("PSN_UAV_LLM_MODEL", "").strip()
        if not base_url or not model:
            raise ValueError(
                "set PSN_UAV_LLM_BASE_URL and PSN_UAV_LLM_MODEL; "
                "PSN_UAV_LLM_API_KEY is optional for local servers"
            )
        return cls(
            base_url=base_url,
            model=model,
            api_key=os.environ.get("PSN_UAV_LLM_API_KEY", ""),
            timeout_s=float(os.environ["PSN_UAV_LLM_TIMEOUT_S"]) if os.environ.get("PSN_UAV_LLM_TIMEOUT_S") else None,
            user_agent=os.environ.get("PSN_UAV_LLM_USER_AGENT", "conceptgraph-psn/0.1"),
        )

    @classmethod
    def from_json(cls, path) -> "ModelClientConfig":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            base_url=str(payload["base_url"]),
            model=str(payload["model"]),
            api_key=str(payload.get("api_key", "")),
            timeout_s=float(payload["timeout_s"]) if payload.get("timeout_s") is not None else None,
            max_tokens=payload.get("max_tokens"),
            json_mode=payload.get("json_mode", False),
            max_retries=payload.get("max_retries"),
            retry_backoff_s=float(payload.get("retry_backoff_s", 1.5)),
            token_param=str(payload.get("token_param", "max_tokens")),
            reasoning=payload.get("reasoning"),
            user_agent=payload.get("user_agent", "conceptgraph-psn/0.1"),
        )


def chat_completions_url(base_url: str) -> str:
    url = base_url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return url + "/chat/completions"
    return url + "/v1/chat/completions"


def multimodal_content(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Serialize JSON fields and lift encoded images into message parts."""
    images: list[dict[str, Any]] = []

    def prepare(value: Any, label: str = "payload") -> Any:
        if isinstance(value, Mapping):
            if value.get("encoding") == "base64":
                mime = value.get("mime_type", "image/png")
                images.extend([
                    {"type": "text", "text": label},
                    {"type": "image_url", "image_url": {
                        "url": f"data:{mime};base64,{value['data']}"
                    }},
                ])
                return {"image_label": label}
            return {key: prepare(item, f"{label}.{key}") for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [prepare(item, f"{label}[{index}]") for index, item in enumerate(value)]
        return value

    text_payload = json.dumps(prepare(payload), ensure_ascii=False, allow_nan=False)
    return [{"type": "text", "text": text_payload}] + images


class OpenAICompatibleClient:
    """Callable request function for ``JsonDecisionBackend``/REFLECT."""

    def __init__(
        self,
        config: ModelClientConfig,
        *,
        opener: Callable[..., Any] = urlopen,
    ) -> None:
        self.config = config
        self.opener = opener
        self.last_diagnostics: dict[str, Any] = {}

    def _safe(self, value: Any) -> str:
        text = str(value)
        if self.config.api_key:
            text = text.replace(self.config.api_key, "[REDACTED]")
        return re.sub(r"sk-[A-Za-z0-9_-]{8,}", "[REDACTED]", text)[:1000]

    def __call__(self, payload: Mapping[str, Any]) -> str:
        request_body = {
            "model": self.config.model,
            "messages": self._messages(payload),
            "stream": False,
        }
        if self.config.max_tokens is not None:
            request_body[self.config.token_param] = self.config.max_tokens
        if self.config.json_mode:
            request_body["response_format"] = {"type": "json_object"}
        if self.config.reasoning is False:
            # Some gateways expose reasoning as a top-level switch; disabling it
            # avoids spending the response budget before any final content.
            request_body["reasoning_effort"] = "none"
            request_body["reasoning"] = {"enabled": False, "exclude": True}
        body = json.dumps(request_body, ensure_ascii=False).encode("utf-8")
        text_parts = [
            part.get("text", "") for message in request_body["messages"]
            for part in (message.get("content", []) if isinstance(message.get("content"), list) else [])
            if isinstance(part, Mapping) and part.get("type") == "text"
        ]
        image_base64_chars = sum(
            len(str(part.get("image_url", {}).get("url", "")).partition(",")[2])
            for message in request_body["messages"]
            for part in (message.get("content", []) if isinstance(message.get("content"), list) else [])
            if isinstance(part, Mapping) and part.get("type") == "image_url"
        )
        request_stats = {
            "request_bytes": len(body),
            "text_chars": sum(map(len, text_parts)),
            "image_base64_chars": image_base64_chars,
        }
        # Some OpenAI-compatible gateways omit a reliable response length and
        # keep HTTP/1.1 connections alive after writing the JSON body.  The
        # client reads the complete response synchronously, so ask the gateway
        # to close this short-lived request explicitly instead of waiting for
        # an idle keep-alive timeout.
        headers = {
            "Content-Type": "application/json",
            "Connection": "close",
            # Explicitly identify this client instead of urllib's runtime-
            # dependent default. Some compatible gateways handle them differently.
            "User-Agent": self.config.user_agent,
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        attempt = 0
        failures: list[dict[str, Any]] = []
        started = time.monotonic()
        while True:
            # Build a fresh Request for every attempt.  urllib request objects
            # may retain state after a failed TLS handshake or partial write.
            request = Request(
                chat_completions_url(self.config.base_url),
                data=body,
                headers=headers,
                method="POST",
            )
            status_code = None
            try:
                with self.opener(request, timeout=self.config.timeout_s) as response:
                    raw = response.read()
                    decoded, transport = self._decode_response(raw)
                content = self._content(decoded)
                self.last_diagnostics = {
                    "attempts": attempt + 1, "retry_count": attempt,
                    "elapsed_s": round(time.monotonic() - started, 3),
                    "failures": failures[-20:],
                    "finish_reason": decoded["choices"][0].get("finish_reason"),
                    "usage": decoded.get("usage"),
                    "user_agent": self.config.user_agent,
                    **transport,
                    **request_stats,
                }
                return content
            except HTTPError as exc:
                # Expose the gateway's redacted error detail instead of
                # silently replacing an unavailable model with a heuristic.
                status_code = exc.code
                retryable = exc.code in (408, 409, 425, 429) or exc.code >= 500
                detail = self._safe(exc.read(4096).decode("utf-8", errors="replace"))
                error = f"LLM HTTP error {exc.code}: {detail}"
                if not retryable:
                    self.last_diagnostics = {
                        "attempts": attempt + 1, "retryable": False,
                        "status_code": status_code, "message": error,
                        "user_agent": self.config.user_agent, **request_stats,
                    }
                    raise ModelRequestError(error, retryable=False, status_code=status_code) from exc
            except TransientModelError as exc:
                error = self._safe(exc)
            except (URLError, TimeoutError, RemoteDisconnected, ConnectionResetError, OSError) as exc:
                error = "LLM connection failed: " + self._safe(getattr(exc, "reason", exc))
            failures.append({"attempt": attempt + 1, "message": error})
            failures = failures[-20:]
            self.last_diagnostics = {"attempts": attempt + 1, "failures": failures,
                                     "user_agent": self.config.user_agent,
                                     **request_stats}
            if self.config.max_retries is not None and attempt >= self.config.max_retries:
                raise ModelRequestError(error, retryable=True, status_code=status_code)
            logger.warning("LLM attempt %d failed; retrying without fallback: %s", attempt + 1, error)
            time.sleep(min(30.0, self.config.retry_backoff_s * (2 ** min(attempt, 5))))
            attempt += 1

    def _decode_response(self, raw: bytes) -> tuple[Mapping[str, Any], dict[str, Any]]:
        """Accept JSON and complete chat-completion envelopes carried in SSE.

        The configured gateway sometimes labels a complete non-streaming
        completion as ``event: error``. Trust its validated completion fields,
        not that label; never recover partial text from a real error event.
        """
        text = raw.decode("utf-8-sig", errors="replace")
        try:
            decoded = json.loads(text)
        except ValueError:
            envelopes = []
            events = []
            for block in re.split(r"\r?\n\r?\n", text):
                lines = block.splitlines()
                data = "\n".join(line[5:].lstrip() for line in lines if line.startswith("data:"))
                if not data or data == "[DONE]":
                    continue
                try:
                    item = json.loads(data)
                except ValueError as exc:
                    raise TransientModelError("LLM returned malformed SSE data") from exc
                if isinstance(item, Mapping) and item.get("error"):
                    raise TransientModelError("LLM provider error: " + self._safe(item["error"]))
                # Only accept a full, finished completion. Incremental deltas
                # and error messages must be retried, never executed.
                choices = item.get("choices") if isinstance(item, Mapping) else None
                if (isinstance(choices, list) and choices
                        and isinstance(choices[0], Mapping)
                        and choices[0].get("finish_reason") == "stop"
                        and isinstance(choices[0].get("message"), Mapping)):
                    envelopes.append(item)
                    events.extend(line[6:].strip() for line in lines if line.startswith("event:"))
                else:
                    raise TransientModelError("LLM SSE event has no finished chat completion")
            if envelopes:
                return envelopes[-1], {"response_transport": "sse_completion", "sse_events": events}
            raise TransientModelError(
                f"LLM returned non-JSON HTTP body (bytes={len(raw)}, "
                f"preview={self._safe(text[:250] + ' ... ' + text[-650:])!r})"
            )
        if not isinstance(decoded, Mapping):
            raise TransientModelError("LLM response must be an object")
        if decoded.get("error"):
            raise TransientModelError("LLM provider error: " + self._safe(decoded["error"]))
        return decoded, {"response_transport": "json"}

    @staticmethod
    def _messages(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        kind = payload.get("kind", "uav_navigation_plan")
        if kind == "uav_skill_reflection":
            instruction = (
                "You are the UAV skill REFLECT module. Return JSON only. "
                "Set apply=true only when a bounded replacement action list is justified. "
                "Schema: {apply:boolean, reason:string, actions:[{name:string}]}. "
                "Use only allowed_actions and respect max_actions. Actions have fixed step sizes."
            )
        elif kind == "conceptgraph_psn_uav_decision":
            instruction = (
                "You control a UAV using the current RGB image and aligned metric-depth image. "
                "Return JSON only with skill, target_id, region_id, and reason. Choose one "
                "allowlisted high-level skill and copy IDs exactly from the request. "
                "Depth colors: blue is near (0.2 m), red is far (20 m), black is invalid. "
                "inspect_global_graph is a tool request; after receiving the graph, choose "
                "a normal navigation skill. Never invent objects, IDs, coordinates, or routes."
            )
        elif kind == "uav_offline_synthesis":
            instruction = SYNTHESIS_PROMPT
        elif payload.get("max_actions") == 1:
            instruction = NAVIGATION_PROMPT
        else:
            instruction = (
                "You are the UAV navigation planner. Return JSON only. "
                "Choose safe allowlisted actions from the observation. "
                "Schema: {actions:[{name:string}]}. "
                "Use stop only as the final action and respect max_actions. "
                "Do not use stop when the target is not visibly confirmed; when uncertain, "
                "continue with a bounded movement or turn so a later observation can be used. "
                "Actions have fixed step sizes given in action_settings. "
                "RGB views follow camera_order; depth summaries are in metres. "
                "available_skills may include progress_only experiences: use their "
                "action patterns as tentative guidance, not as guaranteed complete routes. "
                "demonstration experiences are train-time A* prefixes; adapt them to "
                "the current visual observation rather than replaying them blindly. "
                "The pose is ProjectAirSim NED [x,y,z,qx,qy,qz,qw]."
            )
        return [
            {"role": "system", "content": instruction},
            {"role": "user", "content": multimodal_content(payload)},
        ]

    @staticmethod
    def _content(response: Mapping[str, Any]) -> str:
        try:
            choice = response["choices"][0]
            message = choice["message"]
            content = message.get("content")
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise TransientModelError("LLM response has no choices[0].message.content") from exc
        if isinstance(content, str):
            if not content.strip():
                finish = choice.get("finish_reason")
                fields = sorted(str(key) for key in message.keys())
                refusal = message.get("refusal")
                raise TransientModelError(
                    "LLM response content is empty "
                    f"(finish_reason={finish!r}, message_fields={fields!r}, "
                    f"refusal={str(refusal)[:120]!r})"
                )
            return content
        if isinstance(content, list):
            text = "".join(
                item["text"] for item in content
                if isinstance(item, Mapping) and isinstance(item.get("text"), str)
            )
            if text.strip():
                return text
        raise TransientModelError("LLM response content is empty or not text")
