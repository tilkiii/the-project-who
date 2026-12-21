"""
OpenAI-compatible LLM and Embedding provider for who??.
Handles OpenAI, Groq, DeepSeek, OpenRouter, Mistral, Ollama, and vLLM.
Uses httpx directly without external heavy dependencies.
"""

from __future__ import annotations

import base64
import os
import re
import time
from typing import Any, Dict, List, Optional

import httpx

from who.providers.base import BaseLLMProvider, provider_timeout
from who.utils.logger import get_logger

logger = get_logger("who.providers.openai_compatible")

_MAX_RETRIES = 2


class OpenAICompatibleProvider(BaseLLMProvider):
    """Generic provider for any OpenAI-compatible API (OpenAI, Groq, DeepSeek, Ollama, etc.)."""

    def __init__(
        self,
        provider_id: str,
        display_name: str,
        env_keys: List[str],
        base_url: str,
        default_model: str,
        default_embedding_model: str = "",
        requires_api_key: bool = True,
        extra_headers: Optional[Dict[str, str]] = None,
    ) -> None:
        self.provider_id = provider_id
        self.display_name = display_name
        self.env_keys = env_keys
        self._default_base_url = base_url
        self.default_model = default_model
        self.default_embedding_model = default_embedding_model
        self.requires_api_key = requires_api_key
        self.extra_headers = extra_headers or {}

    def _get_api_key(self) -> Optional[str]:
        for k in self.env_keys:
            val = os.getenv(k, "").strip()
            if val:
                return val
        return None

    def _get_base_url(self) -> str:
        # Check custom base url env var (e.g. OPENAI_API_BASE, OLLAMA_API_BASE)
        env_base = os.getenv(f"{self.provider_id.upper()}_API_BASE")
        if env_base and env_base.strip():
            cleaned = env_base.strip().rstrip("/")
            if self.provider_id in ("ollama", "vllm") and not cleaned.endswith("/v1"):
                return f"{cleaned}/v1"
            return cleaned
        if self.provider_id == "openai":
            alt = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE")
            if alt and alt.strip():
                return alt.strip().rstrip("/")
        return self._default_base_url.rstrip("/")

    @property
    def is_local(self) -> bool:
        """True for servers on the user's own machine (Ollama, vLLM): no API key, no cloud."""
        return not self.requires_api_key

    def _timeout(self) -> float:
        """Seconds to wait for an answer; a local model may first have to be loaded into memory."""
        return provider_timeout(300.0 if self.is_local else 60.0)

    def _post(self, endpoint: str, payload: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        """
        POST with two retries on rate limits and server errors, and a clear message on failure.

        Newer OpenAI models reject `max_tokens` and a custom `temperature`; the request is then repeated
        with the parameters they accept.
        """
        payload = dict(payload)
        retries = 0
        with httpx.Client(timeout=httpx.Timeout(self._timeout(), connect=10.0)) as client:
            while True:
                try:
                    resp = client.post(endpoint, json=payload, headers=headers)
                except httpx.ConnectError as exc:
                    hint = " Is it running? Start it with `ollama serve`." if self.provider_id == "ollama" else ""
                    raise RuntimeError(f"Cannot connect to {self.display_name} at {self._get_base_url()}.{hint}") from exc
                except httpx.TimeoutException as exc:
                    raise RuntimeError(
                        f"{self.display_name} did not answer within {self._timeout():.0f}s "
                        "(set WHO_PROVIDER_TIMEOUT to wait longer)."
                    ) from exc
                if resp.status_code < 400:
                    return resp.json()
                detail = self._error_detail(resp)
                if resp.status_code == 400 and self._adapt_payload(payload, detail):
                    continue
                if (resp.status_code == 429 or resp.status_code >= 500) and retries < _MAX_RETRIES:
                    retries += 1
                    time.sleep(self._retry_delay(resp, retries))
                    continue
                raise RuntimeError(self._error_message(resp.status_code, detail, str(payload.get("model", ""))))

    def _reasoning(self, model: str) -> Dict[str, Any]:
        """gpt-6-luna reasons by default, which is slow and uses up the token limit; no other service gets the field."""
        return {"reasoning_effort": "none"} if self.provider_id == "openai" and model.startswith("gpt-6-luna") else {}

    @staticmethod
    def _adapt_payload(payload: Dict[str, Any], detail: str) -> bool:
        """Adjust parameters the model says it does not support; False when there is nothing to adjust."""
        low = detail.lower()
        if "reasoning_effort" in low and "temperature" not in low and "reasoning_effort" in payload:
            payload.pop("reasoning_effort")
            return True
        if "max_completion_tokens" in low and "max_tokens" in payload:
            payload["max_completion_tokens"] = payload.pop("max_tokens")
            return True
        if "temperature" in low and "temperature" in payload:
            payload.pop("temperature")
            return True
        return False

    @staticmethod
    def _retry_delay(resp: httpx.Response, attempt: int) -> float:
        try:
            wait = float(resp.headers.get("retry-after", ""))
        except ValueError:
            wait = float(2**attempt)
        return max(0.0, min(wait, 20.0))

    @staticmethod
    def _error_detail(resp: httpx.Response) -> str:
        try:
            err = resp.json().get("error", "")
            text = err.get("message", "") if isinstance(err, dict) else str(err)
        except Exception:
            text = resp.text
        return " ".join(str(text).split())[:300]

    def _error_message(self, status: int, detail: str, model: str) -> str:
        key = self._get_api_key()
        if key:
            detail = detail.replace(key, "REDACTED")
        # Some services repeat part of the key ("Incorrect API key provided: sk-ab***yz").
        detail = re.sub(r"\b(?:sk|gsk|key)-[\w*\-]+", "REDACTED", detail)
        if status in (401, 403):
            hint = f"The API key was refused; check {self.env_keys[0]}." if self.env_keys else "Access was refused."
        elif status == 404 and self.provider_id == "ollama":
            hint = f"Model '{model}' is not installed; run `ollama pull {model}` or set OLLAMA_MODEL."
        elif status == 404:
            hint = f"Model '{model}' was not found; set {self.provider_id.upper()}_MODEL."
        elif status == 429:
            hint = "Rate limit or quota reached."
        else:
            hint = "Request failed."
        return f"{self.display_name}: {hint} (HTTP {status}{': ' + detail if detail else ''})"

    def is_available(self) -> bool:
        if not self.requires_api_key:
            # Only probe local servers if explicitly configured or requested
            has_custom_base = bool(os.getenv(f"{self.provider_id.upper()}_API_BASE"))
            requested = os.getenv("WHO_PROVIDER", "").strip().lower() == self.provider_id
            if not has_custom_base and not requested:
                return False

            try:
                base = self._get_base_url()
                with httpx.Client(timeout=0.8) as client:
                    r = client.get(f"{base}/models")
                    return r.status_code < 500
            except Exception:
                return False
        return bool(self._get_api_key())

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        api_key = self._get_api_key()
        if self.requires_api_key and not api_key:
            raise ValueError(f"API key missing for {self.display_name}. Set {self.env_keys[0]}.")

        target_model = model or os.getenv(f"{self.provider_id.upper()}_MODEL", self.default_model)
        # Strip provider prefix if present
        if target_model.startswith(f"{self.provider_id}/"):
            target_model = target_model[len(f"{self.provider_id}/"):]

        base_url = self._get_base_url()
        endpoint = f"{base_url}/chat/completions"

        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self._reasoning(target_model),
        }

        data = self._post(endpoint, payload, headers)
        choices = data.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "") or ""
        return ""

    def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate multimodal vision response via OpenAI-compatible Chat Completions image_url schema."""
        api_key = self._get_api_key()
        if self.requires_api_key and not api_key:
            raise ValueError(f"API key missing for {self.display_name}. Set {self.env_keys[0]}.")

        target_model = model or os.getenv(f"{self.provider_id.upper()}_MODEL", self.default_model)
        if target_model.startswith(f"{self.provider_id}/"):
            target_model = target_model[len(f"{self.provider_id}/"):]

        base_url = self._get_base_url()
        endpoint = f"{base_url}/chat/completions"

        b64_img = base64.b64encode(image_bytes).decode("ascii")
        messages: List[Dict[str, Any]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64_img}"}},
            ],
        })

        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            **self._reasoning(target_model),
        }

        data = self._post(endpoint, payload, headers)
        choices = data.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "") or ""
        return ""

    def embed(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> List[float]:
        api_key = self._get_api_key()
        if self.requires_api_key and not api_key:
            raise ValueError(f"API key missing for {self.display_name}.")

        target_model = model or os.getenv(f"{self.provider_id.upper()}_EMBEDDING_MODEL", self.default_embedding_model)
        if not target_model:
            # Fall back to hash embedding if provider has no embedding model
            from who.providers.offline_provider import hash_embedding
            self.last_embed_was_fallback = True
            return hash_embedding(text)

        if target_model.startswith(f"{self.provider_id}/"):
            target_model = target_model[len(f"{self.provider_id}/"):]

        base_url = self._get_base_url()
        endpoint = f"{base_url}/embeddings"

        headers = {
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": target_model,
            "input": text,
        }

        data = self._post(endpoint, payload, headers)
        vector = data["data"][0]["embedding"]
        self.last_embed_was_fallback = False
        self.last_embed_model = target_model
        return vector
