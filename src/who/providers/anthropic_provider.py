"""
Anthropic Claude provider for who??.

Uses the official ``anthropic`` Python SDK (Messages API).
Default model: Claude Opus 5.5 (``claude-opus-5-5``); override with ``ANTHROPIC_MODEL``.

Notes on current Claude models:
- Sampling parameters (``temperature`` / ``top_p``) are rejected by current models, so the
  ``temperature`` argument of the provider interface is accepted but not sent.
- Thinking is adaptive and counts toward ``max_tokens``; a floor is applied so short
  ``max_tokens`` values from callers do not truncate the answer.
- Server-side refusal fallbacks are enabled by default (``fallbacks: "default"``); disable
  with ``ANTHROPIC_FALLBACKS=off``.
- Anthropic has no embedding endpoint. Embeddings use a local multilingual
  sentence-transformers model when the ``[local-embeddings]`` extra is installed,
  otherwise the offline lexical hash embedding.
"""

from __future__ import annotations

import base64
import os
from typing import Any, Dict, List, Optional

from who.providers.base import BaseLLMProvider, provider_timeout
from who.utils.logger import get_logger

logger = get_logger("who.providers.anthropic")

DEFAULT_ANTHROPIC_MODEL = "claude-opus-5-5"
DEFAULT_LOCAL_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
FALLBACK_BETA = "server-side-fallback-2026-07-01"
# Adaptive thinking shares the max_tokens budget with the visible answer.
MIN_MAX_TOKENS = 16000
VALID_EFFORTS = ("low", "medium", "high", "xhigh", "max")

_local_embedder_cache: Dict[str, Any] = {}


def _local_embedding_model_name() -> str:
    return os.getenv("WHO_LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL).strip() or DEFAULT_LOCAL_EMBEDDING_MODEL


def _load_local_embedder(model_name: str) -> Any:
    """Load (once) a sentence-transformers model; returns None when the extra is not installed."""
    if model_name in _local_embedder_cache:
        return _local_embedder_cache[model_name]
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError:
        _local_embedder_cache[model_name] = None
        return None
    try:
        embedder = SentenceTransformer(model_name)
    except Exception as exc:  # download failure, bad model id, etc.
        logger.warning(f"Local embedding model '{model_name}' could not be loaded ({exc}); using offline hash embedding.")
        embedder = None
    _local_embedder_cache[model_name] = embedder
    return embedder


def local_embeddings_available() -> bool:
    try:
        import importlib.util

        return importlib.util.find_spec("sentence_transformers") is not None
    except Exception:
        return False


class AnthropicRefusalError(RuntimeError):
    """Raised when Claude (and any fallback model) declines the request."""


class AnthropicProvider(BaseLLMProvider):
    """Anthropic Claude integration via the official SDK."""

    provider_id: str = "anthropic"
    display_name: str = "Anthropic Claude"
    default_model: str = DEFAULT_ANTHROPIC_MODEL
    env_keys: List[str] = ["ANTHROPIC_API_KEY"]

    def __init__(self) -> None:
        self.last_embed_was_fallback: bool = False
        self.last_embed_model: Optional[str] = None
        self.last_served_model: Optional[str] = None

    # ------------------------------------------------------------------ config
    @property
    def default_embedding_model(self) -> str:  # type: ignore[override]
        if local_embeddings_available():
            return f"local/{_local_embedding_model_name()}"
        return "offline/lexical-feature-hash"

    def _get_api_key(self) -> Optional[str]:
        return os.getenv("ANTHROPIC_API_KEY", "").strip() or None

    def is_available(self) -> bool:
        return bool(self._get_api_key())

    def _resolve_model(self, model: Optional[str]) -> str:
        target = model or os.getenv("ANTHROPIC_MODEL", "").strip() or self.default_model
        if target.startswith("anthropic/"):
            target = target[len("anthropic/"):]
        return target

    def _make_client(self) -> Any:
        """Build the SDK client (separate method so tests can substitute a fake)."""
        import anthropic

        # One repeat instead of the SDK's two, so that a silent server cannot hold the user for nine minutes.
        return anthropic.Anthropic(api_key=self._get_api_key(), timeout=provider_timeout(180.0), max_retries=1)

    def _request_kwargs(self, model: str, max_tokens: int, system_prompt: Optional[str]) -> Dict[str, Any]:
        kwargs: Dict[str, Any] = {
            "model": model,
            "max_tokens": max(int(max_tokens or 0), MIN_MAX_TOKENS),
        }
        if system_prompt:
            kwargs["system"] = system_prompt
        effort = os.getenv("ANTHROPIC_EFFORT", "").strip().lower()
        if effort in VALID_EFFORTS:
            kwargs["output_config"] = {"effort": effort}
        if os.getenv("ANTHROPIC_FALLBACKS", "default").strip().lower() not in ("off", "0", "false", "none"):
            kwargs["betas"] = [FALLBACK_BETA]
            kwargs["fallbacks"] = "default"
        return kwargs

    def _create(self, kwargs: Dict[str, Any]) -> Any:
        if not self._get_api_key():
            raise ValueError("ANTHROPIC_API_KEY is not set.")
        client = self._make_client()
        if "betas" in kwargs:
            return client.beta.messages.create(**kwargs)
        return client.messages.create(**kwargs)

    def _extract_text(self, response: Any) -> str:
        self.last_served_model = getattr(response, "model", None)
        stop_reason = getattr(response, "stop_reason", None)
        if stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) if details is not None else None
            raise AnthropicRefusalError(f"Claude declined the request (category={category}).")
        parts = [
            getattr(block, "text", "")
            for block in (getattr(response, "content", None) or [])
            if getattr(block, "type", None) == "text"
        ]
        if stop_reason == "max_tokens":
            logger.warning("Claude response hit max_tokens; output may be truncated.")
        return "".join(parts)

    # --------------------------------------------------------------- generate
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,  # accepted for interface compatibility; not sent
        max_tokens: int = 2048,
    ) -> str:
        kwargs = self._request_kwargs(self._resolve_model(model), max_tokens, system_prompt)
        kwargs["messages"] = [{"role": "user", "content": prompt}]
        return self._extract_text(self._create(kwargs))

    def generate_with_image(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,  # accepted for interface compatibility; not sent
        max_tokens: int = 1024,
    ) -> str:
        """Multimodal vision request with a base64 image content block."""
        b64_img = base64.standard_b64encode(image_bytes).decode("ascii")
        kwargs = self._request_kwargs(self._resolve_model(model), max_tokens, system_prompt)
        kwargs["messages"] = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": mime_type, "data": b64_img},
                    },
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        return self._extract_text(self._create(kwargs))

    # ------------------------------------------------------------------ embed
    def embed(
        self,
        text: str,
        model: Optional[str] = None,
    ) -> List[float]:
        """Local multilingual sentence embedding, or offline hash embedding when unavailable."""
        from who.providers.offline_provider import hash_embedding

        model_name = model[len("local/"):] if model and model.startswith("local/") else _local_embedding_model_name()
        embedder = _load_local_embedder(model_name) if local_embeddings_available() else None
        if embedder is None:
            self.last_embed_was_fallback = True
            self.last_embed_model = "offline/lexical-feature-hash"
            return hash_embedding(text)
        vec = embedder.encode(text or "", normalize_embeddings=True)
        self.last_embed_was_fallback = False
        self.last_embed_model = f"local/{model_name}"
        return [float(x) for x in vec]
