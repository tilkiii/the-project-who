"""
Google Gemini provider for who??.
Supports the Gemini Flash and Flash-Lite models and Gemini Embedding.
Uses official google-genai SDK with resilient model-chain fallback for text generation.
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

logger = get_logger("who.providers.gemini")

_KEY_PARAM_RE = re.compile(r"key=[^&\s'\"]+")

# Tried in this order. Google offers the 2.5 models only to projects that already used them.
CANDIDATE_GENERATION_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-flash-lite-latest",
    "gemini-flash-latest",
    "gemini-2.5-flash-lite",
    "gemini-2.5-flash",
]

# Preferred model -> the model that answered in its place, so that a name that is gone is not tried on every call.
_working_models: Dict[str, str] = {}

# From Gemini 3 on, a model may think first, and those tokens may count against the output limit.
_THINKING_HEADROOM = 2048

# Short waits before a failed embedding call is repeated with the same model.
_EMBED_RETRY_DELAYS = (1.0, 3.0)

# Gemini normally answers in seconds, but a call sometimes hangs for minutes; a new one is then faster.
_DEFAULT_TIMEOUT = 30.0
_MIN_TIMEOUT = 10.0  # the API refuses shorter deadlines
_MAX_TIMEOUTS = 2  # unanswered requests before the whole call gives up


def _timeout() -> float:
    return max(_MIN_TIMEOUT, provider_timeout(_DEFAULT_TIMEOUT))


def _is_timeout(exc: Exception) -> bool:
    return isinstance(exc, (httpx.TimeoutException, TimeoutError)) or getattr(exc, "code", None) == 504


def _is_gemini_3_or_later(model: str) -> bool:
    """Gemini 3 and later (also behind a -latest name) ignore temperature, and coming models refuse it."""
    version = re.match(r"gemini-(\d+)", model)
    return int(version.group(1)) >= 3 if version else model.endswith("-latest")


def _generation_limits(model: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
    if _is_gemini_3_or_later(model):
        return {"max_output_tokens": max_tokens + _THINKING_HEADROOM}
    return {"temperature": temperature, "max_output_tokens": max_tokens}


def _models_to_try(preferred: str) -> List[str]:
    return list(dict.fromkeys([_working_models.get(preferred, preferred), preferred, *CANDIDATE_GENERATION_MODELS]))


def _is_passing(exc: Exception) -> bool:
    """True for an error that says nothing about the model itself: a timeout, a rate limit or a server error."""
    code = getattr(exc, "code", None) or getattr(getattr(exc, "response", None), "status_code", None)
    return _is_timeout(exc) or not isinstance(code, int) or code in (408, 429) or code >= 500


def _remember(preferred: str, answered: str, errors: List[Exception]) -> None:
    if answered == preferred or _working_models.get(preferred) == answered:
        return
    if errors and not any(_is_passing(e) for e in errors):
        _working_models[preferred] = answered
        logger.warning(f"Gemini model '{preferred}' cannot be used with this key; using '{answered}' instead.")


class _CutAnswerError(RuntimeError):
    """The model stopped at the token limit; half an answer must not pass for an answer."""


def _refuse_cut_answer(finish_reason: Any, model: str) -> None:
    if str(getattr(finish_reason, "name", finish_reason)) == "MAX_TOKENS":
        logger.warning(f"Gemini model '{model}' stopped at the output limit; its unfinished answer is not used.")
        raise _CutAnswerError(f"Gemini model '{model}' stopped at the output limit before the answer was complete.")


def _no_answer() -> RuntimeError:
    return RuntimeError(
        f"Google Gemini did not answer within {_timeout():.0f}s, {_MAX_TIMEOUTS} times in a row "
        "(try again later, or set WHO_PROVIDER_TIMEOUT to wait longer)."
    )


class GeminiProvider(BaseLLMProvider):
    """Google Gemini AI integration."""

    provider_id: str = "gemini"
    display_name: str = "Google Gemini"
    default_model: str = "gemini-3.5-flash-lite"
    default_embedding_model: str = "gemini-embedding-001"
    env_keys: List[str] = ["GEMINI_API_KEY", "GOOGLE_API_KEY"]

    def __init__(self) -> None:
        self._client: Any = None
        self._init_sdk()

    def _get_api_key(self) -> Optional[str]:
        key = (
            os.getenv("GEMINI_API_KEY", "").strip()
            or os.getenv("GOOGLE_API_KEY", "").strip()
        )
        if not key:
            try:
                from pathlib import Path

                from dotenv import load_dotenv
                env_file = Path(__file__).resolve().parent.parent.parent.parent / ".env"
                if env_file.exists():
                    load_dotenv(dotenv_path=env_file, override=False)
                else:
                    load_dotenv(override=False)
                key = (
                    os.getenv("GEMINI_API_KEY", "").strip()
                    or os.getenv("GOOGLE_API_KEY", "").strip()
                )
            except Exception:
                pass
        return key or None

    def _init_sdk(self) -> None:
        api_key = self._get_api_key()
        if not api_key:
            return
        try:
            from google import genai
            from google.genai import types

            # Without a timeout the SDK waits for as long as the server keeps the connection open.
            self._client = genai.Client(api_key=api_key, http_options=types.HttpOptions(timeout=int(_timeout() * 1000)))
        except Exception as e:
            logger.debug(f"google-genai SDK initialization note: {e}")
            self._client = None

    def is_available(self) -> bool:
        key = self._get_api_key()
        if key and self._client is None:
            self._init_sdk()
        return bool(key)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        api_key = self._get_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        if self._client is None:
            self._init_sdk()

        preferred_model = model or os.getenv("GEMINI_MODEL", self.default_model)
        if preferred_model.startswith("gemini/"):
            preferred_model = preferred_model[len("gemini/"):]

        trial_models = _models_to_try(preferred_model)
        errors: List[Exception] = []
        last_error: Optional[Exception] = None
        timeouts = 0

        # 1. Try google-genai SDK with trial models
        if self._client is not None:
            from google.genai import types
            system = {"system_instruction": system_prompt} if system_prompt else {}

            for target_model in trial_models:
                try:
                    response = self._client.models.generate_content(
                        model=target_model,
                        contents=prompt,
                        config=types.GenerateContentConfig(
                            **_generation_limits(target_model, temperature, max_tokens), **system
                        ),
                    )
                    for candidate in getattr(response, "candidates", None) or []:
                        _refuse_cut_answer(getattr(candidate, "finish_reason", None), target_model)
                    if response and hasattr(response, "text") and response.text:
                        _remember(preferred_model, target_model, errors)
                        return response.text
                except _CutAnswerError:
                    raise
                except Exception as e:
                    errors.append(e)
                    last_error = e
                    logger.debug(f"Gemini SDK generation with model '{target_model}' error: {e}")
                    timeouts += _is_timeout(e)
                    if timeouts >= _MAX_TIMEOUTS:
                        raise _no_answer() from e

        # 2. REST fallback
        for target_model in trial_models:
            try:
                out = self._generate_rest(
                    api_key=api_key,
                    model=target_model,
                    prompt=prompt,
                    system_prompt=system_prompt,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                if out:
                    _remember(preferred_model, target_model, errors)
                    return out
            except _CutAnswerError:
                raise
            except Exception as e:
                errors.append(e)
                last_error = e
                safe_err = _KEY_PARAM_RE.sub("key=REDACTED", str(e))
                logger.debug(f"Gemini REST fallback with model '{target_model}' error: {safe_err}")
                timeouts += _is_timeout(e)
                if timeouts >= _MAX_TIMEOUTS:
                    raise _no_answer() from None  # the cause carries the request URL with the key

        detail = ""
        if last_error is not None:
            # REST errors embed the request URL, which carries ?key=...; never surface the key.
            err_text = _KEY_PARAM_RE.sub("key=REDACTED", str(last_error))
            if api_key:
                err_text = err_text.replace(api_key, "REDACTED")
            detail = f" Last error: {type(last_error).__name__}: {err_text[:200]}"
        raise RuntimeError(f"All Gemini candidate models failed to generate content.{detail}")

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
        """Generate observable analysis from a multimodal prompt and image bytes via Gemini."""
        api_key = self._get_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        if self._client is None:
            self._init_sdk()

        preferred_model = model or os.getenv("GEMINI_MODEL", self.default_model)
        if preferred_model.startswith("gemini/"):
            preferred_model = preferred_model[len("gemini/"):]

        trial_models = _models_to_try(preferred_model)
        errors: List[Exception] = []
        timeouts = 0

        # 1. Try google-genai SDK
        if self._client is not None:
            from google.genai import types
            system = {"system_instruction": system_prompt} if system_prompt else {}
            image_part = types.Part.from_bytes(data=image_bytes, mime_type=mime_type)

            for target_model in trial_models:
                try:
                    response = self._client.models.generate_content(
                        model=target_model,
                        contents=[prompt, image_part],
                        config=types.GenerateContentConfig(
                            **_generation_limits(target_model, temperature, max_tokens), **system
                        ),
                    )
                    for candidate in getattr(response, "candidates", None) or []:
                        _refuse_cut_answer(getattr(candidate, "finish_reason", None), target_model)
                    if response and hasattr(response, "text") and response.text:
                        _remember(preferred_model, target_model, errors)
                        return response.text
                except _CutAnswerError:
                    raise
                except Exception as e:
                    errors.append(e)
                    logger.debug(f"Gemini SDK vision generation with '{target_model}' error: {e}")
                    timeouts += _is_timeout(e)
                    if timeouts >= _MAX_TIMEOUTS:
                        raise _no_answer() from e

        # 2. REST inlineData fallback
        b64_img = base64.b64encode(image_bytes).decode("ascii")
        for target_model in trial_models:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{target_model}:generateContent?key={api_key}"
                payload: Dict[str, Any] = {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {"inlineData": {"mimeType": mime_type, "data": b64_img}},
                            ]
                        }
                    ],
                    "generationConfig": self._rest_limits(target_model, temperature, max_tokens),
                }
                if system_prompt:
                    payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
                with httpx.Client(timeout=_timeout()) as client:
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        _refuse_cut_answer(candidates[0].get("finishReason"), target_model)
                        parts = candidates[0].get("content", {}).get("parts", [])
                        out = "".join(p.get("text", "") for p in parts if "text" in p)
                        if out:
                            _remember(preferred_model, target_model, errors)
                            return out
            except _CutAnswerError:
                raise
            except Exception as e:
                errors.append(e)
                safe_err = _KEY_PARAM_RE.sub("key=REDACTED", str(e))
                logger.debug(f"Gemini REST vision fallback with '{target_model}' error: {safe_err}")
                timeouts += _is_timeout(e)
                if timeouts >= _MAX_TIMEOUTS:
                    raise _no_answer() from None

        raise RuntimeError("All Gemini candidate models failed to generate vision content.")

    @staticmethod
    def _rest_limits(model: str, temperature: float, max_tokens: int) -> Dict[str, Any]:
        limits = _generation_limits(model, temperature, max_tokens)
        return {"maxOutputTokens": limits.pop("max_output_tokens"), **limits}

    def _generate_rest(
        self,
        api_key: str,
        model: str,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: int,
    ) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload: Dict[str, Any] = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": self._rest_limits(model, temperature, max_tokens),
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        with httpx.Client(timeout=_timeout()) as client:
            resp = client.post(url, json=payload)
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if candidates:
                _refuse_cut_answer(candidates[0].get("finishReason"), model)
                parts = candidates[0].get("content", {}).get("parts", [])
                text_chunks = [p.get("text", "") for p in parts if "text" in p]
                return "".join(text_chunks)
            return ""

    def embed(
        self,
        text: str,
        model: Optional[str] = None,
        *,
        allow_fallback: bool = True,
    ) -> List[float]:
        api_key = self._get_api_key()
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")

        if self._client is None:
            self._init_sdk()

        preferred_model = model or os.getenv("GEMINI_EMBEDDING_MODEL", self.default_embedding_model)
        if preferred_model.startswith("gemini/"):
            preferred_model = preferred_model[len("gemini/"):]

        # Only this model: vectors of two models cannot be compared, even when they have the same size,
        # so another model must never stand in for it. A passing error is retried instead.
        last_err: Optional[Exception] = None
        timeouts = 0
        if self._client is not None:
            for delay in (*_EMBED_RETRY_DELAYS, None):
                try:
                    resp = self._client.models.embed_content(
                        model=preferred_model,
                        contents=text,
                    )
                    if resp and hasattr(resp, "embeddings") and resp.embeddings:
                        values = resp.embeddings[0].values
                        if values:
                            self.last_embed_was_fallback = False
                            self.last_embed_model = preferred_model
                            return list(values)
                    last_err = RuntimeError("empty embedding response")
                except Exception as e:
                    last_err = e
                    logger.debug(f"Gemini embed SDK with model '{preferred_model}' error: {e}")
                    timeouts += _is_timeout(e)
                    if timeouts >= _MAX_TIMEOUTS:
                        last_err = _no_answer()
                        break
                    code = getattr(e, "code", None)
                    if isinstance(code, int) and code < 500 and code not in (408, 429):
                        break  # a wrong key, model or request does not get better
                if delay is not None:
                    time.sleep(delay)

        if not allow_fallback:
            raise RuntimeError(f"Gemini embedding with '{preferred_model}' failed ({last_err}).")

        # Universal hash fallback
        self.last_embed_was_fallback = True
        self.last_embed_model = "offline/lexical-feature-hash"
        from who.providers.offline_provider import hash_embedding
        return hash_embedding(text)
