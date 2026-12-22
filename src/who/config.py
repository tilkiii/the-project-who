"""
Configuration management and multi-provider LLM abstraction for who??.

Supported AI Providers:
  • Google Gemini   (GEMINI_API_KEY / GOOGLE_API_KEY)
  • OpenAI          (OPENAI_API_KEY)
  • Anthropic       (ANTHROPIC_API_KEY)
  • Groq            (GROQ_API_KEY)
  • DeepSeek        (DEEPSEEK_API_KEY)
  • OpenRouter      (OPENROUTER_API_KEY)
  • Mistral         (MISTRAL_API_KEY)
  • Ollama          (Local, no key required - OLLAMA_API_BASE)
  • vLLM            (Local, no key required - VLLM_API_BASE)

Configure keys in a `.env` file at the project root.
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from dotenv import load_dotenv

# Load .env file BEFORE any provider or module is imported (prefer current working directory, then package root)!
_cwd_env = Path.cwd() / ".env"
_pkg_env = Path(__file__).resolve().parent.parent.parent / ".env"
if _cwd_env.exists():
    load_dotenv(dotenv_path=_cwd_env, override=False)
elif _pkg_env.exists():
    load_dotenv(dotenv_path=_pkg_env, override=False)
else:
    load_dotenv(override=False)

from pydantic import BaseModel, Field  # noqa: E402

from who.providers.manager import provider_manager  # noqa: E402
from who.providers.offline_provider import hash_embedding  # noqa: E402
from who.utils.logger import get_logger  # noqa: E402
from who.utils.text_cleaner import sanitize_slug  # noqa: E402

logger = get_logger("who.config")


class ProfileSlugCollisionError(ValueError):
    """Raised when two distinct target spellings map to the same filesystem slug."""


class ProviderCallError(RuntimeError):
    """Raised when the configured AI provider fails and the caller (or WHO_STRICT_PROVIDER) forbids the offline fallback."""


def _normalize_identity_key(name: str) -> str:
    """Normalize display name for identity check while preserving Turkish diacritic distinctions."""
    norm = unicodedata.normalize("NFC", re.sub(r"\s+", " ", str(name or "").strip()))
    return norm.replace("İ", "i").lower()


def _is_tracked_demo_profile(slug: str, raw_data_dir: Path) -> bool:
    """Protect the bundled repo 'Target X' demo profile from accidental test/experiment overwrites."""
    if slug != "target_x":
        return False
    if os.getenv("WHO_ALLOW_DEMO_WRITE", "").strip().lower() in ("1", "true", "yes"):
        return False
    return (raw_data_dir / "systems_doctrine.md").exists()


def _resolve_verified_stored_identity(
    td: "TargetDirectories",
    create: bool,
    allow_slug_collision: bool,
) -> Optional[str]:
    """Fail-closed identity check on existing profile directories via profile_meta.json or character.json."""
    if allow_slug_collision or not td.base_dir.exists():
        return None

    if td.meta_file.exists():
        try:
            meta = json.loads(td.meta_file.read_text(encoding="utf-8"))
            if not isinstance(meta, dict):
                raise ValueError("profile_meta.json must be a JSON object")
            stored_name = str(meta.get("canonical_name") or "").strip()
            if not stored_name:
                raise ValueError("profile_meta.json missing non-empty canonical_name")
            return stored_name
        except Exception as exc:
            raise ProfileSlugCollisionError(
                f"Corrupt or incomplete profile_meta.json for '{td.target_slug}': {exc}. "
                f"Repair '{td.meta_file}' before accessing this profile."
            ) from exc

    char_file = td.vault_dir / "character.json"
    if char_file.exists():
        try:
            cdata = json.loads(char_file.read_text(encoding="utf-8"))
            if not isinstance(cdata, dict):
                raise ValueError("character.json must be a JSON object")
            char_name = str(cdata.get("name") or "").strip()
            if char_name:
                return char_name
        except Exception as exc:
            raise ProfileSlugCollisionError(
                f"Corrupt character.json / missing profile_meta.json for '{td.target_slug}': {exc}. "
                f"Repair identity metadata before accessing."
            ) from exc

    populated = any(
        p.is_file()
        for sub in (td.raw_data_dir, td.learned_skills_dir, td.vault_dir)
        if sub.exists()
        for p in sub.rglob("*")
    )
    if populated:
        raise ProfileSlugCollisionError(
            f"Missing profile_meta.json for populated profile '{td.target_slug}'; cannot verify identity for "
            f"'{td.target_name}'. Restore '{td.meta_file}' with canonical_name before accessing."
        )
    return None


class TargetDirectories(BaseModel):
    """Encapsulates the standard filesystem layout for a target profile."""

    target_name: str
    target_slug: str
    base_dir: Path
    raw_data_dir: Path
    learned_skills_dir: Path
    vault_dir: Path
    chroma_dir: Path

    @property
    def meta_file(self) -> Path:
        return self.base_dir / "profile_meta.json"

    def ensure_exists(self, allow_slug_collision: bool = False) -> TargetDirectories:
        """Create all profile subdirectories and record canonical target identity metadata."""
        if _is_tracked_demo_profile(self.target_slug, self.raw_data_dir):
            raise ProfileSlugCollisionError(
                "Refusing to modify tracked read-only 'Target X' demo profile. "
                "Use a distinct target name (e.g. 'My Target') or set WHO_ALLOW_DEMO_WRITE=1."
            )

        stored_name = _resolve_verified_stored_identity(self, create=True, allow_slug_collision=allow_slug_collision)
        if (
            stored_name
            and self.target_name.strip() != self.target_slug
            and _normalize_identity_key(stored_name) != _normalize_identity_key(self.target_name)
        ):
            raise ProfileSlugCollisionError(
                f"Profile slug collision for '{self.target_slug}': existing profile belongs to "
                f"'{stored_name}', refusing to silently merge '{self.target_name}'."
            )

        for d in [self.base_dir, self.raw_data_dir, self.learned_skills_dir, self.vault_dir, self.chroma_dir]:
            d.mkdir(parents=True, exist_ok=True)

        if not self.meta_file.exists():
            try:
                self.meta_file.write_text(
                    json.dumps(
                        {
                            "canonical_name": stored_name or self.target_name,
                            "slug": self.target_slug,
                            "created_at": datetime.now(timezone.utc).isoformat(),
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.debug(f"Could not write profile_meta.json: {exc}")
        return self


def _demo_profile_dir() -> Path:
    """The fictional Target X profile: shipped inside the package, or the original in a source checkout."""
    packaged = Path(__file__).resolve().parent / "demo_profile" / "target_x"
    return packaged if packaged.is_dir() else Path(__file__).resolve().parents[2] / "profiles" / "target_x"


DEMO_PROFILE_DIR = _demo_profile_dir()


def _default_profiles_dir() -> Path:
    """Resolve profiles directory cleanly from PROFILES_DIR, CWD, or editable repo root."""
    env_dir = (os.getenv("PROFILES_DIR") or "").strip()
    if env_dir:
        return Path(env_dir)
    cwd_profiles = Path("profiles")
    if cwd_profiles.exists():
        return cwd_profiles
    pkg_profiles = Path(__file__).resolve().parent.parent.parent / "profiles"
    if pkg_profiles.exists():
        return pkg_profiles
    return cwd_profiles


class Settings(BaseModel):
    """Global configuration settings for who??."""

    profiles_dir: Path = Field(default_factory=_default_profiles_dir)

    # Selected provider override (gemini, openai, anthropic, groq, deepseek, ollama, etc.)
    provider_override: Optional[str] = Field(default_factory=lambda: os.getenv("WHO_PROVIDER") or os.getenv("LLM_PROVIDER"))

    # Active provider properties (resolved dynamically)
    @property
    def active_provider(self) -> str:
        return provider_manager.detect_active_provider().provider_id

    @property
    def active_provider_name(self) -> str:
        return provider_manager.detect_active_provider().display_name

    @property
    def default_llm_model(self) -> str:
        env_model = os.getenv("DEFAULT_LLM_MODEL")
        if env_model:
            return env_model
        return provider_manager.detect_active_provider().default_model

    @property
    def default_embedding_model(self) -> str:
        env_emb = os.getenv("DEFAULT_EMBEDDING_MODEL")
        if env_emb:
            return env_emb
        return provider_manager.detect_active_provider().default_embedding_model

    # API Keys
    gemini_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    openai_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY"))
    anthropic_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY"))
    groq_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("GROQ_API_KEY"))
    deepseek_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("DEEPSEEK_API_KEY"))
    openrouter_api_key: Optional[str] = Field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY"))

    # Local Engine URLs
    ollama_api_base: str = Field(default_factory=lambda: os.getenv("OLLAMA_API_BASE", "http://localhost:11434"))
    vllm_api_base: str = Field(default_factory=lambda: os.getenv("VLLM_API_BASE", "http://localhost:8000/v1"))

    # Neo4j Settings (opt-in: leave NEO4J_URI unset to run instantaneously in local NetworkX mode)
    neo4j_uri: str = Field(default_factory=lambda: os.getenv("NEO4J_URI", "").strip())
    neo4j_user: str = Field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = Field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", "password"))
    neo4j_database: str = Field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))

    # Epistemic Settings
    min_confidence_threshold: float = Field(default_factory=lambda: float(os.getenv("MIN_CONFIDENCE_THRESHOLD", "0.65")))
    evidence_min_quotes: int = Field(default_factory=lambda: int(os.getenv("EVIDENCE_MIN_QUOTES", "2")))
    strict_epistemic_mode: bool = Field(default_factory=lambda: os.getenv("STRICT_EPISTEMIC_MODE", "true").lower() in ("true", "1", "yes"))
    debug: bool = Field(default_factory=lambda: os.getenv("DEBUG", "false").lower() in ("true", "1", "yes"))

    def get_target_dirs(
        self,
        target_name: str,
        create: bool = True,
        allow_slug_collision: bool = False,
    ) -> TargetDirectories:
        """Resolve and optionally create standard profile directory structure for a target."""
        slug = sanitize_slug(target_name)
        base = self.profiles_dir / slug
        raw_data = base / "raw_data"
        learned_skills = base / "learned_skills"
        vault = base / "vault"
        chroma = vault / "chroma"
        td = TargetDirectories(
            target_name=target_name,
            target_slug=slug,
            base_dir=base,
            raw_data_dir=raw_data,
            learned_skills_dir=learned_skills,
            vault_dir=vault,
            chroma_dir=chroma,
        )
        if create and _is_tracked_demo_profile(slug, raw_data):
            raise ProfileSlugCollisionError(
                "Refusing to modify tracked read-only 'Target X' demo profile. "
                "Use a distinct target name (e.g. 'My Target') or set WHO_ALLOW_DEMO_WRITE=1."
            )

        stored_name = _resolve_verified_stored_identity(td, create=create, allow_slug_collision=allow_slug_collision)
        if stored_name and _normalize_identity_key(stored_name) != _normalize_identity_key(target_name):
            # Exact slug lookups on read paths (e.g. CognitiveTwin("alice_smith")) resolve to stored identity
            is_slug_lookup = (not create) and (target_name.strip() == slug)
            if is_slug_lookup:
                td.target_name = stored_name
            else:
                raise ProfileSlugCollisionError(
                    f"Profile slug collision for '{slug}': existing profile belongs to "
                    f"'{stored_name}', refusing to silently merge or expose '{target_name}'."
                )

        if create:
            td.ensure_exists(allow_slug_collision=allow_slug_collision)
        return td


# Singleton configuration settings
settings = Settings()


def call_llm(
    prompt: str,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    provider_id: Optional[str] = None,
    fallback: bool = True,
) -> str:
    """
    Unified LLM call supporting Google Gemini, OpenAI, Claude, Groq, DeepSeek, and Ollama.

    With fallback=False a failed call raises ProviderCallError instead of returning the offline text, for
    commands whose output must come from the model or not at all.
    """
    provider = provider_manager.get_provider(provider_id)
    try:
        return provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except Exception as e:
        if provider.provider_id != "offline" and (
            not fallback or os.getenv("WHO_STRICT_PROVIDER", "").strip().lower() in ("1", "true", "yes")
        ):
            raise ProviderCallError(
                f"The AI provider '{provider.display_name}' did not answer: {' '.join(str(e).split())[:200]}"
            ) from e
        logger.warning(
            f"Provider '{provider.display_name}' call failed: {e}. "
            "Falling back to local corpus-grounded synthesis (set WHO_STRICT_PROVIDER=1 to fail instead)."
        )
        fallback = provider_manager.get_provider("offline")
        text = fallback.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        # The offline template says "configure an API key", which is misleading when a key is
        # configured but the call failed (e.g. invalid key, quota, model error).
        reason = " ".join(str(e).split())[:160]
        notice = (
            f"(Offline fallback: the configured provider '{provider.display_name}' failed: {reason}. "
            "Check the API key and model; set WHO_STRICT_PROVIDER=1 to fail instead.)"
        )
        return str(text).replace(_OFFLINE_NOTICE, notice) if isinstance(text, str) else text


_OFFLINE_NOTICE = "(Offline mode: Configure an API key in .env for full model generation.)"


def call_llm_vision(
    prompt: str,
    image_path: Path | str,
    system_prompt: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    provider_id: Optional[str] = None,
) -> Optional[str]:
    """
    Execute a multimodal Vision LLM call on a local image file.
    Returns None cleanly when running in Offline mode or when the active provider fails/lacks vision support.
    """
    provider = provider_manager.get_provider(provider_id)
    if provider.provider_id == "offline":
        return None

    img_file = Path(image_path)
    if not img_file.exists() or not img_file.is_file():
        return None

    ext = img_file.suffix.lower()
    mime_map = {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
        ".gif": "image/gif",
    }
    mime_type = mime_map.get(ext, "image/png")

    try:
        image_bytes = img_file.read_bytes()
        return provider.generate_with_image(
            prompt=prompt,
            image_bytes=image_bytes,
            mime_type=mime_type,
            system_prompt=system_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
        )
    except NotImplementedError:
        logger.debug(f"Provider '{provider.display_name}' does not support vision queries.")
        return None
    except Exception as exc:
        logger.warning(f"Vision query via '{provider.display_name}' failed for {img_file.name}: {exc}")
        return None


def get_embedding(text: str, model: Optional[str] = None, provider_id: Optional[str] = None) -> List[float]:
    """
    Generate normalized vector embeddings via the active provider (e.g. gemini-embedding-001,
    OpenAI text-embedding-3-small) or fallback to hash-based pseudo embedding.
    """
    provider = provider_manager.get_provider(provider_id)
    try:
        return provider.embed(text=text, model=model)
    except Exception as e:
        logger.debug(f"Embedding via '{provider.display_name}' failed ({e}). Using hash embedding.")
        # Callers must know that this vector does not belong to the provider's embedding space.
        setattr(provider, "last_embed_was_fallback", True)
        return hash_embedding(text)
