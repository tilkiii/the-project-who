"""
Isolation fixture for integration_tests/.
Isolates local profile directories and offline LLM mode WITHOUT mocking ChromaDB or Neo4j backends.
"""

from pathlib import Path

import pytest

from who.config import settings


@pytest.fixture(autouse=True)
def isolate_integration_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    test_profiles = tmp_path / "integration_profiles"
    test_profiles.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "profiles_dir", test_profiles)
    monkeypatch.setenv("PROFILES_DIR", str(test_profiles))
    monkeypatch.setenv("WHO_PROVIDER", "offline")
    for env_key in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GROQ_API_KEY",
        "DEEPSEEK_API_KEY",
        "OPENROUTER_API_KEY",
        "MISTRAL_API_KEY",
    ):
        monkeypatch.setenv(env_key, "")
    yield
