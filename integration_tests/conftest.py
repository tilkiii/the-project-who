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
    monkeypatch.setenv("WHO_PROVIDER", "offline")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    yield
