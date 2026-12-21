"""
Global pytest fixtures and test isolation configuration for who??.
"""

import os
import socket
from pathlib import Path

import pytest

from who.config import settings
from who.harvest.academic_harvester import AcademicHarvester
from who.learn.autonomous_researcher import AutonomousAcademicResearcher

_REAL_CONNECT = socket.socket.connect


def _connect_only_locally(sock, address):
    if isinstance(address, tuple) and address[0] not in ("127.0.0.1", "::1", "localhost"):
        pytest.fail(f"A unit test tried to reach the network: {address[0]}")
    return _REAL_CONNECT(sock, address)


def pytest_sessionfinish(session, exitstatus):
    """With WHO_NO_SKIPS=1 a skipped test fails the run: CI sets it where every optional package is installed."""
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    if os.environ.get("WHO_NO_SKIPS") == "1" and exitstatus == 0 and reporter and reporter.stats.get("skipped"):
        reporter.write_line(f"{len(reporter.stats['skipped'])} test(s) skipped, but WHO_NO_SKIPS=1", red=True)
        session.exitstatus = 1


@pytest.fixture(autouse=True)
def isolate_test_profiles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """
    Ensure all unit and integration tests run against an isolated temporary
    profiles directory, preventing test target pollution in the main workspace.
    """
    test_profiles = tmp_path / "test_profiles"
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

    # Fast, deterministic offline tests. If one of these is renamed, the tests must fail, not go online.
    monkeypatch.setattr(socket.socket, "connect", _connect_only_locally)
    monkeypatch.setattr(AcademicHarvester, "search_author_publications", lambda self, author, max_results=5: [])
    for query in ("query_arxiv", "query_pubmed", "query_semantic_scholar", "query_crossref"):
        monkeypatch.setattr(AutonomousAcademicResearcher, query, lambda self, q, max_results=1: [])

    yield
