"""
Regression suite for who?? v1.3.2 release & repository hardening:
1. Bundled 'Target X' demo profile passes strict v1.3.x evaluation & offline Oracle [P1 | ...] quote synthesis.
2. MCPServer caches CognitiveTwin per target (preserving multi-turn who_chat history), invalidates on vault edits,
   and emits JSON-RPC -32700 Parse error on malformed stdio payloads.
3. Subprocess test environment inherits isolated PROFILES_DIR and cleared external API keys.
4. Dockerfile, docker-compose.yml, requirements.txt, CHANGELOG.md, and release.yml contracts stay synchronized.
"""

from __future__ import annotations

import io
import json
import os
import shutil
from pathlib import Path
from unittest.mock import patch

from who.config import TargetDirectories, settings
from who.engine.evaluator import ProfileEvaluator
from who.engine.oracle import Oracle
from who.mcp_server import MCPServer

_REPO_ROOT = Path(__file__).resolve().parent.parent

_TARGET_X_TRACKED_FILES = (
    "learned_skills/generated_mapping_skill.json",
    "raw_data/systems_doctrine.md",
    "vault/character.json",
    "vault/chroma/local_vector_index.json",
    "vault/chroma/vector_index_meta.json",
    "vault/concept_network.json",
    "vault/graph_metrics.json",
    "vault/knowledge_graph.json",
    "vault/mindset_summary.md",
)


def _fresh_checkout_target_x_dirs(tmp_path: Path) -> TargetDirectories:
    src_base = _REPO_ROOT / "profiles" / "target_x"
    dst_base = tmp_path / "fresh_profiles" / "target_x"
    for rel in _TARGET_X_TRACKED_FILES:
        src_file = src_base / rel
        assert src_file.exists(), f"Missing tracked Target X file: {rel}"
        dst_file = dst_base / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)

    return TargetDirectories(
        target_name="Target X",
        target_slug="target_x",
        base_dir=dst_base,
        raw_data_dir=dst_base / "raw_data",
        learned_skills_dir=dst_base / "learned_skills",
        vault_dir=dst_base / "vault",
        chroma_dir=dst_base / "vault" / "chroma",
        meta_file=dst_base / "profile_meta.json",
    )


def test_bundled_target_x_demo_passes_strict_evaluation_and_offline_oracle(tmp_path: Path):
    """Bundled Target X demo must achieve CORPUS_AND_INDEX_VERIFIED, 3/3 citations, and grounded Oracle answers."""
    tx_dirs = _fresh_checkout_target_x_dirs(tmp_path)
    ev = ProfileEvaluator("Target X", tx_dirs).evaluate_profile()

    assert ev["evaluation_verdict"] == "CORPUS_AND_INDEX_VERIFIED"
    assert ev["metrics"]["citation_validity"]["score"] == 1.0
    assert ev["metrics"]["citation_validity"]["verified_in_corpus"] == 3
    assert ev["metrics"]["hallucination_rate"]["score"] == 0.0
    assert ev["metrics"]["hallucination_rate"]["status"] == "PASS"
    assert ev["metrics"]["retrieval_quality"]["index_status"] == "VERIFIED"
    assert ev["metrics"]["retrieval_quality"]["self_retrieval_recall_at_3"] == 1.0

    oracle_res = Oracle("Target X", tx_dirs).ask("What criteria drive strategic trust?")
    assert oracle_res["evidence_status"] != "NO_RELEVANT_EVIDENCE"
    assert len(oracle_res["primary_quotes"]) >= 1
    assert "No direct primary quotes matching this question were found" not in oracle_res["answer"]
    assert "empirical verification" in oracle_res["answer"].lower()


def test_mcp_server_preserves_multiturn_chat_history_and_returns_parse_error(monkeypatch):
    """MCPServer retains TwinChat history across sequential who_chat calls and returns -32700 on invalid JSON."""
    dirs = settings.get_target_dirs("McpSessionTwin")
    dirs.ensure_exists()
    (dirs.raw_data_dir / "notes.md").write_text(
        "[TARGET_PRIMARY]: selam bugun kutuphanede istatistik calisiyorum aksam musaitim.\n",
        encoding="utf-8",
    )
    (dirs.vault_dir / "mindset_summary.md").write_text("# Mindset\nCasual analytical.", encoding="utf-8")
    (dirs.vault_dir / "knowledge_graph.json").write_text(json.dumps({"nodes": [], "edges": []}), encoding="utf-8")
    (dirs.vault_dir / "character.json").write_text(
        json.dumps({"name": "McpSessionTwin", "style": {"all": ["informal", "samimi"]}}),
        encoding="utf-8",
    )

    server = MCPServer()
    with patch("who.engine.twin_chat.call_llm", return_value="selam iyiyim, aksam konusalim"):
        r1 = server.handle_request({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "who_chat", "arguments": {"target": "McpSessionTwin", "message": "Selam naber?"}},
        })
        r2 = server.handle_request({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "who_chat", "arguments": {"target": "McpSessionTwin", "message": "Merhaba nasılsın?"}},
        })
    assert r1 is not None and "result" in r1
    assert r2 is not None and "result" in r2
    cached_twin = server._get_twin("McpSessionTwin")
    assert len(cached_twin.chat_engine.history) == 4

    # Malformed JSON on stdio returns JSON-RPC -32700 Parse error without crashing loop
    bad_stdin = io.TextIOWrapper(
        io.BytesIO(b'{not valid json}\n{"jsonrpc":"2.0","id":9,"method":"ping"}\n'),
        encoding="utf-8",
    )
    captured_out = io.StringIO()
    monkeypatch.setattr("sys.stdin", bad_stdin)
    monkeypatch.setattr("sys.stdout", captured_out)
    server.run()

    out_lines = [json.loads(ln) for ln in captured_out.getvalue().splitlines() if ln.strip()]
    assert len(out_lines) == 2
    assert out_lines[0]["error"]["code"] == -32700
    assert out_lines[1]["id"] == 9
    assert out_lines[1]["result"] == {}


def test_conftest_subprocess_isolation_and_packaging_alignment(tmp_path: Path):
    """Verify PROFILES_DIR env isolation and Docker/Release/Changelog repository contracts."""
    env_profiles = Path(os.environ["PROFILES_DIR"]).resolve()
    assert env_profiles != (_REPO_ROOT / "profiles").resolve()
    assert os.environ.get("ANTHROPIC_API_KEY", "") == ""

    dockerfile = (_REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert '".[full]"' in dockerfile

    compose = (_REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "127.0.0.1:7474:7474" in compose
    assert "cypher-shell" in compose
    assert "password123" not in compose

    release_wf = (_REPO_ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "softprops/action-gh-release" in release_wf
    assert "python scripts/check_package.py dist" in release_wf
    package_check = (_REPO_ROOT / "scripts" / "check_package.py").read_text(encoding="utf-8")
    assert "profiles/target_x/vault/chroma/local_vector_index.json" in package_check

    changelog = (_REPO_ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [1.3.2]" in changelog
