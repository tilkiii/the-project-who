# Changelog

All notable changes to **`who??` (`the-project-who`)** are documented in this file.

## [Unreleased]

## [1.5.0] - 2026-12-10

### Changed
- **The CLI command is now `who-twin`.** The old `who` name clashes with the built-in `who` command on Linux and macOS (which lists logged-in users) and often lost on `PATH`. `who` still works as a deprecated alias that prints a notice to stderr and will be removed in a future release. `python -m who.cli` keeps working everywhere. The Docker image entrypoint and MCP config examples now use `who-twin`.
- **Claude is the default provider.** `AnthropicProvider` now uses the official `anthropic` SDK, defaults to `claude-opus-5-5` (override with `ANTHROPIC_MODEL`), no longer sends `temperature` (rejected by current models), applies a 16k `max_tokens` floor for adaptive thinking, supports `ANTHROPIC_EFFORT`, enables server-side refusal fallbacks by default (`ANTHROPIC_FALLBACKS=off` to disable) and raises on refusals instead of returning empty text. Provider auto-detection now checks Anthropic first.
- **Gemini is optional.** `google-genai` moved from core dependencies to the `[gemini]` extra; the Gemini provider keeps working over plain HTTP without it. `docker-compose.yml` defaults to `WHO_PROVIDER=anthropic`.
- **Monte Carlo simulation replaced by an evidence-bootstrap ensemble when an LLM is configured.** `simulate_monte_carlo` (SDK, `who simulate --monte-carlo`, MCP `who_simulate`) now asks the twin to react to the scenario over up to 20 bootstrap slices of the subject's own passages and reports the stance distribution, agreement, entropy, citation validity and the passages behind each stance. The hand-tuned utility sweep remains only offline or with `WHO_SIMULATION_MODE=heuristic`, and is labeled `experimental`.

### Added
- `CognitiveTwin.simulate_ensemble()` and `who.engine.ensemble_simulator.EnsembleSimulator`.
- Local multilingual embeddings for Claude users via the `[local-embeddings]` extra (`sentence-transformers`, default `paraphrase-multilingual-MiniLM-L12-v2`, override with `WHO_LOCAL_EMBEDDING_MODEL`).
- `WHO_STRICT_PROVIDER=1` makes provider failures raise instead of silently falling back to offline synthesis.
- `compute_softmax_action_distribution` in `who.engine.simulator` (the old `compute_boltzmann_gibbs_distribution` name remains as an alias).

### Changed (honest terminology and documentation)
- **Heuristic scoring is described as what it is.** The offline simulator scores actions with hand-set heuristic weights and turns the scores into probabilities with a temperature-scaled softmax; the Swarm Arena reports a weighted disagreement score and a mean agreement score. CLI panels, LLM prompts, Arena reports and docstrings no longer describe these as Boltzmann-Gibbs/QRE, Nash equilibria, Helmholtz free energy or Ising spin-glass physics. **JSON output keys are unchanged** (for example `expected_nash_payoff`, `helmholtz_free_energy_F`, `coupled_ising_physics`); they are documented as legacy names in `docs/architecture.md`.
- README rewritten; `docs/index.md`, `docs/architecture.md`, `mkdocs.yml` and related docs aligned with it (research prototype, no OSINT/enterprise framing).
- Package metadata: the `osint` keyword was removed and the development status is now `4 - Beta`.
- `SECURITY.md` lists 1.5.x as the supported release line.

### Internal
- `engine/evaluator.py`, `engine/simulator.py` and `learn/autonomous_researcher.py` were split into the `who.engine.evaluation`, `who.engine.simulation` and `who.learn.research` packages. Every name importable from the original modules is still importable from them.
- Version-named test modules (`tests/test_v1_*.py`) were renamed after the features they cover.
- pytest config sets `asyncio_default_fixture_loop_scope = "function"` for pytest-asyncio.

### Deprecated
- The `who` console command (use `who-twin`); it prints a notice and will be removed in a future release.

### Fixed
- Source lifecycle: Windows backslashes are normalized in the POSIX path-traversal guard.

## [1.4.0] - 2026-12-07

### Added
- **Verified Account Linking Registry (`AccountRegistry` / `vault/linked_accounts.json`):** Register and manage verified target accounts across YouTube, Spotify, Blog/RSS, Substack, Medium, Instagram, X/Twitter, Reddit, LinkedIn, TikTok, GitHub, Dev.to, HackerNews, and GitLab under the strict Zero-Substitution identity gate (`who link-account`, `who accounts`, `CognitiveTwin.link_account`, `CognitiveTwin.list_accounts`, `CognitiveTwin.unlink_account`), including candidate promotion from `who hunt` and automatic linked-feed polling in `who monitor`.
- **Multi-Platform Provenance Source Adapters (`MultiPlatformAdapterHub`):**
  - **YouTube Adapter:** Channel Atom feed polling, WebVTT/SRT/`json3` rolling-caption deduplication, strict uploader/speaker attribution gate, and zero-FFmpeg metadata honesty.
  - **Spotify Adapter:** Public playlist embed/oEmbed ingestion plus official `StreamingHistory*.json` / `endsong_*.json` (`msPlayed < 30000` skip filter) and Exportify CSV/JSON/text ingestion isolated strictly in `vault/cultural_signals.json` with `source_id` & `account_id` provenance.
  - **Blog / RSS Adapter:** Automatic HTML `<link rel="alternate">` feed discovery, Substack/Medium feed transforms, and multi-author Zero-Substitution checks.
  - **Social Media Adapter:** Official user data-export ingestion for X/Twitter (`tweets.js`), Instagram (`posts_1.json`), LinkedIn (`Shares.csv`), TikTok (`user_data.json`), and public Reddit `.rss`/`.json` feeds with automatic PII redaction (`who sync-accounts`, `who harvest --export-path`).
- **Source Provenance Manifest & Rollback / Rebuild Propagation (`SourceLifecycleManager` / `vault/source_manifest.json`):** Track every raw corpus document and cultural signal by `source_id` and `account_id`, and propagate source/account revocation (`who sources`, `who revoke-source`, `CognitiveTwin.revoke_source`) across `raw_data/`, `cultural_signals.json`, `monitored_feed_history.json`, `learned_skills/`, `knowledge_graph.json`, `concept_network.json`, `character.json`, and `vault/chroma/` atomic vector replacement (or clean empty-profile purge when zero primary sources remain).

## [1.3.2] - 2026-12-06

### Fixed
- **Bundled `Target X` Demo Profile & Offline Oracle Citations:** Upgraded `profiles/target_x/raw_data/systems_doctrine.md` to first-person `authorship: self` provenance and bundled deterministic offline vector index metadata (`local_vector_index.json`, `vector_index_meta.json`), raising `who evaluate-profile --target "Target X"` from `42%` (`MISSING_INDEX`, `0/3` citations) to `CORPUS_AND_INDEX_VERIFIED` (`100%` citation validity, `0.0%` hallucination rate, `Recall@3 = 1.0`). Fixed `OfflineProvider` to recognize `[P1 | ...]` passage citations emitted by `Oracle.ask`.
- **MCP Server Multi-Turn Session Memory & JSON-RPC Error Handling:** `MCPServer` now caches `CognitiveTwin` instances per target with automatic vault-mtime invalidation so sequential `who_chat` turns retain `TwinChat.history`, and emits standard JSON-RPC `-32700` (`Parse error`) / `-32600` (`Invalid Request`) responses on malformed stdio payloads.
- **Docker & Neo4j Compose Alignment:** Installed `.[full]` drivers (`neo4j`, `chromadb`, `scholarly`, `yt-dlp`) in `Dockerfile`, bound `docker-compose.yml` Neo4j ports to `127.0.0.1`, and switched the Neo4j healthcheck from `wget` to `cypher-shell`.
- **Subprocess Test Isolation:** `tests/conftest.py` and `integration_tests/conftest.py` now export isolated `PROFILES_DIR` and clear all external provider API keys so subprocess tests cannot leak targets into workspace `profiles/`.

### Changed
- **Release, CI, Docs & Lint Pipelines:** Added automated GitHub Release creation (`softprops/action-gh-release@v2`) alongside PyPI Trusted Publishing in `release.yml`, added Python `3.13` to the Ubuntu/Windows CI matrix, added `docs.yml` (`mkdocs build --strict`), aligned `requirements.txt` with `pyproject.toml` core dependencies, and enforced repo-wide `ruff check` (`E`, `F`, `W`, `I`) with zero warnings across `src/`, `tests/`, `integration_tests/`, `examples/`, and `benchmarks/`.

## [1.3.1] - 2026-12-05

### Fixed
- **Anchored Speaker Attribution & Uninterrupted Quote Verification:** Replaced substring speaker checks with line-start anchored role parsing, isolated diarization metadata headers (`STRUCTURAL_HEADING`), and prevented `quote_verifier` from stitching quotes across interlocutor turns.
- **Vector Budget, Space Compatibility & Atomic Replace:** Enforced deterministic `<= 150` per-document chunk sampling *before* `get_embedding()`, persisted `vector_index_meta.json`, detected `INDEX_INCOMPATIBLE` dimension/model mismatches, and guaranteed atomic `replace=True` index writes.
- **Honest Profile Evaluation:** Rejected malformed index records (`INVALID_INDEX_RECORDS`), capped incompatible indexes, removed `RESEARCH_GRADE` verdict and `0.12` Brier floor, and added capability-specific verdicts and `Recall@3` / speaker-leak checks.
- **Natural Turkish `TwinChat` & Symmetric `1:1` Psychometrics:** Separated pure social turns from factual queries, detected ASCII/diacritic-free Turkish prompts, preserved dialogue turn boundaries vs. wrapped prose, added word-boundary manipulation matching, and calibrated psychometric indices with unweighted `Beta(1.5 + pos, 1.5 + opp)`.

## [1.3.0] - 2026-12-04

### Added & Fixed
- Strict speaker attribution gates, OSINT candidate quarantine, honest live-monitor timestamps/authorship metadata, and legacy third-party dossier exclusion.

## [1.2.1] - 2026-12-03

### Added
- Independent Turkish/English evaluation benchmark (`benchmarks/tr_en/v1`), live Neo4j 5.26 & ChromaDB storage contract workflows, and document/graph resource budgets.

## [1.2.0] - 2026-12-02

### Added
- Passage-level provenance tracking, 3-tier reproducible academic literature pooling, pre-generation evidence gates, and psychometric short-corpus `INSUFFICIENT_DATA` guards.

## [1.1.3] - 2026-11-30

### Added & Fixed
- Fail-closed profile slug collision protection, interlocutor/author isolation, Neo4j target scoping, and PyPI Trusted Publishing.

## [1.0.0] - 2026-11-24

### Added
- Initial stable release of `who??`: Python Agent SDK, 7-tool JSON-RPC 2.0 MCP Server, multi-provider LLM support (Claude, OpenAI, Gemini, Ollama, Offline), Boltzmann-Gibbs scenario simulator, and psycholinguistic vault pipeline.
