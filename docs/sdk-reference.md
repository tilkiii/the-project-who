# Python Agent SDK Reference

The `who` package provides a Python interface designed for AI agents (**Anthropic Claude**, **OpenAI / ChatGPT**, **Google Gemini**, **Ollama**), MCP servers, and offline behavioral analysis workflows.

## Top-Level Exports

```python
from who import (
    CognitiveTwin,
    AcademicResearcher,
    list_targets,
    get_target,
)
```

For native multi-LLM tool calling across OpenAI, Claude, Gemini, and MCP:

```python
from who.mcp_server import MCPServer, get_tool_schemas
```

---

## `list_targets()`

Retrieves all targets currently available in the local vault.

```python
targets = list_targets()
for t in targets:
    print(t["slug"], t["is_ready"], t["raw_documents_count"])
```

## `get_target(target_name: str) -> CognitiveTwin`

Convenience factory, equivalent to `CognitiveTwin(target_name)`.

---

## `CognitiveTwin`

Interface to an individual target's cognitive digital twin.

### Constructor
```python
twin = CognitiveTwin(target_name: str, mode: str = "autodetect")
```

### Methods

#### `chat(message: str, tone: Optional[str] = None) -> str`
Sends an interactive message and receives an in-character response calibrated to the target's persona, memory, and operational guardrails.

#### `ask(question: str) -> Dict[str, Any]`
Asks an analytical question backed by primary corpus quotes, knowledge graph links, and a quantified confidence score.

- `evidence_status`: `EVIDENCE_MATCHED`, `NO_DIRECT_ANSWER` (the passages do not tell), `NO_RELEVANT_EVIDENCE`, `ANSWER_NOT_SUPPORTED` (the answer rests on an unrelated passage), `ANSWER_CONTRADICTS_EVIDENCE`, `CONTESTED_EVIDENCE`, `UNCITED_ANSWER` or `INVALID_CITATION`.
- `answer_check`: `answered`, `not_answered`, `unrelated`, or `not_checked` (for example offline).

#### `simulate_scenario(scenario: str) -> Dict[str, Any]`
Simulates how the target would plausibly react to a hypothetical scenario proposition.

#### `simulate_monte_carlo(scenario: str, iterations: int = 25, ...) -> Dict[str, Any]`
Runs a multi-iteration scenario simulation. With an AI provider it delegates to the evidence-bootstrap ensemble; offline it runs an experimental heuristic sweep (softmax over hand-weighted action scores) returning branch probabilities, payoff bounds, CAPS context shifts, and sensitivity findings.

The two modes return **different schemas**; check `result.get("method")`:
- `"evidence_bootstrap_ensemble"` (AI provider; `samples = min(iterations, 20)`, one LLM call each): same result as `simulate_ensemble` — `status`, `stance_distribution`, `dominant_stance`, `agreement`, `normalized_entropy`, `citation_validity`, `stance_support`, `runs`.
- otherwise (offline, or `WHO_SIMULATION_MODE=heuristic`): `branch_probabilities`, `dominant_branch`, `expected_nash_payoff`, `payoff_bounds`, `critical_sensitivity`, `strategic_synthesis`, `model_transparency`.

#### `simulate_ensemble(scenario: str, samples: int = 12, subset_size: int = 5, random_seed: Optional[int] = 42) -> Dict[str, Any]`
Evidence-bootstrap ensemble: the twin reacts to the scenario `samples` times, each time grounded in a different bootstrap slice of the subject's own passages. Returns the stance distribution, agreement, citation validity and the passages behind each stance. The shares measure evidence agreement, not a calibrated probability of real behaviour. Offline it returns `status: REQUIRES_LLM_PROVIDER`.

#### `explain(claim: str) -> Dict[str, Any]`
Traces any claim or behavioral assertion back to primary quotes, graph paths, and epistemic confidence.

- `evidence_alignment_status`: `SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONTRADICTED_BY_CORPUS`, `CONTESTED`, `TOPICAL_OVERLAP_ONLY`, `UNSUPPORTED` or `LANGUAGE_MISMATCH` (the claim is in another language than the corpus and could not be translated offline).
- `atomic_claims`: the status of each part of a compound claim. `unverified_details`: details that no passage mentions.
- `translated_claim`: the translation that was checked, or `None`. `translation_word_choices`: words of the translation that were compared as another equally good translation, because the passage uses that one (`{"modification": "revision"}`).

- `evidence_check`: `words`, or `meaning` when the AI provider compared the meaning. `deciding_quote` is then the sentence of the passage that decided it. The passages are sent only if the search index was built with the same provider or the provider is local.

#### `compose_outreach(goal: str, context: Optional[str] = None) -> Dict[str, Any]`
Generates communication drafts aligned with the target's epistemic framing and stress-tests them against potential objections.

#### `analyze_drift(new_texts=None, new_documents=None) -> Dict[str, Any]`
Measures longitudinal psycholinguistic drift relative to the target's baseline corpus.

#### `backtest(holdout_ratio: float = 0.25) -> Dict[str, Any]`
Runs Temporal Holdout Validation over chronological target texts to report Brier Score and holdout consistency.

#### `verify_response(candidate_text: str) -> Dict[str, Any]`
Checks a candidate response against the target's stylometric profile (Jensen-Shannon Divergence) and boundary rules.

#### `get_profile() -> Dict[str, Any]`
Returns full target metadata including psychometrics, CAPS matrix, stated vs. revealed framing, character lore, and active decision boundaries.

#### `get_operational_rules() -> List[str]`
Returns the active behavioral guardrails (e.g., `["[TACTICAL_TRANSACTIONALISM] ...", "[STOIC_EQUANIMITY] ..."]`).

#### `get_knowledge_graph() -> Dict[str, Any]`
Returns the target's concept knowledge graph nodes and relationships.

#### `link_account(url_or_handle: str, platform: str = "auto", *, authorship: str = "self", display_name: Optional[str] = None, notes: str = "") -> Dict[str, Any]`
Registers a verified digital account (YouTube, Spotify, Blog/RSS, Substack, Medium, Instagram, X/Twitter, Reddit, LinkedIn, TikTok, GitHub) under the Zero-Substitution identity gate.

#### `list_accounts(include_revoked: bool = False) -> List[Dict[str, Any]]`
Lists verified linked accounts registered for this target.

#### `sync_accounts(*, account_id: Optional[str] = None, export_path: Optional[Path | str] = None, max_items: int = 10, rebuild: bool = False) -> Dict[str, Any]`
Syncs active linked feeds/playlists and optional local data exports (`tweets.js`, `posts_1.json`, `Shares.csv`, `user_data.json`, `StreamingHistory*.json`, `.vtt`/`.srt`), recording provenance in `vault/source_manifest.json` and optionally recompiling the vault.

#### `list_sources(include_revoked: bool = False) -> List[Dict[str, Any]]`
Lists all tracked raw corpus documents and isolated cultural signals in the target's provenance manifest.

#### `revoke_source(*, source_id: Optional[str] = None, account_id: Optional[str] = None, file_name: Optional[str] = None, source_url: Optional[str] = None, rebuild: bool = True) -> Dict[str, Any]`
Revokes a source or linked account, deletes its raw files and cultural signal entries, and recompiles learned skills, knowledge graph, vectors, and character lore from remaining verified sources.

#### `unlink_account(account_id_or_url: str, *, revoke_sources: bool = True, rebuild: bool = True) -> Dict[str, Any]`
Marks a linked account as revoked and optionally revokes all its ingested sources and recompiles the vault.

---

## `AcademicResearcher`

Autonomous academic literature retrieval and empirical rigor evaluator across arXiv, PubMed, Semantic Scholar, and Crossref.

```python
from who import AcademicResearcher

researcher = AcademicResearcher()
res = researcher.research_topic("cognitive rigidity under stress", limit=5)
print(res["status"], res["total_papers_found"], res["source_errors"])
```

`status` is `COMPLETED`, `PARTIAL` (some repositories failed; see `source_errors`), `NO_RESULTS` or `FAILED`. When nothing is found, `papers` is empty: no placeholder or baseline papers are substituted.

With `AcademicResearcher(target_name=...)` and `research_topic(..., ingest=True)`, retrieved papers are saved in the profile's `raw_data/` as third-party bibliographic context (`authorship_mode: third_party`, `speaker: BIBLIOGRAPHIC_CONTEXT`) and registered in `vault/source_manifest.json`, so `who-twin sources` lists them and `who-twin revoke-source` can remove them. They never count as the target's own words.

---

## Native LLM Tool Calling (`get_tool_schemas` + `MCPServer.dispatch_tool_call`)

```python
from who.mcp_server import MCPServer, get_tool_schemas

mcp = MCPServer()

# Supported values: "mcp", "openai", "chatgpt", "anthropic", "claude", "gemini", "google", "ollama", "vllm", "groq", "deepseek", "openrouter", "mistral"
openai_tools = get_tool_schemas("openai")
claude_tools = get_tool_schemas("anthropic")
gemini_tools = get_tool_schemas("gemini")
ollama_tools = get_tool_schemas("ollama")

# Dispatch from OpenAI JSON-string arguments or Claude/Gemini dict arguments:
result = mcp.dispatch_tool_call("who_get_profile", {"target": "Target X"})
```
