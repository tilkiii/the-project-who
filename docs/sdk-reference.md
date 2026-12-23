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
Sends a message and receives an in-character reply based on the person's own texts. Only replies that pass the evidence check are kept in the conversation history.

#### `ask(question: str) -> Dict[str, Any]`
Answers a question from the person's own texts, with the quotes behind the answer. Without an AI provider the status is `PASSAGES_ONLY` and the result lists the closest passages instead of a written answer; a failed provider call gives `PROVIDER_FAILED`.

- `evidence_status`: `EVIDENCE_MATCHED`, `NO_DIRECT_ANSWER` (the passages do not tell), `NO_RELEVANT_EVIDENCE`, `ANSWER_NOT_SUPPORTED` (the answer rests on an unrelated passage), `ANSWER_CONTRADICTS_EVIDENCE`, `CONTESTED_EVIDENCE`, `UNCITED_ANSWER` or `INVALID_CITATION`.
- `answer_check`: `answered`, `not_answered`, `unrelated`, or `not_checked` (for example offline).

#### `simulate_scenario(scenario: str) -> Dict[str, Any]`
How the person might react to a scenario, written by the AI provider from the passages of their own texts that relate to it. Returns `status`, `simulation_analysis`, `evidence_pool` and `cited_passages`. Statuses: `OK`, `INSUFFICIENT_EVIDENCE` (no passage relates to the scenario), `REQUIRES_LLM_PROVIDER` (no provider; nothing is generated) and `PROVIDER_FAILED` (the provider did not answer; nothing is generated).

#### `simulate_monte_carlo(scenario: str, iterations: int = 25, ...) -> Dict[str, Any]`
Runs `simulate_ensemble` with `samples = min(iterations, 20)`. Needs an AI provider.

#### `simulate_ensemble(scenario: str, samples: int = 12, subset_size: int = 5, random_seed: Optional[int] = 42) -> Dict[str, Any]`
The twin reacts to the scenario `samples` times, each time from a different random sample of the person's own passages. Returns `stance_counts` (how many answers took each stance), `citations_total` and `citations_invalid`, and the passages behind each stance. The counts show how consistent the texts are, not the chance that the person acts so. Without a provider it returns `status: REQUIRES_LLM_PROVIDER`; a failed call stops the run with `PROVIDER_FAILED`.

#### `explain(claim: str) -> Dict[str, Any]`
Checks a claim against the person's own texts and returns the passages for and against it.

- `evidence`: `{"supporting": int, "contradicting": int, "sources": int, "checked_by": "words" | "meaning"}`, the passages counted for and against the claim and the number of distinct source files they come from.
- `confidence_score` and `confidence_rating_str` were removed in 2.0. They described the amount of evidence, not the chance of being right. Use `evidence`.

- `evidence_alignment_status`: `SUPPORTED`, `PARTIALLY_SUPPORTED`, `CONTRADICTED_BY_CORPUS`, `CONTESTED`, `TOPICAL_OVERLAP_ONLY`, `UNSUPPORTED` or `LANGUAGE_MISMATCH` (the claim is in another language than the corpus and could not be translated offline).
- `atomic_claims`: the status of each part of a compound claim. `unverified_details`: details that no passage mentions.
- `translated_claim`: the translation that was checked, or `None`. `translation_word_choices`: words of the translation that were compared as another equally good translation, because the passage uses that one (`{"modification": "revision"}`).

- `evidence_check`: `words`, or `meaning` when the AI provider compared the meaning. `deciding_quote` is then the sentence of the passage that decided it, or several sentences joined with ` / `. The passages are sent only if the search index was built with the same provider or the provider is local.

#### `compose_outreach(goal: str, context: Optional[str] = None) -> Dict[str, Any]`
Writes a message to the person from their own passages, lists why they might turn it down, and improves it. Needs an AI provider (`REQUIRES_LLM_PROVIDER` without one, `PROVIDER_FAILED` on a failed call).

#### `analyze_drift(new_texts=None, new_documents=None) -> Dict[str, Any]`
Compares new texts with the profile's texts: changes in word use, hedging and absolute statements, and in the main ideas. The changes describe the texts, not the person.

#### `verify_response(candidate_text: str) -> Dict[str, Any]`
Checks a candidate reply the way chat does before it answers: the passages of the person's own texts that support or contradict it, personal claims no passage backs (`epistemic_claim_support`), and the boundary rules. `referee_gate_passed` says whether chat would accept the reply. Since 1.8 the internal style-distance numbers (`stylometric_jsd`, `stylometric_fidelity_score`) are not returned; `stylometric_alignment` holds only `style_gate_passed`.

`backtest()` was removed in 1.8: it did not measure how accurately the twin answers.

#### `get_profile() -> Dict[str, Any]`
Returns the profile: `status` (`READY`, `THIN` when built from fewer than 100 words of the person's own text, `PARTIAL_NO_VAULT`, `RAW_ONLY`, `CORRUPT_ARTIFACT`, `NOT_FOUND` or `EMPTY`), `own_words`, `cognitive_style` (`None` unless the texts have at least 100 words and enough hedging or certain words), the stored counts, character lore and decision boundaries. Percentages, threshold labels and guessed intervals are left out. A `THIN` profile can be used.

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
