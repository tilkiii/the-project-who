<div align="center">

<img src="assets/logo.svg" alt="who?? logo" width="120" height="120" />

# who??

**Build a "digital twin" of a person from their own words, and every answer it gives points back to the exact passage it came from.**

[![PyPI version](https://img.shields.io/pypi/v/the-project-who.svg)](https://pypi.org/project/the-project-who/)
[![CI](https://github.com/tilkiii/the-project-who/actions/workflows/ci.yml/badge.svg)](https://github.com/tilkiii/the-project-who/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![MCP Server](https://img.shields.io/badge/MCP-server-purple.svg)](https://modelcontextprotocol.io)

</div>

---

## What it does

You give `who??` texts a person wrote or said: articles, interview transcripts, video captions, documents, chat exports. It builds a local profile from them, and then you can:

- **Ask questions about the person** and get answers tied to quotes from their own texts.
- **Check a claim** ("this person prioritizes empirical evidence") against the corpus and see which passages support it.
- **Chat with the twin** or **simulate a reaction** to a scenario, with the sources it relied on.

Everything is stored on your machine in `profiles/<name>/`. You can use it from the command line, from Python, or as an MCP server for Claude Desktop, Claude Code, Cursor and other agents.

**What it is not:** who?? builds a character analysis from a person's own texts and from cognitive-science literature, and uses it to predict how they would respond. Every prediction is grounded in their own words, but none is certain. It is not a mind reader, not a clinical diagnosis tool, and not a surveillance tool.

## A real example

The repository ships with **Target X**, a fictional demo profile built from a single short document ([`profiles/target_x/raw_data/systems_doctrine.md`](profiles/target_x/raw_data/systems_doctrine.md)). Target X is not a real person.

The output below is a real run of the tool on that demo profile, in offline mode (no API key):

```console
$ who-twin explain --target "Target X" --claim "Prioritizes empirical verification"

                                   Probabilistic Behavioral Finding
┌────────────────────┬────────────────────────────────────────────────────────────────────────────────┐
│ Evidence Status    │ SUPPORTED                                                                      │
│ Observed Pattern   │ The data suggests a plausible alignment with: Prioritizes empirical            │
│                    │ verification                                                                   │
│ Confidence Score   │ 17% (Derived from 1 primary quotes and 1 verified sources)                     │
│ Assessment         │ Based on observed evidence from systems_doctrine.md, the data suggests a       │
│                    │ plausible alignment with Prioritizes empirical verification. Confidence Score: │
│                    │ 17% (Derived from 1 supporting primary quotes).                                │
│ Evidence Sources   │ • Based on observed evidence from systems_doctrine.md                          │
│ Primary Quotes     │   "Strategic trust is never granted on rhetoric or goodwill; I require         │
│                    │ empirical verification, transparent audit checkpoints, and symmetric           │
│                    │ skin-in-the-game commitments before endorsing any institutional or technical   │
│                    │ proposal. Theoretical assertions without empirical grounding or probabilistic  │
│                    │ bounds are rejected until expected utility and failure modes are quantified."  │
└────────────────────┴────────────────────────────────────────────────────────────────────────────────┘
```

The quote is copied word for word from the source document. *Evidence Status* says whether the subject's own words support the claim, contradict it, or do not address it; only sentences that actually support the claim count as evidence, so on-topic passages that merely share vocabulary are not listed. The 17% is deliberately modest: the demo corpus is one page long and offline mode uses a lexical matcher. A claim the corpus does not address (for example "Enjoys baking sourdough bread") is reported as UNSUPPORTED with 0%, and one it contradicts ("Trusts proposals based on goodwill and rhetoric alone") as CONTRADICTED BY CORPUS. With an AI provider and a larger corpus, the tool can say more, and it says how much evidence it had.

## Install

Python 3.10 or newer.

```bash
git clone https://github.com/tilkiii/the-project-who.git
cd the-project-who
pip install -e .
```

Installing from source includes the Target X demo profile. `pip install the-project-who` also works; run `who-twin demo` once to add the demo profile to your `profiles/` folder.

This installs the `who-twin` command. If it is not found on your `PATH` (common on Windows), `python -m who.cli` does the same thing.

> [!NOTE]
> Earlier versions used the command `who`. That name clashes with the built-in `who` command on Linux and macOS, so it was renamed to `who-twin`. `who` still works for now but prints a deprecation notice and will be removed in a future release.

Optional extras:

```bash
pip install -e ".[gemini]"            # Google Gemini support
pip install -e ".[local-embeddings]"  # better local semantic search (recommended with Claude)
pip install -e ".[full]"              # ChromaDB, Neo4j, scholarly, yt-dlp
pip install -e ".[ml]"                # heavy local ML: Docling, PaddleOCR, BERTopic, Crawl4AI
pip install -e ".[dev]"               # pytest, ruff, mypy
```

## Choose an AI provider

`who??` runs without any API key, but then it is limited (see below). For natural-language answers, chat and the ensemble simulation, copy `.env.example` to `.env` and fill in **one** provider key.

```ini
# Google Gemini (has a free tier). Needs: pip install -e ".[gemini]"
GEMINI_API_KEY=your_key
# WHO_PROVIDER=gemini

# Anthropic Claude
ANTHROPIC_API_KEY=your_key
# WHO_PROVIDER=anthropic
```

If several keys are set and `WHO_PROVIDER` is not, the tool picks the first one it finds in this order: **Claude, Gemini, OpenAI, Groq, DeepSeek, OpenRouter, Mistral, Ollama** (local). Set `WHO_PROVIDER` to choose explicitly. Run `who-twin providers` to see which one is active.

A few practical notes:

- **Claude** has no embedding API. Install `.[local-embeddings]` for good semantic search, otherwise search falls back to a simple lexical method.
- **Gemini** provides both text generation and embeddings.
- **Ollama** runs fully locally with no key. If you set `WHO_PROVIDER=ollama` and it is not running, the tool uses offline mode and never switches to a cloud provider.

**What works without any key:** text cleaning, speaker separation, lexical and statistical features, the concept graph, quote search, and `explain` (as in the example above). Chat, open questions and simulations still run, but they return short template answers built from the corpus instead of real generated text, and they say so.

## Quick start

```bash
# See what is installed and which profiles exist
who-twin doctor
who-twin targets

# Try the demo profile (the first line is only needed after pip install the-project-who)
who-twin demo
who-twin explain  --target "Target X" --claim "Prioritizes empirical verification"
who-twin ask      --target "Target X" --prompt "What does this person require before trusting a proposal?"
who-twin chat     --target "Target X"
who-twin simulate --target "Target X" --scenario "A partner wants to change the contract alone, with no audit." --monte-carlo

# Guided setup: pick a provider, add a folder of texts, build the first profile
who-twin init

# Or step by step, from documents you have the right to use
who-twin harvest     --target "Subject A" --docs-dir ./texts --authorship self
who-twin learn       --target "Subject A"
who-twin build-vault --target "Subject A"
who-twin evaluate-profile --target "Subject A"
```

**Tell it who wrote the texts.** who?? does not guess: without `--authorship`, documents are kept as context only and no profile can be built from them. Use `self` for the person's own texts. Put interviews in a separate folder and harvest them on their own with `--authorship interview`; each answer must start with the person's name and each question with `Interviewer:`. Texts by others about the person are `third_party`, which keeps them as context.

**After switching AI providers,** run `who-twin reindex --target "Subject A"`. A search index only works with the embedding model that built it. Until you rebuild it, the tool says so and uses simple word search, which can miss passages that say the same thing in other words. `who-twin targets` shows which profiles need it. With a cloud provider this sends the person's own passages to that provider.

`who-twin --help` lists every command.

### From Python

```python
from who import CognitiveTwin

twin = CognitiveTwin("Target X")

finding = twin.explain("Prioritizes empirical verification")
print(finding["confidence_rating_str"], finding["evidence_sources"])

answer = twin.ask("What does this person require before trusting a proposal?")
reply = twin.chat("Would you sign a contract with no audit clause?")

# Needs an AI provider (returns status REQUIRES_LLM_PROVIDER offline)
sim = twin.simulate_ensemble("A partner wants to change the contract alone, with no audit.")
```

More in [`examples/`](examples/) and the [SDK reference](docs/sdk-reference.md).

### As an MCP server

Add this to your MCP client config (Claude Desktop, Claude Code, Cursor):

```json
{
  "mcpServers": {
    "who": {
      "command": "who-twin",
      "args": ["mcp"]
    }
  }
}
```

If your MCP client cannot find `who-twin`, use the full path to it, or `"command": "python"` with `"args": ["-m", "who.cli", "mcp"]`. The server exposes seven tools: `who_list_targets`, `who_get_profile`, `who_chat`, `who_simulate`, `who_explain`, `who_academic_research` and `who_compose_outreach`. Details in [MCP protocol](docs/mcp-protocol.md).

You can also export the same tools as function-calling schemas for OpenAI, Anthropic, Gemini or Ollama with `who.mcp_server.get_tool_schemas(...)`.

## How the simulation works

`simulate --monte-carlo` (or `twin.simulate_ensemble` in Python) does not invent a personality. With an AI provider it runs an **evidence-bootstrap ensemble**:

1. It finds the person's own passages that relate to the scenario.
2. It draws several random subsets of those passages.
3. For each subset, the model reacts to the scenario using only those passages and picks a stance: accept, counter, concede, walk away, or "not enough evidence". It must cite the passages it used.
4. The results are combined into a stance distribution, an agreement score, and the passages behind each stance.

High agreement means the person's texts point one way. A spread means the texts are mixed or thin on that topic. **It is not a probability that the real person will act that way.**

Without a provider, `--monte-carlo` falls back to an older heuristic sweep, which is experimental.

## Supported sources

| Source | Formats |
|---|---|
| Documents | PDF, DOCX, PPTX, Markdown, TXT, images (with local OCR) |
| Transcripts and chats | WebVTT / SRT captions, Zoom and Teams transcripts, WhatsApp `.txt`, Telegram `.json`, email threads |
| Public channels | YouTube captions and channel feeds, blogs, Substack, Medium, RSS / Atom |
| Your own platform exports | X/Twitter, Instagram, LinkedIn, TikTok, Reddit, Spotify |
| Literature | arXiv, PubMed, Semantic Scholar, Crossref |

Each source keeps its provenance. In dialogues, the subject's lines are kept apart from the other speakers' lines, so the twin is not built from words someone else said. A source can be removed later with `revoke-source`, which also removes everything derived from it.

## Limits and responsible use

- **Only as good as the texts.** A short or one-sided corpus gives a thin, one-sided twin. Public texts show a public persona.
- **Not clinical.** The scores are lexical and statistical indicators from text. They are not psychological diagnoses.
- **Predictions, not certainties.** Answers and simulations predict how the person would respond, based on their own words and the literature. The real person may act differently.
- **Use texts you have the right to use:** public material, research corpora, your own writing, or data from people who agreed to it. Do not use `who??` for covert monitoring or to profile private individuals without consent. See [SECURITY.md](SECURITY.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## Documentation

[Getting started](docs/getting-started.md) · [Architecture](docs/architecture.md) · [SDK reference](docs/sdk-reference.md) · [MCP protocol](docs/mcp-protocol.md) · [Academic agent](docs/academic-agent.md) · [Changelog](CHANGELOG.md) · [Contributing](CONTRIBUTING.md)

## License

MIT. See [LICENSE](LICENSE).

## Thanks

We thank Kübranur Kılıç for her contributions.
