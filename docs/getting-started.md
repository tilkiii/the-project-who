# Getting Started

## Installation

Install `who??` directly via pip or clone from GitHub:

```bash
git clone https://github.com/tilkiii/the-project-who.git
cd the-project-who
pip install -e .
```

Optional extras:

```bash
# Persistent ChromaDB HNSW, Neo4j driver, scholarly, yt-dlp:
pip install -e ".[full]"

# Development & testing tools (pytest, ruff, mypy):
pip install -e ".[dev]"
```

## Optional LLM Provider Setup

Harvesting, `learn`, `build-vault`, `explain`, `ask` (closest passages) and `evaluate-profile` work without an API key. `simulate`, `compose`, `arena` and written answers from `ask` and `chat` need an AI provider. To set one up, copy `.env.example` to `.env` and configure any provider you prefer:

```ini
ANTHROPIC_API_KEY=...   # Claude
OPENAI_API_KEY=...      # ChatGPT (GPT-4o / GPT-4o-mini)
GEMINI_API_KEY=...      # Google Gemini
# Or Groq / DeepSeek / OpenRouter / Mistral, or local Ollama:
# OLLAMA_API_BASE=http://localhost:11434
```

Verify detected providers and system health at any time:

```bash
who-twin --version
who-twin doctor
who-twin providers
```

## Guided Setup

`who-twin init` asks for a provider, a name, a folder of texts and who wrote them, then builds the profile. In scripts:

```bash
who-twin init --yes --provider offline --target "Subject A" --docs-dir ./texts --authorship self
```

Step by step, the same is:

```bash
who-twin harvest     --target "Subject A" --docs-dir ./texts --authorship self
who-twin learn       --target "Subject A"
who-twin build-vault --target "Subject A"
```

`--authorship self` says that the person wrote these texts. Put interviews in a separate folder and harvest them on their own with `--authorship interview`; each answer must start with the person's name and each question with `Interviewer:`. Without `--authorship`, documents are kept as context only.

## Quick CLI Usage

Once installed, the `who-twin` command (or `python -m who.cli`) is available in your shell. The old `who` command still works for now but is deprecated, because it clashes with the system `who` command on Linux and macOS:

### 1. Add the Demo Profile and List Profiles
```bash
who-twin demo      # adds the fictional Target X; not needed in a git checkout
who-twin targets
```

### 2. Interactive Twin Chat
```bash
who-twin chat --target "Target X"
```

### 2b. Rebuild the Search Index after Switching Providers
```bash
who-twin reindex --target "Subject A"
```
A search index only works with the embedding model that built it. `who-twin targets` and `who-twin doctor` show profiles that need a rebuild; until then, searches match words only. If the provider cannot create embeddings, the old index is kept. With a cloud provider, the person's own passages are sent to that provider.

The bundled Target X index was built offline, so that it works without a key. It is write-protected. To rebuild it for your provider, set `WHO_ALLOW_DEMO_WRITE=1` first (PowerShell: `$env:WHO_ALLOW_DEMO_WRITE = "1"`). In a git checkout, `git restore profiles/target_x` brings the original back.

### 3. Ask Analytical Evidence Questions
```bash
who-twin ask --target "Target X" --prompt "What principles guide institutional decisions?"
```

### 4. Scenario & Monte Carlo Simulation
```bash
who-twin simulate --target "Target X" --scenario "Proposal demands unilateral control without audit transparency." --monte-carlo --iterations 25
```

### 5. Autonomous Academic Literature Search
```bash
who-twin research --topic "Bayesian mechanism design equilibrium" --sources arxiv
```

### 6. Verified Account Linking, Multi-Platform Sync & Rollback (`v1.4.0`)
```bash
who-twin link-account --target "Subject A" --url "https://subject-a.substack.com"
who-twin link-account --target "Subject A" --url "https://open.spotify.com/playlist/..."
who-twin accounts --target "Subject A"
who-twin sync-accounts --target "Subject A" --export-path ./social_exports --rebuild
who-twin sources --target "Subject A"
who-twin revoke-source --target "Subject A" --account-id acc_twitter_...
```

## Running the MCP Server (Claude Desktop, Claude Code, Cursor)

To expose `who??` as a Model Context Protocol tool provider to Claude Desktop, Claude Code, Cursor, or any MCP client:

```bash
who-twin mcp
```

Add the following to your `claude_desktop_config.json` (or `.mcp.json` / Cursor MCP config):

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
