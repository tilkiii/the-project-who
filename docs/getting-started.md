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

Quantitative feature extraction, graph analytics, and offline corpus-grounded synthesis run **100% offline with zero API keys**. For full natural-language generation, copy `.env.example` to `.env` and configure any provider you prefer:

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

## Quick CLI Usage

Once installed, the `who-twin` command (or `python -m who.cli`) is available in your shell. The old `who` command still works for now but is deprecated, because it clashes with the system `who` command on Linux and macOS:

### 1. List Available Profiles
```bash
who-twin targets
```

### 2. Interactive Twin Chat
```bash
who-twin chat --target "Target X"
```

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
