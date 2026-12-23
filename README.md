<p align="center">
  <img src="https://raw.githubusercontent.com/tilkiii/the-project-who/main/assets/who_hero.svg" width="100%" alt="who??: a digital twin built from a person's own words, with the quote behind every answer. Three claims are checked against a passage: one is contradicted, one is supported, one has no evidence." />
</p>

<p align="center">
  <a href="https://pypi.org/project/the-project-who/"><img src="https://img.shields.io/pypi/v/the-project-who?color=123A44&label=PyPI" alt="PyPI version" /></a>
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/Python-3.10%2B-123A44" alt="Python 3.10 or newer" /></a>
  <a href="https://github.com/tilkiii/the-project-who/actions/workflows/ci.yml"><img src="https://github.com/tilkiii/the-project-who/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI status" /></a>
  <a href="https://github.com/tilkiii/the-project-who/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-123A44" alt="MIT license" /></a>
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> &nbsp;&nbsp;
  <a href="#build-a-twin-from-your-own-texts">Your own texts</a> &nbsp;&nbsp;
  <a href="#use-it-from-python-or-an-ai-agent">Python and MCP</a> &nbsp;&nbsp;
  <a href="#limits-and-responsible-use">Limits</a> &nbsp;&nbsp;
  <a href="#documentation">Documentation</a>
</p>

`who??` reads texts a person wrote or said, such as articles, interviews, captions and chat exports, and builds a local profile of how they think and argue. You can then:

- **Check a claim** about the person and see the sentences that support or contradict it.
- **Ask questions** and get answers tied to quotes from their texts.
- **Chat with the twin**, or **simulate a reaction** to a situation, and see which passages it relied on.

It runs on your computer and works from the command line, from Python, or inside AI agents through MCP.

## See it work

The project comes with **Target X**, a fictional person with a one-page corpus. This is real output, produced without an AI provider or an API key:

<p align="center">
  <img src="https://raw.githubusercontent.com/tilkiii/the-project-who/main/assets/who_explain.svg" width="100%" alt="Terminal output of who-twin explain for the claim 'Prioritizes empirical verification'. Answer: Supported. Evidence: 1 passage for, 0 against, from 1 source. The matching sentence from systems_doctrine.md is quoted in full." />
</p>

The same check on three claims about Target X:

| Claim | Answer | What the person's text says |
|:--|:--|:--|
| Prioritizes empirical verification | **Supported** | It says so: "I require empirical verification…" |
| Trusts proposals based on goodwill and rhetoric alone | **Contradicted** | It says the opposite: "Strategic trust is never granted on rhetoric or goodwill…" |
| Enjoys baking sourdough bread | **No evidence** | It does not mention this, so `who??` does not guess |

When the texts show only part of a claim, the answer is **Partly supported**. When they point both ways, it is **Contested**. You always see how many passages speak for and against the claim, never a made-up confidence score.

## Quick start

You need Python 3.10 or newer.

```bash
pip install the-project-who
who-twin demo
who-twin explain --target "Target X" --claim "Prioritizes empirical verification"
```

`who-twin demo` copies the Target X profile into `profiles/` in the current folder. If your terminal cannot find `who-twin`, which is common on Windows, use `python -m who.cli` instead.

## Build a twin from your own texts

The guided setup asks for a provider, a name, a folder of texts and who wrote them, then builds the profile:

```bash
who-twin init
```

You can also run the steps yourself:

```bash
who-twin harvest     --target "Subject A" --docs-dir ./texts --authorship self
who-twin learn       --target "Subject A"
who-twin build-vault --target "Subject A"
who-twin ask         --target "Subject A" --prompt "What matters most to this person?"
```

`--authorship` says whose words the files contain. Keep each kind in its own folder and run `harvest` once per folder:

| Value | Use it for |
|:--|:--|
| `self` | Texts the person wrote |
| `interview` | Interviews and dialogues. Start each answer with the person's name and each question with `Interviewer:`; only the person's own lines count as evidence |
| `third_party` | Texts by others about the person, kept as context only |

If you leave `--authorship` out, `harvest` asks you. In a script it cannot ask, so the texts are kept as context only and are not used to build the profile.

<details>
<summary><b>Supported sources</b></summary>
<br />

| Source | Formats |
|:--|:--|
| Documents | PDF, DOCX, PPTX, Markdown, TXT, images (with local OCR) |
| Transcripts and chats | WebVTT and SRT captions, Zoom and Teams transcripts, WhatsApp `.txt`, Telegram `.json`, email threads |
| Public channels | YouTube captions and channel feeds, blogs, Substack, Medium, RSS and Atom |
| Your own platform exports | X/Twitter, Instagram, LinkedIn, TikTok, Reddit, Spotify |
| Literature | arXiv, PubMed, Semantic Scholar, Crossref |

Every source keeps a record of where it came from. `who-twin revoke-source` removes a source and everything derived from it.

</details>

<details>
<summary><b>Main commands</b></summary>
<br />

| Command | What it does |
|:--|:--|
| `explain` | Checks a claim against the texts |
| `ask` | Answers a question about the person, with evidence |
| `chat` | Opens a conversation with the twin |
| `simulate` | Describes how the person might react to a scenario (needs a provider) |
| `targets` | Lists your profiles and their state |
| `sources` / `revoke-source` | Lists sources, or removes one |
| `reindex` | Rebuilds the search index after you change provider |
| `providers` / `doctor` | Shows the active provider, or checks the installation |
| `purge` | Deletes a profile and its data |

`who-twin --help` lists the rest. The old command name `who` still works but is deprecated, because it clashes with a system command on Linux and macOS.

</details>

## Choose an AI provider

Without a provider, `explain` compares words only, so it misses most claims that say the same thing in other words. `ask` lists the closest passages and `chat` replies with the closest quote. Written answers and simulations need an AI provider. To set one up, run `who-twin init` or put one key in a `.env` file in the folder you work in.

| Provider | Setting | Good to know |
|:--|:--|:--|
| Google Gemini | `GEMINI_API_KEY` | Install with `pip install "the-project-who[gemini]"` |
| OpenAI | `OPENAI_API_KEY` | Covers both answers and search |
| Anthropic Claude | `ANTHROPIC_API_KEY` | Add `[local-embeddings]` for good search, because Claude has no embedding API |
| Ollama | `WHO_PROVIDER=ollama` | Runs on your computer, needs no key and never switches to a cloud provider |

Groq, DeepSeek, OpenRouter, Mistral and vLLM are supported too. If you set several keys, choose one with `WHO_PROVIDER`. After changing provider, run `who-twin reindex --target "Subject A"`. All settings are described in [`.env.example`](https://github.com/tilkiii/the-project-who/blob/main/.env.example).

**Privacy:** profiles stay in `profiles/` on your computer. With a cloud provider, the passages needed for an answer (up to 24 for a question, sometimes in two rounds) or for the search index are sent to that provider. Offline mode and Ollama send no texts to anyone. When a provider is active, `learn` also searches public paper databases and may send up to two topic keywords; `--no-research` turns that off.

## Use it from Python or an AI agent

```python
from who import CognitiveTwin

twin = CognitiveTwin("Target X")

finding = twin.explain("Prioritizes empirical verification")
print(finding["evidence_alignment_status"], finding["evidence"])

answer = twin.ask("What does this person require before trusting a proposal?")
print(answer["answer"])
```

To give an MCP client such as Claude Desktop, Claude Code or Cursor access to your twins, add this to its configuration:

```json
{
  "mcpServers": {
    "who": { "command": "who-twin", "args": ["mcp"] }
  }
}
```

The server offers seven tools, described in the [MCP guide](https://github.com/tilkiii/the-project-who/blob/main/docs/mcp-protocol.md). More Python examples are in [`examples/`](https://github.com/tilkiii/the-project-who/tree/main/examples).

## How it works

1. **Separate the speakers.** Each passage is labelled with who said it, so an interviewer's question is not mistaken for the person's opinion.
2. **Build the profile.** The person's passages go into a search index and a concept graph, along with language and topic statistics.
3. **Find the evidence.** For each question or claim, the whole of the texts is searched by words, and the search index by meaning. The closest passages are used.
4. **Check before answering.** A claim needs a sentence that actually supports it. With an AI provider, the meaning is checked as well as the words: one question finds the sentences, a second one compares them with the claim, and every quote must match the source text exactly.

<details>
<summary><b>How simulations work</b></summary>
<br />

`who-twin simulate` gives the AI provider the passages related to your scenario and asks how the person might react, with citations. With `--monte-carlo` it asks several times, each time with a different random sample of the passages. The model picks a stance (accept, counter, concede, walk away or not enough evidence), and you see how many answers took each one.

If most answers agree, the texts point one way. That is not the chance that the real person will act that way. Without a provider, the command says so and stops.

</details>

## Limits and responsible use

`who??` is in beta. It analyses a person's character from their own texts and from cognitive-science literature, and predicts how they would respond. The predictions are grounded in their words, but none is certain.

- **It is only as good as the texts.** A short or one-sided corpus gives a one-sided twin, and public texts show a public persona.
- **It is not a clinical tool.** The profile counts what is in the texts; it is not a psychological diagnosis.
- **It is not a surveillance tool.** Use public material, research corpora, your own writing, or texts from people who agreed. Do not profile private individuals without their consent.

See the [security policy](https://github.com/tilkiii/the-project-who/blob/main/SECURITY.md) and the [code of conduct](https://github.com/tilkiii/the-project-who/blob/main/CODE_OF_CONDUCT.md).

## Documentation

| Guide | What is in it |
|:--|:--|
| [Getting started](https://github.com/tilkiii/the-project-who/blob/main/docs/getting-started.md) | Installation, setup and everyday commands |
| [Python SDK](https://github.com/tilkiii/the-project-who/blob/main/docs/sdk-reference.md) | Classes, methods and return values |
| [MCP server](https://github.com/tilkiii/the-project-who/blob/main/docs/mcp-protocol.md) | Tools and client configuration |
| [Architecture](https://github.com/tilkiii/the-project-who/blob/main/docs/architecture.md) | How the parts fit together |
| [Literature research](https://github.com/tilkiii/the-project-who/blob/main/docs/academic-agent.md) | Searching and rating academic papers |
| [Changelog](https://github.com/tilkiii/the-project-who/blob/main/CHANGELOG.md) | What changed in each version |

## Contributing

Bug reports and pull requests are welcome. Start with the [contributing guide](https://github.com/tilkiii/the-project-who/blob/main/CONTRIBUTING.md), or [open an issue](https://github.com/tilkiii/the-project-who/issues).

Thanks to Kübranur Kılıç for her contributions.

## License

[MIT](https://github.com/tilkiii/the-project-who/blob/main/LICENSE)
