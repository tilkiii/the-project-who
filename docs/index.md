# who?? — Evidence-grounded cognitive digital twins

**who??** is an open-source research prototype for building a "digital twin" of a person from texts they wrote or said. Every answer it gives points back to the passages it came from.

You give it articles, transcripts, captions, documents or chat exports. It builds a local profile, and you can ask questions about the person, check a claim against the corpus, chat with the twin, or simulate a reaction to a scenario, each with the sources it relied on.

**What it is not:** it is not a mind reader, a clinical assessment, or a surveillance tool. It analyses a person's character from their own texts and from cognitive-science literature, and predicts how they would respond. Every prediction is grounded in their own words, but none is certain. It only knows what is in the texts you give it, and several scores (for example the offline simulation and the Arena agreement metrics) are hand-tuned heuristics.

---

## Key Capabilities

- **Grounded in primary quotes:** Answers cite passages from the subject's own texts. Similar names found elsewhere are never merged into a profile.
- **Python Agent SDK:** `from who import CognitiveTwin, AcademicResearcher, list_targets` for agent workflows.
- **Model Context Protocol (MCP) Server:** JSON-RPC 2.0 stdio server with 7 tools for Claude Desktop, Claude Code, Cursor and other MCP clients.
- **5 lexical indicators:** Non-clinical lexical indicators for Strategic Pragmatism, Need for Closure, Prospect Risk Calibration, Affective Volatility and Moral Foundations, with `INSUFFICIENT_DATA` guards on short corpora.
- **Literature lookup:** Searches arXiv, PubMed, Semantic Scholar and Crossref and keeps evidence tiers apart (`QUANTITATIVE_EXTRACTED`, `QUALITATIVE_ABSTRACT_MATCH`, `THEORETICAL_BACKGROUND_NO_EFFECT_SIZE`).

---

## Quick Example

```python
from who import CognitiveTwin

# Load the twin built from the (fictional) Target X demo corpus
twin = CognitiveTwin("Target X", mode="formal")

# Ask an in-character question; the answer is grounded in the corpus
reply = twin.chat("How do you approach negotiating with a counterpart who has more leverage?")
print(reply)
```

---

## Architecture at a Glance

```mermaid
flowchart LR
    A[Texts the user provides] --> B[Source adapters & ingestion]
    B --> C[Vector Vault & Knowledge Graph]
    C --> D[Cognitive Twin Engine]
    D --> E[Python SDK]
    D --> F[MCP Server]
    D --> G[CLI Shell]
```
