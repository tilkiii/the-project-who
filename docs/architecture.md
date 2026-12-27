# Architecture & System Design

The `who??` engine has three stages: **Ingestion**, **Profiling**, and **Delivery** (SDK, CLI, MCP). It is a research prototype: the profile is a probabilistic summary of the texts you provide, and several scores are hand-tuned heuristics.

```mermaid
graph TD
    subgraph Data Layer
        H[Source adapters & harvesters] --> R[Raw Data Corpus]
        R --> V[Vector Embedder - ChromaDB]
        R --> G[Knowledge Graph - NetworkX / Neo4j]
    end

    subgraph Profiling Layer
        V & G --> P[Lexical Indicator Profiler]
        P --> S[Learned Skills & Decision Boundaries]
        S --> C[Cognitive Twin Engine]
    end

    subgraph Delivery Layer
        C --> SDK[Python SDK]
        C --> CLI[Terminal CLI]
        C --> MCP[Model Context Protocol Server]
    end
```

## 1. Zero-Substitution Entity Resolution
False attribution makes a profile worthless. Ingestion matches the identifier you give exactly (name, `@handle` or e-mail) and never merges records of people with similar or extended names into a profile.

## 2. What `learn` shows
`learn` counts words in the person's own texts and shows only what it counted:
1. **Writing style** (hedges more than asserts, asserts more than hedges, or about equal): only with at least 100 words and at least 5 hedging or certain words; otherwise "not enough text (N words)".
2. **Absolute statements, words about loss and gain, stated views and reported actions, kinds of situation, time of day:** counts, or "not enough data" with no number.
3. **Conflicting statements:** the groups of ideas joined by conflicting relations in the concept graph, or "none found among N relations".

Profiles with fewer than 100 words of the person's own text are marked `THIN` in `targets`, `doctor`, the SDK and MCP. They still work.

These are word-level signals from the corpus, not psychological measurements of a person.

### Finding the passages
`ask`, `chat`, `simulate` and `explain` search the texts in two ways and join the two rankings:
1. **By words**, over every passage of every document. Turkish word forms count as one word.
2. **By meaning**, over the search index. The index holds up to 150 passages of each document, spread over the whole document; `build-vault` says when a document has more. `WHO_MAX_INDEXED_PASSAGES` raises the limit (one provider call for each passage).

`ask` gives the model up to 24 passages. If the model says that they do not answer the question, it is asked once for other words that an answer may contain, and the search is repeated with them. Only the passages that the answer cites are shown and checked.

### Checking a claim
`explain` compares the claim with the found passages by words. With a provider that already has the passages (see `evidence_check` in the [SDK reference](sdk-reference.md)), the meaning is checked too:
1. **Find.** The model names the sentences that show the claim or say the opposite. Each must be in the passage word for word, or the answer is dropped.
2. **Compare.** A separate question sees only those sentences, with the text around them, and writes down what the claim says and they do not.
3. **Settle a doubt.** Only when the two disagree, a third question checks the named doubt against all found passages. A doubt that stays open means "not shown".

Numbers and words such as "only" must also be in the quoted sentences themselves; if not, the claim is at most partly supported.

## 3. Behavioral boundaries
Derived rules (e.g. `[TACTICAL_TRANSACTIONALISM]`, `[STOIC_EQUANIMITY]`) shape the LLM system prompt to reduce persona drift in multi-turn chats. A rule is written only when the person's own texts have at least 100 words and at least 5 matching words for it; otherwise there is no rule.

## 4. Simulation and Arena (need an AI provider)
- **`simulate`:** the model describes how the person might react, using only the passages of their texts that relate to the scenario, and cites them. The result is the answer and those passages, with no score.
- **`simulate --monte-carlo`:** the model reacts several times, each time from a random sample of the person's passages, and the stances are counted. The counts show how consistent the texts are, not a probability that the real person will act that way.
- **`arena`:** each twin speaks from its own quotes; the model then lists where they agree and disagree.
- Without a provider these commands print what is needed and exit with code 1; the SDK and MCP return `REQUIRES_LLM_PROVIDER`. A failed provider call returns an error (`PROVIDER_FAILED`) and never a template.
