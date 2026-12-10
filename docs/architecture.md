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

## 2. Five lexical indicators
Profiles report five non-clinical lexical indicators, each with an `INSUFFICIENT_DATA` guard on short corpora:
1. **Strategic pragmatism:** pragmatic, utility-focused framing vs. moral or emotional framing.
2. **Need for Cognitive Closure (NFC):** tolerance for ambiguity vs. a preference for firm decisions.
3. **Prospect risk calibration:** loss-averse vs. opportunity-seeking language.
4. **Affective volatility:** composure under challenge vs. emotional escalation.
5. **Moral foundations:** loyalty, authority, fairness and care emphasis.

These are word-level signals from the corpus, not psychological measurements of a person.

## 3. Behavioral boundaries
Derived rules (e.g. `[TACTICAL_TRANSACTIONALISM]`, `[STOIC_EQUANIMITY]`) shape the LLM system prompt to reduce persona drift in multi-turn chats.

## 4. Simulation and Arena scoring (heuristic)
- **Ensemble simulation (with an AI provider):** an evidence-bootstrap ensemble. The model reacts to the scenario using random subsets of the subject's own passages, and the stances are aggregated. This is a summary of what the texts support, not a probability that the real person will act that way.
- **Offline heuristic sweep:** each candidate action gets a score from hand-set heuristic weights; scores are turned into probabilities with a temperature-scaled softmax. It is experimental.
- **Arena agreement scores:** a weighted disagreement score (hand-set axis weights) and a mean agreement score between participants, plus Jensen-Shannon divergence of their discourse.

### Legacy output key names
Some JSON keys keep older, physics-flavoured names for backward compatibility. They do not describe physical or game-theoretic quantities:

| Key | What it actually is |
|---|---|
| `boltzmann_branch_probabilities` | softmax over heuristic action scores |
| `expected_nash_payoff` | expected heuristic payoff under that softmax (same value as `expected_qre_payoff`) |
| `statistical_mechanics.partition_function_Z`, `log_partition_function_logZ` | softmax normalizer (sum / log-sum-exp) |
| `helmholtz_free_energy_F` | negative soft-max score, `-(1/β)·log Z` |
| `specific_heat_capacity_C` | `β²·Var(score)`, sensitivity of the softmax |
| `coupled_ising_physics`, `final_hamiltonian_H_AB` | Arena weighted disagreement score |
| `edwards_anderson_overlap_q_AB` | Arena mean agreement score |
| `ising_spin_glass` (vault graph metrics) | signed-graph structural-balance (frustration) metrics |

In Python, `who.engine.simulator.compute_softmax_action_distribution` is the current name; `compute_boltzmann_gibbs_distribution` remains as an alias.
