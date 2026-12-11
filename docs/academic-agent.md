# Autonomous Academic Literature & Grounding

The `who.learn.autonomous_researcher` (`AcademicResearcher`) module grounds behavioral and psychometric hypotheses against peer-reviewed scientific literature.

## Integrated Repositories

- **arXiv API:** Quantitative finance, game theory, mathematical economics, and computer science.
- **PubMed (E-Utilities):** Cognitive psychology, neurobiology, and chronomics.
- **Semantic Scholar API:** Citation graphs and paper abstracts.
- **Crossref:** Cross-disciplinary bibliographic metadata, DOIs, and publisher abstracts.

## 3-Tier Evidence Separation

- **`QUANTITATIVE_EXTRACTED`**: Retrieved papers reporting explicit empirical correlation (`r`) and sample size (`N >= 10`), eligible for Fisher-z Bayesian weight updates.
- **`QUALITATIVE_ABSTRACT_MATCH`**: Retrieved relevant abstracts lacking explicit `r` or `N`; preserved qualitatively (`r=None`, `N=None`) and excluded from Bayesian Fisher updates.
- **`THEORETICAL_BACKGROUND_NO_EFFECT_SIZE`**: Built-in references, checked against Crossref, that explain why a marker is measured. They carry no correlation, sample size or confidence (`r=None`), are never added to search results and never become findings.
- **`VERIFIED_PUBLISHED_EFFECT`**: The single built-in reference whose effect size is stated exactly as the paper reports it (Tackman et al., 2019: I-talk and depression, r = .10, 95% CI [.07, .13], N = 4,754).

Numeric thresholds in behavioral boundaries and simulation defaults (for example the loss-aversion default 1.85) are who?? heuristics, not values taken from the cited papers. When no retrieved study reports an effect size, the referee's `consensus_r` is a fixed default prior (0.25), reported with `consensus_source: UNINFORMATIVE_DEFAULT_PRIOR`.

## AI Scientific Referee (0-100 Rigor Index)

The `ScientificReferee` evaluates papers based on empirical methodology:
- Sample size ($N$) and statistical power
- Effect sizes and correlation coefficients ($r, p$-values)
- Meta-analytic weighting via Fisher's $z$-transformation
- Methodological classification (Randomized controlled trial, longitudinal empirical, observational, theoretical)

```python
from who import AcademicResearcher

researcher = AcademicResearcher(target_name="Target X")
results = researcher.research_topic(
    topic="Bayesian game theory mechanism design",
    sources=["arxiv"],
    limit=5
)
for paper in results["papers"]:
    print(paper["title"], paper["url"])
```
