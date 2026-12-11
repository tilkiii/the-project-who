"""
03_academic_research.py - Autonomous Academic Literature & Grounding
===================================================================
Demonstrates how the autonomous research engine queries peer-reviewed
databases (arXiv, PubMed, Semantic Scholar, Crossref) with 3-tier evidence separation.
"""

import sys

from who import AcademicResearcher


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("=== Initializing Autonomous Academic Researcher ===")
    researcher = AcademicResearcher(target_name="Target X")

    query_topic = "Bayesian game theory mechanism design equilibrium"
    print(f"\nQuerying peer-reviewed literature for: '{query_topic}'...")

    results = researcher.research_topic(
        topic=query_topic,
        sources=["arxiv"],
        limit=3,
        ingest=False,
    )

    # Status is COMPLETED, PARTIAL (some repositories failed), NO_RESULTS or FAILED.
    # Failed repositories are listed instead of being replaced by placeholder papers.
    print(f"\nStatus: {results.get('status')}")
    print(f"Papers Found: {results.get('total_papers_found', 0)}")
    for err in results.get("source_errors", []):
        print(f"  Repository error: {err}")

    for i, paper in enumerate(results.get("papers", []), 1):
        authors = ", ".join(paper.get("authors", [])[:3]) or "N/A"
        print(f"\n[{i}] {paper.get('title')}")
        print(f"    Authors: {authors}")
        print(f"    Source: {paper.get('repository')} | Evidence Tier: {paper.get('evidence_type', 'N/A')} | URL: {paper.get('doi_or_url')}")
        summary = (paper.get('abstract') or '').strip().replace('\n', ' ')
        print(f"    Abstract: {summary[:200]}...")


if __name__ == "__main__":
    main()
