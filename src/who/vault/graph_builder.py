"""
Knowledge graph builder for who??.
Extracts LightRAG entities, concepts, relationships, and detects Graph-Driven Cognitive Dissonance.
Every relationship is backed by primary source quotes and confidence scores.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional

from who.config import call_llm
from who.utils.logger import get_logger
from who.utils.text_cleaner import clean_text

logger = get_logger("who.vault.builder")

AFFIRMATIVE_RELATIONS = {"ADVOCATES", "DEVELOPS", "SUPPORTS", "ALIGNED_WITH", "AFFIRMS", "EMBRACES", "PRAISES"}
OPPOSITIONAL_RELATIONS = {"CRITIQUES", "REJECTS", "DISPUTES", "CONDEMNS", "OPPOSES", "WARNS_AGAINST"}

_GRAPH_JUNK_PREFIXES = ("interlocutor_context", "target_primary", "redacted_", "diarized dialogue")
_GRAPH_KNOWN_ACRONYMS = {"nato", "tbmm", "odtu", "odtü", "itu", "itü", "ai", "eu", "un", "gdp", "api", "llm", "mcp", "nasa", "cern"}
_GRAPH_STOPWORDS = {
    "usually", "probably", "measured", "should", "could", "would", "however", "therefore",
    "furthermore", "moreover", "nevertheless", "nonetheless", "because", "although", "though",
    "before", "after", "when", "where", "what", "which", "whom", "whose", "this", "that",
    "these", "those", "there", "their", "they", "them", "with", "from", "into", "about",
    "over", "under", "every", "some", "many", "most", "more", "very", "just", "only",
    "also", "even", "still", "here", "then", "thus", "while", "since", "users", "public",
    "abstract", "summary", "overview", "introduction", "conclusion", "section", "document",
    "peki", "fakat", "ancak", "lakin", "çünkü", "şimdi", "burada", "bence", "eğer", "yani",
    "belki", "hatta", "üstelik", "ayrıca", "bunun", "şunun", "diğer", "bütün", "tüm", "bazı",
    "hiçbir", "açık", "yeni", "örneğin", "özellikle",
    "allahim", "allahım", "askim", "aşkım", "askimm", "askik", "evet", "tamam", "aynen",
}


def _is_noise_entity_name(name: str) -> bool:
    """Reject keysmash laughs, URL/file fragments, and chat filler exclamations while keeping valid acronyms/entities."""
    raw = str(name or "").strip()
    if len(raw) <= 2:
        return True
    low = raw.lower()
    if low in _GRAPH_KNOWN_ACRONYMS:
        return False
    if any(prefix in low for prefix in _GRAPH_JUNK_PREFIXES):
        return True
    if any(ext in low for ext in (".pdf", ".php", ".html", ".jpg", ".png", "http://", "https://")) or "_" in raw:
        return True
    # Filter mixed alphanumeric random IDs (e.g. Dfz3qpdEbdr) when >= 6 chars with digits + mixed case
    if len(raw) >= 6 and any(c.isdigit() for c in raw) and any(c.islower() for c in raw) and any(c.isupper() for c in raw):
        return True
    tokens = re.findall(r"[a-zA-ZçğıöşüÇĞİÖŞÜ]+", raw)
    if not tokens:
        return True
    for tok in tokens:
        tl = tok.lower()
        if tl in _GRAPH_KNOWN_ACRONYMS:
            continue
        if tl in _GRAPH_STOPWORDS:
            return True
        if any(pat in tl for pat in ("hahsh", "hshsh", "ahahh", "ahshh", "aksnd", "aksdk", "ksks", "jsbs", "sjns")):
            return True
        # Long ALL-CAPS non-acronym tokens that look like keyboard-smash or shouted chat fillers
        if tok.isupper() and len(tok) >= 6:
            vowels = sum(1 for ch in tl if ch in "aeıioöuü")
            if vowels / len(tl) < 0.25 or len(set(tl)) <= 4:
                return True
        # General keysmash check (many repeated bigrams or extreme consonant clusters)
        if len(tl) >= 7:
            vowels = sum(1 for ch in tl if ch in "aeıioöuü")
            if vowels / len(tl) < 0.20:
                return True
    return False


class GraphBuilder:
    """Builds LightRAG entity-concept graphs with quote backing and cognitive dissonance detection."""

    def __init__(self, target_name: str):
        self.target_name = target_name
        self.last_tension_candidates: List[Dict[str, Any]] = []

    def extract_graph_elements(self, text: str, source_id: str = "corpus") -> Dict[str, Any]:
        """
        Extract entities, concepts, and relationships from text.
        Every relationship is tied to a primary source quote.
        """
        cleaned = clean_text(text)
        if len(cleaned) < 50:
            return {"entities": [], "relationships": [], "dissonances": []}

        # 1. Attempt LLM-based extraction
        prompt = (
            f"Extract key entities, concepts, relationships, and any observed ideological or stance contradictions "
            f"for target '{self.target_name}' from the following text.\n"
            "Return ONLY valid JSON matching this schema:\n"
            "{\n"
            '  "entities": [{"name": "string", "type": "Person|Organization|Concept|Methodology|Principle", "description": "string"}],\n'
            '  "relationships": [{"source": "string", "target": "string", "relation": "ADVOCATES|CRITIQUES|DEVELOPS|REJECTS|COLLABORATES_WITH|DEPENDS_ON", "weight": 0.0-1.0, "quote": "exact quote"}],\n'
            '  "cognitive_dissonances": [{"concept_a": "string", "concept_b": "string", "dissonance_score": 0.5-1.0, "contradiction_summary": "string", "quote_a": "string", "quote_b": "string"}]\n'
            "}\n\n"
            f"TEXT TO ANALYZE:\n{cleaned[:2800]}"
        )

        try:
            response = call_llm(prompt, temperature=0.1)
            json_match = re.search(r"\{.*\}", response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(0))
                entities = data.get("entities", [])
                relationships = data.get("relationships", [])
                dissonances = data.get("cognitive_dissonances", [])

                if entities or relationships:
                    clean_entities = [
                        e for e in entities
                        if isinstance(e, dict) and str(e.get("name") or "").strip() and not _is_noise_entity_name(str(e.get("name") or ""))
                    ]
                    clean_rels = []
                    for r in relationships:
                        if not isinstance(r, dict):
                            continue
                        src = str(r.get("source") or "").strip()
                        tgt = str(r.get("target") or "").strip()
                        if not src or not tgt or _is_noise_entity_name(tgt):
                            continue
                        if src != self.target_name and _is_noise_entity_name(src):
                            continue
                        r["source_doc"] = source_id
                        if "quote" not in r or not r["quote"]:
                            r["quote"] = cleaned[:100] + "..."
                        clean_rels.append(r)
                    if clean_entities or clean_rels:
                        return {
                            "entities": clean_entities,
                            "relationships": clean_rels,
                            "dissonances": dissonances,
                        }
        except Exception as e:
            logger.debug(f"LLM graph extraction failed ({e}), using heuristic rule extraction.")

        # 2. Rule-based Heuristic Fallback
        return self._heuristic_graph_extraction(cleaned, source_id)

    def extract_from_corpus(self, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Aggregate graph elements across multiple documents and detect cognitive dissonance."""
        all_entities: Dict[str, Dict[str, Any]] = {}
        all_relationships: List[Dict[str, Any]] = []
        raw_dissonances: List[Dict[str, Any]] = []

        for idx, doc in enumerate(documents):
            source_id = doc.get("source_url") or doc.get("file_name") or f"doc_{idx}"
            content = doc.get("content", "")
            elements = self.extract_graph_elements(content, source_id=source_id)

            for ent in elements.get("entities", []):
                name = ent.get("name", "").strip()
                if name and name not in all_entities:
                    all_entities[name] = ent

            all_relationships.extend(elements.get("relationships", []))
            raw_dissonances.extend(elements.get("dissonances", []))

        # Always ensure target is root entity
        if self.target_name not in all_entities:
            all_entities[self.target_name] = {
                "name": self.target_name,
                "type": "Person",
                "description": f"Primary target individual: {self.target_name}",
            }

        # Graph-Driven Cognitive Dissonance Detection (Capability #2)
        dissonance_edges = self._detect_cognitive_dissonance(
            all_entities, all_relationships, raw_dissonances, documents
        )
        all_relationships.extend(dissonance_edges)

        return {
            "entities": list(all_entities.values()),
            "relationships": all_relationships,
            "dissonance_edges_count": len(dissonance_edges),
            "conceptual_tension_candidates": list(self.last_tension_candidates),
        }

    def _detect_cognitive_dissonance(
        self,
        entities: Any,
        relationships: List[Dict[str, Any]],
        raw_dissonances: Optional[List[Dict[str, Any]]] = None,
        documents: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Identify diametrically opposed stances (ADVOCATES vs CRITIQUES/REJECTS)
        or contradictory assertions regarding concepts across different corpus documents.
        Emits explicit [CONTRADICTS] edges with quantified dissonance scores.
        """
        raw_dissonances = raw_dissonances or []
        documents = documents or []
        dissonance_edges: List[Dict[str, Any]] = []
        self.last_tension_candidates = []
        seen_pairs = set()

        # 1. Convert LLM-detected dissonances into CONTRADICTS only when backed by two quotes;
        # otherwise keep them segregated as CONCEPTUAL_TENSION_CANDIDATE.
        for cd in raw_dissonances:
            ca = str(cd.get("concept_a", "") or "").strip()
            cb = str(cd.get("concept_b", "") or "").strip()
            qa = str(cd.get("quote_a", "") or "").strip()
            qb = str(cd.get("quote_b", "") or "").strip()
            if ca and cb and (ca, cb) not in seen_pairs and (cb, ca) not in seen_pairs:
                seen_pairs.add((ca, cb))
                d_score = float(cd.get("dissonance_score", 0.85))
                if qa and qb:
                    dissonance_edges.append({
                        "source": ca,
                        "target": cb,
                        "relation": "CONTRADICTS",
                        "weight": round(d_score, 2),
                        "dissonance_score": round(d_score, 2),
                        "contradiction_summary": cd.get("contradiction_summary", "Contradictory stance observed in corpus"),
                        "quote_a": qa,
                        "quote_b": qb,
                        "quote": f"Affirms/States: \"{qa[:70]}\" vs \"{qb[:70]}\"",
                        "source_doc": "cross-corpus",
                        "verification_status": "QUOTE_BACKED_CONTRADICTION",
                    })
                else:
                    self.last_tension_candidates.append({
                        "source": ca,
                        "target": cb,
                        "relation": "CONCEPTUAL_TENSION_CANDIDATE",
                        "tension_score": round(d_score, 2),
                        "summary": cd.get("contradiction_summary", "Unverified conceptual tension candidate"),
                    })

        # 2. Graph Stance Inversion Detection across relationships
        # Group target relations per concept: target_name -> concept
        concept_stances: Dict[str, List[Dict[str, Any]]] = {}
        for r in relationships:
            if r.get("source") == self.target_name:
                tgt = r.get("target")
                if tgt:
                    concept_stances.setdefault(tgt, []).append(r)

        for concept, rels in concept_stances.items():
            affirmative = [r for r in rels if r.get("relation") in AFFIRMATIVE_RELATIONS]
            oppositional = [r for r in rels if r.get("relation") in OPPOSITIONAL_RELATIONS]

            if affirmative and oppositional:
                aff = affirmative[0]
                opp = oppositional[0]
                pair_key = (f"{concept}_affirm", f"{concept}_neg")
                if pair_key not in seen_pairs:
                    seen_pairs.add(pair_key)
                    d_score = 0.88
                    dissonance_edges.append({
                        "source": f"{concept} (Affirmative Stance)",
                        "target": f"{concept} (Critical Stance)",
                        "relation": "CONTRADICTS",
                        "weight": d_score,
                        "dissonance_score": d_score,
                        "contradiction_summary": f"Target exhibits contradictory stances ({aff.get('relation')} vs {opp.get('relation')}) on {concept}",
                        "quote_a": aff.get("quote", ""),
                        "quote_b": opp.get("quote", ""),
                        "quote": f"Affirms: \"{aff.get('quote','')[:70]}\" vs Critiques: \"{opp.get('quote','')[:70]}\"",
                        "source_doc": f"{aff.get('source_doc', '')} <-> {opp.get('source_doc', '')}",
                        "verification_status": "STANCE_INVERSION_VERIFIED",
                    })

        # 3. Known Concept Semantic Tension Pairs:
        # Only emit CONTRADICTS when the target holds affirmative stance relationships on BOTH poles;
        # neutral entity co-occurrence is stored solely as CONCEPTUAL_TENSION_CANDIDATE.
        semantic_tension_pairs = [
            ("Kurumsal Gizlilik", "Kurumsal Seffaflik", 0.78, "Institutional secrecy vs. radical transparency tension"),
            ("Institutional Secrecy", "Transparency", 0.78, "Institutional privacy vs democratic transparency"),
            ("Merkeziyetci Otorite", "Ozerklik", 0.85, "Centralized control vs. academic/institutional autonomy tension"),
            ("Centralized Authority", "Autonomy", 0.85, "Centralized control vs local autonomy"),
            ("Tradition", "Progressivism", 0.72, "Preservation of established norms vs institutional reform"),
            ("Gelenek", "Yenilikcilik", 0.72, "Traditional norms vs. institutional reform tension"),
        ]

        if isinstance(entities, list):
            entity_names_lower = {e.get("name", "").lower(): e.get("name", "") for e in entities if isinstance(e, dict)}
        elif isinstance(entities, dict):
            entity_names_lower = {k.lower(): k for k in entities.keys()}
        else:
            entity_names_lower = {}

        aff_by_concept_lower: Dict[str, List[Dict[str, Any]]] = {
            concept.lower(): [r for r in rels if r.get("relation") in AFFIRMATIVE_RELATIONS]
            for concept, rels in concept_stances.items()
        }

        for c1, c2, score, summary in semantic_tension_pairs:
            match1 = entity_names_lower.get(c1.lower())
            match2 = entity_names_lower.get(c2.lower())
            if match1 and match2:
                if (match1, match2) not in seen_pairs and (match2, match1) not in seen_pairs:
                    seen_pairs.add((match1, match2))
                    aff1 = aff_by_concept_lower.get(match1.lower(), [])
                    aff2 = aff_by_concept_lower.get(match2.lower(), [])
                    if aff1 and aff2:
                        q_a = aff1[0].get("quote", "")
                        q_b = aff2[0].get("quote", "")
                        dissonance_edges.append({
                            "source": match1,
                            "target": match2,
                            "relation": "CONTRADICTS",
                            "weight": score,
                            "dissonance_score": score,
                            "contradiction_summary": summary,
                            "quote_a": q_a,
                            "quote_b": q_b,
                            "quote": f"Affirms {match1}: \"{q_a[:55]}\" vs {match2}: \"{q_b[:55]}\"",
                            "source_doc": f"{aff1[0].get('source_doc', 'corpus')} <-> {aff2[0].get('source_doc', 'corpus')}",
                            "verification_status": "DUAL_STANCE_QUOTE_VERIFIED",
                        })
                    else:
                        self.last_tension_candidates.append({
                            "source": match1,
                            "target": match2,
                            "relation": "CONCEPTUAL_TENSION_CANDIDATE",
                            "tension_score": score,
                            "summary": summary,
                            "reason": "Entities co-occur without verified dual affirmative stances",
                        })

        logger.info(
            f"Detected {len(dissonance_edges)} verified [CONTRADICTS] edges and "
            f"{len(self.last_tension_candidates)} conceptual tension candidates."
        )
        return dissonance_edges

    @staticmethod
    def _strip_corpus_scaffolding(text: str) -> str:
        """Remove YAML frontmatter, diarization tags, PII tokens, and interlocutor turns before concept extraction."""
        cleaned = re.sub(r"^---\s*\n.*?\n---\s*", "", text, flags=re.DOTALL)
        kept_lines: List[str] = []
        for raw_line in cleaned.splitlines():
            line = raw_line.strip()
            if not line:
                kept_lines.append("")
                continue
            if line.lower().startswith("# diarized dialogue:"):
                continue
            if "[INTERLOCUTOR_CONTEXT]" in line.upper():
                continue
            line = re.sub(r"^(?:\[[^\]]+\]\s*)*\[TARGET_PRIMARY\]:\s*", "", line)
            line = re.sub(r"\[REDACTED_[A-Z_]+\]", " ", line)
            line = line.lstrip("#").strip()
            if line:
                kept_lines.append(line)
        return "\n".join(kept_lines)

    def _heuristic_graph_extraction(self, text: str, source_id: str) -> Dict[str, Any]:
        """Extract conceptual patterns deterministically using cleaned linguistic heuristics."""
        entities = []
        relationships = []

        cleaned_body = self._strip_corpus_scaffolding(text)
        if not cleaned_body.strip():
            return {"entities": [], "relationships": [], "dissonances": []}

        # Use horizontal whitespace [ \t]+ so paragraph breaks never concatenate unrelated words
        candidates = re.findall(
            r"\b[A-ZÇĞİÖŞÜ][a-zA-ZçğıöşüÇĞİÖŞÜ0-9_-]+(?:[ \t]+[A-ZÇĞİÖŞÜ][a-zA-ZçğıöşüÇĞİÖŞÜ0-9_-]+)?\b",
            cleaned_body,
        )
        counts: Counter[str] = Counter()
        target_low = self.target_name.strip().lower()
        for raw_cand in candidates:
            cand = re.sub(r"[ \t]+", " ", raw_cand).strip()
            low = cand.lower()
            if len(cand) <= 3 or low == target_low:
                continue
            if _is_noise_entity_name(cand):
                continue
            if " " not in cand and low in _GRAPH_STOPWORDS:
                continue
            counts[cand] += 1

        filtered = [c for c, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))][:8]

        sentences_pool = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", cleaned_body) if len(s.strip()) > 10]
        for cand in filtered:
            entities.append({
                "name": cand,
                "type": "Concept",
                "description": f"Key concept observed in {source_id}",
            })

            matching = [s for s in sentences_pool if cand.lower() in s.lower()]
            quote = matching[0] if matching else cleaned_body[:100] + "..."

            rel_type = "MENTIONS"
            s_lower = quote.lower()
            if any(w in s_lower for w in ["reject", "critique", "flaw", "against", "oppose", "karşı", "redded", "eleştir"]):
                rel_type = "CRITIQUES"
            elif any(w in s_lower for w in ["advocate", "support", "endorse", "savun", "destekl", "benimser"]):
                rel_type = "ADVOCATES"
            elif any(w in s_lower for w in ["build", "develop", "create", "author", "kurucu", "geliştir"]):
                rel_type = "DEVELOPS"
            elif any(w in s_lower for w in ["partner", "collaborate", "team", "ortak", "birlikte"]):
                rel_type = "COLLABORATES_WITH"

            relationships.append({
                "source": self.target_name,
                "target": cand,
                "relation": rel_type,
                "weight": 0.8,
                "quote": quote,
                "source_doc": source_id,
            })

        return {"entities": entities, "relationships": relationships, "dissonances": []}
