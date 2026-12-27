"""
High-Level Personal Agent SDK for who?? Cognitive Digital Twin & OSINT Framework.
Provides an idiomatic Python interface for AI agents, multi-agent frameworks, and autonomous workflows.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from who.config import settings
from who.engine.composer import Composer
from who.engine.evaluator import ProfileEvaluator
from who.engine.explainability_engine import ExplainabilityEngine
from who.engine.oracle import Oracle
from who.engine.simulator import Simulator
from who.engine.twin_chat import TwinChat
from who.harvest.account_registry import AccountRegistry
from who.harvest.social_context_ingestor import load_cultural_signals
from who.harvest.source_adapters import MultiPlatformAdapterHub
from who.learn.autonomous_researcher import AutonomousAcademicResearcher
from who.learn.boundary_synthesizer import rules_with_evidence
from who.learn.feature_extractor import MIN_WORDS_RECOMMENDED
from who.learn.indicators import own_word_count, without_unmeasured
from who.learn.scientific_referee import ScientificReferee
from who.learn.skill_synthesizer import PLAIN_STYLES as _PLAIN_STYLES
from who.utils.text_cleaner import sanitize_slug
from who.vault.source_lifecycle import SourceLifecycleManager


def list_targets() -> List[Dict[str, Any]]:
    """List all profiled targets currently available in the vault."""
    profiles_dir = Path(settings.profiles_dir)
    if not profiles_dir.exists():
        return []

    targets = []
    for item in sorted(profiles_dir.iterdir()):
        if item.is_dir() and not item.name.startswith(".") and item.name not in ("social_graphs", "arena_debates", "__pycache__"):
            raw_dir = item / "raw_data"
            vault_dir = item / "vault"
            skills_dir = item / "learned_skills"

            raw_count = (
                len(list(raw_dir.glob("*.md")) + list(raw_dir.glob("*.txt")))
                if raw_dir.exists()
                else 0
            )
            has_mindset = (vault_dir / "mindset_summary.md").exists()
            has_graph = (vault_dir / "knowledge_graph.json").exists() or (vault_dir / "concept_network.json").exists()
            has_skills = (skills_dir / "generated_mapping_skill.json").exists()

            display_name = item.name.replace("_", " ").title()
            char_file = vault_dir / "character.json"
            if char_file.exists():
                try:
                    char_data = json.loads(char_file.read_text(encoding="utf-8"))
                    display_name = char_data.get("name") or display_name
                except Exception:
                    pass

            built = bool(has_mindset and has_graph)
            words, _ = own_word_count(raw_dir) if built else (0, 0)
            targets.append({
                "slug": item.name,
                "name": display_name,
                "raw_documents_count": raw_count,
                # is_ready: built and usable. status adds THIN for profiles from fewer than 100 words.
                "is_ready": built,
                "status": ("READY" if words >= MIN_WORDS_RECOMMENDED else "THIN") if built else "IN_PROGRESS",
                "own_words": words if built else None,
                "has_skills": has_skills,
                "path": str(item),
            })
    return targets


class CognitiveTwin:
    """Personal Agent interface to a target's cognitive digital twin."""

    def __init__(self, target_name: str, mode: str = "autodetect"):
        self.slug = sanitize_slug(target_name)
        self.dirs = settings.get_target_dirs(target_name, create=False)
        self.target_name = self.dirs.target_name
        self.mode = mode

        # Core engines
        self._chat_engine: Optional[TwinChat] = None
        self._simulator: Optional[Simulator] = None
        self._explain_engine: Optional[ExplainabilityEngine] = None
        self._composer: Optional[Composer] = None
        self._oracle: Optional[Oracle] = None
        self._evaluator: Optional[ProfileEvaluator] = None
        self._drift_detector: Any = None

    @property
    def chat_engine(self) -> TwinChat:
        if self._chat_engine is None:
            self._chat_engine = TwinChat(self.target_name, self.dirs, mode=self.mode)
        return self._chat_engine

    @property
    def simulator(self) -> Simulator:
        if self._simulator is None:
            self._simulator = Simulator(self.target_name, self.dirs)
        return self._simulator

    @property
    def explain_engine(self) -> ExplainabilityEngine:
        if self._explain_engine is None:
            self._explain_engine = ExplainabilityEngine(self.target_name, self.dirs)
        return self._explain_engine

    @property
    def composer(self) -> Composer:
        if self._composer is None:
            self._composer = Composer(self.target_name, self.dirs)
        return self._composer

    @property
    def oracle(self) -> Oracle:
        if self._oracle is None:
            self._oracle = Oracle(self.target_name, self.dirs)
        return self._oracle

    @property
    def evaluator(self) -> ProfileEvaluator:
        if self._evaluator is None:
            self._evaluator = ProfileEvaluator(self.target_name, self.dirs)
        return self._evaluator

    def chat(self, message: str, tone: Optional[str] = None) -> str:
        """
        Chat directly in-character with the target's cognitive digital twin.
        Adheres strictly to the target's persona, verified memory, and active decision boundaries.
        """
        if tone and tone in ("formal", "informal", "autodetect"):
            self.chat_engine.mode = tone
        return self.chat_engine.respond(message)

    def simulate_scenario(self, scenario: str) -> Dict[str, Any]:
        """
        How the person might react to a scenario, written by the AI provider from the passages of their own texts
        that relate to it. Returns status OK with simulation_analysis, evidence_pool and cited_passages;
        REQUIRES_LLM_PROVIDER without a provider; PROVIDER_FAILED when the provider does not answer;
        INSUFFICIENT_EVIDENCE when no passage relates to the scenario.
        """
        return self.simulator.simulate_scenario(scenario)

    def simulate_monte_carlo(
        self,
        scenario: str,
        iterations: int = 25,
        parameter_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        random_seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """
        Runs `simulate_ensemble` with samples = min(iterations, 20). Needs an AI provider
        (status REQUIRES_LLM_PROVIDER without one). parameter_ranges is ignored and kept for compatibility.
        """
        return self.simulator.simulate_monte_carlo(
            scenario=scenario,
            iterations=iterations,
            parameter_ranges=parameter_ranges,
            random_seed=random_seed,
        )

    def simulate_ensemble(
        self,
        scenario: str,
        samples: int = 12,
        subset_size: int = 5,
        random_seed: Optional[int] = 42,
    ) -> Dict[str, Any]:
        """
        Evidence-bootstrap ensemble: ask the twin to react to the scenario `samples` times, each time
        grounded on a different bootstrap slice of the subject's own passages. Returns the stance
        counts (stance_counts), citation counts and the passages behind each stance.
        Requires an AI provider (returns status REQUIRES_LLM_PROVIDER offline, PROVIDER_FAILED on a failed call).
        """
        from who.engine.ensemble_simulator import EnsembleSimulator

        return EnsembleSimulator(self.target_name, self.dirs).simulate(
            scenario, samples=samples, subset_size=subset_size, random_seed=random_seed
        )

    def verify_response(self, candidate_text: str) -> Dict[str, Any]:
        """
        Check a candidate reply the way the chat gate does: against the person's own texts (supporting and
        contradicting quotes, unverified personal claims) and the profile's boundary rules. `referee_gate_passed`
        says whether chat would accept it. The internal style-distance numbers are not returned.
        """
        audit = dict(self.evaluator.verify_stylometric_and_epistemic_fidelity(candidate_text))
        for key in ("stylometric_jsd", "stylometric_fidelity_score"):
            audit.pop(key, None)
        style = dict(audit.get("stylometric_alignment") or {})
        audit["stylometric_alignment"] = {"style_gate_passed": bool(style.get("style_gate_passed"))}
        return audit

    @property
    def drift_detector(self) -> Any:
        if self._drift_detector is None:
            from who.learn.drift_detector import TemporalDriftDetector
            self._drift_detector = TemporalDriftDetector(self.target_name, self.dirs)
        return self._drift_detector

    def analyze_drift(
        self,
        new_texts: Optional[List[str]] = None,
        new_documents: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Compare new texts with the profile's texts: changes in word use, hedging and absolute statements, and in
        the main ideas. The changes describe the texts, not the person.
        """
        return self.drift_detector.detect_drift(new_texts=new_texts, new_documents=new_documents)

    def explain(self, claim: str) -> Dict[str, Any]:
        """
        Check a claim against the person's own texts. The result's status and `evidence` dict
        (supporting, contradicting, sources, checked_by) say what was found.
        """
        return self.explain_engine.explain_claim(claim)

    def ask(self, question: str) -> Dict[str, Any]:
        """
        Ask an analytical question about the target's beliefs, stances, or principles.
        """
        return self.oracle.ask(question)

    def compose_outreach(self, goal: str, context: Optional[str] = None) -> Dict[str, Any]:
        """
        Write a message to the person from their own passages, check it, and improve it. Needs an AI provider
        (status REQUIRES_LLM_PROVIDER without one, PROVIDER_FAILED on a failed call).
        """
        return self.composer.compose_outreach(goal=goal, context=context)

    def get_cultural_signals(self) -> Dict[str, Any]:
        """Retrieve isolated cultural preferences and visual showcase observations from vault/cultural_signals.json."""
        return load_cultural_signals(self.dirs.vault_dir)

    def get_profile(self) -> Dict[str, Any]:
        """
        Get target's comprehensive psychometric profile, CAPS matrix, stated vs revealed preferences,
        empirical boundaries, active rules, cultural signals, channel divergence, and explicit
        profile readiness status (NOT_FOUND | RAW_ONLY | PARTIAL_NO_VAULT | CORRUPT_ARTIFACT | READY | THIN | EMPTY).
        THIN: usable, but built from fewer than MIN_WORDS_RECOMMENDED words of the person's own text.
        """
        warnings: List[str] = []
        corrupt_artifacts: List[str] = []
        available_components: List[str] = []

        profile: Dict[str, Any] = {
            "name": self.target_name,
            "slug": self.slug,
            "status": "EMPTY",
            "available_components": available_components,
            "corrupt_artifacts": corrupt_artifacts,
            "warnings": warnings,
            "next_action": None,
            "cognitive_style": None,
            "behavioral_profile": {},
            "psychometrics": {},
            "caps_contextual_matrix": {},
            "stated_vs_revealed_preference": {},
            "boundaries": {},
            "operational_rules": [],
            "character_lore": {},
            "mindset_summary": "",
            "cultural_signals": {},
            "public_vs_private_divergence": {},
        }

        raw_files = (
            list(self.dirs.raw_data_dir.glob("*.md")) + list(self.dirs.raw_data_dir.glob("*.txt"))
            if self.dirs.raw_data_dir.exists()
            else []
        )
        if raw_files:
            available_components.append("raw_data")

        # 1. Load generated mapping skills & psychometrics
        skill_file = self.dirs.learned_skills_dir / "generated_mapping_skill.json"
        if skill_file.exists():
            try:
                with open(skill_file, "r", encoding="utf-8") as f:
                    skill_data = json.load(f)
                available_components.append("mapping_skill")
                b_prof = skill_data.get("behavioral_profile", {})
                profile["behavioral_profile"] = b_prof
                profile["cognitive_style"] = b_prof.get("cognitive_style") or None
                profile["psychometrics"] = b_prof.get("extended_psychometrics", {})
                profile["caps_contextual_matrix"] = b_prof.get("caps_contextual_matrix", {})
                profile["stated_vs_revealed_preference"] = b_prof.get("stated_vs_revealed_preference", {})
                profile["boundaries"] = skill_data.get("empirical_decision_boundaries", {})
                profile["operational_rules"] = rules_with_evidence(
                    [
                        r for r in skill_data.get("generation_rules", [])
                        if r.startswith("[") or "Ground all" not in r
                    ],
                    self.dirs.learned_skills_dir,
                )
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                corrupt_artifacts.append("generated_mapping_skill.json")
                warnings.append(f"Corrupt or unreadable generated_mapping_skill.json: {exc}")

        # 2. Load character JSON
        char_file = self.dirs.vault_dir / "character.json"
        if char_file.exists():
            try:
                with open(char_file, "r", encoding="utf-8") as f:
                    profile["character_lore"] = json.load(f)
                available_components.append("character")
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                corrupt_artifacts.append("character.json")
                warnings.append(f"Corrupt or unreadable character.json: {exc}")

        # 3. Load mindset summary
        mindset_file = self.dirs.vault_dir / "mindset_summary.md"
        if mindset_file.exists():
            try:
                profile["mindset_summary"] = mindset_file.read_text(encoding="utf-8")
                available_components.append("mindset_summary")
            except OSError as exc:
                corrupt_artifacts.append("mindset_summary.md")
                warnings.append(f"Unreadable mindset_summary.md: {exc}")

        # 4. Load isolated cultural signals & features.json (including Public vs. Private divergence)
        profile["cultural_signals"] = self.get_cultural_signals()
        features_file = self.dirs.learned_skills_dir / "features.json"
        if features_file.exists():
            try:
                with open(features_file, "r", encoding="utf-8") as f:
                    feat_data = json.load(f)
                if not isinstance(feat_data, dict):
                    raise ValueError("features.json must decode to a JSON object")
                available_components.append("features")
                profile["public_vs_private_divergence"] = feat_data.get("public_vs_private_divergence", {})
                if not profile["caps_contextual_matrix"]:
                    profile["caps_contextual_matrix"] = feat_data.get("caps_contextual_matrix", {})
                if not profile["stated_vs_revealed_preference"]:
                    profile["stated_vs_revealed_preference"] = feat_data.get("stated_vs_revealed_preference", {})
            except (OSError, json.JSONDecodeError, ValueError, TypeError) as exc:
                corrupt_artifacts.append("features.json")
                warnings.append(f"Corrupt or unreadable features.json: {exc}")

        # 5. Compute explicit lifecycle status & actionable next step
        if corrupt_artifacts:
            profile["status"] = "CORRUPT_ARTIFACT"
            profile["next_action"] = f'who-twin learn --target "{self.target_name}" && who-twin build-vault --target "{self.target_name}"'
        elif not self.dirs.base_dir.exists():
            profile["status"] = "NOT_FOUND"
            warnings.append(f"Profile '{self.target_name}' does not exist in local workspace.")
            profile["next_action"] = f'who-twin harvest --target "{self.target_name}" --docs-dir <path>'
        elif "mindset_summary" in available_components and (
            "character" in available_components or "mapping_skill" in available_components
        ):
            # Usable, but a profile from a few sentences is called thin, not ready.
            words, _ = own_word_count(self.dirs.raw_data_dir)
            profile["own_words"] = words
            profile["status"] = "READY" if words >= MIN_WORDS_RECOMMENDED else "THIN"
            if profile["status"] == "THIN":
                warnings.append(f"Only {words} words of the person's own text; add more texts for a fuller profile.")
            profile["next_action"] = None
        elif "mapping_skill" in available_components or "features" in available_components:
            profile["status"] = "PARTIAL_NO_VAULT"
            warnings.append("Learning features exist, but cognitive vault artifacts have not been built yet.")
            profile["next_action"] = f'who-twin build-vault --target "{self.target_name}"'
        elif "raw_data" in available_components:
            profile["status"] = "RAW_ONLY"
            warnings.append("Raw documents exist, but learning and vault synthesis have not been run yet.")
            profile["next_action"] = f'who-twin learn --target "{self.target_name}"'
        else:
            profile["status"] = "EMPTY"
            warnings.append("Target directory exists but contains no raw corpus or learned artifacts.")
            profile["next_action"] = f'who-twin harvest --target "{self.target_name}" --docs-dir <path>'

        # Profiles learned before 1.7.0 still hold percentages and threshold labels: leave them out here too.
        for key in ("behavioral_profile", "psychometrics", "caps_contextual_matrix", "stated_vs_revealed_preference",
                    "boundaries", "public_vs_private_divergence"):
            profile[key] = without_unmeasured(profile[key])
        if profile["cognitive_style"] and profile["cognitive_style"] not in _PLAIN_STYLES:
            profile["cognitive_style"] = None
        return profile

    def get_operational_rules(self) -> List[str]:
        """Retrieve active empirical behavioral rules (e.g. [TACTICAL_TRANSACTIONALISM])."""
        return self.get_profile().get("operational_rules", [])

    def get_knowledge_graph(self) -> Dict[str, Any]:
        """Retrieve the target's cognitive knowledge graph nodes and relationships."""
        for filename in ("knowledge_graph.json", "concept_network.json"):
            graph_file = self.dirs.vault_dir / filename
            if graph_file.exists():
                try:
                    with open(graph_file, "r", encoding="utf-8") as f:
                        return json.load(f)
                except Exception:
                    pass
        return {"nodes": [], "edges": []}

    def _reset_cached_engines(self) -> None:
        """Reset lazy engines after vault recompilation or source revocation."""
        self._chat_engine = None
        self._simulator = None
        self._explain_engine = None
        self._composer = None
        self._oracle = None
        self._evaluator = None
        self._drift_detector = None

    def link_account(
        self,
        url_or_handle: str,
        platform: str = "auto",
        *,
        authorship: str = "self",
        display_name: Optional[str] = None,
        notes: str = "",
    ) -> Dict[str, Any]:
        """Register a verified digital account under the Zero-Substitution identity gate."""
        self.dirs.ensure_exists()
        return AccountRegistry(self.target_name, self.dirs).link_account(
            url_or_handle,
            platform=platform,
            authorship=authorship,
            display_name=display_name,
            notes=notes,
        )

    def list_accounts(self, include_revoked: bool = False) -> List[Dict[str, Any]]:
        """List verified linked accounts registered for this target."""
        if not self.dirs.base_dir.exists():
            return []
        return AccountRegistry(self.target_name, self.dirs).list_accounts(include_revoked=include_revoked)

    def sync_accounts(
        self,
        *,
        account_id: Optional[str] = None,
        export_path: Optional[Path | str] = None,
        max_items: int = 10,
        rebuild: bool = False,
    ) -> Dict[str, Any]:
        """Sync active linked accounts and optional local export files, recording provenance in source_manifest.json."""
        self.dirs.ensure_exists()
        reg = AccountRegistry(self.target_name, self.dirs)
        hub = MultiPlatformAdapterHub(self.target_name, self.dirs)
        lifecycle = SourceLifecycleManager(self.target_name, self.dirs)

        if account_id:
            acc = reg.get_account(account_id)
            if not acc or acc.get("status") != "active":
                raise ValueError(f"Active linked account '{account_id}' not found.")
            accounts_to_sync = [acc]
        else:
            accounts_to_sync = reg.list_accounts(include_revoked=False)

        ingested: List[Dict[str, Any]] = []
        for acc in accounts_to_sync:
            recs = hub.sync_linked_account(acc, max_items=max_items)
            ingested.extend(r for r in recs if r.get("status") in ("OK", "active"))

        if export_path is not None:
            exp_acc_id = accounts_to_sync[0]["account_id"] if len(accounts_to_sync) == 1 else None
            exp_plat = accounts_to_sync[0]["platform"] if len(accounts_to_sync) == 1 else "auto"
            exp_recs = hub.ingest_export_path(export_path, platform=exp_plat, account_id=exp_acc_id)
            ok_exp = [r for r in exp_recs if r.get("status") in ("OK", "active")]
            ingested.extend(ok_exp)
            if exp_acc_id and ok_exp:
                reg.mark_synced(exp_acc_id, items_ingested=len(ok_exp))

        if ingested:
            lifecycle.record_ingested_sources(ingested)
        lifecycle.sync_manifest_with_disk()

        rebuild_result: Optional[Dict[str, Any]] = None
        if rebuild:
            rebuild_result = lifecycle.rebuild_profile_from_active_corpus(run_academic_queries=False)
            self._reset_cached_engines()

        return {
            "target_name": self.target_name,
            "synced_accounts_count": len(accounts_to_sync),
            "ingested_items_count": len(ingested),
            "ingested_sources": ingested,
            "rebuilt": rebuild,
            "rebuild_result": rebuild_result,
        }

    def list_sources(self, include_revoked: bool = False) -> List[Dict[str, Any]]:
        """List all tracked corpus and cultural-signal sources in the target's provenance manifest."""
        if not self.dirs.base_dir.exists():
            return []
        return SourceLifecycleManager(self.target_name, self.dirs).list_sources(include_revoked=include_revoked)

    def revoke_source(
        self,
        *,
        source_id: Optional[str] = None,
        account_id: Optional[str] = None,
        file_name: Optional[str] = None,
        source_url: Optional[str] = None,
        rebuild: bool = True,
    ) -> Dict[str, Any]:
        """Revoke a source or linked account and propagate cleanup + recompilation across vectors, graph, and vault."""
        if account_id:
            reg = AccountRegistry(self.target_name, self.dirs)
            acc = reg.get_account(account_id)
            if acc and acc.get("status") == "active":
                reg.unlink_account(acc["account_id"], reason="revoked_via_sdk")
                account_id = acc["account_id"]
        receipt = SourceLifecycleManager(self.target_name, self.dirs).revoke_and_rebuild(
            source_id=source_id,
            account_id=account_id,
            file_name=file_name,
            source_url=source_url,
            rebuild=rebuild,
        )
        self._reset_cached_engines()
        return receipt

    def unlink_account(
        self,
        account_id_or_url: str,
        *,
        revoke_sources: bool = True,
        rebuild: bool = True,
    ) -> Dict[str, Any]:
        """Unlink a registered account and optionally revoke all its ingested sources and recompile the vault."""
        reg = AccountRegistry(self.target_name, self.dirs)
        unlinked = reg.unlink_account(account_id_or_url, reason="unlinked_via_sdk")
        revocation_receipt: Optional[Dict[str, Any]] = None
        if revoke_sources:
            try:
                revocation_receipt = SourceLifecycleManager(self.target_name, self.dirs).revoke_and_rebuild(
                    account_id=unlinked["account_id"],
                    rebuild=rebuild,
                )
                self._reset_cached_engines()
            except ValueError:
                # Account had 0 ingested sources on disk; unlinking alone suffices
                revocation_receipt = None
        return {
            "account": unlinked,
            "revocation": revocation_receipt,
        }


class AcademicResearcher:
    """Autonomous Academic Researcher and AI Scientific Referee interface."""

    def __init__(self, target_name: Optional[str] = None):
        self.target_name = target_name
        output_dir = None
        if target_name:
            target_dirs = settings.get_target_dirs(target_name, create=False)
            output_dir = target_dirs.learned_skills_dir

        self.researcher = AutonomousAcademicResearcher(output_dir=output_dir)
        self.referee = ScientificReferee()

    def research_topic(
        self,
        topic: str,
        sources: Optional[List[str]] = None,
        limit: int = 5,
        ingest: bool = False,
    ) -> Dict[str, Any]:
        """
        Search arXiv, PubMed, Semantic Scholar, and Crossref for peer-reviewed papers.
        Evaluates each paper with the 0-100 Scientific Rigor Index.
        """
        srcs = sources or ["arxiv", "pubmed", "semantic_scholar", "crossref"]
        res = self.researcher.research_topic(topic, sources=srcs, limit=limit)

        if ingest and self.target_name and res.get("papers"):
            self.researcher.ingest_academic_corpus(self.target_name, res["papers"], query=topic)

        return res

    def evaluate_papers(
        self,
        papers: List[Dict[str, Any]],
        marker: str = "general_cognition",
        prior_mean_r: float = 0.25,
    ) -> Dict[str, Any]:
        """Run AI Scientific Referee evaluation on a collection of papers."""
        return self.referee.evaluate_and_rank_corpus(papers, marker=marker, prior_mean_r=prior_mean_r)

    def generate_review(self, papers: List[Dict[str, Any]]) -> str:
        """Synthesize an academic literature review grounded in validated papers."""
        target = self.target_name or "Target Profile"
        return self.researcher.generate_literature_review(target, papers)


def get_target(target_name: str) -> CognitiveTwin:
    """Convenience factory to get a CognitiveTwin instance."""
    return CognitiveTwin(target_name)
