"""Heuristic scenario fields, concept-graph adjustment and competing-mechanism comparison for the Simulator."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Tuple

from who.engine.simulation.softmax import _round_simplex, compute_softmax_action_distribution


class SimulatorScoringMixin:
    """Scenario external fields and commitments, the concept-graph score adjustment, and the competing-mechanism comparison."""

    def _evaluate_scenario_external_fields_and_commitments(
        self,
        scenario: str,
        features_data: Dict[str, Any],
        graph_metrics: Dict[str, Any],
        knowledge_graph: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Project the scenario text x onto:
        1. Concept Graph External Fields h_i(x) in [-1.5, +1.5], added to corpus stance fields h_i^corpus
           so H(s | x) = - sum J_ij s_i s_j - sum (h_i^corpus + h_i(x)) s_i breaks Z2 symmetry naturally.
        2. Conditional Commitment & Sacred-Value Red-Line Guard Evaluation (detecting whether clauses
           preserve or transfer/violate protected rights, autonomy, IP, audit, or governance).
        3. Scenario-induced shifts on baseline covariates (leverage, asymmetry, reputation risk).
        """
        s_lower = scenario.lower()

        # Clause-level preservation, transfer/violation, transparency, opacity, and urgency phrases
        # Note: "devredilmez" is handled solely in negated_transfer_phrases (never double-counted).
        negated_transfer_phrases = [
            "devredilmez", "devredilmemesi", "devredilemez", "devredilmeyecek",
            "not transferred", "never transferred", "no transfer", "will not be transferred",
            "not assigned", "never surrendered",
        ]
        negated_transfer_patterns = [
            re.compile(
                r"\b(?:sponsor|company|label|platform|counterparty)\b[^.;,!?]{0,25}"
                r"\b(?:shall|will|does|do|may|can)\s+(?:not|never)\s+"
                r"(?:receive|obtain|acquire|own|control|hold)\b[^.;,!?]{0,25}"
                r"\b(?:master|rights|ip|ownership|hak)\b"
            ),
        ]
        preserve_clauses = [
            "stay with", "stays with", "remain with", "remains with", "retained by", "retain",
            "preserve", "preserved", "protected", "guaranteed", "audit right",
            "veto right", "fair royalty", "mutual governance", "independent", "autonomy preserved",
            "kalır", "sanatçıda kalır", "kendisinde kalır", "korunur", "korunması",
            "denetim hakkı", "veto hakkı", "adil telif", "bağımsız", "otonomi korunur",
            "garanti", "ortak yönetişim", "onayına tabi", "hakkı tanınır",
        ]
        transfer_violation_clauses = [
            "transferred to", "transfer to", "assigned to", "surrender", "waive", "waives",
            "forfeit", "irrevocable transfer", "exclusive control", "without audit", "no veto",
            "unilateral", "mandatory assignment", "give up", "relinquish",
            "devredilir", "sponsora devredilir", "şirkete devredilir", "devir", "feragat",
            "vazgeç", "tek taraflı", "süresiz devredilir", "denetimsiz", "veto hakkı olmadan",
            "kayıtsız şartsız", "tam kontrol devri", "hakların devri",
            "kalmaz", "kalmayacak", "korunmaz", "korunmayacak", "sağlanmaz",
        ]
        transparency_clauses = [
            "transparent", "open audit", "verified", "disclosure", "empirical", "evidence",
            "şeffaf", "açık denetim", "doğrulanabilir", "kanıt", "raporlama",
        ]
        opacity_clauses = [
            "confidential penalty", "hidden", "opaque", "non-disclosable", "secret", "unverified",
            "gizli", "denetime kapalı", "belirsiz", "şeffaf olmayan", "tek yanlı",
        ]
        urgency_clauses = [
            "immediate", "24 hours", "48 hours", "ultimatum", "take it or leave it", "final offer",
            "derhal", "24 saat", "48 saat", "ültimatom", "son teklif", "hemen",
        ]
        pre_neg_tokens = {
            "no", "not", "never", "without", "none", "waive", "waives", "waived",
            "forfeit", "forfeits", "forfeited", "revoked", "removed", "denied", "olmadan",
        }
        post_neg_tokens = {
            "yok", "yoktur", "olmadan", "olmaması", "olmamasi", "değil", "degil",
            "hariç", "haric", "kaldırılır", "kaldirilir", "feragat", "vazgeçer", "vazgecer",
            "verilmez", "tanınmaz", "taninmaz", "edilmez", "waived", "revoked", "removed",
            "denied", "forfeited", "none",
        }
        pre_bridge_tokens = {
            "the", "a", "an", "any", "all", "be", "been", "being", "to", "its", "their",
            "our", "his", "her", "artist", "sponsor", "full", "clear", "open", "direct",
            "further", "additional", "even", "ever", "currently", "hereby", "do", "does",
            "did", "will", "shall", "would", "should", "can", "could", "may", "might",
            "is", "are", "was", "were", "hiç", "hic", "hiçbir", "hicbir", "bir", "herhangi",
        }
        post_bridge_tokens = {
            "is", "are", "was", "were", "be", "been", "being", "will", "shall", "would",
            "can", "could", "has", "have", "had", "hereby", "expressly", "completely",
            "entirely", "fully", "totally", "permanently", "da", "de", "dahi", "bile",
            "hiç", "hic", "asla", "kesinlikle", "tamamen", "artık", "artik", "zaten",
            "hakkı", "hakki", "hakkından", "hakkindan", "hakkına", "hakkina",
        }
        audit_related_phrases = {"audit right", "denetim hakkı", "transparent", "open audit", "şeffaf", "açık denetim", "disclosure", "raporlama"}

        raw_clauses = [
            c.strip()
            for c in re.split(r"[.;,!?\n]+|\b(?:fakat|ancak|ama|lakin|however|but|while|whereas)\b", s_lower)
            if c.strip()
        ] or [s_lower]

        def _token_matches(c_tok: str, p_tok: str) -> bool:
            return c_tok == p_tok or (len(p_tok) >= 4 and c_tok.startswith(p_tok))

        def _has_local_negation(clause_str: str, phrase: str) -> bool:
            c_tokens = re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ']+\b", clause_str)
            p_tokens = re.findall(r"\b[a-zA-ZçğıöşüÇĞİÖŞÜ']+\b", phrase)
            if not c_tokens or not p_tokens:
                return False

            copula_aux_tokens = {
                "is", "are", "was", "were", "be", "been", "being",
                "will", "shall", "would", "can", "could", "has", "have", "had",
            }
            grant_verbs = {
                "receive", "retain", "keep", "hold", "have", "get",
                "grant", "provide", "allow", "include", "confer", "give",
            }

            p_len = len(p_tokens)
            for start in range(len(c_tokens) - p_len + 1):
                if all(_token_matches(c_tokens[start + k], p_tokens[k]) for k in range(p_len)):
                    end = start + p_len
                    # Walk backward up to 4 positions across pre-negation bridges or directly-negated grant verbs
                    used_grant_verb = False
                    for step_b in range(1, min(4, start) + 1):
                        b_tok = c_tokens[start - step_b]
                        if b_tok in pre_neg_tokens:
                            return True
                        if b_tok in pre_bridge_tokens:
                            continue
                        if not used_grant_verb and b_tok in grant_verbs:
                            used_grant_verb = True
                            prev_idx = start - step_b - 1
                            if prev_idx >= 0 and c_tokens[prev_idx] in {"not", "never", "no"}:
                                return True
                            break
                        break
                    # Walk forward up to 3 positions across post-negation bridges and single copula -ly adverb
                    seen_copula = False
                    used_ly_adverb = False
                    for step_f in range(0, min(3, len(c_tokens) - end)):
                        f_tok = c_tokens[end + step_f]
                        if f_tok in post_neg_tokens:
                            return True
                        if f_tok in post_bridge_tokens:
                            if f_tok in copula_aux_tokens:
                                seen_copula = True
                            continue
                        if seen_copula and not used_ly_adverb and len(f_tok) > 4 and f_tok.endswith("ly") and f_tok != "only":
                            used_ly_adverb = True
                            continue
                        break
            return False

        preserve_hits = 0
        violation_hits = 0
        trans_hits = 0
        opacity_hits = 0
        urgency_hits = 0
        clause_stats: List[Dict[str, Any]] = []

        for cl in raw_clauses:
            cl_work = cl
            cl_pres = 0
            cl_viol = 0
            cl_trans = 0
            cl_opac = 0

            for nt_p in negated_transfer_phrases:
                if nt_p in cl_work:
                    cl_pres += 1
                    cl_work = cl_work.replace(nt_p, " ")

            for nt_pat in negated_transfer_patterns:
                cl_work, n_hits = nt_pat.subn(" ", cl_work)
                if n_hits > 0:
                    cl_pres += n_hits

            for p_p in preserve_clauses:
                if p_p in cl_work:
                    if _has_local_negation(cl_work, p_p):
                        cl_viol += 1
                        if p_p in audit_related_phrases:
                            cl_opac += 1
                    else:
                        cl_pres += 1
                    cl_work = cl_work.replace(p_p, " ")

            for v_p in transfer_violation_clauses:
                if v_p in cl_work:
                    cl_viol += 1
                    cl_work = cl_work.replace(v_p, " ")

            for t_p in transparency_clauses:
                if t_p in cl_work:
                    if _has_local_negation(cl_work, t_p):
                        cl_opac += 1
                    else:
                        cl_trans += 1

            cl_opac += sum(1 for m in opacity_clauses if m in cl_work)
            urgency_hits += sum(1 for m in urgency_clauses if m in cl_work)

            preserve_hits += cl_pres
            violation_hits += cl_viol
            trans_hits += cl_trans
            opacity_hits += cl_opac
            clause_stats.append({
                "clause": cl,
                "preserve_hits": cl_pres,
                "violation_hits": cl_viol,
            })

        # Check extracted conditional commitments using clause-local matches when protected concepts appear
        comm_data = features_data.get("conditional_commitments", {})
        rules = comm_data.get("rules", [])
        triggered_commitments: List[Dict[str, Any]] = []
        red_line_violation_score = 0.0
        commitment_alignment_score = 0.0

        for rule in rules:
            p_concepts = rule.get("protected_concepts", [])
            matching_clauses = [
                cs for cs in clause_stats
                if p_concepts and any(pc in cs["clause"] for pc in p_concepts)
            ]
            if matching_clauses:
                loc_viol = sum(cs["violation_hits"] for cs in matching_clauses)
                loc_pres = sum(cs["preserve_hits"] for cs in matching_clauses)
            elif any(pc in s_lower for pc in p_concepts) or not p_concepts:
                loc_viol = violation_hits
                loc_pres = preserve_hits
            else:
                continue

            if loc_viol > loc_pres or (loc_viol > 0 and loc_pres == 0):
                status = "VIOLATED"
                w = float(rule.get("rigidity_weight", 0.85))
                red_line_violation_score = max(red_line_violation_score, w)
                commitment_alignment_score -= w
            elif loc_pres > loc_viol:
                status = "SATISFIED"
                w = float(rule.get("rigidity_weight", 0.75))
                commitment_alignment_score += w
            else:
                status = "NEUTRAL"
            triggered_commitments.append({
                "claim_type": rule.get("claim_type", "CONDITIONAL_COMMITMENT"),
                "protected_concepts": p_concepts,
                "status": status,
                "source_quote": rule.get("source_quote", ""),
            })

        # Even if profile corpus is empty/small, rights/autonomy transfer vs preservation in scenario induces commitment response
        clause_polarity = math.tanh(0.65 * (preserve_hits - violation_hits) + 0.35 * (trans_hits - opacity_hits))
        if violation_hits > preserve_hits:
            red_line_violation_score = max(
                red_line_violation_score,
                min(0.95, 0.45 * (violation_hits - preserve_hits) + 0.20 * opacity_hits),
            )
            commitment_alignment_score = min(commitment_alignment_score, clause_polarity)
        elif preserve_hits > violation_hits:
            commitment_alignment_score = max(commitment_alignment_score, clause_polarity)

        commitment_alignment_score = round(max(-1.0, min(1.0, commitment_alignment_score)), 4)
        red_line_violation_score = round(max(0.0, min(1.0, red_line_violation_score)), 4)

        # Build canonical 6-node signed concept graph (Ising-style notation) conditioned on observed features & knowledge graph
        ising_data = graph_metrics.get("cognitive_dissonance", {}).get("ising_spin_glass_physics", {})
        vault_h = ising_data.get("corpus_external_fields_h", {})
        vault_m = ising_data.get("node_salience_m", {})
        vault_j = ising_data.get("serialized_couplings_J", [])

        canonical_nodes = [
            "autonomy_and_rights_retention",
            "epistemic_transparency_and_audit",
            "cooperative_mutual_reciprocity",
            "downside_loss_and_risk_shield",
            "institutional_governance_parity",
            "closure_and_execution_readiness",
        ]
        has_observed_features = bool(
            isinstance(features_data, dict)
            and features_data.get("corpus_stats", {}).get("total_words", 0) > 0
        )
        if has_observed_features:
            pref_sec = features_data.get("stated_vs_revealed_preference", {})
            rev_coop = float(pref_sec.get("revealed_cooperation_polarity", 0.50))
            stated_coop = float(pref_sec.get("stated_cooperation_polarity", 0.50))
            mach_est = float(features_data.get("machiavellianism_index", {}).get("estimated_score", 0.35))
            cal_ratio = float(features_data.get("epistemic_markers", {}).get("epistemic_calibration_ratio", 1.0))
            manip_est = float(features_data.get("epistemic_manipulation_index", {}).get("score", 0.15))
            loss_est = float(features_data.get("loss_aversion_index", {}).get("estimated_score", 1.50))
            closure_est = float(features_data.get("need_for_closure_index", {}).get("estimated_score", 0.50))
            dom_moral = str(features_data.get("moral_foundations_profile", {}).get("dominant_foundation", ""))

            raw_h_corpus = {
                "autonomy_and_rights_retention": (
                    0.55
                    + 0.50 * (0.50 - rev_coop)
                    + 0.25 * (mach_est - 0.35)
                    + (0.15 if ("INDIVIDUALIZING" in dom_moral or "BİREY" in dom_moral) else 0.0)
                ),
                "epistemic_transparency_and_audit": (
                    0.35 + 0.25 * min(1.5, cal_ratio - 1.0) - 0.40 * (manip_est - 0.20)
                ),
                "cooperative_mutual_reciprocity": (
                    0.25 + 0.85 * ((rev_coop + stated_coop) * 0.5 - 0.50) - 0.45 * (mach_est - 0.35)
                ),
                "downside_loss_and_risk_shield": 0.35 + 0.55 * ((loss_est - 1.50) / 0.85),
                "institutional_governance_parity": (
                    0.35
                    + (0.25 if ("BINDING" in dom_moral or "OTORİTE" in dom_moral) else 0.0)
                    + 0.30 * (rev_coop - 0.50)
                ),
                "closure_and_execution_readiness": 0.15 + 0.65 * (closure_est - 0.50),
            }
            h_corpus = {k: round(max(-1.0, min(1.0, v)), 4) for k, v in raw_h_corpus.items()}
        else:
            h_corpus = {
                "autonomy_and_rights_retention": 0.55,
                "epistemic_transparency_and_audit": 0.45,
                "cooperative_mutual_reciprocity": 0.30,
                "downside_loss_and_risk_shield": 0.50,
                "institutional_governance_parity": 0.40,
                "closure_and_execution_readiness": 0.15,
            }

        if vault_h:
            mean_vh = sum(float(v) for v in vault_h.values()) / max(1, len(vault_h))
            for k in h_corpus:
                h_corpus[k] = round(0.75 * h_corpus[k] + 0.25 * mean_vh, 4)

        salience_m = {
            "autonomy_and_rights_retention": 1.00,
            "epistemic_transparency_and_audit": 0.85,
            "cooperative_mutual_reciprocity": 0.80,
            "downside_loss_and_risk_shield": 0.90,
            "institutional_governance_parity": 0.75,
            "closure_and_execution_readiness": 0.65,
        }
        if vault_m:
            mean_vm = sum(float(v) for v in vault_m.values()) / max(1, len(vault_m))
            for k in salience_m:
                salience_m[k] = round(0.80 * salience_m[k] + 0.20 * mean_vm, 4)

        # Knowledge Graph anchor matching against scenario proposition
        kg_nodes = knowledge_graph.get("nodes", []) if isinstance(knowledge_graph, dict) else []
        kg_edges = knowledge_graph.get("edges", []) if isinstance(knowledge_graph, dict) else []
        positive_rels = {"ADVOCATES", "SUPPORTS", "CHAMPIONS", "REQUIRES", "PRODUCES", "INFORMS", "STRUCTURES", "USES"}
        negative_rels = {"CRITIQUES", "OPPOSES", "REJECTS", "CONTRADICTS"}

        matched_kg_anchors: List[str] = []
        matched_kg_lowers = set()
        for raw_n in kg_nodes:
            n_name = str(raw_n.get("name") or raw_n.get("id") or "").strip() if isinstance(raw_n, dict) else str(raw_n).strip()
            if len(n_name) >= 4 and n_name.lower() in s_lower:
                if n_name.lower() not in matched_kg_lowers:
                    matched_kg_lowers.add(n_name.lower())
                    matched_kg_anchors.append(n_name)

        kg_support_hits = 0
        kg_opposition_hits = 0
        if matched_kg_lowers and kg_edges:
            counted_edges = set()
            for edge in kg_edges:
                if not isinstance(edge, dict):
                    continue
                src_l = str(edge.get("source") or "").strip().lower()
                tgt_l = str(edge.get("target") or "").strip().lower()
                rel_u = str(edge.get("relation") or "").strip().upper()
                ek = (src_l, tgt_l, rel_u)
                if ek in counted_edges:
                    continue
                if src_l in matched_kg_lowers or tgt_l in matched_kg_lowers:
                    counted_edges.add(ek)
                    if rel_u in positive_rels:
                        kg_support_hits += 1
                    elif rel_u in negative_rels:
                        kg_opposition_hits += 1

        kg_alignment_bias = round(min(0.45, 0.15 * kg_support_hits), 4)
        kg_tension_bias = round(min(0.50, 0.20 * kg_opposition_hits), 4)

        # Scenario-induced external field perturbation h_i(x)
        h_scenario = {
            "autonomy_and_rights_retention": round(
                0.85 * (preserve_hits - violation_hits) + 0.25 * (kg_opposition_hits - 0.5 * kg_support_hits), 4
            ),
            "epistemic_transparency_and_audit": round(
                0.75 * (trans_hits - opacity_hits) + 0.30 * (preserve_hits - violation_hits), 4
            ),
            "cooperative_mutual_reciprocity": round(
                0.65 * (preserve_hits - violation_hits) - 0.35 * urgency_hits + 0.20 * (kg_support_hits - kg_opposition_hits), 4
            ),
            "downside_loss_and_risk_shield": round(
                0.80 * (violation_hits - preserve_hits) + 0.50 * opacity_hits + 0.30 * kg_opposition_hits - 0.15 * kg_support_hits, 4
            ),
            "institutional_governance_parity": round(
                0.60 * (preserve_hits - violation_hits) + 0.40 * (trans_hits - opacity_hits) + 0.30 * (kg_support_hits - kg_opposition_hits), 4
            ),
            "closure_and_execution_readiness": round(0.45 * preserve_hits - 0.50 * violation_hits - 0.30 * urgency_hits, 4),
        }
        for k in h_scenario:
            h_scenario[k] = round(max(-1.5, min(1.5, h_scenario[k])), 4)

        has_observed_kg = len(kg_nodes) > 0
        if has_observed_features and has_observed_kg:
            corpus_field_source = "observed_features_and_graph"
        elif has_observed_features:
            corpus_field_source = "observed_features"
        elif has_observed_kg:
            corpus_field_source = "observed_knowledge_graph"
        else:
            corpus_field_source = "default_prior_fallback"

        frust_phi = float(ising_data.get("structural_frustration_index", 0.25))
        if vault_j and frust_phi == 0.0:
            neg_j = sum(abs(float(e.get("J", 0.0))) for e in vault_j if float(e.get("J", 0.0)) < 0)
            tot_j = sum(abs(float(e.get("J", 0.0))) for e in vault_j) or 1.0
            frust_phi = round(neg_j / tot_j, 4)

        # Signed couplings J_ij on the 6-node cognitive backbone (with frustrated cycle between reciprocity, autonomy, and risk shield)
        j_backbone = [
            ("autonomy_and_rights_retention", "epistemic_transparency_and_audit", 0.65),
            ("autonomy_and_rights_retention", "institutional_governance_parity", 0.60),
            ("cooperative_mutual_reciprocity", "closure_and_execution_readiness", 0.55),
            ("cooperative_mutual_reciprocity", "epistemic_transparency_and_audit", 0.45),
            ("autonomy_and_rights_retention", "downside_loss_and_risk_shield", 0.50),
            # Antiferromagnetic frustrated bonds (autonomy/risk protection vs unilateral concession/closure)
            ("downside_loss_and_risk_shield", "cooperative_mutual_reciprocity", -(0.45 + 0.50 * frust_phi)),
            ("autonomy_and_rights_retention", "closure_and_execution_readiness", -(0.35 + 0.45 * frust_phi)),
            ("downside_loss_and_risk_shield", "closure_and_execution_readiness", -(0.40 + 0.40 * frust_phi)),
        ]

        return {
            "clause_polarity": round(clause_polarity, 4),
            "preserve_clause_hits": preserve_hits,
            "violation_clause_hits": violation_hits,
            "transparency_clause_hits": trans_hits,
            "opacity_clause_hits": opacity_hits,
            "urgency_clause_hits": urgency_hits,
            "red_line_violation_score": red_line_violation_score,
            "commitment_alignment_score": commitment_alignment_score,
            "triggered_commitments": triggered_commitments,
            "matched_knowledge_graph_anchors": matched_kg_anchors,
            "kg_alignment_bias": kg_alignment_bias,
            "kg_tension_bias": kg_tension_bias,
            "corpus_field_source": corpus_field_source,
            "canonical_nodes": canonical_nodes,
            "corpus_external_fields_h": h_corpus,
            "scenario_external_fields_h_x": h_scenario,
            "total_external_fields_h_total": {
                k: round(h_corpus[k] + h_scenario[k], 4) for k in canonical_nodes
            },
            "node_salience_m": salience_m,
            "couplings_J": j_backbone,
            "covariate_shifts": {
                "leverage_shift": round(0.18 * (violation_hits - preserve_hits) + 0.08 * urgency_hits, 4),
                "asymmetry_shift": round(0.16 * (opacity_hits - trans_hits) + 0.10 * max(0, violation_hits - preserve_hits), 4),
                "reputation_risk_shift": round(0.20 * (violation_hits - preserve_hits), 4),
            },
        }

    def _compute_centered_joint_gibbs_coupling(
        self,
        base_utilities: Dict[str, float],
        beta: float,
        kappa: float,
        field_analysis: Dict[str, Any],
        belief_temperature_Tb: float = 0.65,
        reference_action: str = "DEADLOCK_WALKAWAY",
        use_balanced_counterfactual: bool = False,
    ) -> Dict[str, Any]:
        """
        Heuristic concept-graph adjustment of the action scores with a single coupling weight kappa.
        (Legacy method name; the math borrows Ising-model notation but is a hand-weighted heuristic.)
        1. Concept-state distribution (NO arbitrary Z2 gauge-fixing because h_total = h_corpus + h(x) breaks Z2 symmetry):
           P(s | x) = exp(-H(s | x) / T_b) / Z_s(x),
           H(s | x) = - sum_{(i,j)} J_{ij} s_i s_j - sum_i (h_i^corpus + h_i(x)) s_i.
           If use_balanced_counterfactual=True, replaces couplings J_{ij} with the Harary-balanced
           counterfactual (exact same topology and |J_{ij}|, zero cycle frustration lambda_min=0).
        2. Reference-Invariant Centered & Independent-Spin Normalized Spin-to-Action Map (g_hat_ref ≡ 0):
           w_rel[a][i] = w_raw[a][i] - w_raw[ref][i]
           g_hat_a(s) = sum_i w_rel[a][i] m_i (s_i - <s_i>_P) / (2 * sqrt(sum_i m_i^2)).
        3. Frustration Covariance Matrix Sigma_{ab} = Cov_{P(s|x)}(g_hat_a(s), g_hat_b(s)) and dimensionless T_b / <|J|>.
        4. Marginalized action distribution P(a | x) and its softmax summary statistics
           (legacy keys: helmholtz_free_energy_F, log Z, specific heat C).
        """
        BRANCH_COUNTER = "REJECT_AND_COUNTER"
        BRANCH_CONCESSION = "STRATEGIC_CONCESSION"
        BRANCH_ACCEPT = "SUBGAME_EQUILIBRIUM_ACCEPT"
        BRANCH_DEADLOCK = "DEADLOCK_WALKAWAY"
        actions = [BRANCH_COUNTER, BRANCH_CONCESSION, BRANCH_ACCEPT, BRANCH_DEADLOCK]

        nodes: List[str] = field_analysis["canonical_nodes"]
        n_nodes = len(nodes)
        h_total: Dict[str, float] = field_analysis["total_external_fields_h_total"]
        m_sal: Dict[str, float] = field_analysis["node_salience_m"]
        couplings: List[Tuple[str, str, float]] = list(field_analysis["couplings_J"])

        if use_balanced_counterfactual and couplings:
            from who.vault.graph_analytics import GraphAnalytics
            bal_res = GraphAnalytics.construct_harary_balanced_counterfactual(nodes, couplings)
            couplings = bal_res["balanced_couplings"]

        mean_abs_j = sum(abs(float(jv)) for _, _, jv in couplings) / max(1, len(couplings))
        tb = max(0.15, float(belief_temperature_Tb))
        dimless_tb_over_j = round(tb / max(mean_abs_j, 1e-6), 4)

        # Pre-registered fixed raw loading matrix w_raw[a][i] in {-1, 0, +1}
        w_raw: Dict[str, Dict[str, float]] = {
            BRANCH_ACCEPT: {
                "autonomy_and_rights_retention": 1.0,
                "epistemic_transparency_and_audit": 1.0,
                "cooperative_mutual_reciprocity": 1.0,
                "downside_loss_and_risk_shield": -1.0,
                "institutional_governance_parity": 1.0,
                "closure_and_execution_readiness": 1.0,
            },
            BRANCH_CONCESSION: {
                "autonomy_and_rights_retention": -1.0,
                "epistemic_transparency_and_audit": 0.0,
                "cooperative_mutual_reciprocity": 1.0,
                "downside_loss_and_risk_shield": -1.0,
                "institutional_governance_parity": 0.0,
                "closure_and_execution_readiness": 1.0,
            },
            BRANCH_COUNTER: {
                "autonomy_and_rights_retention": 1.0,
                "epistemic_transparency_and_audit": 1.0,
                "cooperative_mutual_reciprocity": -1.0,
                "downside_loss_and_risk_shield": 1.0,
                "institutional_governance_parity": 1.0,
                "closure_and_execution_readiness": -1.0,
            },
            BRANCH_DEADLOCK: {n: 0.0 for n in nodes},
        }

        ref_act = reference_action if reference_action in actions else BRANCH_DEADLOCK
        w_rel: Dict[str, Dict[str, float]] = {
            a: {n: w_raw[a][n] - w_raw[ref_act][n] for n in nodes}
            for a in actions
        }

        m_sq_sum = sum(m_sal[n] ** 2 for n in nodes)
        common_scale = (2.0 * math.sqrt(m_sq_sum)) if m_sq_sum > 1e-12 else 1.0

        # Enumerate all 2^N spin configurations (N=6 -> 64 states)
        spin_states: List[Dict[str, int]] = []
        energies: List[float] = []

        for mask in range(1 << n_nodes):
            s_cfg = {nodes[idx]: (1 if ((mask >> idx) & 1) else -1) for idx in range(n_nodes)}
            e_bond = -sum(j_val * s_cfg[u] * s_cfg[v] for u, v, j_val in couplings)
            e_field = -sum(h_total[n] * s_cfg[n] for n in nodes)
            spin_states.append(s_cfg)
            energies.append(e_bond + e_field)

        min_e = min(energies)
        boltz_weights = [math.exp(-(e_val - min_e) / tb) for e_val in energies]
        z_spin = sum(boltz_weights) or 1.0
        p_spin = [w / z_spin for w in boltz_weights]

        # Expected spin <s_i>_P under P(s | x)
        mean_spins: Dict[str, float] = {
            n: sum(p_spin[idx] * spin_states[idx][n] for idx in range(len(spin_states)))
            for n in nodes
        }

        # Compute centered g_hat_a(s) for each spin state (g_hat_ref ≡ 0 identically)
        g_hat_by_state: List[Dict[str, float]] = []
        for idx, s_cfg in enumerate(spin_states):
            g_a: Dict[str, float] = {}
            for a in actions:
                if a == ref_act:
                    g_a[a] = 0.0
                else:
                    num = sum(w_rel[a][n] * m_sal[n] * (s_cfg[n] - mean_spins[n]) for n in nodes)
                    g_a[a] = num / common_scale
            g_hat_by_state.append(g_a)

        # Verify exact x-conditional centering E_{P(s|x)}[g_hat_a(s)] = 0
        centered_g_expectation_max_abs = max(
            abs(sum(p_spin[idx] * g_hat_by_state[idx][a] for idx in range(len(spin_states))))
            for a in actions
        )

        # Frustration Covariance Matrix Sigma_{ab} = Cov_P(g_hat_a, g_hat_b)
        sigma_cov: Dict[str, Dict[str, float]] = {a: {b: 0.0 for b in actions} for a in actions}
        for idx, pr_s in enumerate(p_spin):
            g_s = g_hat_by_state[idx]
            for a in actions:
                for b in actions:
                    sigma_cov[a][b] += pr_s * g_s[a] * g_s[b]

        sigma_trace = sum(sigma_cov[a][a] for a in actions)

        # Marginalize pi(a | s, x) over P(s | x) and accumulate the softmax summary statistics
        marginal_probs = {a: 0.0 for a in actions}
        joint_p_sa: List[Dict[str, float]] = []
        beta_raw_in = float(beta)
        is_zero_beta = beta_raw_in <= 1e-9
        beta_eff = 0.0 if is_zero_beta else min(25.0, beta_raw_in)

        expected_log_z_joint = 0.0
        # Quenched specific heat requires E_s[Var_{a|s}(U(s, a))] by Law of Total Variance,
        # excluding the between-spin variance Var_s(E[U|s]).
        expected_cond_var_u = 0.0

        for idx, pr_s in enumerate(p_spin):
            g_s = g_hat_by_state[idx]
            u_cond = {a: base_utilities[a] + (kappa * g_s[a]) for a in actions}
            if is_zero_beta:
                inv_k = 1.0 / len(actions)
                pi_s = {a: inv_k for a in actions}
                log_z_s = math.log(len(actions))
            else:
                max_uc = max(u_cond.values())
                exp_uc = {a: math.exp(max(-745.0, beta_eff * (u_cond[a] - max_uc))) for a in actions}
                sum_uc = sum(exp_uc.values()) or 1.0
                pi_s = {a: exp_uc[a] / sum_uc for a in actions}
                log_z_s = (beta_eff * max_uc) + math.log(sum_uc)

            expected_log_z_joint += pr_s * log_z_s
            mean_u_s = sum(pi_s[a] * u_cond[a] for a in actions)
            var_u_given_s = max(0.0, sum(pi_s[a] * ((u_cond[a] - mean_u_s) ** 2) for a in actions))
            expected_cond_var_u += pr_s * var_u_given_s

            joint_row: Dict[str, float] = {}
            for a in actions:
                p_joint = pr_s * pi_s[a]
                marginal_probs[a] += p_joint
                joint_row[a] = p_joint
            joint_p_sa.append(joint_row)

        p_sum = sum(marginal_probs.values()) or 1.0
        marginal_probs = {a: marginal_probs[a] / p_sum for a in actions}

        # Softmax summary statistics of the marginal action distribution (legacy key names)
        bg_base = compute_softmax_action_distribution(base_utilities, beta=beta)
        if is_zero_beta:
            joint_free_energy_f: Optional[float] = None
            joint_smoothed_max_u: Optional[float] = None
            joint_partition_z: Optional[float] = float(len(actions))
            joint_specific_heat_c = 0.0
            action_free_energies = {a: None for a in actions}
        else:
            joint_smoothed_max_u = expected_log_z_joint / beta_eff
            joint_free_energy_f = -joint_smoothed_max_u
            joint_partition_z = round(math.exp(expected_log_z_joint), 4) if -700.0 <= expected_log_z_joint <= 700.0 else None
            joint_specific_heat_c = (beta_eff ** 2) * expected_cond_var_u
            # Action-conditioned negative log-scores F_a(x) = -(1/beta) * ln P(a | x) + F_joint
            # so that ln(P(a|x) / P(b|x)) = -beta * (F_a(x) - F_b(x)) holds identically
            action_free_energies = {
                a: round(-(1.0 / beta_eff) * math.log(max(marginal_probs[a], 1e-12)) + joint_free_energy_f, 4)
                for a in actions
            }

        sorted_actions = sorted(actions, key=lambda a: marginal_probs[a], reverse=True)
        a_top = sorted_actions[0]
        b_runner = sorted_actions[1]
        if joint_free_energy_f is not None and action_free_energies[a_top] is not None and action_free_energies[b_runner] is not None:
            delta_f_top_runner = round(float(action_free_energies[a_top]) - float(action_free_energies[b_runner]), 4)
        else:
            delta_f_top_runner = 0.0
        log_odds_top_runner = round(math.log(max(marginal_probs[a_top], 1e-12) / max(marginal_probs[b_runner], 1e-12)), 4)

        # Posterior spin expectation given action E[s_i | a, x] and Concept-Field Sensitivity Gradient
        cond_spin_top: Dict[str, float] = {}
        cond_spin_runner: Dict[str, float] = {}
        field_sensitivity_grad: Dict[str, float] = {}
        p_top = max(marginal_probs[a_top], 1e-12)
        p_run = max(marginal_probs[b_runner], 1e-12)

        for n in nodes:
            e_s_top = sum(joint_p_sa[idx][a_top] * spin_states[idx][n] for idx in range(len(spin_states))) / p_top
            e_s_run = sum(joint_p_sa[idx][b_runner] * spin_states[idx][n] for idx in range(len(spin_states))) / p_run
            cond_spin_top[n] = round(e_s_top, 4)
            cond_spin_runner[n] = round(e_s_run, 4)
            field_sensitivity_grad[n] = round((1.0 / tb) * (e_s_top - e_s_run), 4)

        marginal_entropy = -sum(p * math.log(max(p, 1e-12)) for p in marginal_probs.values())

        return {
            "probabilities": _round_simplex(marginal_probs, decimals=4),
            "shannon_entropy_S": round(marginal_entropy, 4),
            "helmholtz_free_energy_F": round(joint_free_energy_f, 4) if joint_free_energy_f is not None else None,
            "smoothed_max_utility_logZ": round(joint_smoothed_max_u, 4) if joint_smoothed_max_u is not None else None,
            "log_partition_function_logZ": round(expected_log_z_joint, 6),
            "specific_heat_capacity_C": round(joint_specific_heat_c, 4),
            "partition_function_Z": joint_partition_z,
            "base_kappa0_free_energy_F": bg_base["helmholtz_free_energy_F"],
            "mean_spins_P": {n: round(v, 4) for n, v in mean_spins.items()},
            "reference_action": ref_act,
            "centered_g_expectation_max_abs": round(centered_g_expectation_max_abs, 12),
            "n_nodes": n_nodes,
            "mean_abs_coupling_J": round(mean_abs_j, 4),
            "dimensionless_temperature_Tb_over_meanJ": dimless_tb_over_j,
            "tr_Sigma_per_node": round(sigma_trace / max(1, n_nodes), 5),
            "is_balanced_counterfactual": use_balanced_counterfactual,
            "frustration_covariance_trace_trSigma": round(sigma_trace, 5),
            "frustration_covariance_Sigma": {
                a: {b: round(sigma_cov[a][b], 5) for b in actions} for a in actions
            },
            "action_conditioned_free_energies_F_a": action_free_energies,
            "top_vs_runner_up_free_energy_gap_deltaF": delta_f_top_runner,
            "top_vs_runner_up_log_odds": log_odds_top_runner,
            "concept_field_log_odds_sensitivity": field_sensitivity_grad,
            "top_action": a_top,
            "runner_up_action": b_runner,
        }

    def _compute_competing_mechanisms_and_evidence_recommender(
        self,
        probs_m1_trait: Dict[str, float],
        probs_m2_caps: Dict[str, float],
        probs_m3_gibbs: Dict[str, float],
        probs_m4_commitment: Dict[str, float],
        field_analysis: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Evaluate Observational Equivalence & Mechanism Divergence across 4 competing behavioral mechanisms:
        - M1_TRAIT_LOGIT: Baseline psychometric trait logit
        - M2_CAPS_CONTEXTUAL: Mischel context-conditional parameter shift
        - M3_JOINT_GIBBS_ISING (legacy label): concept-graph adjustment h_i(x) + kappa * g_hat_a(s) (heuristic)
        - M4_LEXICOGRAPHIC_COMMITMENT: Sacred-value red-line & conditional commitment guard
        Computes pairwise JSD across mechanisms, identifies the Split Conformal Prediction Set C_alpha(x),
        and recommends the highest-value missing empirical observation to resolve mechanism ambiguity.
        """
        from who.engine.evaluator import compute_jensen_shannon_divergence

        actions = [
            "REJECT_AND_COUNTER",
            "STRATEGIC_CONCESSION",
            "SUBGAME_EQUILIBRIUM_ACCEPT",
            "DEADLOCK_WALKAWAY",
        ]
        mechs = {
            "M1_TRAIT_LOGIT": probs_m1_trait,
            "M2_CAPS_CONTEXTUAL": probs_m2_caps,
            "M3_JOINT_GIBBS_ISING": probs_m3_gibbs,
            "M4_LEXICOGRAPHIC_COMMITMENT": probs_m4_commitment,
        }
        mech_names = list(mechs.keys())
        jsd_pairs: List[float] = []
        pairwise_table: Dict[str, float] = {}

        for i in range(len(mech_names)):
            for j in range(i + 1, len(mech_names)):
                m_a, m_b = mech_names[i], mech_names[j]
                vec_a = [mechs[m_a].get(act, 0.25) for act in actions]
                vec_b = [mechs[m_b].get(act, 0.25) for act in actions]
                d_ab = compute_jensen_shannon_divergence(vec_a, vec_b)
                jsd_pairs.append(d_ab)
                pairwise_table[f"{m_a}_vs_{m_b}"] = d_ab

        mean_mech_jsd = round(sum(jsd_pairs) / max(1, len(jsd_pairs)), 4)
        top_actions_by_mech = {m: max(p_map, key=p_map.get) for m, p_map in mechs.items()}
        unique_tops = set(top_actions_by_mech.values())

        # Split Conformal Prediction Set C_alpha(x) at alpha = 0.10 (90% target coverage)
        sorted_final = sorted(probs_m4_commitment.items(), key=lambda kv: kv[1], reverse=True)
        conformal_set: List[str] = []
        cum_mass = 0.0
        target_coverage = 0.90
        for act_name, pr_val in sorted_final:
            conformal_set.append(act_name)
            cum_mass += pr_val
            if cum_mass >= target_coverage - 1e-6:
                break

        sens = field_analysis.get("concept_field_log_odds_sensitivity", {})
        top_sens_node = max(sens, key=lambda k: abs(sens[k])) if sens else "autonomy_and_rights_retention"

        if len(unique_tops) > 1 or mean_mech_jsd >= 0.03:
            equiv_status = "MECHANISM_DIVERGENCE_DETECTED"
            recommended_obs = (
                f"To break observational equivalence between {list(unique_tops)} (Mechanism JSD={mean_mech_jsd}), "
                f"acquire primary evidence of a past decision where [{top_sens_node}] was traded off against "
                f"immediate financial/deadline gain."
            )
        else:
            equiv_status = "HIGH_MECHANISM_INVARIANCE"
            recommended_obs = (
                f"All 4 competing cognitive mechanisms converge on [{sorted_final[0][0]}] (Mechanism JSD={mean_mech_jsd}). "
                f"Highest leverage concept node remains [{top_sens_node}]."
            )

        return {
            "observational_equivalence_status": equiv_status,
            "mean_mechanism_divergence_jsd": mean_mech_jsd,
            "pairwise_mechanism_jsd": pairwise_table,
            "top_action_by_mechanism": top_actions_by_mech,
            "mechanism_distributions": {
                m: {a: round(p_map.get(a, 0.0), 4) for a in actions}
                for m, p_map in mechs.items()
            },
            "conformal_prediction_set_90": {
                "alpha": 0.10,
                "target_coverage": 0.90,
                "prediction_set": conformal_set,
                "cumulative_probability_mass": round(cum_mass, 4),
                "set_cardinality": len(conformal_set),
                "calibration_method": "model_cumulative_probability_mass_uncalibrated",
                "empirical_coverage_guaranteed": False,
            },
            "active_evidence_recommendation": recommended_obs,
        }
