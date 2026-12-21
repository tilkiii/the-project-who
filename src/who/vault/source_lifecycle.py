"""
Source Lifecycle Management, Rollback, and Multi-Layer Rebuild Propagation for who?? v1.4.0.

Maintains `vault/source_manifest.json` across raw corpus documents and isolated cultural
signals, enforcing path-contained artifact deletion, cultural signal recomputation/purge,
feed-monitor & linked-account state cleanup, and full end-to-end Vault/Graph/Vector
recompilation when sources are revoked.
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from who.engine.evaluator import ProfileEvaluator
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.learn.academic_researcher import AcademicResearcher
from who.learn.boundary_synthesizer import BoundarySynthesizer
from who.learn.feature_extractor import FeatureExtractor
from who.learn.prompt_optimizer import PromptOptimizer
from who.learn.skill_synthesizer import SkillSynthesizer
from who.learn.topic_mapper import TopicMapper
from who.utils.logger import get_logger
from who.utils.provenance import (
    extract_target_primary_passages,
    is_excluded_non_primary_corpus_file,
    parse_yaml_frontmatter_and_body,
)
from who.utils.text_cleaner import is_boilerplate_or_junk
from who.vault.graph_analytics import GraphAnalytics
from who.vault.graph_builder import GraphBuilder
from who.vault.graph_store import GraphStore
from who.vault.mindset_profiler import MindsetProfiler
from who.vault.vector_embedder import VectorEmbedder

logger = get_logger("who.vault.source_lifecycle")

SCHEMA_VERSION = "1.4.0"
VALID_ARTIFACT_KINDS = ("raw_document", "cultural_signal")

_STALE_LEARNED_SKILL_FILES = (
    "features.json",
    "chronomics.json",
    "topics.json",
    "topic_evolution.json",
    "generated_mapping_skill.json",
    "optimized_prompts.json",
    "behavioral_boundaries.json",
    "retrieved_academic_literature.json",
)

_STALE_VAULT_FILES = (
    "character.json",
    "mindset_summary.md",
    "cognitive_evidence_report.md",
    "profile_confidence_report.md",
    "concept_network.json",
    "knowledge_graph.json",
    "graph_metrics.json",
    "relationship_strengths.json",
    "evaluation_report.json",
)

_STALE_CHROMA_FILES = (
    "local_vector_index.json",
    "vector_index_meta.json",
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_url_like(val: str) -> bool:
    low = (val or "").strip().lower()
    return low.startswith(("http://", "https://", "spotify:"))


def _normalize_url_for_match(url: str) -> str:
    raw = (url or "").strip()
    if not raw:
        return ""
    if raw.lower().startswith("spotify:playlist:"):
        pid = raw.split(":")[-1].strip()
        return f"https://open.spotify.com/playlist/{pid}".lower()
    return raw.rstrip("/").lower()


def _urls_match(a: Optional[str], b: Optional[str]) -> bool:
    na = _normalize_url_for_match(a or "")
    nb = _normalize_url_for_match(b or "")
    return bool(na and nb and na == nb)


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(
        f".{target_path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    )
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    try:
        tmp_path.write_text(serialized, encoding="utf-8")
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def _parse_doc_metadata(fpath: Path, frontmatter: Dict[str, str]) -> Dict[str, str]:
    vis = frontmatter.get("visibility", "").strip().lower()
    src_type = frontmatter.get("source_type", "").strip().lower()
    if not vis:
        if fpath.name.startswith("dialogue_"):
            vis = "private_dialogue"
        elif fpath.name.startswith(("social_", "web_", "blog_", "youtube_")) or src_type in (
            "web_article",
            "blog_post",
            "rss_entry",
            "youtube_transcript",
            "social_public_text",
            "social_visual_caption",
        ):
            vis = "public_persona"
        else:
            vis = "unspecified"
    return {"visibility": vis, "source_type": src_type or "document"}


class SourceLifecycleManager:
    """Tracks ingested sources in `vault/source_manifest.json` and propagates revocations across all vault layers."""

    SCHEMA_VERSION = SCHEMA_VERSION

    def __init__(self, target_name: str, target_dirs: Any):
        self.target_name = target_name
        self.dirs = target_dirs
        self.manifest_file = Path(target_dirs.vault_dir) / "source_manifest.json"

    # ------------------------------------------------------------------
    # Deterministic IDs, Path Containment & Manifest I/O
    # ------------------------------------------------------------------

    @staticmethod
    def generate_source_id(
        *,
        file_name: str = "",
        source_url: str = "",
        artifact_kind: str = "raw_document",
        extra_seed: str = "",
    ) -> str:
        if artifact_kind == "cultural_signal":
            seed = f"cultural_signal:{source_url or file_name or extra_seed}"
        else:
            seed = file_name or source_url or extra_seed
        digest = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:10]
        return f"src_{digest}"

    def _resolve_contained_raw_path(self, file_name: str) -> Path:
        raw_name = str(file_name or "").strip()
        if not raw_name or "\x00" in raw_name:
            raise ValueError("Invalid empty or null-byte file_name in raw_data containment check.")
        norm_slashes = raw_name.replace("\\", "/")
        has_drive_prefix = len(raw_name) >= 2 and raw_name[0].isalpha() and raw_name[1] == ":"
        cand_rel = Path(norm_slashes)
        if (
            cand_rel.is_absolute()
            or has_drive_prefix
            or ".." in norm_slashes.split("/")
            or ".." in cand_rel.parts
            or raw_name.startswith(("/", "\\"))
        ):
            raise ValueError(
                f"Path traversal refused: file_name '{file_name}' escapes raw_data_dir."
            )
        raw_root = Path(self.dirs.raw_data_dir).resolve()
        resolved = (raw_root / cand_rel).resolve()
        if not resolved.is_relative_to(raw_root) or resolved == raw_root:
            raise ValueError(
                f"Path traversal refused: file_name '{file_name}' escapes raw_data_dir."
            )
        return resolved

    def _validate_selector_file_name(self, file_name: str) -> str:
        cleaned = str(file_name or "").strip()
        if cleaned == "cultural_signals.json":
            return cleaned
        self._resolve_contained_raw_path(cleaned)
        return cleaned

    def _load_manifest_payload(self) -> Dict[str, Any]:
        if self.manifest_file.exists():
            try:
                loaded = json.loads(self.manifest_file.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and isinstance(loaded.get("sources"), list):
                    loaded["schema_version"] = SCHEMA_VERSION
                    loaded.setdefault("target_name", self.target_name)
                    return loaded
            except Exception as exc:
                logger.warning(f"Could not read source_manifest.json, re-initializing: {exc}")
        return {
            "schema_version": SCHEMA_VERSION,
            "target_name": self.target_name,
            "updated_at": _utc_now_iso(),
            "sources": [],
        }

    def _save_manifest_payload(self, payload: Dict[str, Any]) -> None:
        payload["schema_version"] = SCHEMA_VERSION
        payload["target_name"] = self.target_name
        payload["updated_at"] = _utc_now_iso()
        _atomic_write_json(self.manifest_file, payload)

    @classmethod
    def _playlist_source_id(cls, pl: Dict[str, Any]) -> str:
        explicit = str(pl.get("source_id") or "").strip()
        if explicit:
            return explicit
        src = str(pl.get("source") or "").strip()
        title = str(pl.get("title") or "").strip()
        return cls.generate_source_id(
            file_name="" if _is_url_like(src) else src,
            source_url=src if _is_url_like(src) else "",
            artifact_kind="cultural_signal",
            extra_seed=title,
        )

    @classmethod
    def _visual_obs_source_id(cls, obs: Dict[str, Any]) -> str:
        explicit = str(obs.get("source_id") or "").strip()
        if explicit:
            return explicit
        fn = str(obs.get("file_name") or obs.get("source") or "").strip()
        url = str(obs.get("source_url") or "").strip()
        summary = str(obs.get("observable_summary") or "").strip()[:80]
        return cls.generate_source_id(
            file_name=fn,
            source_url=url,
            artifact_kind="cultural_signal",
            extra_seed=f"visual:{summary}",
        )

    # ------------------------------------------------------------------
    # 1. Manifest Tracking
    # ------------------------------------------------------------------

    def record_ingested_sources(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Upsert ingested raw_document or cultural_signal records as active entries in source_manifest.json."""
        if not records:
            return []

        payload = self._load_manifest_payload()
        sources: List[Dict[str, Any]] = list(payload.get("sources", []))
        now_iso = _utc_now_iso()
        upserted: List[Dict[str, Any]] = []

        for rec in records:
            if not isinstance(rec, dict):
                continue
            raw_kind = str(rec.get("artifact_kind") or "").strip()
            file_name = str(rec.get("file_name") or "").strip()
            source_url = str(rec.get("source_url") or "").strip()
            src_type = str(rec.get("source_type") or "").strip()

            if raw_kind in VALID_ARTIFACT_KINDS:
                artifact_kind = raw_kind
            elif file_name == "cultural_signals.json" or src_type.startswith(("spotify", "visual_showcase")):
                artifact_kind = "cultural_signal"
            else:
                artifact_kind = "raw_document"

            if artifact_kind == "raw_document" and file_name:
                self._resolve_contained_raw_path(file_name)

            source_id = str(rec.get("source_id") or "").strip() or self.generate_source_id(
                file_name=file_name,
                source_url=source_url,
                artifact_kind=artifact_kind,
                extra_seed=str(rec.get("title") or ""),
            )

            sha256_val = str(rec.get("sha256") or "").strip()
            if not sha256_val and artifact_kind == "raw_document" and file_name:
                raw_p = self._resolve_contained_raw_path(file_name)
                if raw_p.exists() and raw_p.is_file():
                    sha256_val = hashlib.sha256(raw_p.read_bytes()).hexdigest()

            entry: Dict[str, Any] = {
                "source_id": source_id,
                "account_id": str(rec.get("account_id") or "").strip() or None,
                "platform": str(rec.get("platform") or ("spotify" if artifact_kind == "cultural_signal" else "local")).strip().lower(),
                "source_type": src_type or ("spotify_playlist" if artifact_kind == "cultural_signal" else "document"),
                "artifact_kind": artifact_kind,
                "file_name": file_name,
                "source_url": source_url,
                "title": str(rec.get("title") or file_name or source_url or source_id).strip(),
                "sha256": sha256_val,
                "target_passages_count": int(rec.get("target_passages_count") or 0),
                "status": "active",
                "ingested_at": str(rec.get("ingested_at") or now_iso),
                "revoked_at": None,
            }

            replaced = False
            filtered: List[Dict[str, Any]] = []
            for existing in sources:
                same_id = existing.get("source_id") == source_id
                same_raw_file = (
                    artifact_kind == "raw_document"
                    and file_name
                    and existing.get("artifact_kind") == "raw_document"
                    and existing.get("file_name") == file_name
                )
                if same_id or same_raw_file:
                    if not replaced:
                        filtered.append(entry)
                        replaced = True
                else:
                    filtered.append(existing)
            if not replaced:
                filtered.append(entry)
            sources = filtered
            upserted.append(entry)

        payload["sources"] = sources
        self._save_manifest_payload(payload)
        return upserted

    def sync_manifest_with_disk(self) -> List[Dict[str, Any]]:
        """Discover untracked raw_data/*.md|*.txt and cultural_signals.json items and register them in source_manifest.json."""
        payload = self._load_manifest_payload()
        sources: List[Dict[str, Any]] = list(payload.get("sources", []))
        now_iso = _utc_now_iso()
        dirty = False

        by_id: Dict[str, int] = {
            str(s.get("source_id")): idx for idx, s in enumerate(sources) if s.get("source_id")
        }

        # 1. Scan raw_data/*.md and raw_data/*.txt
        raw_dir = Path(self.dirs.raw_data_dir)
        if raw_dir.exists():
            raw_files = sorted(
                list(raw_dir.glob("*.md")) + list(raw_dir.glob("*.txt")),
                key=lambda p: p.name,
            )
            for df in raw_files:
                try:
                    content = df.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    continue
                fm, _, _ = parse_yaml_frontmatter_and_body(content)
                fm_sid = fm.get("source_id", "").strip()
                fm_aid = fm.get("account_id", "").strip() or None
                fm_plat = fm.get("platform", "").strip().lower()
                fm_stype = fm.get("source_type", "").strip()
                fm_url = (fm.get("source_url") or fm.get("url") or "").strip()
                fm_title = fm.get("title", "").strip() or df.name

                if not fm_plat:
                    if df.name.startswith("youtube_"):
                        fm_plat = "youtube"
                    elif df.name.startswith(("blog_", "web_")):
                        fm_plat = "blog"
                    elif df.name.startswith("dialogue_"):
                        fm_plat = "dialogue"
                    elif df.name.startswith("social_"):
                        fm_plat = "social"
                    else:
                        fm_plat = "local"

                if not fm_stype:
                    fm_stype = "dialogue" if df.name.startswith("dialogue_") else "document"

                is_excl, _ = is_excluded_non_primary_corpus_file(df.name, fm)
                passages_cnt = (
                    0
                    if is_excl
                    else len(
                        extract_target_primary_passages(
                            content, target_name=self.target_name, source_id=df.name
                        )
                    )
                )
                sha_hex = hashlib.sha256(content.encode("utf-8")).hexdigest()

                existing_idx: Optional[int] = None
                if fm_sid and fm_sid in by_id:
                    existing_idx = by_id[fm_sid]
                else:
                    for idx, s in enumerate(sources):
                        if s.get("artifact_kind") == "raw_document" and s.get("file_name") == df.name:
                            existing_idx = idx
                            break

                sid = fm_sid or self.generate_source_id(
                    file_name=df.name, source_url=fm_url, artifact_kind="raw_document"
                )
                if existing_idx is not None:
                    cur = sources[existing_idx]
                    if cur.get("status") != "active":
                        cur["status"] = "active"
                        cur["revoked_at"] = None
                        cur["ingested_at"] = now_iso
                        dirty = True
                    if fm_aid and not cur.get("account_id"):
                        cur["account_id"] = fm_aid
                        dirty = True
                    if fm_url and not cur.get("source_url"):
                        cur["source_url"] = fm_url
                        dirty = True
                    if cur.get("sha256") != sha_hex or cur.get("target_passages_count") != passages_cnt:
                        cur["sha256"] = sha_hex
                        cur["target_passages_count"] = passages_cnt
                        dirty = True
                else:
                    new_entry = {
                        "source_id": sid,
                        "account_id": fm_aid,
                        "platform": fm_plat,
                        "source_type": fm_stype,
                        "artifact_kind": "raw_document",
                        "file_name": df.name,
                        "source_url": fm_url,
                        "title": fm_title,
                        "sha256": sha_hex,
                        "target_passages_count": passages_cnt,
                        "status": "active",
                        "ingested_at": now_iso,
                        "revoked_at": None,
                    }
                    by_id[sid] = len(sources)
                    sources.append(new_entry)
                    dirty = True

        # 2. Scan vault/cultural_signals.json (playlists & visual_showcase_observations)
        signals = load_cultural_signals(self.dirs.vault_dir)
        for pl in signals.get("playlists", []):
            if not isinstance(pl, dict):
                continue
            sid = self._playlist_source_id(pl)
            pl_src = str(pl.get("source") or "").strip()
            pl_url = pl_src if _is_url_like(pl_src) else str(pl.get("source_url") or "").strip()
            pl_fname = "cultural_signals.json" if _is_url_like(pl_src) or not pl_src else pl_src
            pl_aid = str(pl.get("account_id") or "").strip() or None
            pl_stype = str(pl.get("source_type") or "spotify_playlist").strip()
            pl_title = str(pl.get("title") or pl_src or "Spotify Playlist").strip()
            pl_sha = hashlib.sha256(
                json.dumps(pl.get("tracks", []), sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()

            existing_idx = by_id.get(sid)
            if existing_idx is None:
                for idx, s in enumerate(sources):
                    if s.get("artifact_kind") != "cultural_signal":
                        continue
                    if (pl_url and _urls_match(s.get("source_url"), pl_url)) or (
                        pl_fname != "cultural_signals.json" and s.get("file_name") == pl_fname
                    ):
                        existing_idx = idx
                        break

            if existing_idx is not None:
                cur = sources[existing_idx]
                if cur.get("status") != "active":
                    cur["status"] = "active"
                    cur["revoked_at"] = None
                    cur["ingested_at"] = str(pl.get("ingested_at") or now_iso)
                    dirty = True
                if pl_aid and not cur.get("account_id"):
                    cur["account_id"] = pl_aid
                    dirty = True
            else:
                new_entry = {
                    "source_id": sid,
                    "account_id": pl_aid,
                    "platform": str(pl.get("platform") or "spotify").strip().lower(),
                    "source_type": pl_stype,
                    "artifact_kind": "cultural_signal",
                    "file_name": pl_fname,
                    "source_url": pl_url,
                    "title": pl_title,
                    "sha256": pl_sha,
                    "target_passages_count": 0,
                    "status": "active",
                    "ingested_at": str(pl.get("ingested_at") or now_iso),
                    "revoked_at": None,
                }
                by_id[sid] = len(sources)
                sources.append(new_entry)
                dirty = True

        for obs in signals.get("visual_showcase_observations", []):
            if not isinstance(obs, dict):
                continue
            sid = self._visual_obs_source_id(obs)
            obs_fn = str(obs.get("file_name") or obs.get("source") or "cultural_signals.json").strip()
            obs_url = str(obs.get("source_url") or "").strip()
            obs_aid = str(obs.get("account_id") or "").strip() or None
            obs_plat = str(obs.get("platform") or "social").strip().lower()
            obs_title = str(obs.get("observable_summary") or obs_fn or "Visual Showcase")[:120].strip()
            obs_sha = hashlib.sha256(
                json.dumps(obs.get("observed_themes", []), sort_keys=True, ensure_ascii=False).encode("utf-8")
            ).hexdigest()

            existing_idx = by_id.get(sid)
            if existing_idx is None:
                for idx, s in enumerate(sources):
                    if (
                        s.get("artifact_kind") == "cultural_signal"
                        and s.get("source_type") == "visual_showcase_observation"
                        and obs_fn != "cultural_signals.json"
                        and s.get("file_name") == obs_fn
                    ):
                        existing_idx = idx
                        break

            if existing_idx is not None:
                cur = sources[existing_idx]
                if cur.get("status") != "active":
                    cur["status"] = "active"
                    cur["revoked_at"] = None
                    dirty = True
            else:
                new_entry = {
                    "source_id": sid,
                    "account_id": obs_aid,
                    "platform": obs_plat,
                    "source_type": "visual_showcase_observation",
                    "artifact_kind": "cultural_signal",
                    "file_name": obs_fn,
                    "source_url": obs_url,
                    "title": obs_title,
                    "sha256": obs_sha,
                    "target_passages_count": 0,
                    "status": "active",
                    "ingested_at": str(obs.get("analyzed_at") or now_iso),
                    "revoked_at": None,
                }
                by_id[sid] = len(sources)
                sources.append(new_entry)
                dirty = True

        payload["sources"] = sources
        if dirty or self.manifest_file.exists():
            self._save_manifest_payload(payload)
        return sources

    def _raw_files_imported_as(self, file_name: str) -> List[str]:
        """raw_data/ files whose source file had this name; several folders can hold a file with the same name."""
        found = []
        for path in sorted(Path(self.dirs.raw_data_dir).glob("*.md")):
            meta, _, _ = parse_yaml_frontmatter_and_body(path.read_text(encoding="utf-8", errors="replace"))
            if meta.get("file_name") == file_name:
                found.append(path.name)
        return found

    def list_sources(self, include_revoked: bool = False) -> List[Dict[str, Any]]:
        """Sync manifest with disk and return active (or all) manifest entries."""
        entries = self.sync_manifest_with_disk()
        if include_revoked:
            return list(entries)
        return [e for e in entries if e.get("status") == "active"]

    # ------------------------------------------------------------------
    # 2. Rollback & Rebuild Propagation
    # ------------------------------------------------------------------

    def revoke_and_rebuild(
        self,
        *,
        source_id: Optional[str] = None,
        account_id: Optional[str] = None,
        file_name: Optional[str] = None,
        source_url: Optional[str] = None,
        rebuild: bool = True,
        run_academic_queries: bool = False,
    ) -> Dict[str, Any]:
        """Revoke matching sources across raw_data and cultural_signals, clean state, and recompile the profile."""
        sel_sid = (source_id or "").strip() or None
        sel_aid = (account_id or "").strip() or None
        sel_fname = (file_name or "").strip() or None
        sel_url = (source_url or "").strip() or None

        if not any((sel_sid, sel_aid, sel_fname, sel_url)):
            raise ValueError(
                "At least one revocation selector (source_id, account_id, file_name, or source_url) must be provided."
            )

        if sel_fname is not None:
            sel_fname = self._validate_selector_file_name(sel_fname)

        self.sync_manifest_with_disk()
        payload = self._load_manifest_payload()
        manifest_entries: List[Dict[str, Any]] = list(payload.get("sources", []))

        def _entry_matches(entry: Dict[str, Any]) -> bool:
            if entry.get("status") != "active":
                return False
            if sel_sid and entry.get("source_id") == sel_sid:
                return True
            if sel_aid and entry.get("account_id") == sel_aid:
                return True
            if sel_fname and entry.get("file_name") == sel_fname:
                return True
            if sel_url and _urls_match(entry.get("source_url"), sel_url):
                return True
            return False

        matched_entries = [e for e in manifest_entries if _entry_matches(e)]
        matched_sids: Set[str] = {str(e["source_id"]) for e in matched_entries if e.get("source_id")}
        if sel_sid:
            matched_sids.add(sel_sid)

        matched_cultural_urls: Set[str] = {
            _normalize_url_for_match(e.get("source_url", ""))
            for e in matched_entries
            if e.get("artifact_kind") == "cultural_signal" and e.get("source_url")
        }
        matched_cultural_files: Set[str] = {
            str(e.get("file_name"))
            for e in matched_entries
            if e.get("artifact_kind") == "cultural_signal"
            and e.get("file_name")
            and e.get("file_name") != "cultural_signals.json"
        }

        # Discover matching raw_data files (validate path containment before any deletion)
        raw_paths_to_delete: List[Path] = []
        seen_raw_paths: Set[Path] = set()
        revoked_urls: Set[str] = set()
        deleted_contents_for_hash: List[str] = []
        if sel_url:
            revoked_urls.add(sel_url)

        for e in matched_entries:
            if e.get("source_url"):
                revoked_urls.add(str(e["source_url"]))
            if e.get("artifact_kind") == "raw_document" and e.get("file_name"):
                safe_p = self._resolve_contained_raw_path(str(e["file_name"]))
                if safe_p.exists() and safe_p.is_file() and safe_p not in seen_raw_paths:
                    seen_raw_paths.add(safe_p)
                    raw_paths_to_delete.append(safe_p)

        if sel_fname and sel_fname != "cultural_signals.json":
            direct_p = self._resolve_contained_raw_path(sel_fname)
            if direct_p.exists() and direct_p.is_file() and direct_p not in seen_raw_paths:
                seen_raw_paths.add(direct_p)
                raw_paths_to_delete.append(direct_p)

        raw_dir = Path(self.dirs.raw_data_dir)
        if raw_dir.exists():
            if sel_fname and not raw_paths_to_delete:
                same_name = self._raw_files_imported_as(sel_fname)
                if len(same_name) > 1:
                    raise ValueError(
                        f"{len(same_name)} sources were imported from a file named '{sel_fname}': {', '.join(same_name)}. "
                        "Give one of these names, or its source id from `who-twin sources`."
                    )
            for df in sorted(list(raw_dir.glob("*.md")) + list(raw_dir.glob("*.txt")), key=lambda p: p.name):
                safe_df = self._resolve_contained_raw_path(df.name)
                try:
                    txt = safe_df.read_text(encoding="utf-8", errors="replace")
                except Exception:
                    txt = ""
                fm, _, _ = parse_yaml_frontmatter_and_body(txt)
                fm_sid = fm.get("source_id", "").strip()
                fm_aid = fm.get("account_id", "").strip()
                fm_fn = fm.get("file_name", "").strip()
                fm_url = (fm.get("source_url") or fm.get("url") or "").strip()

                hit = (
                    (sel_sid and fm_sid == sel_sid)
                    or (fm_sid and fm_sid in matched_sids)
                    or (sel_aid and fm_aid == sel_aid)
                    or (sel_fname and (df.name == sel_fname or fm_fn == sel_fname))
                    or (sel_url and _urls_match(fm_url, sel_url))
                )
                if hit:
                    if fm_sid:
                        matched_sids.add(fm_sid)
                    if fm_url:
                        revoked_urls.add(fm_url)
                    if safe_df not in seen_raw_paths:
                        seen_raw_paths.add(safe_df)
                        raw_paths_to_delete.append(safe_df)

        # Discover matching cultural_signals.json entries
        cultural_file = Path(self.dirs.vault_dir) / "cultural_signals.json"
        cultural_payload = load_cultural_signals(self.dirs.vault_dir) if cultural_file.exists() else {}
        old_playlists = list(cultural_payload.get("playlists", []))
        old_visual_obs = list(cultural_payload.get("visual_showcase_observations", []))
        kept_playlists: List[Dict[str, Any]] = []
        kept_visual_obs: List[Dict[str, Any]] = []
        removed_cultural_entries = 0

        for pl in old_playlists:
            if not isinstance(pl, dict):
                continue
            pl_sid = self._playlist_source_id(pl)
            pl_aid = str(pl.get("account_id") or "").strip()
            pl_src = str(pl.get("source") or "").strip()
            pl_url = str(pl.get("source_url") or (pl_src if _is_url_like(pl_src) else "")).strip()
            pl_fn = str(pl.get("file_name") or ("" if _is_url_like(pl_src) else pl_src)).strip()

            pl_hit = (
                pl_sid in matched_sids
                or (sel_aid and pl_aid == sel_aid)
                or (sel_url and (_urls_match(pl_src, sel_url) or _urls_match(pl_url, sel_url)))
                or (
                    sel_fname
                    and (
                        sel_fname == "cultural_signals.json"
                        or pl_src == sel_fname
                        or pl_fn == sel_fname
                        or (pl_fn and Path(pl_fn).name == sel_fname)
                    )
                )
                or (_normalize_url_for_match(pl_url) in matched_cultural_urls and bool(pl_url))
                or (pl_fn in matched_cultural_files and bool(pl_fn))
            )
            if pl_hit:
                removed_cultural_entries += 1
                matched_sids.add(pl_sid)
                if pl_url:
                    revoked_urls.add(pl_url)
            else:
                kept_playlists.append(pl)

        for obs in old_visual_obs:
            if not isinstance(obs, dict):
                continue
            obs_sid = self._visual_obs_source_id(obs)
            obs_aid = str(obs.get("account_id") or "").strip()
            obs_fn = str(obs.get("file_name") or obs.get("source") or "").strip()
            obs_url = str(obs.get("source_url") or "").strip()

            obs_hit = (
                obs_sid in matched_sids
                or (sel_aid and obs_aid == sel_aid)
                or (sel_url and _urls_match(obs_url, sel_url))
                or (
                    sel_fname
                    and (
                        sel_fname == "cultural_signals.json"
                        or obs_fn == sel_fname
                        or (obs_fn and Path(obs_fn).name == sel_fname)
                    )
                )
                or (_normalize_url_for_match(obs_url) in matched_cultural_urls and bool(obs_url))
                or (obs_fn in matched_cultural_files and bool(obs_fn))
            )
            if obs_hit:
                removed_cultural_entries += 1
                matched_sids.add(obs_sid)
                if obs_url:
                    revoked_urls.add(obs_url)
            else:
                kept_visual_obs.append(obs)

        if not matched_entries and not raw_paths_to_delete and removed_cultural_entries == 0:
            raise ValueError("No active source matched the specified revocation selector.")

        # Step A — Delete Raw Corpus Artifacts (+ companion dialogue_pairs_<stem>.json)
        deleted_raw_files: List[str] = []
        deleted_raw_names_set: Set[str] = set()
        for rp in raw_paths_to_delete:
            if rp.exists() and rp.is_file():
                try:
                    deleted_contents_for_hash.append(rp.read_text(encoding="utf-8", errors="replace"))
                except Exception:
                    pass
                rp.unlink()
                deleted_raw_files.append(rp.name)
                deleted_raw_names_set.add(rp.name)

            if rp.name.startswith("dialogue_") and rp.suffix.lower() == ".md":
                stem = rp.stem[len("dialogue_") :]
                companion_name = f"dialogue_pairs_{stem}.json"
                companion_path = self._resolve_contained_raw_path(companion_name)
                if companion_path.exists() and companion_path.is_file():
                    companion_path.unlink()
                    if companion_name not in deleted_raw_names_set:
                        deleted_raw_files.append(companion_name)
                        deleted_raw_names_set.add(companion_name)

        # Step B — Purge Cultural Signals (recompute aggregates or delete cultural_signals.json if empty)
        if removed_cultural_entries > 0 and cultural_file.exists():
            if kept_playlists or kept_visual_obs:
                cultural_payload["playlists"] = kept_playlists
                cultural_payload["visual_showcase_observations"] = kept_visual_obs
                SocialContextIngestor(self.target_name, self.dirs)._recompute_aggregates_and_save(
                    cultural_payload
                )
            else:
                cultural_file.unlink(missing_ok=True)

        now_iso = _utc_now_iso()

        # Step C — Clean Monitor History & Linked Account State
        self._clean_monitor_history(revoked_urls, deleted_contents_for_hash)
        if sel_aid:
            self._mark_linked_account_revoked(sel_aid, now_iso)

        # Step D — Mark Manifest Revoked
        revoked_source_ids: List[str] = []
        for entry in manifest_entries:
            if entry.get("status") != "active":
                continue
            e_sid = str(entry.get("source_id") or "")
            e_raw_deleted = (
                entry.get("artifact_kind") == "raw_document"
                and entry.get("file_name") in deleted_raw_names_set
            )
            if e_sid in matched_sids or e_raw_deleted or _entry_matches(entry):
                entry["status"] = "revoked"
                entry["revoked_at"] = now_iso
                if e_sid and e_sid not in revoked_source_ids:
                    revoked_source_ids.append(e_sid)
        payload["sources"] = manifest_entries
        self._save_manifest_payload(payload)

        # Step E — Full Vault & Vector Recompilation
        if rebuild:
            rebuild_res = self.rebuild_profile_from_active_corpus(
                run_academic_queries=run_academic_queries
            )
            remaining_docs = int(rebuild_res["remaining_primary_documents"])
            status = (
                "REVOKED_AND_REBUILT" if remaining_docs > 0 else "REVOKED_AND_PURGED_EMPTY"
            )
            return {
                "status": status,
                "revoked_source_ids": revoked_source_ids,
                "deleted_raw_files": deleted_raw_files,
                "removed_cultural_entries": removed_cultural_entries,
                "remaining_primary_documents": remaining_docs,
                "recompiled": bool(rebuild_res["recompiled"]),
                "evaluation_verdict": rebuild_res["evaluation_verdict"],
            }

        learn_docs, _, _, _ = self._collect_active_primary_corpus()
        return {
            "status": "REVOKED_NO_REBUILD",
            "revoked_source_ids": revoked_source_ids,
            "deleted_raw_files": deleted_raw_files,
            "removed_cultural_entries": removed_cultural_entries,
            "remaining_primary_documents": len(learn_docs),
            "recompiled": False,
            "evaluation_verdict": None,
        }

    def _clean_monitor_history(self, revoked_urls: Set[str], deleted_texts: List[str]) -> None:
        history_file = Path(self.dirs.raw_data_dir) / "monitored_feed_history.json"
        if history_file.exists() and (revoked_urls or deleted_texts):
            try:
                history = json.loads(history_file.read_text(encoding="utf-8"))
                if isinstance(history, dict):
                    hashes_to_purge: Set[str] = set()
                    norm_urls = {_normalize_url_for_match(u) for u in revoked_urls if u}
                    for candidate in list(revoked_urls) + list(norm_urls) + deleted_texts:
                        if not candidate:
                            continue
                        b = candidate.encode("utf-8")
                        hashes_to_purge.add(hashlib.sha256(b).hexdigest())
                        hashes_to_purge.add(hashlib.md5(b).hexdigest())
                        clean_b = FeatureExtractor._extract_target_body(candidate).encode("utf-8")
                        if clean_b:
                            hashes_to_purge.add(hashlib.sha256(clean_b).hexdigest())

                    if isinstance(history.get("processed_hashes"), list):
                        history["processed_hashes"] = [
                            h for h in history["processed_hashes"] if h not in hashes_to_purge
                        ]
                        history["total_scanned"] = len(history["processed_hashes"])
                    if isinstance(history.get("processed_urls"), list):
                        history["processed_urls"] = [
                            u
                            for u in history["processed_urls"]
                            if _normalize_url_for_match(str(u)) not in norm_urls
                        ]
                    _atomic_write_json(history_file, history)
            except Exception as exc:
                logger.debug(f"Could not clean monitored_feed_history.json: {exc}")

        alerts_file = Path(self.dirs.vault_dir) / "monitoring_alerts.json"
        if alerts_file.exists() and revoked_urls:
            try:
                alerts = json.loads(alerts_file.read_text(encoding="utf-8"))
                if isinstance(alerts, list):
                    norm_urls = {_normalize_url_for_match(u) for u in revoked_urls if u}
                    kept_alerts = [
                        a
                        for a in alerts
                        if not isinstance(a, dict)
                        or _normalize_url_for_match(str(a.get("item_url") or "")) not in norm_urls
                    ]
                    if len(kept_alerts) != len(alerts):
                        _atomic_write_json(alerts_file, kept_alerts)
            except Exception as exc:
                logger.debug(f"Could not clean monitoring_alerts.json: {exc}")

    def _mark_linked_account_revoked(self, account_id: str, revoked_at: str) -> None:
        linked_file = Path(self.dirs.vault_dir) / "linked_accounts.json"
        if not linked_file.exists():
            return
        try:
            data = json.loads(linked_file.read_text(encoding="utf-8"))
            changed = False
            if isinstance(data, dict) and isinstance(data.get("accounts"), list):
                for acc in data["accounts"]:
                    if isinstance(acc, dict) and acc.get("account_id") == account_id:
                        acc["status"] = "revoked"
                        acc["revoked_at"] = revoked_at
                        acc.setdefault("revocation_reason", "source_lifecycle_revoked")
                        changed = True
                if changed:
                    data["updated_at"] = revoked_at
                    _atomic_write_json(linked_file, data)
            elif isinstance(data, dict) and isinstance(data.get("accounts"), dict):
                acc = data["accounts"].get(account_id)
                if isinstance(acc, dict):
                    acc["status"] = "revoked"
                    acc["revoked_at"] = revoked_at
                    data["updated_at"] = revoked_at
                    _atomic_write_json(linked_file, data)
        except Exception as exc:
            logger.debug(f"Could not update linked_accounts.json for '{account_id}': {exc}")

    # ------------------------------------------------------------------
    # Active Corpus Collection & Full Layer Recompilation
    # ------------------------------------------------------------------

    def _collect_active_primary_corpus(
        self,
    ) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]], List[str]]:
        raw_dir = Path(self.dirs.raw_data_dir)
        if not raw_dir.exists():
            return [], [], [], []

        doc_files = sorted(
            list(raw_dir.glob("*.md")) + list(raw_dir.glob("*.txt")),
            key=lambda p: p.name,
        )

        learn_docs: List[Dict[str, Any]] = []
        texts: List[str] = []
        vault_docs: List[Dict[str, Any]] = []
        quotes_by_doc: List[List[str]] = []

        for df in doc_files:
            try:
                content = df.read_text(encoding="utf-8", errors="replace")
            except Exception:
                continue
            fm, _, _ = parse_yaml_frontmatter_and_body(content)
            is_excl, _ = is_excluded_non_primary_corpus_file(df.name, fm)
            if is_excl:
                continue

            meta = _parse_doc_metadata(df, fm)
            target_passages = extract_target_primary_passages(
                content, target_name=self.target_name, source_id=df.name
            )
            clean_body = "\n".join(p["text"] for p in target_passages if p.get("text")).strip()
            clean_target_text = FeatureExtractor._extract_target_body(
                content, source_id=df.name
            ).strip()

            if not target_passages or not clean_body:
                continue

            eff_text = clean_target_text or clean_body
            learn_docs.append(
                {
                    "content": eff_text,
                    "raw_content": content,
                    "target_content": eff_text,
                    "file_name": df.name,
                    "source_id": df.name,
                    "visibility": meta["visibility"],
                    "source_type": meta["source_type"],
                }
            )
            texts.append(eff_text)
            vault_docs.append(
                {
                    "content": clean_body,
                    "file_name": df.name,
                    "source_id": df.name,
                    "visibility": meta["visibility"],
                    "source_type": meta["source_type"],
                    "speaker": "TARGET_PRIMARY",
                    "passages": target_passages,
                }
            )

            doc_quotes: List[str] = []
            seen_q: Set[str] = set()
            for p in target_passages:
                line = str(p.get("text") or "").strip()
                if len(line) > 35 and not is_boilerplate_or_junk(line) and line not in seen_q:
                    seen_q.add(line)
                    doc_quotes.append(line)
            if doc_quotes:
                if len(doc_quotes) > 5:
                    step_q = len(doc_quotes) / 5.0
                    doc_quotes = [doc_quotes[int(k * step_q)] for k in range(5)]
                quotes_by_doc.append(doc_quotes)

        # Include verified target responses from active dialogue_pairs_*.json if companion dialogue_<stem>.md exists
        for pairs_file in sorted(raw_dir.glob("dialogue_pairs_*.json"), key=lambda p: p.name):
            stem = pairs_file.stem[len("dialogue_pairs_") :]
            if not (raw_dir / f"dialogue_{stem}.md").exists():
                continue
            try:
                pairs_data = json.loads(pairs_file.read_text(encoding="utf-8"))
                if isinstance(pairs_data, list):
                    dlg_quotes: List[str] = []
                    for item in pairs_data:
                        if not isinstance(item, dict):
                            continue
                        resp = str(item.get("target_response") or "").strip()
                        if len(resp) > 35 and not is_boilerplate_or_junk(resp) and resp not in dlg_quotes:
                            dlg_quotes.append(resp)
                    if dlg_quotes:
                        quotes_by_doc.append(dlg_quotes[:5])
            except Exception:
                pass

        # Stratified round-robin quote selection across remaining active documents
        sample_quotes: List[str] = []
        q_round = 0
        while len(sample_quotes) < 15 and quotes_by_doc:
            added = False
            for dq in quotes_by_doc:
                if q_round < len(dq):
                    cand = dq[q_round]
                    if cand not in sample_quotes:
                        sample_quotes.append(cand)
                        added = True
                        if len(sample_quotes) >= 15:
                            break
            if not added:
                break
            q_round += 1

        return learn_docs, texts, vault_docs, sample_quotes

    def rebuild_profile_from_active_corpus(
        self,
        *,
        run_academic_queries: bool = False,
    ) -> Dict[str, Any]:
        """Recompile all learned_skills, graph, vector, mindset, and evaluation artifacts from remaining active docs."""
        learn_docs, texts, vault_docs, sample_quotes = self._collect_active_primary_corpus()
        skills_dir = Path(self.dirs.learned_skills_dir)
        vault_dir = Path(self.dirs.vault_dir)
        chroma_dir = Path(self.dirs.chroma_dir)

        if not learn_docs:
            self._purge_derived_profile_artifacts(skills_dir, vault_dir, chroma_dir)
            return {
                "status": "PURGED_EMPTY",
                "remaining_primary_documents": 0,
                "recompiled": False,
                "vector_chunks_indexed": 0,
                "graph_nodes": 0,
                "graph_relationships": 0,
                "evaluation_verdict": "EMPTY_CORPUS",
                "overall_evaluation_score": None,
            }

        skills_dir.mkdir(parents=True, exist_ok=True)
        vault_dir.mkdir(parents=True, exist_ok=True)
        chroma_dir.mkdir(parents=True, exist_ok=True)

        # 1. Feature Extraction
        features = FeatureExtractor(output_dir=skills_dir).extract_features(
            texts, documents=learn_docs
        )

        # 2. Topic Modeling & Evolution
        topic_res = TopicMapper(output_dir=skills_dir).extract_topics(learn_docs, nr_topics=5)
        topics = topic_res.get("topics", [])

        # 3. Academic Literature & Behavioral Boundaries
        lit_file = skills_dir / "retrieved_academic_literature.json"
        lit: List[Dict[str, Any]] = []
        if run_academic_queries:
            lit = AcademicResearcher(output_dir=skills_dir).research_markers(
                features, topics, max_papers_per_query=2
            )
        else:
            if lit_file.exists():
                try:
                    loaded_lit = json.loads(lit_file.read_text(encoding="utf-8"))
                    if isinstance(loaded_lit, list):
                        lit = loaded_lit
                    elif isinstance(loaded_lit, dict) and isinstance(loaded_lit.get("papers"), list):
                        lit = loaded_lit["papers"]
                except Exception:
                    lit = []
            boundaries_file = skills_dir / "behavioral_boundaries.json"
            if boundaries_file.exists():
                try:
                    existing_b = json.loads(boundaries_file.read_text(encoding="utf-8"))
                    b_map = existing_b.get("boundaries", {}) if isinstance(existing_b, dict) else {}
                    bs = BoundarySynthesizer(profiles_dir=Path(self.dirs.base_dir).parent)
                    new_rules = bs.generate_behavioral_rules(features=features, boundaries_map=b_map)
                    bs.save_target_boundaries_and_rules(skills_dir, b_map, new_rules)
                except Exception:
                    pass

        # 4. Skill Synthesis & 5. Prompt Optimization
        skill = SkillSynthesizer(output_dir=skills_dir).synthesize_mapping_skill(
            self.target_name, features, topics, lit
        )
        PromptOptimizer(output_dir=skills_dir).optimize_prompts(self.target_name, skill)

        # 6. Clear & Rebuild Knowledge Graph + GDS Analytics
        (vault_dir / "knowledge_graph.json").unlink(missing_ok=True)
        gs = GraphStore(self.target_name, vault_dir=vault_dir)
        try:
            if hasattr(gs, "clear_target_graph"):
                gs.clear_target_graph()
            else:
                gs.nx_graph.clear()
            graph_elements = GraphBuilder(self.target_name).extract_from_corpus(vault_docs)
            gs.store_graph(
                graph_elements.get("entities", []),
                graph_elements.get("relationships", []),
                replace=True,
            )
            ga = GraphAnalytics(gs, vault_dir=vault_dir)
            graph_metrics = (
                ga.compute_and_save_metrics()
                if hasattr(ga, "compute_and_save_metrics")
                else ga.run_analytics()
            )
        finally:
            gs.close()

        # 7. Atomic Vector Index Replacement
        vector_docs = [d for d in vault_docs if str(d.get("content") or "").strip()]
        ve = VectorEmbedder(self.target_name, chroma_dir=chroma_dir, strict_backend=False)
        total_chunks = ve.add_documents(vector_docs, replace=True) if vector_docs else 0
        if not vector_docs or total_chunks == 0:
            if vector_docs:
                ve.add_documents([], replace=True)
            for fname in _STALE_CHROMA_FILES:
                (chroma_dir / fname).unlink(missing_ok=True)

        # 8. Rebuild Mindset Profile & character.json (never preserving revoked postExamples)
        MindsetProfiler(self.target_name, vault_dir=vault_dir).build_profile(
            mapping_skill=skill,
            graph_metrics=graph_metrics,
            sample_quotes=sample_quotes,
            features=features,
            preserve_existing_quotes=False,
        )

        # 9. Re-evaluate Profile Consistency & Citation Veracity
        ev = ProfileEvaluator(self.target_name, self.dirs).evaluate_profile()

        return {
            "status": "REBUILT",
            "remaining_primary_documents": len(learn_docs),
            "recompiled": True,
            "vector_chunks_indexed": int(total_chunks),
            "graph_nodes": int(graph_metrics.get("total_nodes", 0)),
            "graph_relationships": int(graph_metrics.get("total_relationships", 0)),
            "evaluation_verdict": ev.get("evaluation_verdict"),
            "overall_evaluation_score": ev.get("overall_evaluation_score"),
        }

    def _purge_derived_profile_artifacts(
        self,
        skills_dir: Path,
        vault_dir: Path,
        chroma_dir: Path,
    ) -> None:
        """Wipe all derived graph, vector, learned_skills, and persona files while preserving audit trails."""
        if vault_dir.exists():
            gs = GraphStore(self.target_name, vault_dir=vault_dir)
            try:
                if hasattr(gs, "clear_target_graph"):
                    gs.clear_target_graph()
                else:
                    gs.store_graph([], [], replace=True)
            finally:
                gs.close()

        if chroma_dir.exists():
            try:
                ve = VectorEmbedder(self.target_name, chroma_dir=chroma_dir, strict_backend=False)
                if ve.collection is not None:
                    ve.add_documents([], replace=True)
            except Exception:
                pass
            for fname in _STALE_CHROMA_FILES:
                (chroma_dir / fname).unlink(missing_ok=True)

        if skills_dir.exists():
            for fname in _STALE_LEARNED_SKILL_FILES:
                (skills_dir / fname).unlink(missing_ok=True)

        if vault_dir.exists():
            for fname in _STALE_VAULT_FILES:
                (vault_dir / fname).unlink(missing_ok=True)
