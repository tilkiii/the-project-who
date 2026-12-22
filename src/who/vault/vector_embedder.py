"""
Semantic vector memory and embedding store.
Embeds text chunks into ChromaDB with metadata filtering and local persistence fallback.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from who.config import _is_tracked_demo_profile, get_embedding, settings
from who.providers.offline_provider import hash_embedding
from who.utils.logger import get_logger
from who.utils.provenance import extract_target_primary_passages
from who.utils.text_cleaner import sanitize_slug
from who.vault.passage_search import build_passages

logger = get_logger("who.vault.vector")

# Every indexed passage is one call to the embedding provider, and free plans allow few of them per minute.
# The word search always reads the whole text, so a limit here costs only a part of the search by meaning.
_MAX_CHUNKS_PER_DOC = 150


def _max_passages_per_document() -> int:
    """The limit, or WHO_MAX_INDEXED_PASSAGES when it is a positive number."""
    raw = os.getenv("WHO_MAX_INDEXED_PASSAGES", "").strip()
    return int(raw) if raw.isdigit() and int(raw) > 0 else _MAX_CHUNKS_PER_DOC


def _is_valid_chunk_record(rec: Any) -> bool:
    if not isinstance(rec, dict):
        return False
    txt = rec.get("text")
    emb = rec.get("embedding")
    if not isinstance(txt, str) or not txt.strip():
        return False
    if not isinstance(emb, list) or not emb:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)) for v in emb)


HASH_MODEL = "offline/lexical-feature-hash"


class EmbeddingUnavailableError(RuntimeError):
    """The active provider could not embed the corpus, so the existing index was left as it was."""


def active_embedding_model() -> str:
    """Embedding model that the active provider is configured to use (no network call)."""
    provider_id = settings.active_provider
    if provider_id == "offline":
        return HASH_MODEL
    model = os.getenv(f"{provider_id.upper()}_EMBEDDING_MODEL", "").strip() or settings.default_embedding_model
    return model.removeprefix(f"{provider_id}/") or HASH_MODEL


def embeddings_leave_this_computer() -> bool:
    """True when embedding a text sends it to a cloud provider."""
    from who.providers.manager import provider_manager

    model = active_embedding_model()
    is_local = bool(getattr(provider_manager.detect_active_provider(), "is_local", False))
    return model != HASH_MODEL and not model.startswith("local/") and not is_local


def index_state(chroma_dir: Path) -> Dict[str, str]:
    """
    Compare a profile's vector index with the active provider, from files only (no embedding call).

    `status` is OK, MISSING_INDEX, EMPTY_INDEX or INDEX_INCOMPATIBLE (then searches use words only).
    """
    active = active_embedding_model()
    meta: Dict[str, Any] = {}
    try:
        loaded = json.loads((chroma_dir / "vector_index_meta.json").read_text(encoding="utf-8"))
        meta = loaded if isinstance(loaded, dict) else {}
    except (OSError, ValueError):
        pass
    built_with = str(meta.get("embedding_model") or "")
    if not meta and not (chroma_dir / "local_vector_index.json").exists():
        status = "MISSING_INDEX"
    elif meta and not meta.get("chunk_count"):
        status = "EMPTY_INDEX"
    elif built_with and built_with != active:
        status = "INDEX_INCOMPATIBLE"
    else:
        status = "OK"
    return {"status": status, "index_model": built_with, "active_model": active, "index_provider": str(meta.get("provider_id") or "")}


def incompatible_index_message(target_name: str, chroma_dir: Optional[Path], index_model: str, active_model: str) -> str:
    """Say in plain words what is wrong with the index, what it changes and how to fix it."""

    def label(model: str) -> str:
        return "the offline word-based method" if model == HASH_MODEL else f"'{model or 'an unknown model'}'"

    text = (
        f"Semantic search is off for '{target_name}': its search index was built with {label(index_model)}, but the "
        f"active provider uses {label(active_model)}. Simple word search is used instead and can miss passages that "
        f'say the same thing in other words. To fix it, run: who-twin reindex --target "{target_name}"'
    )
    if embeddings_leave_this_computer():
        text += f" (this sends the profile's own passages to {settings.active_provider_name})"
    if index_model and index_model != HASH_MODEL:
        text += ", or switch back to the provider that built the index"
    text += "."
    base = chroma_dir.parent.parent if chroma_dir else None
    if base is not None and _is_tracked_demo_profile(base.name, base / "raw_data"):
        text += " The bundled demo profile is write-protected: set WHO_ALLOW_DEMO_WRITE=1 first."
    return text


class VectorEmbedder:
    """Manages ChromaDB vector collections and semantic similarity search."""

    _incompatible_warned: set = set()

    def __init__(self, target_name: str, chroma_dir: Optional[Path] = None, strict_backend: bool = False):
        self.target_name = target_name
        self.chroma_dir = chroma_dir
        self.strict_backend = strict_backend
        self.collection = None
        self._client: Any = None
        self.local_chunks: List[Dict[str, Any]] = []
        self.last_query_embedding_failed = False
        self.index_meta: Dict[str, Any] = {}
        self.last_backend_write_ok: Optional[bool] = None
        self.last_search_status: str = "IDLE"
        self.passages_total = 0  # passages that the last add_documents call found, indexed or not

        self._init_chroma()
        self._load_index_meta()

    def _init_chroma(self) -> None:
        """Initialize ChromaDB client or local vector store fallback without eagerly creating empty directories."""
        if self.chroma_dir and self.chroma_dir.exists():
            try:
                import chromadb
                client = chromadb.PersistentClient(path=str(self.chroma_dir))
                self._client = client
                safe_col_name = f"who_{sanitize_slug(self.target_name)}"[:63]
                self.collection = client.get_or_create_collection(
                    name=safe_col_name,
                    metadata={"hnsw:space": "cosine"}
                )
                logger.info(f"Initialized ChromaDB collection '{safe_col_name}' at {self.chroma_dir}")
                if self.collection.count() == 0:
                    # The index was built before chromadb was installed (the bundled demo, for example).
                    self._load_local_vector_index()
                return
            except Exception as e:
                logger.debug(f"ChromaDB persistent client not available ({e}). Using embedded vector fallback.")
                if self.strict_backend:
                    raise

        # Fallback local index file
        self._load_local_vector_index()

    @staticmethod
    def _upsert_chunks(collection: Any, chunks: List[Dict[str, Any]]) -> None:
        collection.upsert(
            ids=[c["id"] for c in chunks],
            documents=[c["text"] for c in chunks],
            embeddings=[c["embedding"] for c in chunks],
            metadatas=[c["metadata"] for c in chunks],
        )

    def _collection_dimension(self) -> Optional[int]:
        """Dimension of the vectors stored in ChromaDB, or None when the collection is empty."""
        stored = self.collection.get(limit=1, include=["embeddings"]).get("embeddings")
        return len(stored[0]) if stored is not None and len(stored) else None

    def _swap_collection(self, chunks: List[Dict[str, Any]]) -> None:
        """
        Replace the collection by one with another vector dimension.

        A ChromaDB collection keeps its first dimension for good, so the new vectors go into a second
        collection, and the old one is deleted only when that is complete.
        """
        name = self.collection.name
        staging = f"{name[:58]}_new"
        if any(getattr(c, "name", c) == staging for c in self._client.list_collections()):
            self._client.delete_collection(staging)
        fresh = self._client.create_collection(name=staging, metadata={"hnsw:space": "cosine"})
        self._upsert_chunks(fresh, chunks)
        self._client.delete_collection(name)
        fresh.modify(name=name)
        self.collection = fresh

    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        replace: bool = False,
        strict_backend: Optional[bool] = None,
        require_provider_embeddings: bool = False,
    ) -> int:
        """
        Window, sample, uniformly embed, and atomically store TARGET_PRIMARY chunks with provenance.

        With `require_provider_embeddings`, a failing embedding call raises EmbeddingUnavailableError before
        anything is written, instead of building an offline index.
        """
        enforce_strict = self.strict_backend if strict_backend is None else bool(strict_backend)
        if self.chroma_dir:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            if self.collection is None:
                self._init_chroma()

        # 1. Build candidate text windows & deterministic <=150/doc sampling BEFORE invoking any embeddings
        candidate_chunks: List[Dict[str, Any]] = []
        self.passages_total = 0
        for idx, doc in enumerate(documents):
            source_type = doc.get("source_type", "document")
            speaker = doc.get("speaker", "TARGET_PRIMARY")
            source_id = doc.get("source_url") or doc.get("file_name") or doc.get("source_id") or f"doc_{idx}"
            content = str(doc.get("content") or "")
            visibility = str(doc.get("visibility") or "public")
            passages = doc.get("passages")

            if passages:
                target_units = [p for p in passages if p.get("speaker") == "TARGET_PRIMARY" and str(p.get("text") or "").strip()]
            elif speaker not in ("TARGET_PRIMARY", "MIXED_DIARIZED"):
                target_units = []
            elif speaker == "MIXED_DIARIZED" or any(
                tag in content.upper()
                for tag in ("[INTERLOCUTOR_CONTEXT]", "[REPORTED_CONTEXT]", "[THIRD_PARTY_NARRATIVE]", "[TARGET_PRIMARY]")
            ) or content.lstrip().startswith("---"):
                target_units = extract_target_primary_passages(
                    content,
                    target_name=self.target_name,
                    source_id=str(source_id),
                )
            elif content.strip():
                l_start = int(doc.get("line_start", 1))
                l_end = int(doc.get("line_end", l_start + content.count("\n")))
                target_units = [{
                    "passage_id": str(doc.get("passage_id") or f"{source_id}#L{l_start}-L{l_end}"),
                    "line_start": l_start,
                    "line_end": l_end,
                    "attribution_basis": str(doc.get("attribution_basis") or "corpus_chunk"),
                    "text": content,
                }]
            else:
                target_units = []

            doc_candidates: List[Dict[str, Any]] = [
                {
                    "id": f"{source_id}_chunk_{chunk_seq}",
                    "text": passage["text"],
                    "metadata": {
                        "source_id": str(source_id),
                        "source_type": str(source_type),
                        "speaker": "TARGET_PRIMARY",
                        "visibility": visibility,
                        "target_name": self.target_name,
                        "passage_id": passage["passage_id"],
                        "source_passage_ids": passage["source_passage_ids"],
                        "line_start": int(passage["line_start"]),
                        "line_end": int(passage["line_end"]),
                        "attribution_basis": passage["attribution_basis"],
                    },
                }
                for chunk_seq, passage in enumerate(build_passages(target_units, str(source_id)))
            ]
            self.passages_total += len(doc_candidates)

            limit = _max_passages_per_document()
            if len(doc_candidates) > limit:
                step = len(doc_candidates) / float(limit)
                doc_candidates = [doc_candidates[int(i * step)] for i in range(limit)]

            candidate_chunks.extend(doc_candidates)

        # 2. Embed retained chunks first and enforce a single uniform embedding space across the batch
        active_provider_id = settings.active_provider
        active_emb_model = settings.default_embedding_model
        embeddings_batch: List[List[float]] = []
        used_fallback = False
        models_seen: set = set()

        from who.providers.manager import provider_manager
        provider_obj = provider_manager.get_provider()

        for cand in candidate_chunks:
            if hasattr(provider_obj, "last_embed_was_fallback"):
                setattr(provider_obj, "last_embed_was_fallback", False)
            emb = list(get_embedding(cand["text"]))
            embeddings_batch.append(emb)
            if getattr(provider_obj, "last_embed_was_fallback", False):
                used_fallback = True
                if require_provider_embeddings and active_embedding_model() != HASH_MODEL:
                    raise EmbeddingUnavailableError(
                        f"{provider_obj.display_name} could not create embeddings with '{active_embedding_model()}'."
                    )
            elif getattr(provider_obj, "last_embed_model", None):
                active_emb_model = str(getattr(provider_obj, "last_embed_model"))
                models_seen.add(active_emb_model)

        if len(models_seen) > 1:
            # Same vector size does not mean the same space: one index holds the vectors of one model only.
            if require_provider_embeddings:
                raise EmbeddingUnavailableError(f"The embedding model changed while embedding ({', '.join(sorted(models_seen))}).")
            used_fallback = True

        dims_seen = {len(v) for v in embeddings_batch if v}
        if candidate_chunks and (len(dims_seen) != 1 or not dims_seen or used_fallback):
            if enforce_strict and len(dims_seen) != 1:
                self.last_backend_write_ok = False
                raise RuntimeError(
                    f"Inconsistent embedding dimensions within write batch ({sorted(dims_seen)}); "
                    "aborting write without modifying existing index."
                )
            if active_embedding_model() != HASH_MODEL:
                logger.warning(
                    "Embedding provider changed models, produced mixed dimensions or fell back mid-batch; "
                    "re-embedding batch uniformly in 128-dim offline lexical-hash space."
                )
            embeddings_batch = [hash_embedding(cand["text"]) for cand in candidate_chunks]
            active_provider_id = "offline"
            active_emb_model = HASH_MODEL
            dims_seen = {128}

        index_model = str(self.index_meta.get("embedding_model") or "")
        if not replace and candidate_chunks and self.index_meta.get("chunk_count") and index_model not in ("", active_emb_model):
            raise EmbeddingUnavailableError(
                f"The index was built with '{index_model}' and cannot take vectors of '{active_emb_model}'. "
                "Rebuild it completely instead (replace=True)."
            )

        all_chunks: List[Dict[str, Any]] = []
        for cand, emb in zip(candidate_chunks, embeddings_batch):
            all_chunks.append({
                **cand,
                "embedding": emb,
            })

        batch_dim = next(iter(dims_seen)) if dims_seen else int(self.index_meta.get("dimension") or 0)

        # 3. Validate backend writes BEFORE finalizing replace=True cleanup
        if self.collection is not None:
            try:
                old_ids = list(self.collection.get().get("ids", [])) if replace else []
                if replace and all_chunks and self._collection_dimension() not in (None, batch_dim):
                    self._swap_collection(all_chunks)
                    old_ids = []
                elif all_chunks:
                    self._upsert_chunks(self.collection, all_chunks)
                if replace and old_ids:
                    new_id_set = {c["id"] for c in all_chunks}
                    stale_ids = [oid for oid in old_ids if oid not in new_id_set]
                    if stale_ids:
                        self.collection.delete(ids=stale_ids)
                self.last_backend_write_ok = True
                logger.info(f"Upserted {len(all_chunks)} chunks to ChromaDB.")
            except Exception as e:
                self.last_backend_write_ok = False
                logger.error(f"ChromaDB upsert error: {e}")
                if enforce_strict:
                    raise RuntimeError(f"ChromaDB backend upsert failed: {e}") from e
        else:
            self.last_backend_write_ok = None

        # 4. Atomic local fallback persistence (replace happens only after new chunks are ready)
        if replace:
            self.local_chunks = list(all_chunks)
        else:
            existing_by_id = {c.get("id"): idx for idx, c in enumerate(self.local_chunks) if c.get("id")}
            for chunk in all_chunks:
                cid = chunk.get("id")
                if cid and cid in existing_by_id:
                    self.local_chunks[existing_by_id[cid]] = chunk
                else:
                    if cid:
                        existing_by_id[cid] = len(self.local_chunks)
                    self.local_chunks.append(chunk)

        self._persist_local_vector_index()
        self.index_meta = {
            "schema_version": "1.3.1",
            "provider_id": active_provider_id,
            "embedding_model": active_emb_model,
            "dimension": batch_dim,
            "normalized": True,
            "chunk_count": len(self.local_chunks),
        }
        self._persist_index_meta()
        return len(all_chunks)

    def _get_query_embedding_and_space(self, query: str) -> Tuple[List[float], Dict[str, Any]]:
        from who.providers.manager import provider_manager
        provider_obj = provider_manager.get_provider()
        if hasattr(provider_obj, "last_embed_was_fallback"):
            setattr(provider_obj, "last_embed_was_fallback", False)
        q_emb = list(get_embedding(query))
        used_fb = bool(getattr(provider_obj, "last_embed_was_fallback", False))
        p_id = "offline" if used_fb else settings.active_provider
        m_id = HASH_MODEL if used_fb else str(getattr(provider_obj, "last_embed_model", None) or settings.default_embedding_model)
        return q_emb, {"provider_id": p_id, "embedding_model": m_id, "dimension": len(q_emb)}

    def _warn_incompatible(self, q_model: str, q_dim: int) -> None:
        """Tell the user once per process and index that searches use words only, and why."""
        idx_model = str(self.index_meta.get("embedding_model") or "")
        warn_key = (str(self.chroma_dir or ""), idx_model, self.index_meta.get("dimension"), q_model, q_dim)
        if warn_key in VectorEmbedder._incompatible_warned:
            return
        VectorEmbedder._incompatible_warned.add(warn_key)
        if q_model == HASH_MODEL and active_embedding_model() != HASH_MODEL:
            # The index is fine; only the call for this question failed. A rebuild would not help.
            logger.warning(
                f"{settings.active_provider_name} could not create an embedding for this question, so simple word "
                "search is used instead of semantic search. Check the API key, the model and the connection."
            )
            return
        logger.warning(incompatible_index_message(self.target_name, self.chroma_dir, idx_model, q_model))

    def search_similar(self, query: str, top_k: int = 4) -> List[Dict[str, Any]]:
        """Find top-k chunks compatible with the active embedding space; returns [] on mismatch or <=0 similarity."""
        if not query.strip():
            self.last_search_status = "OK"
            return []

        query_emb, q_space = self._get_query_embedding_and_space(query)
        q_dim = len(query_emb)
        # The provider could not embed this question (quota, network): the search falls back to words.
        self.last_query_embedding_failed = (
            q_space.get("embedding_model") == HASH_MODEL and active_embedding_model() != HASH_MODEL
        )

        # Pre-check recorded index metadata if present (catches both model and dim mismatches)
        if self.index_meta and self.index_meta.get("dimension"):
            idx_dim = int(self.index_meta.get("dimension") or 0)
            idx_model = str(self.index_meta.get("embedding_model") or "")
            q_model = str(q_space.get("embedding_model") or "")
            if (idx_dim and idx_dim != q_dim) or (idx_model and q_model and idx_model != q_model and "mock" not in q_model.lower()):
                self.last_search_status = "INDEX_INCOMPATIBLE"
                self._warn_incompatible(q_model, q_dim)
                return []

        # 1. Query ChromaDB if active
        if self.collection is not None and not self.local_chunks:
            try:
                results = self.collection.query(
                    query_embeddings=[query_emb],
                    n_results=top_k,
                )
                items = []
                docs = results.get("documents", [[]])[0]
                metas = results.get("metadatas", [[]])[0]
                distances = results.get("distances", [[]])[0] if "distances" in results else [0.2] * len(docs)
                for d, m, dist in zip(docs, metas, distances):
                    score = round(1.0 - (dist if dist is not None else 0.2), 3)
                    if score > 0.0:
                        items.append({
                            "text": d,
                            "metadata": m,
                            "similarity_score": min(1.0, score),
                        })
                self.last_search_status = "OK"
                return items
            except Exception as e:
                if "dimension" in str(e).lower():
                    self.last_search_status = "INDEX_INCOMPATIBLE"
                    logger.debug(f"ChromaDB embedding dimension mismatch: {e}")
                    self._warn_incompatible(str(q_space.get("embedding_model") or ""), q_dim)
                    return []
                logger.debug(f"ChromaDB search query failed ({e}). Running local cosine search.")

        # 2. Local cosine similarity fallback
        valid_chunks = [c for c in self.local_chunks if _is_valid_chunk_record(c)]
        if not valid_chunks:
            self.last_search_status = "EMPTY_INDEX"
            return []

        dim_mismatch_seen = False
        scored = []
        for c in valid_chunks:
            emb = c.get("embedding", [])
            if len(emb) != q_dim:
                dim_mismatch_seen = True
                continue
            sim = self._cosine_similarity(query_emb, emb)
            if sim > 0.0:
                scored.append({
                    "text": c.get("text", ""),
                    "metadata": c.get("metadata", {}),
                    "similarity_score": round(sim, 3),
                })

        if dim_mismatch_seen and not scored:
            self.last_search_status = "INDEX_INCOMPATIBLE"
            self._warn_incompatible(str(q_space.get("embedding_model") or ""), q_dim)
            return []

        self.last_search_status = "OK"
        scored.sort(key=lambda x: x["similarity_score"], reverse=True)
        return scored[:top_k]

    def _cosine_similarity(self, v1: List[float], v2: List[float]) -> float:
        """Compute cosine similarity between two vectors."""
        if not v1 or not v2 or len(v1) != len(v2):
            return 0.0
        dot = sum(a * b for a, b in zip(v1, v2))
        norm1 = math.sqrt(sum(a * a for a in v1)) or 1e-9
        norm2 = math.sqrt(sum(b * b for b in v2)) or 1e-9
        return dot / (norm1 * norm2)

    def _persist_local_vector_index(self) -> None:
        """Atomically save local vector index to json in chroma directory."""
        if not self.chroma_dir:
            return
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        idx_file = self.chroma_dir / "local_vector_index.json"
        tmp_file = self.chroma_dir / "local_vector_index.json.tmp"
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(self.local_chunks, f, indent=2, ensure_ascii=False)
            os.replace(tmp_file, idx_file)
        except Exception as e:
            logger.debug(f"Could not persist local vector index: {e}")

    def _load_local_vector_index(self) -> None:
        """Load local vector index if present."""
        if not self.chroma_dir:
            return
        idx_file = self.chroma_dir / "local_vector_index.json"
        if idx_file.exists():
            try:
                with open(idx_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                    self.local_chunks = loaded if isinstance(loaded, list) else []
            except Exception as e:
                logger.debug(f"Could not read local vector index: {e}")

    def _persist_index_meta(self) -> None:
        """Persist embedding model, dimension, and schema metadata alongside the vector store."""
        if not self.chroma_dir:
            return
        meta_file = self.chroma_dir / "vector_index_meta.json"
        tmp_file = self.chroma_dir / "vector_index_meta.json.tmp"
        try:
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(self.index_meta, f, indent=2, ensure_ascii=False)
            os.replace(tmp_file, meta_file)
        except Exception as e:
            logger.debug(f"Could not persist vector_index_meta.json: {e}")

    def _load_index_meta(self) -> None:
        """Load vector_index_meta.json if present."""
        if not self.chroma_dir:
            return
        meta_file = self.chroma_dir / "vector_index_meta.json"
        if meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        self.index_meta = data
            except Exception as e:
                logger.debug(f"Could not read vector_index_meta.json: {e}")
