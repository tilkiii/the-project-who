"""
Live ChromaDB contract integration tests.
Verifies real PersistentClient write & independent readback, integer line provenance,
interlocutor exclusion across mixed interviews, replace=True cleanup, and strict error reporting.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from who.utils.provenance import segment_passages_with_provenance
from who.utils.text_cleaner import sanitize_slug
from who.vault.vector_embedder import VectorEmbedder


def _require_chromadb():
    require = os.getenv("WHO_REQUIRE_CHROMA", "").strip() == "1"
    try:
        import chromadb

        return chromadb
    except Exception as exc:
        if require:
            pytest.fail(f"chromadb required (WHO_REQUIRE_CHROMA=1) but unavailable: {exc}")
        pytest.skip(f"chromadb not installed locally: {exc}")


def test_chroma_persistence_line_provenance_and_replace_contract(tmp_path: Path):
    chromadb = _require_chromadb()
    chroma_dir = tmp_path / "chroma_store"
    target = "ChromaContractTarget"
    ve = VectorEmbedder(target, chroma_dir=chroma_dir, strict_backend=True)

    interview = (
        "ChromaContractTarget: First direct sentence on empirical auditing.\n"
        "Interviewer: InterlocutorQuestionToken999 why ask about shortcuts?\n"
        "ChromaContractTarget: Third direct sentence requiring archival proofs."
    )
    passages = segment_passages_with_provenance(interview, target_name=target, authorship="interview", source_id="iv.txt")

    count = ve.add_documents([
        {
            "source_id": "iv.txt",
            "source_type": "document_txt",
            "speaker": "MIXED_DIARIZED",
            "visibility": "public_persona",
            "passages": passages,
            "content": interview,
        },
        {
            "source_id": "intro.txt",
            "source_type": "document_txt",
            "speaker": "TARGET_PRIMARY",
            "visibility": "public_persona",
            "passage_id": "intro.txt#L7-L7",
            "line_start": 7,
            "line_end": 7,
            "attribution_basis": "explicit_self_authored",
            "content": "Custom line seven primary methodological statement for retrieval testing.",
        },
    ], replace=True)
    assert count == 3
    assert ve.collection is not None
    assert ve.last_backend_write_ok is True

    # Independent direct client readback (+ fresh subprocess verification)
    direct_client = chromadb.PersistentClient(path=str(chroma_dir))
    col_name = f"who_{sanitize_slug(target)}"[:63]
    direct_col = direct_client.get_collection(col_name)
    assert (direct_col.metadata or {}).get("hnsw:space") == "cosine"
    fetched = direct_col.get(include=["documents", "metadatas"])
    assert len(fetched["ids"]) == 3
    docs_blob = "\n".join(fetched["documents"])
    assert "InterlocutorQuestionToken999" not in docs_blob

    lines_seen = sorted(int(m["line_start"]) for m in fetched["metadatas"])
    assert lines_seen == [1, 3, 7]
    for meta in fetched["metadatas"]:
        assert meta["speaker"] == "TARGET_PRIMARY"
        assert isinstance(meta["line_start"], int)
        assert isinstance(meta["line_end"], int)
        assert str(meta["passage_id"]).startswith(f"{meta['source_id']}#L")

    sub_out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            (
                f"import chromadb; c=chromadb.PersistentClient(path={str(chroma_dir)!r}); "
                f"col=c.get_collection({col_name!r}); print(len(col.get()['ids']))"
            ),
        ],
        text=True,
    ).strip()
    assert int(sub_out) == 3

    # Query parity & separate target collection isolation
    other_target = VectorEmbedder("SeparateTargetB", chroma_dir=chroma_dir, strict_backend=True)
    other_target.add_documents([{"source_id": "b.txt", "content": "SeparateTargetB private statement."}], replace=True)

    res_ve = ve.search_similar("archival proofs", top_k=1)
    assert res_ve and res_ve[0]["metadata"]["line_start"] == 3

    # Replace removes intro.txt without affecting SeparateTargetB
    ve.add_documents([
        {
            "source_id": "iv.txt",
            "source_type": "document_txt",
            "speaker": "MIXED_DIARIZED",
            "passages": passages,
            "content": interview,
        }
    ], replace=True)
    reopened = chromadb.PersistentClient(path=str(chroma_dir)).get_collection(col_name)
    assert len(reopened.get()["ids"]) == 2
    assert len(other_target.collection.get()["ids"]) == 1

    # Strict error propagation on backend upsert failure
    with patch.object(ve.collection, "upsert", side_effect=OSError("simulated disk full")):
        with pytest.raises(RuntimeError, match="ChromaDB backend upsert failed"):
            ve.add_documents([{"source_id": "fail.txt", "content": "Will raise."}], strict_backend=True)
    assert ve.last_backend_write_ok is False
