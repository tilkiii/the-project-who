"""
Format parser, missing/failing backend strictness, and graph scaling budget integration tests.
Runs reliably without external Neo4j servers; enforces pypdf parsing when WHO_REQUIRE_CHROMA=1.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
import tracemalloc
import zipfile

import networkx as nx
import pytest

from who.harvest.document_ingestor import DocumentIngestor
from who.vault.graph_analytics import GraphAnalytics
from who.vault.graph_store import GraphStore
from who.vault.vector_embedder import VectorEmbedder


def _build_minimal_valid_pdf(text: str) -> bytes:
    """Build a valid single-page PDF 1.4 byte stream readable by pypdf and text fallbacks."""
    safe_txt = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream_body = f"BT\n/F1 12 Tf\n72 720 Td\n({safe_txt}) Tj\nET\n".encode("latin1")
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n",
        (
            f"4 0 obj\n<< /Length {len(stream_body)} >>\nstream\n".encode("latin1")
            + stream_body
            + b"endstream\nendobj\n"
        ),
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objs:
        offsets.append(len(out))
        out.extend(obj)
    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for off in offsets[1:]:
        out.extend(f"{off:010d} 00000 n \n".encode("latin1"))
    out.extend(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin1"))
    return bytes(out)


def _write_minimal_docx(path: Path, paragraphs: list[str]) -> None:
    para_xml = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{para_xml}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("[Content_Types].xml", '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="xml" ContentType="application/xml"/></Types>')
        zf.writestr("word/document.xml", doc_xml)


def test_pdf_valid_corrupt_metadata_and_docx_contracts(tmp_path: Path):
    """Valid PDF & OOXML DOCX extract clean target text; truncated/metadata/blank PDFs produce zero fake passages."""
    out_raw = tmp_path / "raw_out"
    ing = DocumentIngestor(output_dir=out_raw, target_name="FormatTarget", authorship="interview")

    valid_pdf = tmp_path / "valid.pdf"
    valid_pdf.write_bytes(_build_minimal_valid_pdf("FormatTarget: Verified PDF auditability remains essential."))
    if os.getenv("WHO_REQUIRE_CHROMA", "").strip() == "1":
        import pypdf  # noqa: F401
    res_valid = ing.ingest_file(valid_pdf)
    assert res_valid["status"] == "OK"
    assert "Verified PDF auditability remains essential" in res_valid["content"]

    truncated_pdf = tmp_path / "truncated.pdf"
    truncated_pdf.write_bytes(b"%PDF-1.4\n1 0 obj << /Type /Catalog /Truncated")
    res_trunc = ing.ingest_file(truncated_pdf)
    assert res_trunc["status"] == "EXTRACTION_FAILED"
    assert res_trunc["target_passages"] == []

    meta_only_pdf = tmp_path / "meta_only.pdf"
    meta_only_pdf.write_bytes(
        b"%PDF-1.4\n1 0 obj << /Producer (Adobe InDesign CC) /Creator (Acrobat) /CreationDate (D:20260101) >> endobj\n%%EOF"
    )
    res_meta = ing.ingest_file(meta_only_pdf)
    assert res_meta["status"] == "EXTRACTION_FAILED"

    # Real OOXML DOCX interview check
    docx_file = tmp_path / "interview.docx"
    _write_minimal_docx(
        docx_file,
        [
            "Interviewer: Why forbid hasty changes?",
            "FormatTarget: Reproducible verification prevents silent regression.",
        ],
    )
    res_docx = ing.ingest_file(docx_file)
    assert res_docx["status"] == "OK"
    assert [p["text"] for p in res_docx["target_passages"]] == [
        "Reproducible verification prevents silent regression."
    ]


def test_strict_backend_flags_and_missing_optional_fallbacks(tmp_path: Path, monkeypatch):
    """Missing backends fall back cleanly when non-strict, while strict_backend=True surfaces write errors."""
    monkeypatch.setenv("NEO4J_URI", "")
    gs = GraphStore("OfflineGraphOwner", vault_dir=tmp_path / "gvault")
    assert gs.connected_to_neo4j is False
    gs.store_graph([{"name": "A", "type": "Concept"}], [], replace=True)
    assert len(gs.get_all_nodes()) == 1

    ve = VectorEmbedder("MockFailVector", chroma_dir=tmp_path / "cdir")

    class _FailingCollection:
        def upsert(self, **kwargs):
            raise RuntimeError("boom")

        def get(self):
            return {"ids": []}

    ve.collection = _FailingCollection()
    with pytest.raises(RuntimeError, match="ChromaDB backend upsert failed"):
        ve.add_documents([{"source_id": "x.md", "content": "Hello world passage text."}], strict_backend=True)
    assert ve.last_backend_write_ok is False


def test_graph_scaling_budgets_and_spectral_budget_skip(tmp_path: Path):
    """Verify spectral & Ising correctness plus 32/128/512-node latency/memory budgets and skipped_budget honesty."""
    # 1. Exact small unbalanced triangle correctness
    gs_small = GraphStore("SmallSigned", vault_dir=tmp_path / "small")
    gs_small.store_graph(
        entities=[{"name": "A"}, {"name": "B"}, {"name": "C"}],
        relationships=[
            {"source": "A", "target": "B", "relation": "ADVOCATES", "weight": 1.0},
            {"source": "B", "target": "C", "relation": "ADVOCATES", "weight": 1.0},
            {"source": "A", "target": "C", "relation": "CONTRADICTS", "weight": 1.0, "dissonance_score": 1.0},
        ],
        replace=True,
    )
    m_small = GraphAnalytics(gs_small).run_analytics()
    assert m_small["network_physics"]["spectral_laplacian"]["spectral_status"] == "computed"
    assert m_small["network_physics"]["spectral_laplacian"]["is_structurally_balanced"] is False
    assert m_small["network_physics"]["spectral_laplacian"]["signed_laplacian_frustration_lambda_min"] > 0.0

    # 2. 32 / 128 / 512 node scaling checks (within strict budget)
    for n_nodes, max_secs in ((32, 10.0), (128, 15.0), (512, 30.0)):
        gs = GraphStore(f"Scale_{n_nodes}", vault_dir=tmp_path / f"v_{n_nodes}")
        g = nx.watts_strogatz_graph(n_nodes, k=4, p=0.2, seed=42)
        ents = [{"name": f"N{i}", "type": "Concept"} for i in range(n_nodes)]
        rels = [
            {
                "source": f"N{u}",
                "target": f"N{v}",
                "relation": "CONTRADICTS" if (u + v) % 17 == 0 else "ADVOCATES",
                "weight": 0.9,
            }
            for u, v in g.edges()
        ]
        gs.store_graph(ents, rels, replace=True)

        tracemalloc.start()
        t0 = time.perf_counter()
        metrics = GraphAnalytics(gs).run_analytics()
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert elapsed < max_secs, f"{n_nodes}-node GraphAnalytics took {elapsed:.2f}s"
        assert peak_bytes < 512 * 1024 * 1024
        assert metrics["network_physics"]["spectral_laplacian"]["spectral_status"] == "computed"
        assert metrics["network_physics"]["spectral_laplacian"]["largest_component_size"] == n_nodes

    # 3. Exceeding max_spectral_nodes budget must return skipped_budget and None (never 0.0)
    gs_over = GraphStore("BudgetSkip", vault_dir=tmp_path / "over")
    gs_over.store_graph(
        entities=[{"name": f"X{i}"} for i in range(40)],
        relationships=[{"source": f"X{i}", "target": f"X{(i + 1) % 40}", "relation": "ADVOCATES"} for i in range(40)],
        replace=True,
    )
    over_metrics = GraphAnalytics(gs_over, max_spectral_nodes=16).run_analytics()
    spec = over_metrics["network_physics"]["spectral_laplacian"]
    assert spec["spectral_status"] == "skipped_budget"
    assert spec["algebraic_connectivity_lambda2"] is None
    assert spec["signed_laplacian_frustration_lambda_min"] is None
    assert spec["is_structurally_balanced"] is None
