"""
Synthetic unit and integration tests for v1.4.0 Source Lifecycle Management,
Rollback, and Multi-Layer Rebuild Propagation (`who.vault.source_lifecycle`).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from who.config import settings
from who.harvest.social_context_ingestor import SocialContextIngestor, load_cultural_signals
from who.vault.source_lifecycle import SCHEMA_VERSION, SourceLifecycleManager
from who.vault.vector_embedder import VectorEmbedder


def _build_kuantum_markdown(account_id: str, source_url: str) -> str:
    return (
        "---\n"
        "who_provenance: trusted_v1\n"
        "source_id: src_doc_kuantum\n"
        f"account_id: {account_id}\n"
        "platform: blog\n"
        "source_type: blog_post\n"
        f"source_url: {source_url}\n"
        "title: Kuantum Kriptografi ve Fotonik Sistemler\n"
        "published: 2026-01-12T11:30:00+03:00\n"
        "authorship_mode: self\n"
        "speaker: TARGET_PRIMARY\n"
        "visibility: public_persona\n"
        "---\n\n"
        "Kuantum Kriptografi protokollerinde olası fotonik anahtar dağıtımı mimarisi muhtemel saldırı yüzeylerini ölçülebilir biçimde daraltır.\n\n"
        "Fotonik Anahtar Dağıtımı üzerinde açık işbirliği ve şeffaf uzlaşı protokollerini belki uzun vadeli güvenlik için destekledik ve onayladık.\n\n"
        "Örgü Tabanlı Şifreleme yaklaşımları sanırım klasik asimetrik algoritmaların kırılganlık risklerini dengeli ve açık biçimde azaltıyor.\n\n"
        "Kuantum Kriptografi laboratuvarlarında olası hata düzeltme eşiklerini muhtemel donanım gürültüsü altında birlikte test ederek imzaladık.\n\n"
        "Kriptografik Doğrulama katmanında belki olasılıksal güvenlik sınırlarını açık istişare ve ortak mutabakat ile yeniden kalibre etmek gerekir.\n\n"
        "Post-Kuantum Protokolleri geçişinde sanırım kurumsal sistemlerin muhtemel entegrasyon maliyetlerini şeffaf metriklerle değerlendiriyoruz.\n\n"
        "Fotonik Dedektör kalibrasyonunda olası faz kaymalarını açık işbirliği çerçevesinde analiz edip ortak doğrulama raporunu onayladık.\n\n"
        "Kuantum Kriptografi araştırmalarında muhtemel teorik varsayımları deneysel fotonik ölçümler ve uzlaşı temelli hakemlikle sınıyoruz.\n"
    )


def _build_denizcilik_markdown(account_id: str, source_url: str) -> str:
    return (
        "---\n"
        "who_provenance: trusted_v1\n"
        "source_id: src_doc_denizcilik\n"
        f"account_id: {account_id}\n"
        "platform: blog\n"
        "source_type: blog_post\n"
        f"source_url: {source_url}\n"
        "title: Denizcilik Navigasyon ve Açık Deniz Seyir Sistemleri\n"
        "published: 2026-02-18T15:45:00+03:00\n"
        "authorship_mode: self\n"
        "speaker: TARGET_PRIMARY\n"
        "visibility: public_persona\n"
        "---\n\n"
        "Denizcilik Navigasyon sistemlerinde olası açık deniz akıntı sapmalarını muhtemel uydu ölçümleriyle karşılaştırarak rotayı güncelliyoruz.\n\n"
        "Açık Deniz Seyir donanımlarında belki geleneksel sekstant okumaları ile modern denizcilik navigasyon radarlarını birlikte doğrulamak gerekir.\n\n"
        "Denizcilik Navigasyon haritalarında sanırım kıyı şeridi derinlik verileri fırtına koşullarında gemi güvenliği için kritik önem taşıyor.\n\n"
        "Oşinografi Rotalama modellerinde muhtemel rüzgar koridorlarını denizcilik navigasyon telemetrisi üzerinden açık işbirliğiyle kalibre ettik.\n"
    )


def test_manifest_record_sync_and_list_legacy_sources() -> None:
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    mgr = SourceLifecycleManager(target, dirs)

    # 1. Manually drop a legacy markdown file without prior manifest registration
    legacy_md = dirs.raw_data_dir / "legacy_notes.md"
    legacy_md.write_text(
        "---\n"
        "platform: blog\n"
        "source_type: blog_post\n"
        "source_url: https://denizkaya.dev/legacy\n"
        "authorship_mode: self\n"
        "---\n\n"
        "Analitik sistem düşüncesi olası karmaşık ağ yapılarında muhtemel geri bildirim döngülerini inceler.\n",
        encoding="utf-8",
    )

    # 2. Manually ingest a Spotify CSV via legacy SocialContextIngestor (no manifest call yet)
    ingestor = SocialContextIngestor(target, dirs)
    ingestor._upsert_playlist_record(
        title="Gece Çalışma Seçkisi",
        source="https://open.spotify.com/playlist/1111111111111111111111",
        source_type="spotify_playlist_url",
        tracks=[{"artist": "Nils Frahm", "title": "Says", "genre": "ambient"}],
    )

    # list_sources() calls sync_manifest_with_disk() and discovers both on-disk items
    active = mgr.list_sources(include_revoked=False)
    assert len(active) == 2
    kinds = {entry["artifact_kind"] for entry in active}
    assert kinds == {"raw_document", "cultural_signal"}

    manifest_raw = json.loads((dirs.vault_dir / "source_manifest.json").read_text(encoding="utf-8"))
    assert manifest_raw["schema_version"] == SCHEMA_VERSION
    assert all(entry["source_id"].startswith("src_") for entry in active)
    assert all(entry["status"] == "active" and entry["revoked_at"] is None for entry in active)

    # 3. Explicit record_ingested_sources upsert updates/adds cleanly without duplicating legacy_notes.md
    upserted = mgr.record_ingested_sources(
        [
            {
                "source_id": "src_explicit_legacy",
                "account_id": "acc_blog_01",
                "platform": "blog",
                "source_type": "blog_post",
                "artifact_kind": "raw_document",
                "file_name": "legacy_notes.md",
                "source_url": "https://denizkaya.dev/legacy",
                "title": "Legacy Notes",
                "target_passages_count": 1,
            }
        ]
    )
    assert len(upserted) == 1
    assert upserted[0]["source_id"] == "src_explicit_legacy"

    refreshed = mgr.list_sources(include_revoked=False)
    raw_entries = [e for e in refreshed if e["artifact_kind"] == "raw_document"]
    assert len(raw_entries) == 1
    assert raw_entries[0]["source_id"] == "src_explicit_legacy"
    assert raw_entries[0]["account_id"] == "acc_blog_01"


def test_multi_source_revoke_propagates_across_all_layers_and_purges_empty_on_last_source() -> None:
    target = "Deniz Kaya"
    dirs = settings.get_target_dirs(target)
    mgr = SourceLifecycleManager(target, dirs)

    url_a = "https://denizkaya.dev/posts/kuantum-kriptografi"
    url_b = "https://denizkaya.dev/posts/denizcilik-navigasyon"
    pl_url_a = "https://open.spotify.com/playlist/37i9dQZF1DX4sWSpwq3LiO"
    pl_url_b = "https://open.spotify.com/playlist/37i9dQZF1DX0XUsuxWHRQd"

    doc_a_path = dirs.raw_data_dir / "blog_kuantum.md"
    doc_b_path = dirs.raw_data_dir / "blog_denizcilik.md"
    doc_a_txt = _build_kuantum_markdown("acc_blog_a", url_a)
    doc_b_txt = _build_denizcilik_markdown("acc_blog_b", url_b)
    doc_a_path.write_text(doc_a_txt, encoding="utf-8")
    doc_b_path.write_text(doc_b_txt, encoding="utf-8")

    # Seed Spotify Playlist A & Spotify Playlist B in isolated cultural_signals.json
    ingestor = SocialContextIngestor(target, dirs)
    ingestor._upsert_playlist_record(
        title="Kuantum Odak Klasikleri",
        source=pl_url_a,
        source_type="spotify_playlist_url",
        tracks=[
            {"artist": "Nils Frahm", "title": "My Friend the Forest", "genre": "neoclassical"},
            {"artist": "Max Richter", "title": "On the Nature of Daylight", "genre": "neoclassical"},
        ],
    )
    ingestor._upsert_playlist_record(
        title="Açık Deniz Seyir Şarkıları",
        source=pl_url_b,
        source_type="spotify_playlist_url",
        tracks=[
            {"artist": "Alestorm", "title": "Keelhauled", "genre": "sea shanty"},
            {"artist": "Santiano", "title": "Santiano", "genre": "sea shanty"},
        ],
    )

    # Stamp source_id and account_id onto cultural_signals.json playlists and register manifest
    sig_file = dirs.vault_dir / "cultural_signals.json"
    sig_data = json.loads(sig_file.read_text(encoding="utf-8"))
    for pl in sig_data["playlists"]:
        if pl["source"] == pl_url_a:
            pl["source_id"] = "src_playlist_a"
            pl["account_id"] = "acc_spotify_a"
        elif pl["source"] == pl_url_b:
            pl["source_id"] = "src_playlist_b"
            pl["account_id"] = "acc_spotify_b"
    sig_file.write_text(json.dumps(sig_data, indent=2, ensure_ascii=False), encoding="utf-8")

    # Seed monitor feed history and linked_accounts.json to verify Step C state cleanup
    url_a_hash = hashlib.sha256(url_a.encode("utf-8")).hexdigest()
    url_b_hash = hashlib.sha256(url_b.encode("utf-8")).hexdigest()
    body_b_hash = hashlib.sha256(doc_b_txt.encode("utf-8")).hexdigest()
    (dirs.raw_data_dir / "monitored_feed_history.json").write_text(
        json.dumps(
            {
                "processed_hashes": [url_a_hash, url_b_hash, body_b_hash],
                "last_scan": "2026-03-01T00:00:00+00:00",
                "total_scanned": 3,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (dirs.vault_dir / "linked_accounts.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "target_name": target,
                "accounts": [
                    {"account_id": "acc_blog_a", "platform": "blog", "url": url_a, "status": "active", "revoked_at": None},
                    {"account_id": "acc_blog_b", "platform": "blog", "url": url_b, "status": "active", "revoked_at": None},
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Also drop a legacy knowledge_graph.json containing stale terms to prove rebuild removes it
    (dirs.vault_dir / "knowledge_graph.json").write_text(
        json.dumps({"nodes": [{"name": "Denizcilik Navigasyon"}], "relationships": []}),
        encoding="utf-8",
    )

    # Register & compile full initial multi-source profile
    all_initial = mgr.list_sources(include_revoked=False)
    assert len(all_initial) == 4

    initial_build = mgr.rebuild_profile_from_active_corpus(run_academic_queries=False)
    assert initial_build["status"] == "REBUILT"
    assert initial_build["remaining_primary_documents"] == 2
    assert initial_build["recompiled"] is True

    # Confirm BOTH domains & playlists exist BEFORE revocation
    vec_before = (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8").lower()
    assert "kuantum" in vec_before and "kriptografi" in vec_before
    assert "denizcilik" in vec_before and "navigasyon" in vec_before

    graph_before = (dirs.vault_dir / "concept_network.json").read_text(encoding="utf-8").lower()
    assert "kuantum" in graph_before
    assert "denizcilik" in graph_before

    char_before = json.loads((dirs.vault_dir / "character.json").read_text(encoding="utf-8"))
    joined_posts_before = " ".join(char_before["postExamples"]).lower()
    assert "kuantum" in joined_posts_before
    assert "denizcilik" in joined_posts_before

    topics_before = (dirs.learned_skills_dir / "topics.json").read_text(encoding="utf-8").lower()
    assert "kuantum" in topics_before
    assert "denizcilik" in topics_before

    signals_before = load_cultural_signals(dirs.vault_dir)
    artists_before = {a["name"] for a in signals_before["top_artists"]}
    assert {"Nils Frahm", "Max Richter", "Alestorm", "Santiano"}.issubset(artists_before)

    # ------------------------------------------------------------------
    # PHASE 1: Revoke Doc B (account_id="acc_blog_b") + Playlist B (source_url=pl_url_b)
    # ------------------------------------------------------------------
    receipt_b = mgr.revoke_and_rebuild(
        account_id="acc_blog_b",
        source_url=pl_url_b,
        rebuild=True,
        run_academic_queries=False,
    )
    assert receipt_b["status"] == "REVOKED_AND_REBUILT"
    assert set(receipt_b["revoked_source_ids"]) == {"src_doc_denizcilik", "src_playlist_b"}
    assert receipt_b["deleted_raw_files"] == ["blog_denizcilik.md"]
    assert receipt_b["removed_cultural_entries"] == 1
    assert receipt_b["remaining_primary_documents"] == 1
    assert receipt_b["recompiled"] is True
    assert receipt_b["evaluation_verdict"] == "DATA_COMPLETE"  # 1.7.0 data status (was CORPUS_AND_INDEX_VERIFIED)

    assert not doc_b_path.exists()
    assert doc_a_path.exists()

    # 1. Vector index completely purged of "denizcilik" / "navigasyon", retains "kuantum" / "kriptografi"
    vec_after = (dirs.chroma_dir / "local_vector_index.json").read_text(encoding="utf-8").lower()
    assert "denizcilik" not in vec_after
    assert "navigasyon" not in vec_after
    assert "kuantum" in vec_after and "kriptografi" in vec_after

    ve_live = VectorEmbedder(target, chroma_dir=dirs.chroma_dir)
    hits_revoked = ve_live.search_similar("denizcilik navigasyon açık deniz", top_k=5)
    assert all(
        "denizcilik" not in h["text"].lower() and "navigasyon" not in h["text"].lower()
        for h in hits_revoked
    )

    # 2. Graph files completely purged of "denizcilik" / "navigasyon", retains "kuantum"
    assert not (dirs.vault_dir / "knowledge_graph.json").exists()
    graph_after = (dirs.vault_dir / "concept_network.json").read_text(encoding="utf-8").lower()
    assert "denizcilik" not in graph_after
    assert "navigasyon" not in graph_after
    assert "kuantum" in graph_after

    metrics_after = (dirs.vault_dir / "graph_metrics.json").read_text(encoding="utf-8").lower()
    assert "denizcilik" not in metrics_after and "navigasyon" not in metrics_after

    # 3. character.json postExamples & topics.json completely purged of "denizcilik" / "navigasyon"
    char_after = json.loads((dirs.vault_dir / "character.json").read_text(encoding="utf-8"))
    char_serialized = json.dumps(char_after, ensure_ascii=False).lower()
    assert "denizcilik" not in char_serialized
    assert "navigasyon" not in char_serialized
    assert any("kuantum" in ex.lower() for ex in char_after["postExamples"])

    topics_after = (dirs.learned_skills_dir / "topics.json").read_text(encoding="utf-8").lower()
    assert "denizcilik" not in topics_after
    assert "navigasyon" not in topics_after
    assert "kuantum" in topics_after

    for text_artifact in (
        dirs.learned_skills_dir / "features.json",
        dirs.learned_skills_dir / "generated_mapping_skill.json",
        dirs.vault_dir / "mindset_summary.md",
        dirs.vault_dir / "cognitive_evidence_report.md",
    ):
        artifact_low = text_artifact.read_text(encoding="utf-8").lower()
        assert "denizcilik" not in artifact_low, f"Leak in {text_artifact.name}"
        assert "navigasyon" not in artifact_low, f"Leak in {text_artifact.name}"

    # 4. cultural_signals.json purged of Playlist B's artists/genres while keeping Playlist A intact
    signals_after = load_cultural_signals(dirs.vault_dir)
    assert len(signals_after["playlists"]) == 1
    assert signals_after["playlists"][0]["source"] == pl_url_a
    assert signals_after["total_tracks_analyzed"] == 2
    artists_after = {a["name"] for a in signals_after["top_artists"]}
    genres_after = {g["name"] for g in signals_after["top_genres"]}
    assert artists_after == {"Nils Frahm", "Max Richter"}
    assert "Alestorm" not in artists_after and "Santiano" not in artists_after
    assert "sea shanty" not in genres_after
    assert "neoclassical" in genres_after

    # 5. Monitor history & linked_accounts.json cleaned
    hist_after = json.loads((dirs.raw_data_dir / "monitored_feed_history.json").read_text(encoding="utf-8"))
    assert url_b_hash not in hist_after["processed_hashes"]
    assert body_b_hash not in hist_after["processed_hashes"]
    assert url_a_hash in hist_after["processed_hashes"]

    linked_after = json.loads((dirs.vault_dir / "linked_accounts.json").read_text(encoding="utf-8"))
    by_acc = {a["account_id"]: a for a in linked_after["accounts"]}
    assert by_acc["acc_blog_b"]["status"] == "revoked"
    assert by_acc["acc_blog_b"]["revoked_at"] is not None
    assert by_acc["acc_blog_a"]["status"] == "active"

    # ------------------------------------------------------------------
    # PHASE 2: Revoke LAST remaining sources (Doc A + Playlist A) -> REVOKED_AND_PURGED_EMPTY
    # ------------------------------------------------------------------
    receipt_a = mgr.revoke_and_rebuild(
        source_id="src_doc_kuantum",
        source_url=pl_url_a,
        rebuild=True,
    )
    assert receipt_a["status"] == "REVOKED_AND_PURGED_EMPTY"
    assert set(receipt_a["revoked_source_ids"]) == {"src_doc_kuantum", "src_playlist_a"}
    assert receipt_a["deleted_raw_files"] == ["blog_kuantum.md"]
    assert receipt_a["removed_cultural_entries"] == 1
    assert receipt_a["remaining_primary_documents"] == 0
    assert receipt_a["recompiled"] is False

    # Zero ghost derived artifacts remain across vault/, chroma/, and learned_skills/
    assert not doc_a_path.exists()
    assert not (dirs.vault_dir / "cultural_signals.json").exists()
    assert not (dirs.chroma_dir / "local_vector_index.json").exists()
    assert not (dirs.chroma_dir / "vector_index_meta.json").exists()

    for purged_vault_file in (
        "character.json",
        "mindset_summary.md",
        "cognitive_evidence_report.md",
        "profile_confidence_report.md",
        "concept_network.json",
        "knowledge_graph.json",
        "graph_metrics.json",
        "relationship_strengths.json",
        "evaluation_report.json",
    ):
        assert not (dirs.vault_dir / purged_vault_file).exists(), f"Expected {purged_vault_file} to be purged"

    for purged_skill_file in (
        "features.json",
        "topics.json",
        "topic_evolution.json",
        "generated_mapping_skill.json",
        "optimized_prompts.json",
        "behavioral_boundaries.json",
    ):
        assert not (dirs.learned_skills_dir / purged_skill_file).exists(), f"Expected {purged_skill_file} to be purged"

    # ChromaDB / VectorEmbedder live search returns 0 ghost chunks
    ve_empty = VectorEmbedder(target, chroma_dir=dirs.chroma_dir)
    assert ve_empty.search_similar("kuantum kriptografi", top_k=5) == []

    # Audit trail preserved intact in source_manifest.json & linked_accounts.json
    assert (dirs.vault_dir / "source_manifest.json").exists()
    assert (dirs.vault_dir / "linked_accounts.json").exists()
    assert mgr.list_sources(include_revoked=False) == []
    audit_entries = mgr.list_sources(include_revoked=True)
    assert len(audit_entries) == 4
    assert all(e["status"] == "revoked" and e["revoked_at"] is not None for e in audit_entries)


def test_companion_dialogue_pairs_deleted_and_validation_errors() -> None:
    target = "Selin Arslan"
    dirs = settings.get_target_dirs(target)
    mgr = SourceLifecycleManager(target, dirs)

    dlg_md = dirs.raw_data_dir / "dialogue_wp_export.md"
    dlg_pairs = dirs.raw_data_dir / "dialogue_pairs_wp_export.json"
    dlg_md.write_text(
        "---\nwho_provenance: trusted_v1\nsource_type: whatsapp\nvisibility: private_dialogue\n---\n\n"
        "[TARGET_PRIMARY]: Yarın sabah laboratuvarda deneysel veri setini birlikte kontrol edelim.\n",
        encoding="utf-8",
    )
    dlg_pairs.write_text(
        json.dumps([{"context_speaker": "Can", "context_text": "Plan ne?", "target_response": "Kontrol edelim."}]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="At least one revocation selector"):
        mgr.revoke_and_rebuild()

    with pytest.raises(ValueError, match="No active source matched"):
        mgr.revoke_and_rebuild(source_id="src_nonexistent_999")

    res = mgr.revoke_and_rebuild(file_name="dialogue_wp_export.md", rebuild=False)
    assert res["status"] == "REVOKED_NO_REBUILD"
    assert set(res["deleted_raw_files"]) == {"dialogue_wp_export.md", "dialogue_pairs_wp_export.json"}
    assert not dlg_md.exists()
    assert not dlg_pairs.exists()


def test_path_traversal_guard_refuses_escaping_raw_data_dir(tmp_path: Path) -> None:
    target = "Ece Yılmaz"
    dirs = settings.get_target_dirs(target)
    mgr = SourceLifecycleManager(target, dirs)

    outside_secret = dirs.base_dir / "outside_secret.md"
    outside_secret.write_text("sensitive file outside raw_data_dir", encoding="utf-8")
    abs_outside = tmp_path / "abs_outside.md"
    abs_outside.write_text("sensitive file in tmp root", encoding="utf-8")

    # 1. Selector traversal attempts (relative "..", nested "..", absolute path)
    for malicious_name in (
        "../outside_secret.md",
        "..\\outside_secret.md",
        "subdir/../../outside_secret.md",
        "../vault/source_manifest.json",
        str(abs_outside),
    ):
        with pytest.raises(ValueError, match="Path traversal refused"):
            mgr.revoke_and_rebuild(file_name=malicious_name, rebuild=False)

    # 2. record_ingested_sources traversal attempt
    with pytest.raises(ValueError, match="Path traversal refused"):
        mgr.record_ingested_sources(
            [
                {
                    "source_id": "src_bad",
                    "artifact_kind": "raw_document",
                    "file_name": "../outside_secret.md",
                }
            ]
        )

    # 3. Tampered source_manifest.json traversal attempt via source_id selector
    (dirs.vault_dir / "source_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": SCHEMA_VERSION,
                "target_name": target,
                "sources": [
                    {
                        "source_id": "src_tampered",
                        "artifact_kind": "raw_document",
                        "file_name": "../outside_secret.md",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Path traversal refused"):
        mgr.revoke_and_rebuild(source_id="src_tampered", rebuild=False)

    assert outside_secret.exists()
    assert abs_outside.exists()


def test_visual_observation_revocation_and_non_primary_context_exclusion() -> None:
    target = "Mert Demir"
    dirs = settings.get_target_dirs(target)
    mgr = SourceLifecycleManager(target, dirs)

    # Primary self-authored document + non-primary bibliographic context file
    (dirs.raw_data_dir / "primary_post.md").write_text(
        "---\n"
        "who_provenance: trusted_v1\n"
        "source_id: src_primary_mert\n"
        "platform: blog\n"
        "source_type: blog_post\n"
        "authorship_mode: self\n"
        "speaker: TARGET_PRIMARY\n"
        "---\n\n"
        "Dağıtık Sistemler mimarisinde olası mutabakat gecikmelerini muhtemel çoğunluk oylamasıyla dengeliyoruz.\n\n"
        "Hata Toleransı protokollerinde belki asenkron mesajlaşma kuyruklarını açık işbirliğiyle doğrulamak gerekir.\n",
        encoding="utf-8",
    )
    bib_file = dirs.raw_data_dir / "academic_reference_1.md"
    bib_file.write_text(
        "---\nsource_type: academic_paper\nspeaker: BIBLIOGRAPHIC_CONTEXT\n---\n\n"
        "External bibliographic abstract that must never count as primary target speech.\n",
        encoding="utf-8",
    )

    # Seed cultural_signals.json with a visual showcase observation + playlist
    ingestor = SocialContextIngestor(target, dirs)
    payload = ingestor._load_or_init_signals()
    payload["playlists"] = [
        {
            "source_id": "src_mert_pl",
            "title": "Sistem Tasarım",
            "source": "https://open.spotify.com/playlist/2222222222222222222222",
            "source_type": "spotify_playlist_url",
            "track_count": 1,
            "artist_counts": {"Brian Eno": 1},
            "genre_counts": {"ambient": 1},
            "theme_keywords": ["sistem"],
            "tracks": [{"artist": "Brian Eno", "title": "Music for Airports", "genre": "ambient"}],
        }
    ]
    payload["visual_showcase_observations"] = [
        {
            "file_name": "ig_sailing_post.png",
            "platform": "instagram",
            "observed_themes": ["yelkencilik", "marina"],
            "observable_summary": "Marina üzerinde yelkenli tekne fotoğrafı.",
        }
    ]
    ingestor._recompute_aggregates_and_save(payload)

    # Revoke visual observation while running academic queries on remaining primary doc
    vis_receipt = mgr.revoke_and_rebuild(
        file_name="ig_sailing_post.png",
        rebuild=True,
        run_academic_queries=True,
    )
    assert vis_receipt["status"] == "REVOKED_AND_REBUILT"
    assert vis_receipt["removed_cultural_entries"] == 1
    assert vis_receipt["remaining_primary_documents"] == 1
    assert (dirs.learned_skills_dir / "retrieved_academic_literature.json").exists()

    sig_mid = load_cultural_signals(dirs.vault_dir)
    assert sig_mid["visual_showcase_observations"] == []
    assert "yelkencilik" not in sig_mid["cultural_themes"]
    assert len(sig_mid["playlists"]) == 1

    # Revoke the only primary doc (leaving only bibliographic academic_reference_1.md + playlist)
    last_primary = mgr.revoke_and_rebuild(source_id="src_primary_mert", rebuild=True)
    assert last_primary["status"] == "REVOKED_AND_PURGED_EMPTY"
    assert last_primary["remaining_primary_documents"] == 0
    assert bib_file.exists()
    assert not (dirs.vault_dir / "character.json").exists()
    assert (dirs.vault_dir / "cultural_signals.json").exists()

