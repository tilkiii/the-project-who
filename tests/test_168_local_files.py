"""Reading files in any common encoding, and two source files with the same name."""

import json

import pytest

from who.config import settings
from who.harvest.dialogue_harvester import DialogueHarvester
from who.harvest.document_ingestor import DocumentIngestor
from who.harvest.social_context_ingestor import SocialContextIngestor
from who.harvest.source_adapters import SocialMediaAdapter
from who.utils.local_files import decode_text
from who.utils.provenance import parse_yaml_frontmatter_and_body
from who.vault.source_lifecycle import SourceLifecycleManager

PERSON = "Tuna Örnek"
TURKISH = "İnce fırçayı ılık suda yıkarım.\n\nŞövaleyi güneşe çevirmem, çünkü boya çatlar.\n"
KITES = "Uçurtmanın çıtasını kendim yontarım.\n"
SOUP = "Çorbaya limonu en son sıkarım.\n"


def _body(path):
    return parse_yaml_frontmatter_and_body(path.read_text(encoding="utf-8"))[1].strip()


def _harvest(folder, out, authorship="self"):
    return DocumentIngestor(output_dir=out, target_name=PERSON, authorship=authorship).ingest_directory(folder)


def _write(path, text, encoding="utf-8"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))
    return path


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1254", "utf-16", "utf-16-le", "utf-16-be", "utf-32"])
def test_a_text_is_stored_the_same_in_every_encoding(tmp_path, encoding):
    _write(tmp_path / "in" / "notes.txt", TURKISH, encoding)
    _harvest(tmp_path / "in", tmp_path / "out")
    [stored] = (tmp_path / "out").iterdir()
    assert _body(stored) == TURKISH.strip()


def test_plain_english_is_unchanged():
    assert decode_text(b"I sharpen the chisel first.\r\n") == ("I sharpen the chisel first.\r\n", "utf-8")


def test_a_damaged_utf8_file_is_not_read_as_another_encoding():
    text, encoding = decode_text(TURKISH.encode("utf-8") + b"\xff son")
    assert encoding == "utf-8" and text.startswith(TURKISH) and text.count("\ufffd") == 1


def test_bytes_that_cp1254_does_not_have_do_not_crash():
    text, encoding = decode_text("Boyarım".encode("cp1254") + b"\x81")
    assert (text, encoding) == ("Boyarım\ufffd", "cp1254")


def test_html_uses_its_declared_charset():
    page = '<html><head><meta charset="{}"></head><body><p>{}</p></body></html>'
    assert "Краска сохнет" in decode_text(page.format("windows-1251", "Краска сохнет").encode("cp1251"), html=True)[0]
    assert "“ılık”" in decode_text(page.format("iso-8859-9", "“ılık”").encode("cp1254"), html=True)[0]
    # Saved again as UTF-8 by an editor that left the old declaration in place.
    assert "ılık" in decode_text(page.format("windows-1254", "ılık").encode("utf-8"), html=True)[0]


def test_harvest_names_the_file_and_the_encoding(tmp_path, monkeypatch):
    import who.utils.local_files as local_files

    said = []
    monkeypatch.setattr(local_files.logger, "warning", said.append)
    _write(tmp_path / "in" / "old.txt", TURKISH, "cp1254")
    _write(tmp_path / "in" / "new.txt", KITES)
    _harvest(tmp_path / "in", tmp_path / "out")
    assert len(said) == 1 and "old.txt" in said[0] and "cp1254" in said[0]


def test_chats_and_exports_are_decoded_too(tmp_path):
    chat = _write(
        tmp_path / "chat.txt",
        "[01/02/2026, 10:00] Can: Boya kurudu mu?\n[01/02/2026, 10:05] Tuna Örnek: Işıkta kurutmam.\n",
        "cp1254",
    )
    [pair] = DialogueHarvester(output_dir=tmp_path / "out", target_alias=PERSON).parse_file(chat)
    assert pair["target_response"] == "Işıkta kurutmam."
    shares = _write(tmp_path / "Shares.csv", 'Date,ShareCommentary\n2026-01-01,"Atölyede ışığı ölçüyorum."\n', "utf-16")
    [record] = SocialMediaAdapter.ingest_linkedin_export(shares, PERSON, tmp_path / "raw")
    assert "Atölyede ışığı ölçüyorum." in (tmp_path / "raw" / record["file_name"]).read_text(encoding="utf-8")


def test_same_name_in_two_folders_keeps_both(tmp_path):
    out = tmp_path / "out"
    _write(tmp_path / "a" / "notes.txt", KITES)
    _write(tmp_path / "b" / "notes.txt", SOUP)
    for folder in ("a", "b", "a", "b"):
        _harvest(tmp_path / folder, out)
    assert sorted(map(_body, out.iterdir())) == sorted([KITES.strip(), SOUP.strip()])
    assert not any(
        str(tmp_path) in p.read_text(encoding="utf-8") or tmp_path.name in p.read_text(encoding="utf-8")
        for p in out.iterdir()
    )


def test_an_edited_file_replaces_its_earlier_version(tmp_path):
    source = _write(tmp_path / "a" / "notes.txt", KITES)
    _harvest(tmp_path / "a", tmp_path / "out")
    source.write_text(SOUP, encoding="utf-8")
    _harvest(tmp_path / "a", tmp_path / "out")
    assert [_body(p) for p in (tmp_path / "out").iterdir()] == [SOUP.strip()]


def test_a_longer_copy_from_another_folder_replaces_the_shorter_one(tmp_path):
    _write(tmp_path / "a" / "notes.txt", KITES)
    _write(tmp_path / "b" / "notes.txt", KITES + "\n" + SOUP)
    for folder in ("a", "b"):
        _harvest(tmp_path / folder, tmp_path / "out")
    [stored] = (tmp_path / "out").iterdir()
    assert SOUP.strip() in _body(stored) and KITES.strip() in _body(stored)


def _as_an_older_version_stored_it(out, change=lambda text: text):
    [stored] = out.iterdir()
    lines = [line for line in stored.read_text(encoding="utf-8").splitlines() if not line.startswith("source_origin")]
    stored.write_text(change("\n".join(lines)), encoding="utf-8")
    return stored


def test_a_source_stored_by_an_older_version(tmp_path):
    out = tmp_path / "out"
    source = _write(tmp_path / "a" / "notes.txt", KITES)
    _harvest(tmp_path / "a", out)
    stored = _as_an_older_version_stored_it(out)
    _harvest(tmp_path / "a", out)
    assert list(out.iterdir()) == [stored] and "source_origin" in stored.read_text(encoding="utf-8")
    _as_an_older_version_stored_it(out)
    source.write_text(SOUP, encoding="utf-8")
    _harvest(tmp_path / "a", out)
    assert len(list(out.iterdir())) == 2


def test_harvesting_again_repairs_broken_letters_and_labels(tmp_path):
    out = tmp_path / "out"
    _write(tmp_path / "a" / "notes.txt", TURKISH, "cp1254")
    _harvest(tmp_path / "a", out)
    garbled = TURKISH.encode("cp1254").decode("utf-8", errors="replace").strip()
    _as_an_older_version_stored_it(out, lambda text: text.replace(TURKISH.strip(), garbled))
    assert "\ufffd" in _body(next(out.iterdir()))
    _harvest(tmp_path / "a", out)
    assert [_body(p) for p in out.iterdir()] == [TURKISH.strip()]

    # 1.6.6 stored an interview's introduction as the person's own words.
    out = tmp_path / "out2"
    _write(
        tmp_path / "b" / "talk.txt", f"Atölye dar bir sokakta.\n\nInterviewer: Hangi fırça?\n\n{PERSON}: İnce olan.\n"
    )
    _harvest(tmp_path / "b", out, "interview")
    _as_an_older_version_stored_it(
        out, lambda text: text.replace("[ATTRIBUTION_UNKNOWN]: Atölye", "[TARGET_PRIMARY]: Atölye")
    )
    _harvest(tmp_path / "b", out, "interview")
    assert [_body(p).count("[TARGET_PRIMARY]: Atölye") for p in out.iterdir()] == [0]


def test_two_whatsapp_exports_have_the_same_name(tmp_path):
    out = tmp_path / "out"
    for folder, answer in (("a", "Çıtayı yonttum."), ("b", "Limon aldım.")):
        chat = f"[01/02/2026, 10:00] Can: Ne yaptın?\n[01/02/2026, 10:05] {PERSON}: {answer}\n"
        DialogueHarvester(output_dir=out, target_alias=PERSON).parse_file(_write(tmp_path / folder / "_chat.txt", chat))
    markdown, pairs = sorted(out.glob("*.md")), sorted(out.glob("dialogue_pairs_*.json"))
    assert len(markdown) == len(pairs) == 2
    for md in markdown:  # each chat finds its own pairs
        own = json.loads((out / f"dialogue_pairs_{md.stem[len('dialogue_') :]}.json").read_text(encoding="utf-8"))
        assert own[0]["target_response"] in md.read_text(encoding="utf-8")


def test_social_texts_with_the_same_name_are_kept(tmp_path):
    ingestor = SocialContextIngestor(PERSON, settings.get_target_dirs(PERSON))
    names = {
        ingestor.ingest_social_text_file(_write(tmp_path / f / "post.txt", t))["output_file"]
        for f, t in (("a", KITES), ("b", SOUP))
    }
    assert len(names) == 2


def test_revoking_one_of_two_leaves_the_other(tmp_path):
    dirs = settings.get_target_dirs(PERSON)
    for folder, text in (("a", KITES), ("b", SOUP)):
        _write(tmp_path / folder / "notes.txt", text)
        _harvest(tmp_path / folder, dirs.raw_data_dir)
    manager = SourceLifecycleManager(PERSON, dirs)
    manager.sync_manifest_with_disk()
    first, second = manager.list_sources()
    with pytest.raises(ValueError, match="2 sources"):
        manager.revoke_and_rebuild(file_name="notes.txt", rebuild=False)
    assert len(list(dirs.raw_data_dir.glob("*.md"))) == 2
    manager.revoke_and_rebuild(source_id=second["source_id"], rebuild=False)
    assert [p.name for p in dirs.raw_data_dir.glob("*.md")] == [first["file_name"]]
    manager.revoke_and_rebuild(file_name="notes.txt", rebuild=False)
    assert not list(dirs.raw_data_dir.glob("*.md"))
