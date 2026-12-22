"""Loading of the person's own documents for the profile checks and the chat gate."""

from __future__ import annotations

from typing import List, Tuple

from who.utils.provenance import is_excluded_non_primary_corpus_file, parse_yaml_frontmatter_and_body


class CorpusDocumentsMixin:
    """Reads the profile's raw documents, leaving out files that are not the person's own words."""

    def _load_raw_documents(self) -> List[Tuple[str, str]]:
        """(file name, text) of each raw document, sorted by file name."""
        if not self.dirs.raw_data_dir.exists():
            return []
        raw_files = sorted(
            list(self.dirs.raw_data_dir.glob("*.md")) + list(self.dirs.raw_data_dir.glob("*.txt")),
            key=lambda p: p.name,
        )
        docs: List[Tuple[str, str]] = []
        for rf in raw_files:
            try:
                text = rf.read_text(encoding="utf-8").strip()
                if not text:
                    continue
                fm, _, _ = parse_yaml_frontmatter_and_body(text)
                is_excl, _ = is_excluded_non_primary_corpus_file(rf.name, fm)
                if is_excl:
                    continue
                docs.append((rf.name, text))
            except Exception:
                pass
        return docs
