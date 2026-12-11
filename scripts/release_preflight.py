"""Release preflight: refuse a release tag that cannot be published cleanly.

Checks, for tag vX.Y.Z:
* the tag version equals the version in pyproject.toml and src/who/__init__.py;
* CHANGELOG.md has a "## [X.Y.Z]" heading;
* (unless --skip-pypi) X.Y.Z is not on PyPI yet. Published versions and their
  tags are immutable: a fix needs a new patch version, never a moved tag.

Files are read from the working tree, or from a commit with --rev.

Usage:
    python scripts/release_preflight.py vX.Y.Z [--rev SHA] [--skip-pypi]
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

PACKAGE = "the-project-who"
PYPI_JSON = "https://pypi.org/pypi/{package}/{version}/json"
TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)$")


def read_file(path: str, rev: str | None) -> str:
    if rev:
        return subprocess.run(
            ["git", "show", f"{rev}:{path}"], check=True, capture_output=True, text=True, encoding="utf-8"
        ).stdout
    return Path(path).read_text(encoding="utf-8")


def pyproject_version(text: str) -> str | None:
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else None


def package_version(text: str) -> str | None:
    m = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1) if m else None


def changelog_has(text: str, version: str) -> bool:
    return re.search(rf"^##\s*\[?{re.escape(version)}\]?(\s|$)", text, re.MULTILINE) is not None


def on_pypi(version: str) -> bool:
    try:
        with urllib.request.urlopen(PYPI_JSON.format(package=PACKAGE, version=version), timeout=30):  # noqa: S310
            return True
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return False
        raise


def preflight_problems(tag: str, pyproject: str, init: str, changelog: str) -> list[str]:
    m = TAG_RE.match(tag)
    if not m:
        return [f"tag {tag!r} is not of the form vX.Y.Z"]
    version = m.group(1)
    problems = []
    pv, iv = pyproject_version(pyproject), package_version(init)
    if pv != version:
        problems.append(f"tag {tag} does not match pyproject.toml version {pv}")
    if iv != version:
        problems.append(f"tag {tag} does not match src/who/__init__.py __version__ {iv}")
    if not changelog_has(changelog, version):
        problems.append(f"CHANGELOG.md has no '## [{version}]' heading")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Release preflight checks")
    parser.add_argument("tag")
    parser.add_argument("--rev", default=None)
    parser.add_argument("--skip-pypi", action="store_true")
    args = parser.parse_args(argv)

    problems = preflight_problems(
        args.tag,
        read_file("pyproject.toml", args.rev),
        read_file("src/who/__init__.py", args.rev),
        read_file("CHANGELOG.md", args.rev),
    )
    m = TAG_RE.match(args.tag)
    if m and not args.skip_pypi and on_pypi(m.group(1)):
        problems.append(
            f"{PACKAGE} {m.group(1)} is already published on PyPI; tags are immutable, release a new patch version"
        )
    if problems:
        for p in problems:
            print(f"Release preflight FAILED: {p}", file=sys.stderr)
        return 1
    print(f"Release preflight passed for {args.tag}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
