"""1.5.5: every Python version advertised on PyPI is tested in CI."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_ci_covers_every_advertised_python_version():
    classifiers = set(re.findall(r"Python :: (3\.\d+)", (ROOT / "pyproject.toml").read_text(encoding="utf-8")))
    ci = ROOT / ".github" / "workflows" / "ci.yml"
    if not ci.exists():  # sdist has no .github
        return
    matrix = re.search(r"python-version: \[([^\]]+)\]", ci.read_text(encoding="utf-8")).group(1)
    assert classifiers <= set(re.findall(r"3\.\d+", matrix))
