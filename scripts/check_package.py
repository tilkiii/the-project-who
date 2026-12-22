"""Check the built sdist and wheel the way a user meets them: install the wheel and use it outside the repository.

Usage:
    python scripts/check_package.py dist
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import venv
import zipfile
from pathlib import Path

ALLOWED_PROFILE_FILES = {
    "profiles/.gitkeep",
    "profiles/target_x/learned_skills/generated_mapping_skill.json",
    "profiles/target_x/raw_data/systems_doctrine.md",
    "profiles/target_x/vault/character.json",
    "profiles/target_x/vault/chroma/local_vector_index.json",
    "profiles/target_x/vault/chroma/vector_index_meta.json",
    "profiles/target_x/vault/concept_network.json",
    "profiles/target_x/vault/graph_metrics.json",
    "profiles/target_x/vault/knowledge_graph.json",
    "profiles/target_x/vault/mindset_summary.md",
}
PERSON = "Demo Person"
TEXTS = {
    "english.md": "I require an independent audit before any agreement.\n\nI never rent spare rooms.\n",
    "turkish.md": "Tropikal ağaç asla kullanmam.\n\nYerli ceviz ağacı kullanırım.\n",
}
EXPECTED = {
    "Requires an independent audit before any agreement": "SUPPORTED",
    "Rents spare rooms": "CONTRADICTED_BY_CORPUS",
    "Tropikal ağaç kullanır": "CONTRADICTED_BY_CORPUS",
    "Yerli ceviz ağacı kullanır": "SUPPORTED",
    "Collects old coins": "UNSUPPORTED",
}
EXPLAIN = """
import json, sys
from who.config import settings
from who.engine.explainability_engine import ExplainabilityEngine
person, claims = json.loads(sys.argv[1])
engine = ExplainabilityEngine(person, settings.get_target_dirs(person))
print("RESULT " + json.dumps({c: engine.explain_claim(c)["evidence_alignment_status"] for c in claims}))
"""


def sdist_problems(names: list[str]) -> list[str]:
    """Problems with the file list of the sdist. No profile except the fictional demo may be in it."""
    files = [n.split("/", 1)[1] for n in names if "/" in n]
    problems = [] if "tests/conftest.py" in files else ["tests/conftest.py is missing from the sdist"]
    for f in files:
        if f.startswith("profiles/") and "." in f.rsplit("/", 1)[-1] and f not in ALLOWED_PROFILE_FILES:
            problems.append(f"unexpected file under profiles/: {f}")
    return problems


def wheel_problems(names: list[str]) -> list[str]:
    """The wheel holds the whole demo profile and no other one."""
    prefix = "who/demo_profile/"
    wanted = {f.replace("profiles/", prefix, 1) for f in ALLOWED_PROFILE_FILES if "target_x" in f}
    found = {n for n in names if n.startswith(prefix) and not n.endswith("/")}
    return [f"missing in the wheel: {n}" for n in sorted(wanted - found)] + [
        f"unexpected file in the wheel: {n}" for n in sorted(found - wanted)
    ]


def use_wheel(wheel: Path, work: Path) -> list[str]:
    """Install the wheel into a new environment, build a small profile and ask about it."""
    env = {k: v for k, v in os.environ.items() if not k.endswith("_API_KEY") and k != "PYTHONPATH"}
    env.update(
        PROFILES_DIR=str(work / "profiles"), WHO_PROVIDER="offline", WHO_NON_INTERACTIVE="1", PYTHONIOENCODING="utf-8"
    )
    venv.create(work / "venv", with_pip=True)
    bin_dir = work / "venv" / ("Scripts" if os.name == "nt" else "bin")
    python, who_twin = str(bin_dir / "python"), str(bin_dir / "who-twin")

    def run(*command: str) -> str:
        done = subprocess.run(command, cwd=work, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if done.returncode:
            raise RuntimeError(f"{' '.join(command[:3])} exited with {done.returncode}:\n{done.stdout}\n{done.stderr}")
        return done.stdout

    (work / "texts").mkdir()
    for name, text in TEXTS.items():
        (work / "texts" / name).write_text(text, encoding="utf-8")
    problems = []
    try:
        run(python, "-m", "pip", "install", "-q", "--disable-pip-version-check", str(wheel))
        version, shown = wheel.name.split("-")[1], run(who_twin, "--version")
        if version not in shown.split() and f"v{version}" not in shown.split():
            problems.append(f"who-twin --version prints {shown.strip()!r}, the wheel is {version}")
        run(who_twin, "harvest", "--target", PERSON, "--docs-dir", "texts", "--authorship", "self")
        run(who_twin, "learn", "--target", PERSON)
        run(who_twin, "build-vault", "--target", PERSON)
        out = run(python, "-c", EXPLAIN, json.dumps([PERSON, list(EXPECTED)]))
        run(who_twin, "demo")
        demo = run(who_twin, "explain", "--target", "Target X", "--claim", "Prioritizes empirical verification")
        # 1.7.0 shows the answer in words ("Answer  Supported") and passage counts instead of the status code.
        if not re.search(r"Answer\s+Supported\b", demo) or not re.search(r"Evidence\s+[1-9]\d* passages? for", demo):
            problems.append(f"explain on the demo profile does not find support:\n{demo}")
    except RuntimeError as exc:
        return [*problems, str(exc)]
    got = json.loads(next(line for line in out.splitlines() if line.startswith("RESULT "))[len("RESULT "):])
    problems += [f"{claim!r} is {got[claim]}, expected {want}" for claim, want in EXPECTED.items() if got[claim] != want]
    return problems


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        print(__doc__, file=sys.stderr)
        return 2
    dist = Path(args[0]).resolve()
    sdists, wheels = sorted(dist.glob("*.tar.gz")), sorted(dist.glob("*.whl"))
    if len(sdists) != 1 or len(wheels) != 1:
        problems = [f"expected one sdist and one wheel in {dist}, found {len(sdists)} and {len(wheels)}"]
    else:
        with tarfile.open(sdists[0], "r:gz") as tf:
            problems = sdist_problems(tf.getnames())
        with zipfile.ZipFile(wheels[0]) as zf:
            problems += wheel_problems(zf.namelist())
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            problems += use_wheel(wheels[0], Path(tmp))
    for p in problems:
        print(f"Package check FAILED: {p}", file=sys.stderr)
    if problems:
        return 1
    print(f"{wheels[0].name} installs and works.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
