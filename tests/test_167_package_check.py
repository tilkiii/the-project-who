"""1.6.7: the built package is checked before a release, and a release needs green checks on main."""

import importlib.util
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_package.py"
WORKFLOWS = ROOT / ".github" / "workflows"

pytestmark = pytest.mark.skipif(not SCRIPT.exists() or not WORKFLOWS.exists(), reason="the sdist has no scripts or .github")


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_package", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_a_clean_sdist_has_no_problem(check):
    names = ["pkg-1", "pkg-1/tests/conftest.py", "pkg-1/profiles/target_x", *(f"pkg-1/{f}" for f in check.ALLOWED_PROFILE_FILES)]
    assert check.sdist_problems(names) == []


def test_a_real_profile_in_the_sdist_is_refused(check):
    problems = check.sdist_problems(["pkg-1/tests/conftest.py", "pkg-1/profiles/real_person/raw_data/a.md"])
    assert problems == ["unexpected file under profiles/: profiles/real_person/raw_data/a.md"]


def test_a_missing_conftest_is_reported(check):
    assert check.sdist_problems(["pkg-1/README.md"]) == ["tests/conftest.py is missing from the sdist"]


def test_the_release_waits_only_for_workflows_that_run_on_every_push():
    release = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    required = re.search(r"for workflow in ([^;]+); do", release).group(1).split()
    assert "ci.yml" in required
    for name in required:
        triggers = (WORKFLOWS / name).read_text(encoding="utf-8").split("\njobs:")[0]
        assert re.search(r"push:\s+branches: \[main\]", triggers), name
        assert "paths" not in triggers, name


def test_the_wheel_gets_exactly_the_demo_files(check):
    """setup.py copies the demo into the wheel; its list, the sdist list and the files in git must agree."""
    listed = set(re.findall(r'^    "(.+)",$', (ROOT / "setup.py").read_text(encoding="utf-8"), re.M))
    assert {f"profiles/target_x/{f}" for f in listed} == {f for f in check.ALLOWED_PROFILE_FILES if "target_x" in f}
    assert all((ROOT / "profiles" / "target_x" / f).is_file() for f in listed)
    wheel = [f"who/demo_profile/target_x/{f}" for f in listed]
    assert check.wheel_problems(wheel) == []
    assert check.wheel_problems(wheel[1:] + ["who/demo_profile/real_person/a.md"]) == [
        f"missing in the wheel: {wheel[0]}",
        "unexpected file in the wheel: who/demo_profile/real_person/a.md",
    ]
