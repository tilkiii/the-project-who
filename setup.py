"""Everything else is in pyproject.toml. This only copies the demo profile into the wheel, so that it exists once."""

import shutil
from pathlib import Path

from setuptools import setup
from setuptools.command.build_py import build_py

# Listed by name: another file that happens to lie in this folder must never reach a package.
DEMO_FILES = (
    "learned_skills/generated_mapping_skill.json",
    "raw_data/systems_doctrine.md",
    "vault/character.json",
    "vault/chroma/local_vector_index.json",
    "vault/chroma/vector_index_meta.json",
    "vault/concept_network.json",
    "vault/graph_metrics.json",
    "vault/knowledge_graph.json",
    "vault/mindset_summary.md",
)


class BuildWithDemo(build_py):
    def run(self):
        super().run()
        if self.editable_mode:
            return
        for name in DEMO_FILES:
            target = Path(self.build_lib) / "who" / "demo_profile" / "target_x" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(Path(__file__).parent / "profiles" / "target_x" / name, target)


setup(cmdclass={"build_py": BuildWithDemo})
