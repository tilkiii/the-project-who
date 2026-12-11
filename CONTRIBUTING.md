# Contributing to who??

Thank you for your interest in contributing to **who??**! We welcome contributions to the digital-twin engine, source adapters and ingestion, and the literature research tools.

## Code of Conduct

This project adheres to the [Contributor Covenant](CODE_OF_CONDUCT.md). By participating, you are expected to uphold this code.

## Development Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/tilkiii/the-project-who.git
   cd the-project-who
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\activate
   ```

3. **Install the package in editable mode with development dependencies:**
   ```bash
   pip install -e ".[dev]"
   ```

4. **Install pre-commit hooks:**
   ```bash
   pre-commit install
   ```

5. **Install the repository git hooks** (commit message and pre-push guards):
   ```bash
   sh scripts/install-git-hooks.sh      # or, in PowerShell: ./scripts/install-git-hooks.ps1
   ```
   `commit-msg` rejects assistant/bot attribution lines in commit messages. `pre-push` blocks a push when a pushed commit has a foreign or bot author/committer identity (commits made in the GitHub web UI by the maintainer are accepted), when an existing `v*` release tag would be moved or deleted, when a new tag does not match `pyproject.toml`, `who.__version__` and `CHANGELOG.md`, or when the unit tests or ruff fail. The same metadata and release checks run in CI (`commit-hygiene.yml`, the `Release Preflight` job in `release.yml`).

   Release tags are immutable: once `vX.Y.Z` is on PyPI, a fix ships as a new patch version, never by moving the tag.

## Development Guidelines

- **Clean Namespace:** All core library logic must live inside `src/who/`. Import paths must always be `from who import ...` or `from who.submodule import ...`.
- **Epistemic Honesty:** All psychometric and behavioral profiling logic must enforce probabilistic bounds and evidence citation. Deterministic assertions without empirical support are rejected.
- **Code Style:** We use [Ruff](https://astral.sh/ruff) for linting and formatting. Run:
  ```bash
  ruff check src/who tests/ examples/
  ruff format src/who tests/ examples/
  ```
- **Type Annotations:** Annotate public function and method signatures with standard type hints.
- **Testing:** Add pytest test cases under `tests/` for any new engine or utility. Verify test suite passes:
  ```bash
  pytest
  ```

## Submitting Pull Requests

1. Fork the repo and create a topic branch from `main` (e.g. `feature/mcp-streaming` or `fix/vector-filter`).
2. Commit your changes with descriptive, conventional commit messages (`feat: ...`, `fix: ...`, `docs: ...`).
3. Ensure all tests and linters pass locally.
4. Push your branch to GitHub and open a Pull Request using the provided PR template.
