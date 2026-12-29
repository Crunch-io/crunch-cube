# crunch-cube

`cr.cube`, an open source Python library that turns Crunch cube JSON responses into table-like numpy results. Published to PyPI and the private Nexus.

## Commands

Taken from CI (`.github/workflows/ci.yml`), `release.yml` and `tox.ini`. Run from the repository root.

- Setup: `pip install -e '.[testing]'`
- Test (all): `pytest`
- Test (focused): `pytest tests/unit/test_cubepart.py`
- Format check: `black . --check`
- Lint: `check-manifest && flake8 --extend-exclude=.venv,build,dist,.tox .`
- Type check: `mypy ./src/cr/ --ignore-missing-imports`
- Build: `uv build --python 3.11`

CI runs `tox -e formatter`, `tox -e lint`, `tox -e typechecker` and `tox`. It pins `flake8==5.0.4` and `mypy==1.11`.

## Conventions

- Language and runtime versions: Python 3.9 to 3.12 (CI matrix).
- Code style: `black` for formatting, `flake8` for lint.
- Layout: library code in `src/cr/cube/`; tests in `tests/unit/` and `tests/integration/`, with data in `tests/fixtures/` and `tests/expectations/`.
- Branch names: start with the Jira key, for example `AT-1234-short-description`.
- Worktrees: one per branch, in `../crunch-cube.worktrees/<branch>`, created with `git worktree add`. Never switch a checkout's branch to start other work.
- Each worktree has its own virtual environment. An editable install points at one worktree only, so do not share one.
- Commit messages: `KEY-1234: what changed`.
- AI attribution: off. `.claude/settings.json` sets `attribution.commit` and `attribution.pr` to empty strings on purpose, so Claude Code adds no `Co-Authored-By` line to commits and no footer to pull requests. Do not add them by hand.
- Pull requests: target `master` and follow `.github/pull_request_template.md`.
- Pull request title: it becomes a line in the release notes, so write it as one.
- Pull request label: exactly one of `bug`, `enhancement`, `documentation`, `maintenance`, `breaking-change` or `skip-changelog`.

The next three sections and the type, string and path rules apply to new and changed code. Do not rewrite existing code only to match them.

- All function signatures require type hints
- f-strings for formatting
- `pathlib.Path` not `os.path`

## Type Hints

- Python 3.9 must work: use `X | None` only in files that start with `from __future__ import annotations`; elsewhere use `Optional[X]`
- `list[str]` not `List[str]`
- `TypedDict` for complex dict shapes
- `Protocol` for structural typing

## Testing

- pytest
- `test_{what}_{condition}_{expected}` naming
- Assert specific values
- Mock at system boundaries
- Coverage must stay at 100%: `pytest --cov=src --cov-report=term-missing`

## What to Avoid

- Relative imports
- print() for logging (use logging module)
- Mutable default arguments
- Bare except clauses
- time.sleep() in tests

## Landmines

- `check-manifest` fails if a tracked file is neither in the source distribution nor listed under `[check-manifest]` in `setup.cfg`.
- Pre-commit runs `ruff`, but CI checks `black` and `flake8`. CI decides.
- The pre-commit `giticket` hook looks for 8 or more digits, so it does not add Jira keys. Write the key yourself.
- `flake8` settings differ between `.flake8` and `setup.cfg`.
- `.python-version` lists versions older than the CI matrix, so `uv build` needs `--python`.
- The version comes from the git tag (`setuptools-scm`). Never write a version number in the source; an uninstalled tree reports `0+unknown`.
- `HISTORY.md` is frozen at 3.3.12. Do not add release entries; the notes live on GitHub Releases.

## Delivery mode

Mode: `human-merge` (also set in `.crunch/agent.yml`).

- Who merges: a person, by hand.
- How releases happen: see [RELEASING.md](RELEASING.md). A person tags `master` with `vX.Y.Z` and publishes a GitHub release from that tag. A tag alone releases nothing.
- `release.yml` then requires a successful CI push run on that commit, builds once, and publishes to TestPyPI, PyPI and the Nexus `production`, `unstable`, `devel` and `stable` repositories.
- A version published to PyPI cannot be replaced; fix it with a new patch version.
- The agent stops at a pull request with passing checks. It never merges, enables auto-merge, tags, releases or deploys. The one exception: when a person types `/crunch-release`, it tags and publishes a release after they confirm the version.

## Definition of done overrides

Adds to `crunch-definition-of-done`:

- Tests are added or updated.
