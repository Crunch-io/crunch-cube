# crunch-cube

`cr.cube`, an open source Python library that turns Crunch cube JSON responses into table-like numpy results. Published to PyPI and the private Nexus.

## Commands

Taken from CI (`.github/workflows/ci.yml`) and `tox.ini`. Run from the repository root.

- Setup: `pip install -e '.[testing]'`
- Test (all): `pytest`
- Test (focused): `pytest tests/unit/test_cubepart.py`
- Format check: `black . --check`
- Lint: `check-manifest && flake8 --extend-exclude=.venv,build,dist,.tox .`
- Type check: `mypy ./src/cr/ --ignore-missing-imports`
- Build: `make dist`

CI runs `tox -e formatter`, `tox -e lint`, `tox -e typechecker` and `tox`. It pins `flake8==5.0.4` and `mypy==1.11`.

## Conventions

- Language and runtime versions: Python 3.9 to 3.12 (CI matrix).
- Code style: `black` for formatting, `flake8` for lint.
- Layout: library code in `src/cr/cube/`; tests in `tests/unit/` and `tests/integration/`, with data in `tests/fixtures/` and `tests/expectations/`.
- Branch names: start with the Jira key, for example `AT-1234-short-description`.
- Commit messages: `KEY-1234: what changed`.
- Pull requests: target `master`.

## Landmines

- `check-manifest` fails if a tracked file is neither in the source distribution nor listed under `[check-manifest]` in `setup.cfg`.
- Pre-commit runs `ruff`, but CI checks `black` and `flake8`. CI decides.
- The pre-commit `giticket` hook looks for 8 or more digits, so it does not add Jira keys. Write the key yourself.
- `flake8` settings differ between `.flake8` and `setup.cfg`.
- `.python-version` lists versions older than the CI matrix.
- `__version__` in `src/cr/cube/__init__.py` is rewritten from the tag when a release is built.

## Delivery mode

Mode: `human-merge` (also set in `.crunch/agent.yml`).

- Who merges: a person, by hand.
- How releases happen: a person creates a GitHub release with a `vX.Y.Z` tag, and `.github/workflows/release.yml` publishes to TestPyPI, PyPI and Nexus.
- The agent stops at a pull request with passing checks. It never merges, enables auto-merge, tags, releases or deploys.

## Definition of done overrides

Adds to `crunch-definition-of-done`:

- None.
