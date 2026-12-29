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
- Pull requests: target `master` and follow `.github/pull_request_template.md`.
- Pull request title: it becomes a line in the release notes, so write it as one.
- Pull request label: exactly one of `bug`, `enhancement`, `documentation`, `maintenance`, `breaking-change` or `skip-changelog`.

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
