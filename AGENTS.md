# crunch-cube

`cr.cube`, an open source Python library that turns Crunch cube JSON responses into table-like numpy results. Published to PyPI and the private Nexus.

## graphify

This project has a knowledge graph at graphify-out/ with god nodes, community structure, and cross-file relationships.

Rules:
- When graphify-out/graph.json exists, use the graph before your first grep, search or source-file read for a codebase question, and put this rule in every subagent prompt that explores code. For a precise structural lookup, run a terse `file:line` command — `graphify def NAME`, `graphify callers NAME` / `graphify callees NAME` (add `--depth 3` for callers of callers), `graphify chain FROM TO`, `graphify importers FILE`, `graphify tests NAME`, or `graphify outline FILE`; `callers` already cross-checks with rg, so do not grep again to confirm. Use `graphify query "<question>"` for a broad question about how a feature spans files. Read raw files only for the lines these commands point to. Use `graphify path "<A>" "<B>"` for relationships and `graphify explain "<concept>"` for focused concepts. When the answer is under a Markdown heading, `graphify section "<heading>"` prints that section's text, so the .md need not be opened. These return a scoped subgraph, usually much smaller than GRAPH_REPORT.md or raw grep output.
- If graphify-out/wiki/index.md exists, use it for broad navigation instead of raw source browsing.
- Read graphify-out/GRAPH_REPORT.md only for broad architecture review or when query/path/explain do not surface enough context.
- After modifying code, run `graphify update .` to keep the graph current (AST-only, no API cost).
- A committed graphify-out/graph.json is rewritten whole on every build, so a large diff to it in a pull request is expected. Do not flag it as churn or suggest skipping the graph rebuild or its hooks.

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

## Engineering Principles

Write code as if we will maintain it for years. Prefer clear, cohesive implementations over the quickest local patch, solve root causes, and leave the surrounding code easier to understand.
Think about features end to end before changing them. As relevant, trace the public API from the cube JSON through parsing, dimensions and measures to the returned arrays, including typing, error behavior, backwards compatibility and performance.
A feature is complete when its implementation, tests, documentation, error messages, and release note tell the same coherent story. Cover important edge cases and the user-visible behavior, not only the happy-path implementation.
Before finishing, review the diff from both a user's and a maintainer's perspective: does it fit existing design, is its behavior unsurprising, and would we be happy to support it long term?

## Conventions

- Language and runtime versions: Python 3.9 to 3.12 (CI matrix).
- Code style: CI checks `black` and `flake8`; pre-commit also runs `ruff-format` and `ruff`. Code must pass CI.
- Layout: library code in `src/cr/cube/`; tests in `tests/unit/` and `tests/integration/`, with data in `tests/fixtures/` and `tests/expectations/`.
- Branch names: start with the Jira key, for example `AT-1234-short-description`.
- Worktrees: one per branch, in `../crunch-cube.worktrees/<branch>`, created with `git worktree add`. Never switch a checkout's branch to start other work.
- Each worktree has its own virtual environment, created by `bash .crunch/setup-worktree.sh`. An editable install points at one worktree only, so do not share one.
- In a worktree, run the commands above with its environment active: `source .venv/bin/activate && <command>`.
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

- Add tests for behaviour changes and keep affected code covered.
