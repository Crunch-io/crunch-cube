# Releasing cr.cube

## Summary

The package version is the git tag. To release, push a `vX.Y.Z` tag and publish a
GitHub release from it. The release workflow builds the package once and publishes
the same files to PyPI and to the private Nexus. No version-bump commit is needed.

## How to release

1. Make sure `HISTORY.md` describes the changes and is merged to `master`.
2. Create the release on GitHub (**Releases → Draft a new release**), choosing
   **Create new tag on publish** with a tag named `vX.Y.Z` (for example `v3.4.0`)
   targeting `master`, or select an existing tag. Pre-releases use PEP 440
   suffixes: `v3.4.0rc1`, `v3.4.0a1`, `v3.4.0b1`.
3. Click **Publish release**. The `Release cr.cube` workflow starts.
4. Check the workflow run: all three jobs (`build`, `pypi`, `nexus`) must be green.

## Spec

### Versioning

- Single source of truth: the git tag. `setuptools-scm` (declared in
  `pyproject.toml`) turns tag `vX.Y.Z` into package version `X.Y.Z`.
- `cr.cube.__version__` is read from the installed package metadata
  (`importlib.metadata`). It is no longer written in `src/cr/cube/__init__.py`.
- A source tree that is not installed reports `0+unknown`.
- Builds from commits after a tag get a development version such as
  `3.4.1.dev3+g1a2b3c4`. These are never published: the workflow only runs for
  tags.

### Trigger

| Event | Behaviour |
| --- | --- |
| `release: published` | Releases the tag of the published release. |
| `workflow_dispatch` (input `tag`) | Re-runs the release for an existing tag, for example after a failed publish job. |

Creating a tag alone does nothing; the release is the trigger. Draft releases do
not trigger the workflow until published.

### Jobs

1. **build** (`ubuntu-latest`)
   - Rejects tag names that do not match `vX.Y.Z` with an optional `a|b|rc` suffix.
   - Checks out the tag with full history (setuptools-scm needs it).
   - Builds sdist and wheel once with `uv build`.
   - Fails if the built filenames do not carry exactly the tag's version, or if
     `dist/` holds anything other than one sdist and one wheel.
   - Uploads `dist/` as a workflow artifact.
2. **pypi** (`ubuntu-latest`, needs `build`)
   - Publishes the artifact to TestPyPI, then PyPI, with `uv publish`.
   - Uses `--check-url`, so files already on the index are skipped and a re-run
     does not fail on duplicates.
3. **nexus** (`self-hosted`, needs `pypi`)
   - Publishes the same artifact to the `production`, `unstable`, `devel` and
     `stable` repositories on `nexus.dev.crint.net` with `uv publish`.
   - Runs on the self-hosted runner because Nexus is only reachable internally.

The same files are published everywhere; nothing is rebuilt per target.

### Secrets

| Secret | Used by |
| --- | --- |
| `TESTPYPI_APIKEY` | `pypi` job, TestPyPI |
| `PYPI_APIKEY` | `pypi` job, PyPI |
| `NEXUS_USER`, `NEXUS_PASSWORD` | `nexus` job |

### Failure and re-run

- `build` fails: nothing is published. Fix the cause and re-run (a tag mismatch
  means the release must be recreated from a corrected tag).
- `pypi` fails: nothing reaches Nexus. Re-run the failed jobs; already-uploaded files
  are skipped.
- `nexus` fails part-way: some Nexus repositories may already hold the version.
  Nexus hosted repositories normally reject re-uploads, so re-running the job
  will fail on the repositories that succeeded. Either delete the version from
  those repositories first or publish the remaining ones by hand.
- A published version cannot be replaced on PyPI. To fix a bad release, publish a
  new patch version.

### Out of scope

- Writing `HISTORY.md`: still done by hand in the PRs that change behaviour.
- Building or uploading dependency wheels to Nexus (the previous workflow ran
  `pip wheel . numpy==1.23.5` and uploaded every wheel it produced).
