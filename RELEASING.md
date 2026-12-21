# Releasing cr.cube

## Summary

The package version is the git tag. To release, push a `vX.Y.Z` tag and publish a
GitHub release from it. The release workflow builds the package once and publishes
the same files to PyPI and to the private Nexus. No version-bump commit is needed.

## How to release

The examples use `v3.4.0`; replace it with the version you are releasing.
Pre-releases use PEP 440 suffixes: `v3.4.0rc1`, `v3.4.0a1`, `v3.4.0b1`.

1. Make sure `HISTORY.md` describes the changes and is merged to `master`.
2. Update your local `master` and check the latest tag, so you pick the next version:

   ```bash
   git checkout master
   git pull origin master
   git fetch --tags
   git tag --sort=-v:refname | head -3
   ```

3. Create the tag on the commit you want to release (the tip of `master`) and push it.
   An annotated tag is preferred; a lightweight tag also works.

   ```bash
   git tag -a v3.4.0 -m "v3.4.0"
   git push origin v3.4.0
   ```

   Pushing the tag runs CI but does not release anything.

4. Create the GitHub release from the tag. This is what starts the release workflow.

   ```bash
   gh release create v3.4.0 --verify-tag --title "v3.4.0" --generate-notes
   ```

   Add `--prerelease` for `a`/`b`/`rc` versions. `--verify-tag` aborts if the tag was
   not pushed. In the web UI the same step is **Releases → Draft a new release →
   Choose a tag → Publish release**.

5. Watch the `Release cr.cube` workflow; all three jobs (`build`, `pypi`, `nexus`)
   must be green.

   ```bash
   gh run watch "$(gh run list --workflow release.yml --limit 1 --json databaseId --jq '.[0].databaseId')"
   ```

6. Confirm the published version, for example
   `pip install --no-cache-dir cr_cube==3.4.0` in a clean environment.

Shortcut: `gh release create v3.4.0 --target master --title "v3.4.0" --generate-notes`
creates the tag on GitHub and the release in one step, so steps 3 and 4 are not
needed. Use it only when `master` is exactly the commit you want to release.

### Fixing a wrong tag

Only before the release is published (nothing is on PyPI or Nexus yet):

```bash
git tag -d v3.4.0                 # delete locally
git push origin :refs/tags/v3.4.0 # delete on GitHub
```

Then recreate the tag on the right commit. Once a release has been published to PyPI,
the version cannot be reused: release a new patch version instead.

### Re-running a failed release

```bash
gh workflow run release.yml -f tag=v3.4.0
```

(Or **Actions → Release cr.cube → Run workflow** and enter the tag.) The workflow file
must already be on `master` for this to work.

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
