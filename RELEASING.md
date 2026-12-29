# Releasing cr.cube

## Summary

The package version is the git tag. To release, push a `vX.Y.Z` tag and publish a
GitHub release from it. The release workflow builds the package once and publishes
the same files to PyPI and to the private Nexus. No version-bump commit is needed.

## How to release

The examples use `v3.4.0`; replace it with the version you are releasing.
Pre-releases use PEP 440 suffixes: `v3.4.0rc1`, `v3.4.0a1`, `v3.4.0b1`.

1. Make sure everything you want in the release is merged to `master`. Release notes
   are generated from the merged pull requests (see [Release notes](#release-notes)),
   so there is no changelog file to edit and no commit to make on `master`.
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
   not pushed. The same step on the website is described in
   [Using the GitHub website](#using-the-github-website).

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

### Using the GitHub website

The website does the same as the commands above, with one difference: it can create
the tag for you when you publish the release, so you do not need a local `git tag`
or `git push`.

**Release from a new tag (the usual case)**

1. Make sure everything you want in the release is merged to `master`.
2. Open the repository on GitHub and go to **Releases** (right-hand sidebar of the
   **Code** tab, or `https://github.com/Crunch-io/crunch-cube/releases`). The top
   entry shows the latest version, so you know the next one to use.
3. Click **Draft a new release**.
4. Open the **Choose a tag** dropdown, type the new tag (for example `v3.4.0`) and
   select **Create new tag: v3.4.0 on publish**. The tag name must be `vX.Y.Z`,
   optionally with an `a`, `b` or `rc` suffix; anything else makes the workflow fail
   at its first step.
5. Set **Target** to `master` (the tag will be created on its latest commit).
6. Enter the **Release title** (the tag name, `v3.4.0`) and click **Generate release
   notes**, then edit the notes if needed.
7. For an `a`/`b`/`rc` version tick **Set as a pre-release**. For a normal release
   leave **Set as the latest release** ticked.
8. Click **Publish release**. Do not use **Save draft**: a draft does not start the
   workflow until it is published.

**Release from a tag that already exists** (for example one pushed with
`git push origin v3.4.0`)

Follow the same steps, but in step 4 pick the existing tag from the dropdown. The
**Target** field is then not used.

**Watch the release**

1. Go to the **Actions** tab and open the latest **Release cr.cube** run (it starts
   within a few seconds of publishing).
2. All three jobs, `build`, `pypi` and `nexus`, must be green. Click a job to read
   its log; a red `build` job usually means a wrong tag name or a version mismatch.
3. Check the new version appears on the project's PyPI page.

**Re-run a failed release**

- Re-run only the failed jobs: open the failed run and click **Re-run failed jobs**
  (top right). This is the right choice when `pypi` or `nexus` failed.
- Or start a new run for an existing tag: **Actions → Release cr.cube → Run
  workflow**, keep the branch as `master`, type the tag (for example `v3.4.0`) in
  the **tag** box and click **Run workflow**. The workflow file must already be on
  `master`.

**Fix a wrong release**

On the **Releases** page, open the release and use the delete (trash) button to
remove the release. This does not delete the tag; deleting a tag is easiest with
the git commands in the next section. Do this only if nothing was published to PyPI
or Nexus yet; otherwise release a new patch version.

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

## Release notes

Release notes are generated by GitHub from the pull requests merged since the
previous tag (`--generate-notes` on the command line, **Generate release notes** on
the website) and are stored on the GitHub release. Nothing is committed to the
repository for them. The notes are only as good as the PRs, so:

- Give every PR a title that reads well as a changelog line, for example
  `Fix pruning of empty numeric-array x MR vectors`. Ticket prefixes are fine.
- Add one label to each PR. `.github/release.yml` groups the notes by it:

  | Label | Section |
  | --- | --- |
  | `breaking-change` | Breaking changes |
  | `enhancement` | New features |
  | `bug` | Bug fixes |
  | `documentation` | Documentation |
  | `maintenance` | Maintenance |
  | any other / none | Other changes |
  | `skip-changelog` | left out of the notes |

- Before publishing, read the generated notes (on the website they are editable in
  the release form; with `gh`, add `--draft` and edit the draft) and fix wording.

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
   - Requires at least one successful CI run (`ci.yml`, push event) on the tagged
     commit, so a commit with red or missing CI cannot be released. It waits up to
     30 minutes if CI is still running, for example right after pushing the tag.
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
  means the release must be recreated from a corrected tag). If the CI gate failed,
  fix CI on that commit first; pull-request CI runs do not count, only the push run
  on `master` or on the tag.
- `pypi` fails: nothing reaches Nexus. Re-run the failed jobs; already-uploaded files
  are skipped.
- `nexus` fails part-way: some Nexus repositories may already hold the version.
  Nexus hosted repositories normally reject re-uploads, so re-running the job
  will fail on the repositories that succeeded. Either delete the version from
  those repositories first or publish the remaining ones by hand.
- A published version cannot be replaced on PyPI. To fix a bad release, publish a
  new patch version.

### Out of scope

- A curated changelog file in the repository. `HISTORY.md` is frozen at 3.3.12; the
  notes of later versions live only on GitHub Releases.
- Building or uploading dependency wheels to Nexus (the previous workflow ran
  `pip wheel . numpy==1.23.5` and uploaded every wheel it produced).
