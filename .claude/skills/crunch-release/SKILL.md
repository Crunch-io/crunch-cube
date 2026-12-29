---
name: crunch-release
description: Releases a new version of cr.cube by tagging master and publishing a GitHub release, after the person confirms. Use when a person types /crunch-release.
argument-hint: "[version, for example 3.4.0 or 3.4.0rc1]"
disable-model-invocation: true
---

# Release cr.cube

Follows [RELEASING.md](../../../RELEASING.md). Read it and `.github/workflows/release.yml` first. If they disagree with this skill, stop and say so.

Publishing sends the package to PyPI and Nexus. **A version on PyPI cannot be replaced.** Nothing is tagged, pushed or published until the person confirms at step 4.

Requested version: $ARGUMENTS

## 1. Check the starting point

Release from the worktree that has `master` checked out (`git worktree list`). Never switch another worktree to `master`; if none has it, ask before adding one.

Run these in that worktree and stop at the first problem:

- `git status --porcelain` is empty.
- `git fetch origin --tags`, then the current branch is `master` and `HEAD` equals `origin/master`. Do not switch or pull without asking.
- A successful CI push run exists on that commit: `gh run list --workflow ci.yml --commit "$(git rev-parse HEAD)" --json status,conclusion,event`. A pull request run does not count.

## 2. Review what is in the release

- Last tag: `git tag --sort=-v:refname | head -1`.
- Merged pull requests since then: `git log <last-tag>..HEAD --merges --oneline`, then `gh pr view <number> --json title,labels` for each.
- Flag pull requests with no label, more than one of the release labels, or a title that reads badly as a release note. The person fixes them or accepts them.
- If there is nothing new since the last tag, stop.

## 3. Choose the version

Suggest one from the labels: `breaking-change` means a major bump, `enhancement` a minor, anything else a patch. The person chooses; never pick for them.

The tag must match `vX.Y.Z`, optionally followed by `a`, `b` or `rc` and a number. It must not exist already, locally or on `origin`.

## 4. Show the plan and wait

Show the version, the commit, the pull requests and the release notes preview:

```bash
gh api repos/{owner}/{repo}/releases/generate-notes -f tag_name=vX.Y.Z -f target_commitish=master -f previous_tag_name=<last-tag> --jq .body
```

Then show these commands and ask for a clear yes to this version. Add `--prerelease` for `a`, `b` or `rc`.

```bash
git tag -a vX.Y.Z -m "vX.Y.Z"
git push origin vX.Y.Z
gh release create vX.Y.Z --verify-tag --title "vX.Y.Z" --generate-notes
```

Anything other than a yes means stop.

## 5. Release and verify

1. Run the three commands in order. Stop at the first failure.
2. Watch the `Release cr.cube` workflow: find the run with `gh run list --workflow release.yml --limit 3`, check it is for this tag, then `gh run watch <id>`.
3. All three jobs (`build`, `pypi`, `nexus`) must be green.
4. In a new temporary virtual environment: `pip install --no-cache-dir cr_cube==X.Y.Z`.

## If something fails

Report the failing job and its log, then stop. Do not delete a tag or a release, move a tag, or re-run the workflow unless the person asks.

- `build` failed: nothing was published.
- `pypi` failed: nothing reached Nexus.
- `nexus` failed part-way: some repositories may already hold the version, so a plain re-run will fail. See RELEASING.md.

## Report

The version, commit, release link, each job's result and whether the install check passed. "Release published on GitHub" is not the same as "available on PyPI".
