# Release process

This describes how to cut a release of `qiskit-fermions`. It assumes push access to the
[upstream repository](https://github.com/Qiskit/qiskit-fermions) and that the `pypi` deployment
environment is configured for trusted publishing. The pattern follows Qiskit's.

Each minor version `X.Y` is a **series** of releases:

- a long-lived `stable/X.Y` branch, which receives backported fixes and publishes its own
  documentation to `stable/X.Y/` on the GitHub Pages site;
- a `X.Y.Z` tag per release, which is what actually triggers publication
  (`.github/workflows/release.yml`).

Only the **first** tag of a series is created on `main`, from the same commit as the `stable/X.Y`
branch. It may be a pre-release (`X.Y.0a1`, `X.Y.0rc1`) or the final `X.Y.0`. Every later tag of the
series (the final release after a pre-release, and every patch release) is created on `stable/X.Y`
only. See [Release notes](#release-notes) for what this means for `reno`.

## Cutting a new minor release (the first tag of a series)

### 1. Prepare the release commit

On a branch off `main`:

```bash
git fetch upstream --tags
make version-bump VERSION=X.Y.Z   # or X.Y.0rc1, X.Y.0a1, ...
```

This rewrites `python/qiskit_fermions/VERSION.txt`, the `[project]` version in `pyproject.toml` and
the `[workspace.package]` version in `Cargo.toml`, and refreshes `Cargo.lock`. **Stage `Cargo.lock`
as well**: it is committed, and `make lint` runs `cargo metadata --locked`, which fails if it
disagrees with `Cargo.toml`. It also reports on `earliest_version` in `releasenotes/config.yaml`,
which stays unchanged here, because the series has no tag yet (see
[`earliest_version`](#earliest_version)).

Sort the notes at the top level of `releasenotes/notes/` into series folders (see
[Where notes live](#where-notes-live)). Merge any open backport to the previous stable branch first,
so that its note is recognized as backported, then run:

```bash
make sort-release-notes   # ARGS=--dry-run to only print the moves; REMOTE=<name> if not upstream
```

Then add a `prelude` note in `releasenotes/notes/X.Y/`. This is the only release of a series whose
prelude is added on `main`.

Open a pull request and merge it. Note the resulting commit on `main`; every later step refers to it
as `$REL`.

### 2. Create the stable branch

```bash
git fetch upstream main
git branch stable/X.Y $REL
git push upstream stable/X.Y
```

Do this *before* pushing the tag. Pushing the branch is also what creates `stable/X.Y/` on the Pages
site: a tag push builds the documentation but deliberately does not publish it (see the ref-to-prefix
mapping in `.github/workflows/docs_deploy.yml`).

Update the backport target in `.mergify.yml` to the new branch.

### 3. Push the tag

```bash
git tag X.Y.Z $REL
git push upstream X.Y.Z
```

Verify `$REL` first: this triggers `release.yml`, which builds the wheels and sdist, **publishes to
PyPI, which cannot be undone**, and then creates the GitHub release. The GitHub release in turn
makes Zenodo archive the tagged source and mint a version DOI for it, which cannot be undone either.
Zenodo takes the record's metadata from `CITATION.cff` and its version from the tag. Expect
pre-releases to be archived as well: Zenodo documents no exception for them, and records for them
have been reported.

If only the GitHub release fails, the package is already on PyPI. Delete any draft release that the
job left behind and re-run the failed job; never re-tag.

At this point `X.Y.Z`, `main`, and `stable/X.Y` all point at the same commit.

The documentation that step 2 published was built before the tag existed, so its release notes page
files the new notes under "Upcoming release". Republish it now that the tag exists:

```bash
gh workflow run docs_deploy.yml --repo Qiskit/qiskit-fermions --ref stable/X.Y
```

### 4. Post-release housekeeping on `main`

In a follow-up pull request against `main` ("open development for X.Y+1"):

```bash
git fetch upstream --tags
make version-bump VERSION=X.Y+1.0.dev0   # e.g. 0.2.0.dev0; stage Cargo.lock
```

Fetch the tags first: this bump also sets `earliest_version` to the tag pushed in step 3.

## Later releases of a series (from `stable/X.Y`)

This covers the final release after a pre-release (e.g. `0.1.0` after `0.1.0rc1`) and every patch
release. `main` is not touched: its version and its `earliest_version` stay as they are.

### 1. Make sure the notes are in place

Every note of the release must be on `stable/X.Y`, normally because it came with its backport (see
[Backporting a fix](#backporting-a-fix)). The notes stay where the backports put them, at the top
level of `releasenotes/notes/`: a stable branch never moves its notes (see
[Where notes live](#where-notes-live)).

### 2. Prepare the release commit on `stable/X.Y`

On a branch off `stable/X.Y`:

```bash
git fetch upstream --tags
make version-bump VERSION=X.Y.Z   # stage Cargo.lock
```

This sets `earliest_version` to the first tag of the series, which it normally is already.

For a final release after a pre-release, also add its `prelude` note at the top level of
`releasenotes/notes/`. Add it on the stable branch **only**: a prelude added on `main` would also appear in the notes of
the next minor release (see [Release notes](#release-notes)). A patch release usually needs no
prelude.

Open a pull request against `stable/X.Y` and merge it. Note the resulting commit; the next step
refers to it as `$REL`.

### 3. Push the tag and republish the documentation

```bash
git tag X.Y.Z $REL
git push upstream X.Y.Z
gh workflow run docs_deploy.yml --repo Qiskit/qiskit-fermions --ref stable/X.Y
```

The same caution as for a new minor applies: the tag publishes to PyPI. The merge in step 2 already
published the documentation of `stable/X.Y`, but before the tag existed, which is why it is
republished.

## Release notes

Release notes are tracked with `reno` from the `0.1.0` release on. `reno` files a note under the
first release tag reachable from the commit that added the file, and it only knows the tags in the
history of the branch it builds. Moving a note into another directory never changes its release:
`reno` identifies a note by the hash suffix of its file name and follows renames.

Since later tags of a series exist on `stable/X.Y` only, the two kinds of branch show different
pages:

- **`stable/X.Y` is the record of its series.** Its release notes page shows every release of the
  series under its own heading.
- **`main` is a preview of the next minor release.** It never sees the later tags of a series, so it
  files their notes (backported fixes, for instance) under the next minor's first tag, and when the
  next stable branch is created from `main`, the notes come along. A fix that is backported to
  `X.Y.Z` is therefore also listed in the notes of the next minor release. Qiskit usually accepts
  the same duplication. It is harmless for a fix, but not for a prelude, which is why the prelude of
  a later release is added on the stable branch only.

### Where notes live

Every new note goes at the top level of `releasenotes/notes/`, a backported fix included, and the
backport copies it to the same path on the stable branch. Contributors never pick a folder.

Only `main` sorts notes into series folders, once per series, in step 1 of a new minor release.
`make sort-release-notes` moves each top-level note with `git mv`:

- into `releasenotes/notes/X.(Y-1)/`, the previous series, when the note also exists on
  `stable/X.(Y-1)`, because it was backported and first shipped in one of that series' patch
  releases;
- into `releasenotes/notes/X.Y/`, the new series, otherwise.

It reads the new series from `VERSION.txt` and the previous one from the release tags reachable
from `HEAD`, and looks the stable branch up on the remote, so fetch first.

A stable branch never moves its notes. Its backported notes stay at the top level, so their paths
differ from those on `main`. That is harmless: the folder never changes the release a note is filed
under, and when a later edit of a note (a typo fix, say) is backported, git's rename detection
applies it to the file at its top-level path. Qiskit lays out its notes the same way.

### `earliest_version`

`earliest_version` in `releasenotes/config.yaml` sets the oldest release that the notes page of a
branch includes. `make version-bump` sets it from the tags reachable from `HEAD`:

| Bump | `earliest_version` | Example |
|---|---|---|
| a dev version, opening development on `main` | the first tag of the newest earlier series | `0.3.0.dev0` gives `0.2.0rc1` |
| any other version of series `X.Y` | the first tag of series `X.Y` | `0.2.0` or `0.2.1` gives `0.2.0rc1` |
| no such tag is reachable | unchanged | the first tag of a new series |

So `main` shows the series that was branched off last and the upcoming release, and a stable branch
shows its own series. Both rules name the same tag for `main` and the newest stable branch, so a
change to the setting on `main` backports cleanly to that branch. This is what Qiskit does, with the
setting in its `.. release-notes::` directive rather than in the `reno` configuration.

The value must be a tag that is reachable from the branch being built. Otherwise the documentation
build fails outright with `ValueError: earliest-version set to unknown revision`. That is why the
tool only picks tags from the history of `HEAD`, and why you fetch the tags before a bump: a missing
tag leaves the value unchanged, and the tool says so.

## Backporting a fix

Label the pull request against `main` with `stable backport potential`. Mergify opens the backport
pull request against `stable/X.Y`, and `backport.yml` copies the labels and milestone across.

A backported fix **must carry its release note on the stable branch**, or the release that ships the
fix does not mention it. Add the note at the top level of `releasenotes/notes/`, like any other
note, in the pull request against `main`; the backport carries it over. On `main` the note is filed
under the next minor release (see [Release notes](#release-notes)), and when that release is
prepared, it is sorted into `releasenotes/notes/X.Y/` (see [Where notes live](#where-notes-live)).

## Why the ordering matters

Two constraints are easy to get wrong and neither fails loudly at the point of the mistake.

**`earliest_version` requires a reachable tag.** See [`earliest_version`](#earliest_version). The
first tag of a series is created from the same commit as `stable/X.Y`, so it is reachable from
`main` *and* from the stable branch, and both can use it.

**A publishable artifact must be built from the tag.** `python/qiskit_fermions/version.py` appends a
`+<sha>` local version identifier whenever `HEAD` carries no tag. PyPI rejects local version
identifiers, so never build and upload an artifact from the release branch before tagging.
`release.yml` checks out the tag, so the automated pipeline is unaffected.

## Verifying a release

- Wheel and sdist jobs green, and the GitHub release is marked as a pre-release only if the tag
  carries a pre-release suffix.
- `pip install qiskit-fermions==X.Y.Z` reports exactly `X.Y.Z`, with no `+<sha>` suffix.
- A Zenodo record for `X.Y.Z` exists, with the authors from `CITATION.cff` rather than GitHub's
  contributor list (Zenodo's fallback when it cannot read the file). If none appeared, check the
  Errors tab of the repository's entry in Zenodo's GitHub settings.
- That record is a new version of the existing project, not a separate one: it is listed on the page
  that [10.5281/zenodo.25013011](https://doi.org/10.5281/zenodo.25013011) resolves to. That DOI is
  shared by all releases, and it is the one that `CITATION.cff`, the README and the documentation
  cite.
- Documentation builds pass on both `main` and `stable/X.Y`, the release notes page of
  `stable/X.Y/` is headed `X.Y.Z` (after the republish), and `stable/X.Y/` appears on the Pages
  index. `main`'s page shows `X.Y.Z` only for the first tag of a series.

A locally built release notes page headed `0.0.0` just means the checkout has no tags; fetch them
(`git fetch --tags`) and rebuild.

<!-- vim: set tw=100: -->
