#!/usr/bin/env python3
# This code is a Qiskit project.
#
# (C) Copyright IBM 2026
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at https://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Sort the top-level release notes into their series folders.

New notes always go at the top level of ``releasenotes/notes/``, backported fixes included.  When
the first tag of series ``X.Y`` is prepared on ``main``, this moves each top-level note with
``git mv``:

* into the folder of the previous series, e.g. ``releasenotes/notes/0.4/``, when a note of the same
  name exists on that series' stable branch, because the note was backported and first shipped in
  one of its patch releases;
* into ``releasenotes/notes/X.Y/`` otherwise.

The series ``X.Y`` is read from ``python/qiskit_fermions/VERSION.txt`` (``X.Y.0.dev0`` before the
version bump, ``X.Y.0rc1`` or similar after it).  The previous series is the newest one with a
release tag reachable from ``HEAD``, and its stable branch is looked up on the remote given by
``--remote``, so fetch first.  The folder of a note never changes the release ``reno`` files it
under (see ``docs/release-process.md``).

Run via ``make sort-release-notes`` (``REMOTE=<name>`` selects the remote, ``upstream`` by default).
"""

import argparse
import os
import subprocess
import sys

from set_version import _PEP440, _series, reachable_release_tags

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERSION_TXT = os.path.join(ROOT_DIR, "python", "qiskit_fermions", "VERSION.txt")
NOTES_DIR = "releasenotes/notes"


def _git(*args: str) -> str:
    """Run a git command in the repository root and return its standard output."""
    return subprocess.run(
        ["git", "--no-pager", *args], cwd=ROOT_DIR, capture_output=True, text=True, check=True
    ).stdout


def current_series() -> tuple[int, int]:
    """Return the ``(major, minor)`` series of the version in ``VERSION.txt``."""
    with open(VERSION_TXT) as handle:
        version = handle.read().strip()
    if _PEP440.match(version) is None:
        raise SystemExit(f"error: {version!r} in VERSION.txt is not an accepted PEP 440 version")
    return _series(version)


def previous_series(target: tuple[int, int]) -> tuple[int, int]:
    """Return the newest series older than ``target`` that has a release tag reachable from HEAD."""
    older = [_series(tag) for tag in reachable_release_tags() if _series(tag) < target]
    if not older:
        raise SystemExit(
            "error: no release tag of an earlier series is reachable from HEAD; run "
            "`git fetch --tags` first"
        )
    return max(older)


def stable_note_names(ref: str) -> set[str]:
    """Return the file names of all notes on ``ref``, whatever folder they are in."""
    try:
        _git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}")
    except subprocess.CalledProcessError:
        raise SystemExit(f"error: {ref} does not exist; fetch it first") from None
    paths = _git("ls-tree", "-r", "--name-only", ref, NOTES_DIR).split()
    return {os.path.basename(path) for path in paths if path.endswith(".yaml")}


def top_level_notes() -> list[str]:
    """Return the tracked notes directly in ``releasenotes/notes/``, sorted by name."""
    paths = _git("ls-files", "--", f"{NOTES_DIR}/*.yaml").split()
    return sorted(path for path in paths if os.path.dirname(path) == NOTES_DIR)


def main() -> int:
    """Entry point: work out the destination of every top-level note and move it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--remote", default="upstream", help="remote with the stable branches")
    parser.add_argument("--dry-run", action="store_true", help="print the moves, change nothing")
    args = parser.parse_args()

    target = current_series()
    previous = previous_series(target)
    target_dir = f"{target[0]}.{target[1]}"
    previous_dir = f"{previous[0]}.{previous[1]}"
    stable_ref = f"{args.remote}/stable/{previous_dir}"
    backported = stable_note_names(stable_ref)

    notes = top_level_notes()
    if not notes:
        print(f"No notes at the top level of {NOTES_DIR}/.")
        return 0

    print(f"Notes also on {stable_ref} go into {previous_dir}/, all others into {target_dir}/.")
    for path in notes:
        name = os.path.basename(path)
        folder = previous_dir if name in backported else target_dir
        destination = f"{NOTES_DIR}/{folder}/{name}"
        print(f"{path} -> {destination}")
        if not args.dry_run:
            os.makedirs(os.path.join(ROOT_DIR, NOTES_DIR, folder), exist_ok=True)
            _git("mv", path, destination)
    if args.dry_run:
        print("Dry run: nothing was moved.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
