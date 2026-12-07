# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Check that the guide notebooks were executed in order from a fresh kernel.

The docs build does not execute notebooks (``nbsphinx_execute = "never"``), so the
hosted guides render whatever outputs are stored in the committed ``.ipynb``. A
notebook saved without executing it, or edited by hand, therefore publishes cells whose
output area is empty -- which is how qiskit-sqd#427 shipped a guide with three
cells missing their output.

Consecutive execution counts are the invariant worth enforcing. Requiring every code
cell to carry output would be wrong: a cell that only imports a module prints nothing,
and that empty output is correct. But a cell that *ran* always has a non-null
``execution_count``, whether or not it printed anything, so a notebook whose counts read
1, 2, 3, ... from top to bottom is one that was executed in order from a fresh kernel.

The kernel hands out one ever-increasing number per execution, so out-of-order counts
mean the stored outputs came from a session that did not run top to bottom -- re-run the
second of three cells and its count becomes 4. This script deliberately has no fix mode:
renumbering would make such a notebook indistinguishable from a fresh-kernel run, and
filling in a null count would mark a cell as executed when it never was.

What this does not catch: outputs deleted from a notebook whose counts were left alone.
Nothing in the stored format distinguishes that from a cell that genuinely printed
nothing, so it needs a reader's eye on the rendered page.

Usage (from the repo root):

    python tools/notebook_execution_counts.py [PATH ...]

With no PATH, every notebook under ``docs/`` is checked. Exits non-zero if any notebook
is not numbered consecutively.
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import warnings

import nbformat

# One guide declares nbformat 4.5 but predates its required per-cell "id". That is not
# this check's business, and the warning would be noise on every CI run.
warnings.filterwarnings("ignore", category=nbformat.warnings.MissingIDFieldWarning)

DEFAULT_ROOT = "docs"

# The directories that docs/conf.py's exclude_patterns keeps out of the Sphinx build.
_SKIPPED_DIRS = frozenset(
    {
        "_build",
        "_ecosystem_build",
        "_qiskit_build",
        "_pytorch_build",
        ".ipynb_checkpoints",
        "jupyter_execute",
    }
)


def _describe(notebook: nbformat.NotebookNode) -> str | None:
    """Return a complaint about this notebook's execution counts, or None if it is fine."""
    counts = [cell.execution_count for cell in notebook.cells if cell.cell_type == "code"]
    expected = list(range(1, len(counts) + 1))
    if counts == expected:
        return None
    if all(count is None for count in counts):
        return f"never executed: all {len(counts)} code cell(s) have a null execution count"
    unexecuted = [i for i, count in enumerate(counts, start=1) if count is None]
    if unexecuted:
        positions = ", ".join(str(i) for i in unexecuted)
        return (
            f"code cell(s) at position {positions} have a null execution count; counts are {counts}"
        )
    return f"execution counts are {counts}, expected {expected}"


def main() -> int:
    """Check notebook execution counts; return a process exit status."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        help=f"Notebooks or directories to check (default: {DEFAULT_ROOT}/).",
    )
    args = parser.parse_args()

    notebooks: list[pathlib.Path] = []
    for raw in args.paths or [DEFAULT_ROOT]:
        path = pathlib.Path(raw)
        notebooks.extend(sorted(path.rglob("*.ipynb")) if path.is_dir() else [path])
    # Checkpoints and build output hold stale copies of the guides, not guides of their
    # own: a local `tox -e docs` leaves one under docs/_build for every notebook.
    notebooks = [p for p in notebooks if not _SKIPPED_DIRS.intersection(p.parts)]

    if not notebooks:
        print("ERROR: no notebooks found.", file=sys.stderr)
        return 1

    bad = []
    for path in notebooks:
        complaint = _describe(nbformat.read(str(path), as_version=4))
        if complaint is not None:
            bad.append((path, complaint))

    for path, complaint in bad:
        print(f"ERROR: {path}: {complaint}", file=sys.stderr)
    if bad:
        print(
            f"\n{len(bad)} of {len(notebooks)} notebook(s) are not numbered consecutively. "
            "Restart the kernel and run all cells, then save.",
            file=sys.stderr,
        )
        return 1
    print(f"OK: {len(notebooks)} notebook(s) numbered consecutively.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
