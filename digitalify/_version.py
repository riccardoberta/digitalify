"""Version of digitalify: ``MAJOR.MINOR.N``.

``MAJOR.MINOR`` comes from the latest git tag ``vMAJOR.MINOR`` and ``N`` is the
number of commits since that tag, so every commit has its own version.
Uncommitted changes add ``+dirty``.  Without a tag the base is ``0.0`` and
``N`` counts every commit.

In a git checkout (``pip install -e .``) the version is read from git; an
installed copy uses the version recorded when it was built.

This module imports nothing from the package, so ``setup.py`` can run it.
"""

from __future__ import annotations

import functools
import re
import subprocess
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
_TAG = re.compile(r"^v(\d+)\.(\d+)-(\d+)-g[0-9a-f]+(-dirty)?$")


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True,
                             timeout=10, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def version_from_git() -> str | None:
    """The version of the checkout this file lives in, or None outside git."""
    if not (_ROOT / ".git").exists():
        return None
    described = _git("describe", "--tags", "--long", "--dirty", "--match", "v[0-9]*.[0-9]*")
    m = _TAG.match(described or "")
    if m:
        major, minor, n, dirty = m.groups()
    else:
        n = _git("rev-list", "--count", "HEAD")
        if n is None:
            return None
        major, minor = "0", "0"
        dirty = _git("status", "--porcelain", "--untracked-files=no")
    return f"{major}.{minor}.{n}" + ("+dirty" if dirty else "")


@functools.cache
def get_version() -> str:
    """The version string (computed once per process)."""
    version = version_from_git()
    if version is not None:
        return version
    try:
        from importlib.metadata import version as installed
        return installed("digitalify")
    except Exception:
        return "0.0.0+unknown"
