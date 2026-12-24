"""Shared helpers for the 1.4.3 maintenance tests (synthetic data only).

``run_in_tree`` executes a snippet in a fresh interpreter that imports TINTOlib
from a given source tree, so the published base and the candidate can be
compared without sharing modules. The base tree is read from ``E1_BASE_DIR``
(default: the ``base`` directory next to the candidate).
"""

from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATE_DIR = Path(__file__).resolve().parents[1]

_PREAMBLE = """
import sys
from pathlib import Path
import TINTOlib
_root = Path(TINTOlib.__file__).resolve().parents[1]
assert _root == Path(sys.argv[1]).resolve(), "TINTOlib imported from " + str(_root)
"""


def base_dir() -> Path:
    path = Path(os.environ.get("E1_BASE_DIR") or CANDIDATE_DIR.parent / "base")
    if not (path / "TINTOlib" / "__init__.py").is_file():
        raise unittest.SkipTest(f"HOLD_COVERAGE: base tree not available at {path}")
    return path.resolve()


def arial_available() -> bool:
    from PIL import ImageFont

    try:
        ImageFont.truetype("arial.ttf", 10)
    except OSError:
        return False
    return True


def popen_in_tree(tree, code, args, cwd):
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(tree), str(CANDIDATE_DIR / "tests")])
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["MPLBACKEND"] = "Agg"
    command = [sys.executable, "-c", _PREAMBLE + code, str(tree)] + [str(a) for a in args]
    return subprocess.Popen(
        command, cwd=str(cwd), env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )


def finish(process, timeout=1800):
    try:
        out, err = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate()
        raise
    if process.returncode != 0:
        raise AssertionError(f"Subprocess failed ({process.returncode}):\n{err[-4000:]}")
    return out


def run_in_tree(tree, code, args, cwd):
    """Run ``code`` with ``sys.argv[2:] == args``; raise with stderr on failure."""
    return finish(popen_in_tree(tree, code, args, cwd))


def synthetic_frame(n_samples, n_features, seed, *, target=False, prefix="f"):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.uniform(0.05, 0.95, size=(n_samples, n_features)),
        columns=[f"{prefix}{i}" for i in range(n_features)],
    )
    if target:
        frame["label"] = np.arange(n_samples) % 2
    return frame


def tree_bytes(root) -> dict:
    """Relative path -> bytes for every file under ``root``."""
    root = Path(root)
    return {
        p.relative_to(root).as_posix(): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file()
    }
