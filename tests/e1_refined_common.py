"""Stand-in for the MPI hill climbing, shared by the REFINED temporary-file tests."""

from __future__ import annotations

import pickle
import subprocess

import numpy as np
import pandas as pd

OPTIONS = ("--init", "--mapping", "--evolution", "--num")

# Captured at import, before any test patches it: patching "TINTOlib.refined.subprocess.run"
# replaces the function for the whole process, including numpy and joblib.
REAL_RUN = subprocess.run


def is_hill_climbing(command) -> bool:
    return isinstance(command, (list, tuple)) and all(name in command for name in OPTIONS)


def options(command) -> dict:
    return {name: command[command.index(name) + 1] for name in OPTIONS}


def fake_hill_climbing(*popenargs, **kwargs):
    """Write the mapping the real script would write for zero swaps.

    Any command other than the MPI hill climbing goes to the real ``subprocess.run``.
    """
    command = popenargs[0] if popenargs else kwargs.get("args")
    if not is_hill_climbing(command):
        return REAL_RUN(*popenargs, **kwargs)
    opts = options(command)
    with open(opts["--init"], "rb") as handle:
        gene_names, _dist, init_map = pickle.load(handle)
    grid = np.char.strip(init_map.astype(str), "F").astype(int)
    coords = np.array([[axis[0] for axis in np.where(grid == i)] for i in range(len(gene_names))])
    with open(opts["--mapping"], "wb") as handle:
        pickle.dump([gene_names, coords, grid], handle)
    pd.Series([0.0]).to_csv(opts["--evolution"])
    return subprocess.CompletedProcess(command, 0, "", "")
