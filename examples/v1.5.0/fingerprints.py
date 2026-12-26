"""Hash the synthetic images of ten encoders, to compare two versions of TINTOlib.

    python fingerprints.py runs/fingerprints_1.4.3.json     # with TINTOlib 1.4.3 installed
    python fingerprints.py runs/fingerprints_1.5.0.json     # with the release candidate installed

Only arguments that exist in both versions are used. Run both on the same computer and with the
same versions of NumPy, SciPy and scikit-learn: another numerical library can change the last
decimals. REFINED and SuperTML are not included because they need MPI and the Arial font.
"""

import hashlib
import json
import platform
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.datasets import load_wine

from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.deepInsight import DeepInsight
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.fotomics import Fotomics
from TINTOlib.igtd import IGTD
from TINTOlib.tinto import TINTO

COMMON = {"problem": "classification", "format": "both"}
ENCODERS = {
    "TINTO": lambda: TINTO(random_seed=42, **COMMON),
    "TINTO with blur": lambda: TINTO(blur=True, random_seed=42, **COMMON),
    "IGTD": lambda: IGTD(random_seed=42, **COMMON),
    "DeepInsight": lambda: DeepInsight(random_seed=42, **COMMON),
    "Fotomics": lambda: Fotomics(random_seed=42, **COMMON),
    "Clusters": lambda: Clusters(n_clusters=9, random_seed=42, **COMMON),
    "BarGraph": lambda: BarGraph(**COMMON),
    "DistanceMatrix": lambda: DistanceMatrix(**COMMON),
    "Combination": lambda: Combination(**COMMON),
    "BIE": lambda: BIE(**COMMON),
    "FeatureWrap": lambda: FeatureWrap(**COMMON),
}


def content_hash(arrays):
    """SHA-256 of the shape, dtype and values of several arrays, in order."""
    found = hashlib.sha256()
    for array in arrays:
        array = np.ascontiguousarray(array)
        found.update(f"{array.shape}{array.dtype.str}".encode())
        found.update(array.tobytes())
    return found.hexdigest()


def read_png(path):
    with Image.open(path) as image:
        return np.asarray(image)


def main(destination):
    frame = load_wine(as_frame=True).frame
    train, new = frame.iloc[::2], frame.iloc[1::2]
    png, npy = {}, {}
    with tempfile.TemporaryDirectory() as folder:
        for name, build in ENCODERS.items():
            encoder = build()
            encoder.fit(train)
            output = Path(folder).resolve() / name.replace(" ", "_")
            encoder.transform(new, str(output))
            manifest = pd.read_csv(output / "image_exports.csv")
            png[name] = content_hash(read_png(output / route) for route in manifest["png"])
            npy[name] = content_hash(np.load(output / route, allow_pickle=False) for route in manifest["npy"])
            print(f"{name:16s} {len(manifest)} rows")
    result = {
        "TINTOlib": version("TINTOlib"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {name: version(name) for name in
                     ("numpy", "scipy", "scikit-learn", "pandas", "matplotlib", "Pillow")},
        "png": png,
        "npy": npy,
    }
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("Written:", destination)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python fingerprints.py output.json")
    main(sys.argv[1])
