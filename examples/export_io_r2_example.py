"""Synthetic example for TINTOlib 1.4.2 numerical export, dual output, and PNG/NPY I/O.

Separates:
1. Part A: API demonstrations for dual ``format="both"`` export (TINTO, cBIE, Clusters)
   and recursive batch PNG -> NPY directory conversion.
2. Part B: An independent TRAIN / TEST pipeline example where both the encoder and
   ``RasterScale`` are fitted strictly on TRAIN before transforming TEST.
3. Part C (1.4.2): Native ``format="both"`` / ``format="npy"`` examples for
   BarGraph, DistanceMatrix, Combination, FeatureWrap, and SuperTML-EF (with explicit
   ``load_image(..., output_layout="CHW")``).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from TINTOlib.barGraph import BarGraph
from TINTOlib.bie import BIE
from TINTOlib.clusters import Clusters
from TINTOlib.combination import Combination
from TINTOlib.distanceMatrix import DistanceMatrix
from TINTOlib.featureWrap import FeatureWrap
from TINTOlib.supertml import SuperTML
from TINTOlib.tinto import TINTO
from TINTOlib.utils.image_io import (
    RasterScale,
    convert_images,
    load_image,
    npy_to_png,
    png_to_npy,
    save_raster,
)


def main() -> None:
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        rng.uniform(0.0, 1.0, size=(12, 6)),
        columns=[f"f{i}" for i in range(6)],
    )
    df["target"] = np.arange(len(df)) % 2

    with tempfile.TemporaryDirectory(prefix="tintolib_141_export_io_demo_") as tmp:
        root = Path(tmp)

        # --- Part A: API demonstrations (dual export & batch conversion) ---
        # 1. Dual export (separated png/ and npy/ trees) for TINTO
        tinto_out = root / "tinto_both"
        tinto_demo = TINTO(problem="classification", image_size=(8, 8), blur=False, format="both")
        tinto_demo.fit_transform(df, str(tinto_out))

        # 2. Native uint8 NPY + dual export for cBIE (precision=64 bits vs uint8 storage)
        bie_out = root / "cbie_both"
        cbie = BIE(problem="classification", precision=64, correlated=True, format="both")
        cbie.fit_transform(df, str(bie_out))

        # 3. Clusters RGB mixMethod dual export with opt-in pre-quantization float64 NPY
        cl_out = root / "clusters_rgb_f64_both"
        cl = Clusters(
            problem="classification",
            algorithm="mixMethod",
            ensamMethod=["kmeans", "gaussianMix"],
            n_clusters=4,
            format="both",
            npy_dtype="float64",
        )
        cl.fit_transform(df, str(cl_out))

        # 4. Recursive batch PNG -> NPY conversion preserving subdirectories
        report = convert_images(
            source_dir=tinto_out / "png",
            destination_dir=root / "batch_converted_npy",
            target_format="npy",
            recursive=True,
            manifest=True,
        )
        print("Batch converted:", report["converted_count"], "errors:", report["error_count"])

        # --- Part B: Independent TRAIN / TEST pipeline with TRAIN-only RasterScale ---
        train_df = df.iloc[:8].reset_index(drop=True)
        test_df = df.iloc[8:].reset_index(drop=True)

        split_encoder = TINTO(problem="classification", image_size=(8, 8), blur=False, format="both")
        train_dir = root / "split_train_both"
        test_dir = root / "split_test_both"
        split_encoder.fit_transform(train_df, str(train_dir))
        split_encoder.transform(test_df, str(test_dir))

        train_npy_paths = sorted((train_dir / "npy").rglob("*.npy"))
        test_npy_paths = sorted((test_dir / "npy").rglob("*.npy"))

        # Learn global RasterScale bounds strictly from TRAIN rasters
        scale = RasterScale().fit_files(train_npy_paths)
        test_sample = load_image(test_npy_paths[0])
        p8, diag = scale.transform(test_sample, representation="quantized", return_diagnostics=True)
        save_raster(p8, root / "test_sample_p8.png")

        npy_to_png(
            test_npy_paths[0],
            root / "test_sample_linear.png",
            mode="linear",
            bounds=scale,
            out_of_range="clip",
            metadata=True,
        )
        png_to_npy(
            root / "test_sample_linear.png",
            root / "test_sample_reconstructed.npy",
            bounds=scale,
            dtype=np.float64,
        )
        print("Test diagnostics:", diag)

        # --- Part C (1.4.2): Extended native NPY / dual export (5 encoders) ---
        BarGraph(problem="classification", pixel_width=2, gap=1, zoom=2, format="both").fit_transform(
            df, str(root / "bargraph_both")
        )
        DistanceMatrix(problem="regression", zoom=2, format="both").fit_transform(
            df, str(root / "dm_both")
        )
        Combination(problem="unsupervised", zoom=2, format="both").fit_transform(
            df.iloc[:, :-1], str(root / "combination_both")
        )
        FeatureWrap(problem="classification", image_size=(4, 5), bins=4, zoom=2, format="both").fit_transform(
            df, str(root / "featurewrap_both")
        )
        # SuperTML requires a resolvable arial.ttf font in the runtime environment.
        SuperTML(
            problem="unsupervised", feature_importance=False, image_size=(64, 64), font_size=8, format="both"
        ).fit_transform(df.iloc[:, :-1], str(root / "supertml_ef_both"))
        comb_chw = load_image(
            root / "combination_both" / "npy" / "images" / "000000.npy",
            layout="HWC",
            output_layout="CHW",
        )
        print("Combination CHW shape/dtype:", comb_chw.shape, comb_chw.dtype)


if __name__ == "__main__":
    main()
