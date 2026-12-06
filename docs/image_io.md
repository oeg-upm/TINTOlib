# Numerical Image Export and PNG/NPY Conversion (TINTOlib 1.4.1)

This document describes the numerical export, dual PNG/NPY generation, bidirectional conversion, and explicit scaling/loading utilities in `TINTOlib` 1.4.1.

> **Scope note:** This API handles raster serialization, pixel/numeric format conversion, and explicit scaling. It does **not** alter encoder algorithms (mapping, relocation, blur, clustering, RBF, outliers, internal scalers, variable ordering, or geometry), does **not** implement rectangular geometry (`IMG-RECT-01`), and does **not** implement tabular feature inversion (`IMG2TAB-01`).

---

## 1. Supported Encoders and Compatibility Matrix

| Encoder | Inheritance | Native `png` | Native `npy` (dtype / shape) | Native `both` | `features_positions.csv` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `TINTO` | `MappingMethod` | Legacy matplotlib `binary` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Single zoom, single rasterization |
| `IGTD` | `MappingMethod` | Legacy matplotlib `gray` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Preserves cohort extrema & polarity |
| `REFINED` | `MappingMethod` | Legacy matplotlib `viridis` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | `fit` requires MPI; transform-only testable without MPI |
| `DeepInsight` | `ParamImageMethod` | Legacy matplotlib `gray` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Preserves assigner/relocate/grouping |
| `Fotomics` | `ParamImageMethod` | Legacy matplotlib `gray` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Preserves `LogScaler` and outlier logic |
| `BIE` / `cBIE` | `AbstractImageMethod` | Legacy matplotlib `gray` (`vmin=0, vmax=1`) | `uint8`, `HW`, `{0, 255}` | Yes (`png/` + `npy/`) | No | Keyword-only `format`; `precision` (32/64 bits) distinct from `uint8` dtype |
| `Clusters` | `AbstractImageMethod` | Legacy Pillow `L` or `RGB` `uint8` | `uint8` (default) or opt-in `float64`, `HW`/`HWC` | Yes (`png/` + `npy/`) | No | Keyword-only `format`, `npy_dtype`; PNG always unchanged |
| `BarGraph` | `AbstractImageMethod` | Legacy Pillow `L` `uint8` | Not native (convert PNG via `image_io`) | No (rejects assigned `both`/`npy` with `ValueError`) | No | Unchanged legacy PNG exporter (historical constructor) |
| `DistanceMatrix` | `AbstractImageMethod` | Legacy Pillow `L` `uint8` | Not native (convert PNG via `image_io`) | No (rejects assigned `both`/`npy` with `ValueError`) | No | Unchanged legacy PNG exporter (historical constructor) |
| `Combination` | `AbstractImageMethod` | Legacy Pillow `RGB` `uint8` | Not native (convert PNG via `image_io`) | No (rejects assigned `both`/`npy` with `ValueError`) | No | Unchanged legacy PNG exporter (historical constructor) |
| `FeatureWrap` | `AbstractImageMethod` | Legacy matplotlib `gray` | Not native (convert PNG via `image_io`) | No (rejects assigned `both`/`npy` with `ValueError`) | No | Unchanged legacy PNG exporter (historical constructor) |
| `SuperTML` | `AbstractImageMethod` | Legacy Pillow `RGB` `uint8` | Not native (convert PNG via `image_io`) | No (rejects assigned `both`/`npy` with `ValueError`) | No | Unchanged legacy PNG exporter (historical constructor) |

---

## 2. Separated Dual Export (`format="both"`)

Historical single-format `format="png"` and `format="npy"` outputs keep their exact legacy paths and CSV schemas.

When `format="both"` is passed to any of the seven supported encoders, `fit_transform` or `transform` performs a single `fit` and a single rasterization per sample, writing separated `png/` and `npy/` directory trees inside a **new or empty** output folder:

```text
output/
    png/
        00/
            000000.png
        01/
            000001.png
    npy/
        00/
            000000.npy
        01/
            000001.npy
    classification.csv      # valid relative PNG routes ('png/00/000000.png'), target, features
    features_positions.csv  # generated ONLY by MappingMethod subclasses
    image_exports.csv       # columns: sample_index, png, npy
```

For `problem="regression"` and `problem="unsupervised"`, the class subdirectories (`00/`, `01/`, ...) are replaced by `images/` under both `png/images/` and `npy/images/`, and the root table is `regression.csv` or `unsupervised.csv`.

Safety guarantees in `format="both"`:
- Refuses non-empty or symlink destination directories before `fit`.
- Stages and publishes each `(png, npy)` pair atomically via `_atomic_group` (`overwrite=False`).
- Validates exact 1-to-1 sample count, unique paths, and stem/subfolder correspondence before publishing CSVs.
- Rolls back files created during a failed dual-export run if an exception occurs mid-export.

### `BIE` / `cBIE` specifics

- `BIE` accepts keyword-only `format="png"` while preserving all six historical positional arguments `(problem, transformer, verbose, precision, zoom, correlated)`.
- `precision` (`32` or `64`) sets the IEEE-754 bit encoding width (matrix width `precision * zoom`), which is distinct from the NPY storage dtype (`uint8`, storing exact binary levels `0` and `255`).
- Both `correlated=True` (cBIE, default) and `correlated=False` (classic BIE) preserve their learned/original variable order across `png`, `npy`, and `both`.

### `Clusters` specifics

- `Clusters` accepts keyword-only `format="png"` and `npy_dtype="uint8"` while preserving all fifteen historical positional arguments.
- With default `npy_dtype="uint8"`, NPY stores the exact quantized `uint8` matrix (`HW` for monochannel algorithms, `HWC` with 3 channels for `mixMethod`) matching the PNG raster.
- With explicit opt-in `npy_dtype="float64"` (allowed only when `format="npy"` or `format="both"`), NPY exports the pre-quantization `float64` matrix immediately before uint8 quantization: values are already transformed by `Clusters`' internal `StandardScaler`, clustering/distance/RBF/probability/factor/KDE model, and per-channel `MinMaxScaler(feature_range=(0, 255))` fitted on TRAIN (with zero-padding to `dim x dim` and zero-filled unused `mixMethod` channels), prior to `[0, 255]` clipping and rounding. Outside values before clipping may lie outside `[0, 255]` and do not represent original tabular features. PNG generation preserves historical v1.4.0 behavior.

---

## 3. Single-Image and Batch Conversion (`TINTOlib.utils.image_io`)

### Exact Discrete Conversion vs. Approximate Floating-Point Quantization

1. **`PNG uint8 -> NPY uint8 -> PNG uint8`**: Exact decoded pixel preservation across 8-bit `L`, `RGB`, and `RGBA` modes (PNG compression/chunks/metadata bytes are not preserved).
2. **`NPY uint8 -> PNG uint8 -> NPY uint8`**: Exact decoded pixel preservation for `HW`, `HWC`, and `CHW` uint8 arrays (1, 3, or 4 channels).
3. **`NPY float32/64 -> PNG uint8 -> NPY`**: Approximate in general unless all values are exactly reconstructible in the source dtype:
   - Requires explicit `mode="linear"` and explicit `bounds=(a, b)` (or a `RasterScale`).
   - No silent autoscaling and no silent clipping (`out_of_range="error"` by default; pass `out_of_range="clip"` explicitly to clip).
   - Pass `exact=True` to enforce strict numerical round-trip equality in the source dtype via the exact same inverse affine transformation used by `png_to_npy(..., bounds=(a, b), dtype=source_dtype)` (for integer inputs such as `uint8`, equality is checked in `float64` without integer truncation so fractional losses can never be hidden). Clipping (`out_of_range="clip"`) is forbidden when `exact=True`.
   - Numerical value equality does **not** imply PNG file-byte or metadata identity, nor scalar recovery from colormapped PNGs.
   - Approximate reconstruction from a linear grayscale `L` PNG uses `png_to_npy(..., bounds=(a, b))`, with in-range quantization error `<= (b - a) / 510` (plus floating-point rounding).
   - `mode="legacy"` writes a visual matplotlib colormapped RGBA PNG (`UserWarning`); colormapped PNGs such as `viridis` **cannot** be inverted to scalar rasters and are rejected by `png_to_npy(..., bounds=...)`.

### Batch Directory Conversion (`convert_images`)

```python
from TINTOlib.utils.image_io import convert_images

report = convert_images(
    source_dir="output/png",
    destination_dir="converted_npy",
    target_format="npy",
    recursive=True,
    overwrite=False,
    manifest=True,
)
```

- Requires explicit `target_format` (`"npy"` or `"png"`).
- Deterministic sorted order by relative POSIX path; preserves subdirectory hierarchy and file stems.
- Ignores files not matching the source extension (e.g., `.csv`, `.json`, `.txt`) and never modifies or deletes originals.
- Performs pre-flight collision, full ancestor-chain symlink/confinement (including destination root, nested subdirectories, sidecars, and explicit/implicit manifests), and overwrite checks before writing any file (ordinary local filesystem checks; does not guarantee protection against concurrent external writers/TOCTOU adversaries).
- Wraps per-file directory preparation inside the per-file error handler so ordinary directory errors record cleanly when `stop_on_error=False`.
- Returns a structured report dict with `total_discovered`, `converted_count`, `error_count`, `ignored_count`, `records`, and `errors` (and optionally writes `conversion_report.json` when `manifest=True`).

---

## 4. Optional Fixed-Bounds Scaling (`RasterScale`)

`RasterScale` is an optional advanced utility (not required for native export or `uint8` conversions). It learns global scalar bounds `(a, b)` exclusively from caller-supplied TRAIN rasters (`fit` or streaming `fit_files`) or accepts explicit bounds (`RasterScale.from_bounds((a, b))`). `transform` never refits.

| `representation` | FINAL-R03 Profile | Clipping | Default dtype | Optional dtype |
| --- | --- | --- | --- | --- |
| `"raw"` | Original scalar | No | Input dtype | `float32`, `float64` |
| `"normalized"` | F0 | No | `float32` | `float64` |
| `"clipped"` | F1 | `[0, 1]` | `float32` | `float64` |
| `"quantized"` | P8 | `[0, 1]` + `np.rint(u * 255)` | `uint8` | `uint8` only |

```python
import numpy as np
from TINTOlib.utils.image_io import RasterScale, save_raster, load_image, load_images

# Fit bounds strictly on TRAIN rasters (never refit on VALIDATION/TEST)
scale = RasterScale().fit(train_rasters, layout="NHW")
# Or stream from disk: scale = RasterScale().fit_files(train_npy_paths)
# val_raster below is 2D (layout='HW' default); pass layout='NHW' for 3D batches
f0 = scale.transform(val_raster, representation="normalized", dtype=np.float32)
f1 = scale.transform(val_raster, representation="clipped", dtype=np.float64)
p8, diag = scale.transform(val_raster, representation="quantized", return_diagnostics=True)

# Codec control: save identical uint8 pixels to PNG and NPY.
save_raster(p8, "codec.png")
save_raster(p8, "codec.npy")
a = load_image("codec.png", output_layout="CHW", channels=3, divisor=255, dtype=np.float32)
b = load_image("codec.npy", output_layout="CHW", channels=3, divisor=255, dtype=np.float32)
batch = load_images(["codec.png", "codec.npy"], output_layout="CHW", channels=3, divisor=255)
```

---

## 5. Channels, Layouts, and Safety Limits

- Native channels and values are preserved by default.
- Ambiguous 3D `.npy` files require explicit `layout="HWC"` or `layout="CHW"`.
- `load_image` / `load_images`:
  - Explicit `output_layout` (`"HW"`, `"HWC"`, `"CHW"`), explicit `channels` (`1`, `3`, `4`), explicit `drop_opaque_alpha=True` (rejects translucent alpha `< 255`), explicit `divisor` (never divides implicitly by 255), explicit zero-valued `padding=(bottom, right)`, optional non-clipping `value_range=(lo, hi)`.
  - Never performs implicit RGB-to-grayscale conversion.
- Disk safety:
  - Rejects pickled/object/structured/complex NPY files (`allow_pickle=False`), invalid NPY payload lengths, palette (`P`), `LA`, 16-bit, sub-byte, `tRNS`, and animated PNGs.
  - Enforces per-file size (`256 MiB`) and element count (`16,777,216`) bounds prior to allocation.
