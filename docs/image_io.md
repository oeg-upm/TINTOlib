# Numerical Image Export and PNG/NPY Conversion (TINTOlib 1.4.3)

> This page describes TINTOlib `1.4.3`. The public Read the Docs site follows the released version.

This document describes the numerical export, dual PNG/NPY generation, bidirectional conversion, and explicit scaling/loading utilities across all twelve built-in encoders in `TINTOlib` 1.4.3.

> **Scope note:** This API handles raster serialization, pixel/numeric format conversion, and explicit scaling. It does **not** alter encoder algorithms (mapping, relocation, blur, clustering, RBF, outliers, internal scalers, variable ordering, fonts, Random Forest, or geometry) and does **not** implement tabular feature inversion (`IMG2TAB-01`). Rectangular canvases (`IMG-RECT-01`) are implemented since 1.4.3 through the encoders' `image_size` argument.

---

## 1. Supported Encoders and Compatibility Matrix

| Encoder | Inheritance | Native `png` | Native `npy` (dtype / shape) | Native `both` | `features_positions.csv` | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `TINTO` | `MappingMethod` | Legacy matplotlib `binary` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Single zoom, single rasterization |
| `IGTD` | `MappingMethod` | Matplotlib `gray` (default `png_clip="auto"` `(0.0, 255.0)`; explicit `None` autoscales PNG visually only) | `float64`, `HW` (unclipped) | Yes (`png/` + `npy/`) | Yes | Single inductive TRAIN `(lo, hi)` intensity scaling; preserves inverted polarity & white `255` unoccupied padding (no batch re-estimation) |
| `REFINED` | `MappingMethod` | Legacy matplotlib `viridis` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | `fit` requires MPI; transform-only testable without MPI |
| `DeepInsight` | `ParamImageMethod` | Legacy matplotlib `gray` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Preserves assigner/relocate/grouping |
| `Fotomics` | `ParamImageMethod` | Legacy matplotlib `gray` | `float64`, `HW` | Yes (`png/` + `npy/`) | Yes | Preserves `LogScaler` and outlier logic |
| `BIE` / `cBIE` | `AbstractImageMethod` | Legacy matplotlib `gray` (`vmin=0, vmax=1`) | `uint8`, `HW`, `{0, 255}` | Yes (`png/` + `npy/`) | No | Keyword-only `format`; `precision` (32/64 bits) distinct from `uint8` dtype |
| `Clusters` | `AbstractImageMethod` | Legacy Pillow `L` or `RGB` `uint8` | `uint8` (default) or opt-in `float64`, `HW`/`HWC` | Yes (`png/` + `npy/`) | No | Keyword-only `format`, `npy_dtype`; PNG always unchanged |
| `BarGraph` | `AbstractImageMethod` | Legacy Pillow `L` `uint8` (`NEAREST` zoom) | `uint8`, `HW`, `{0, 255}` | Yes (`png/` + `npy/`) | No | Keyword-only `format`; NPY extracted from resized PIL raster (no PNG encode/decode) |
| `DistanceMatrix` | `AbstractImageMethod` | Legacy Pillow `L` `uint8` (truncation `uint8(D*255)`) | `float64`, `HW` (`(d*zoom, d*zoom)`) | Yes (`png/` + `npy/`) | No | Keyword-only `format`; pre-quantization `[0, 1]` on non-degenerate rows; constant/non-finite rows raise `ValueError` in `npy`/`both` |
| `Combination` | `AbstractImageMethod` | Legacy Pillow `RGB` `uint8` (truncation `uint8(img*255)`) | `float64`, `HWC` (`(d*zoom, d*zoom, 3)`) | Yes (`png/` + `npy/`) | No | Keyword-only `format`; channels `(DistanceMatrix, Bars, RowValues)`; constant/non-finite rows raise `ValueError` in `npy`/`both` |
| `FeatureWrap` | `AbstractImageMethod` | Legacy matplotlib `gray` `RGBA` (`vmin=0, vmax=255`) | `uint8`, `HW` (`(size[0]*zoom, size[1]*zoom)`) | Yes (`png/` + `npy/`) | No | Keyword-only `format`; packed byte raster `0..255` pre-colormap; column encoding learned from TRAIN in `fit` |
| `SuperTML` | `AbstractImageMethod` | Legacy Pillow `RGB` `uint8` (`arial.ttf`) | `uint8`, `HWC` (`(height, width, 3)`) | Yes (`png/` + `npy/`) | No | Keyword-only `format`; EF supports all problems; VF requires `y` in `fit` (`ValueError` for `unsupervised` in all formats); requires resolvable `arial.ttf` |

---

## 2. Separated Dual Export (`format="both"`)

Legacy single-output encoders retain their paths and CSV schemas. The five new native NPY modes use their documented path and writer contracts.

When `format="both"` is passed to any of the twelve supported built-in encoders, `fit_transform` fits once before export; `transform` reuses the fitted encoder. BOTH performs one rasterization per sample, writing separated `png/` and `npy/` directory trees inside a **new or empty** output folder:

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

Safety guarantees in `format="both"` (and the destination guard of standalone `format="npy"`, in all twelve encoders):
- Refuses non-empty directories, non-directory targets, parent traversal (`..`), and symlink destination paths or ancestors before `fit` and before directory creation (preserving only authenticated macOS root links `/tmp`, `/var`, `/etc -> /private/...` as non-final ancestors).
- Confines generated sample and CSV/manifest paths under the canonical output root before writing.
- Stages each `(png, npy)` pair and publishes it through `_atomic_group` (`overwrite=False`) without replacing existing files, always using `np.save(..., allow_pickle=False)` via file handles.
- Validates exact 1-to-1 sample count, unique paths, and stem/subfolder correspondence before publishing CSVs.
- Rolls back files created during a failed run and surfaces errors. The parent folders that the export created are removed again if they are still empty.
- Files get your usual permissions (the umask default), as `format="png"` does; use `umask 077` for owner-only files.
- Hard links are not required. Without them (for example on exFAT) each file is created exclusively and written directly under its final name: another process can see it half written, and it can be left incomplete if the process dies. An existing file is never replaced. The cleanup after a failure checks each file's identity before deleting it, but does not protect against another process modifying the folder at the same time.
- These public `image_io` functions still write owner-only files (`0600`): `save_raster`, `png_to_npy`, `npy_to_png` (including their JSON sidecars) and `convert_images` (including `conversion_report.json`).
- Note: these checks cover ordinary single-process errors on local filesystems and do not promise power-loss transactions, global multi-file atomicity, or protection against concurrent external filesystem races.
- Standalone `format="png"` keeps its historical PNG rendering across encoders (the 1.4.3 default changes are listed in the changelog) except `IGTD`, where omitting `png_clip` now defaults to fixed `(0.0, 255.0)` PNG scaling (`png_clip="auto"`) to match upstream `zhuyitan/IGTD` `[0, 255]` display semantics (pass `png_clip=None` explicitly for per-image visual PNG autoscaling only; it does not restore batch intensity scaling). In standalone `format="npy"`, all twelve encoders run the ancestor/confinement checks before `fit`/`mkdir`, write each NPY atomically with your usual permissions (without `fsync`) and still overwrite existing regular files (a read-only one is refused).

### Five extended encoders (`BarGraph`, `DistanceMatrix`, `Combination`, `FeatureWrap`, `SuperTML`)

All five accept keyword-only `format="png"` at the end of `__init__` without altering any historical positional arguments, do not introduce `npy_dtype`, and do not emit `features_positions.csv`:

- **`BarGraph`**: NPY is `uint8` `HW` `(S*zoom, S*zoom)` with exact binary values `{0, 255}`, extracted directly from the resized in-memory Pillow `L` image (`NEAREST`). Matches decoded PNG `L` pixel-for-pixel. The historical `image_size >= 2` domain and constructor checks are preserved; 1.4.3 adds integer validation of `pixel_width`, `gap` and `zoom`.
- **`DistanceMatrix`**: NPY is pre-quantization `float64` `HW` `(d*zoom, d*zoom)` (range `[0, 1]` on non-degenerate observations). Legacy PNG keeps exact `np.uint8(np.squeeze(image_matrix) * 255)` truncation. Constant zero-range rows (or overflow producing NaN/Inf) preserve legacy PNG behavior and raise explicit `ValueError` in `npy`/`both` without imputing values (with full rollback in `both`).
- **`Combination`**: NPY is pre-quantization `float64` `HWC` `(d*zoom, d*zoom, 3)` with channels `(R=DistanceMatrix, G=BarGraph 0/1, B=row-normalized values)`. Legacy PNG keeps exact `np.uint8(np.squeeze(image_matrix) * 255)` truncation. Constant zero-range or non-finite rows raise explicit `ValueError` in `npy`/`both` (with full rollback in `both`).
- **`FeatureWrap`**: NPY is `uint8` `HW` `(size[0]*zoom, size[1]*zoom)` storing the exact packed byte values `0..255` validated for finiteness, bounds `[0, 255]`, and integrality before cast (no rounding/clipping). Legacy PNG uses `matplotlib.image.imsave(..., cmap="gray", format="png", dpi=zoom, vmin=0, vmax=255)` (`RGBA`, not pixel-identical to scalar `HW` NPY). Scaling, interval limits and category vocabularies are learned per column from TRAIN in `fit` and only applied by `transform`; models saved before 1.4.3 must be refitted. Pre-existing limitation preserved: base `_load_data` rejects non-numeric columns.
- **`SuperTML`**: NPY is `uint8` `HWC` `(height, width, 3)` extracted directly from the rendered PIL `RGB` image (no PNG round-trip), matching decoded PNG `RGB` pixel-for-pixel. `SuperTML-EF` (`feature_importance=False`) supports all problem types; `SuperTML-VF` (`feature_importance=True`) requires targets `y` in `fit` and raises `ValueError` for `problem="unsupervised"` in all formats. Requires a resolvable `arial.ttf` font (no silent fallback).

### `BIE` / `cBIE` specifics

- `BIE` accepts keyword-only `format="png"` while preserving all six historical positional arguments `(problem, transformer, verbose, precision, zoom, correlated)`.
- `precision` (`32` or `64`) sets the IEEE-754 bit encoding width (matrix width `precision * zoom`), which is distinct from the NPY storage dtype (`uint8`, storing exact binary levels `0` and `255`).
- Both `correlated=True` (cBIE, default) and `correlated=False` (classic BIE) preserve their learned/original variable order across `png`, `npy`, and `both`.

### `Clusters` specifics

- `Clusters` accepts keyword-only `format="png"` and `npy_dtype="uint8"` while preserving all fifteen historical positional arguments.
- With default `npy_dtype="uint8"`, NPY stores the exact quantized `uint8` matrix (`HW` for monochannel algorithms, `HWC` with 3 channels for `mixMethod`) matching the PNG raster.
- With explicit opt-in `npy_dtype="float64"` (allowed only when `format="npy"` or `format="both"`), NPY exports the pre-quantization `float64` matrix immediately before uint8 quantization: values are already transformed by `Clusters`' internal `StandardScaler`, clustering/distance/RBF/probability/factor/KDE model, and per-channel `MinMaxScaler(feature_range=(0, 255))` fitted on TRAIN (with zero-padding to `height x width` and zero-filled unused `mixMethod` channels), prior to `[0, 255]` clipping and rounding. Outside values before clipping may lie outside `[0, 255]` and do not represent original tabular features. PNG generation preserves historical v1.4.0 behavior.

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
- `load_images(paths, max_batch_bytes=2 * 1024**3, ...)`:
  - `paths` can be any iterable; images keep their order and dtype and are written into one preallocated array.
  - The element limit applies to each image; the whole batch is limited by memory. The size is computed after reading and converting the first image, so an oversized batch fails before the rest are read; the error says how many images fit.
  - `max_batch_bytes` is keyword-only (positive integer, default 2 GiB); `None` disables the limit.
- Disk safety:
  - Rejects pickled/object/structured/complex NPY files (`allow_pickle=False`), invalid NPY payload lengths, palette (`P`), `LA`, 16-bit, sub-byte, `tRNS`, and animated PNGs.
  - Enforces per-file size (`256 MiB`) and per-image element count (`16,777,216`) bounds prior to allocation.

### Scope

PNG clipping is opt-in (`png_clip=None` default) for `TINTO`, `REFINED`, `DeepInsight`, and `Fotomics`, whereas `IGTD` defaults to `png_clip="auto"` (`(0.0, 255.0)`) for `format="png"` and `format="both"` (and `None` for `format="npy"`; explicit `png_clip=None` selects per-image visual PNG autoscaling only and never re-enables batch intensity scaling). Native NPY values remain unclipped across all `MappingMethod` encoders (on `IGTD`, shifted inference samples scaled with frozen TRAIN bounds can lie outside `[0, 255]`, and legacy IGTD pickles without saved bounds require refitting before `transform`; reproduce historical batch-scaled IGTD experiments using historical PyPI releases). `BarGraph` and `Combination` retain legacy negative slicing by default; `clip_bars` is opt-in. `FeatureWrap` learns its column encoding in `fit`; `transform` only applies it. `SuperTML-VF` requires a target; its sample order is fixed by `random_seed` (NumPy's global generator is not used), and reproducible comparisons need the same effective Arial face. Its forest seeds do not eliminate platform-dependent differences. See the changelog for relocation, security, IGTD post-fit inspection (`intensity_bounds_`, `fitted_state_`), and fitted-state boundaries.
