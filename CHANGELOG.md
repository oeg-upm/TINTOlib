# Changelog

## 1.4.2 - 2026-12-07

TINTOlib 1.4.2 is a **GitHub-only release** (tagged on GitHub without a PyPI upload; `pip install TINTOlib` on PyPI remains at `1.4.1`). It extends native NumPy (`.npy`) and separated dual PNG/NPY (`format="both"`) exports to the five previously PNG-only encoders while preserving all historical defaults, positional signatures, PNG outputs, and encoding algorithms across all twelve built-in encoders (except the `DeepInsight`/`Fotomics` relocation correction listed under *Fixed*).

> **Documentation notice:** By maintainer decision, updates to `README.md`, ReadTheDocs, and general documentation are deferred until the next cumulative PyPI release. Packaged `README.md` still reflects `1.4.1` (including the earlier note listing the five encoders as PNG-only), and `docs/image_io.md` / `examples/export_io_r2_example.py` retain candidate labels from `NPY-ALL-01`. Use this `CHANGELOG.md` entry and the GitHub `v1.4.2` Release notes as the authoritative delta reference for `1.4.2`.

### Added

- **Post hoc spatial attribution projection** via `project_attributions` on TINTO, IGTD, REFINED, DeepInsight and Fotomics with accredited unblurred anchor layouts. It sums caller-aligned signed scalar heatmaps in logical or exported coordinates, reports positive and negative mass separately and retains shared-anchor mass as residual by default. Uniform sharing is optional. This spatial association carries no guarantee of causal attribution.
- **COORD-API-02 read-only fitted-layout queries** for TINTO, IGTD, REFINED, DeepInsight, and Fotomics. The new views are `feature_names_` and `layout_statistics_`, with typed feature and pixel lookups via `get_feature_coordinates` and `get_pixel_features`. `get_image_mapping` relates caller-supplied float64 scalar or decoded uint8 RGB/RGBA arrays to fitted anchors. It keeps observed raster values, supplied raw/effective values, and learned encoder relevance separate, with explicit coordinate space, region/channel selection, and a required row budget. It does not infer a raster's origin, undo clipping/quantization, or project attributions.
- **DeepInsight/Fotomics `feature_relevance_`** exposes weights only when their fitted provenance is available. New states carry one private provenance marker; older states still load under the existing rules, with relevance unavailable for this view unless certified. Existing COORD schemas and rendering are unchanged.

- **Native `.npy` and separated dual export (`format="both"`) across the five remaining encoders** (bringing all twelve built-in encoders to native `png` / `npy` / `both` support; default remains `format="png"`, keyword-only `format` appended at the end of `__init__`, no `npy_dtype` added, and no `features_positions.csv` emitted):
  - `BarGraph`: `uint8` `HW` `(0, 255)` array `(S*zoom, S*zoom)` extracted directly from the resized in-memory Pillow `L` image (`NEAREST`), matching decoded PNG `L` pixel-for-pixel.
  - `DistanceMatrix`: pre-quantization `float64` `HW` `(d*zoom, d*zoom)` raster. Legacy `format="png"` keeps exact `np.uint8(np.squeeze(image_matrix) * 255)` behavior; non-finite rasters (e.g., constant zero-range or overflow observations) raise `ValueError` in `format="npy"` and `format="both"` without imputing values (rolling back `both` exports cleanly).
  - `Combination`: pre-quantization `float64` `HWC` `(d*zoom, d*zoom, 3)` raster with channels `(R=DistanceMatrix, G=BarGraph 0/1, B=row-normalized values)`. Applies the same non-finite policy as `DistanceMatrix` (legacy PNG unchanged; `ValueError` in `npy`/`both` with rollback in `both`).
  - `FeatureWrap`: `uint8` `HW` `(size[0]*zoom, size[1]*zoom)` packed byte raster (`0..255`) validated for finiteness, bounds `[0, 255]`, and exact integrality before cast (no rounding or clipping); legacy matplotlib `gray` RGBA PNG unchanged.
  - `SuperTML`: `uint8` `HWC` `(pixels, pixels, 3)` RGB array extracted directly from the rendered PIL `RGB` image, matching decoded PNG `RGB` pixel-for-pixel. `SuperTML-EF` supports all problem types; `SuperTML-VF` requires targets `y` during `fit` (raising `ValueError` for `problem="unsupervised"` across all formats) and requires a resolvable `arial.ttf` font without silent fallback.
- **Standalone `format="npy"` destination guard on the five newly enabled encoders:** Pre-`fit`/`mkdir` ancestor-symlink and root-confinement checks while preserving standalone `overwrite=True` semantics for regular files.
- **Fixed-scale PNG clipping through one parameter, `png_clip`**, in `TINTO`, `IGTD`, `REFINED`, `DeepInsight` and `Fotomics` (change prepared for `1.4.2`):
  - `png_clip=None` (default) keeps the historical PNG output, scaled image by image.
  - `png_clip="auto"` uses the nominal bounds of the method: the `feature_range` of an exact `MinMaxScaler`, `(0, 1)` for an exact `LogScaler`, and `(0, 255)` for `IGTD`. Other transformers need explicit bounds.
  - `png_clip=(lo, hi)` sets the bounds explicitly: a tuple of two finite real numbers with `lo < hi`.
  - Active clipping draws the PNG on a fixed scale, so colours can differ from the default even for values inside the bounds. The `float64` NPY raster is not clipped, and active clipping is rejected with `format="npy"`.
  - Migration from unreleased `1.4.2` development builds, which used a boolean `png_clip` plus `png_range`: `False` becomes `None`, `True` becomes `"auto"`, and `True` with `png_range=(lo, hi)` becomes `png_clip=(lo, hi)`. `png_range` is no longer accepted. States saved with the earlier fields still load with the equivalent setting.
- **Selectable displacement cost for relocation, `relocate_metric`**, in `TINTO`, `DeepInsight` and `Fotomics` (change prepared for `1.4.2`; keyword-only, added after the existing keyword-only parameters, no positional signature changes):
  - Accepted values: `None` (default), `"manhattan"`, `"euclidean"`, `"sqeuclidean"`, `"chebyshev"` or the tuple `("minkowski", p)` with a real `1 <= p <= 64` (`p=1` and `p=2` are the same as `"manhattan"` and `"euclidean"`; the upper bound is an API policy and `p=64` is not exactly Chebyshev). Names are exact (no case folding or aliases).
  - It changes only the cost of moving a feature to its destination pixel when `relocate` is active. The projection/embedding, the initial assignment, which features move, their relevance weights, capacity rules and rendering are unchanged.
  - `None` keeps the previous behavior: `TINTO` uses the unweighted squared Euclidean cost over all features and pixels; `DeepInsight` and `Fotomics` use the relevance-weighted Manhattan cost for the features that share a pixel. Passing the equivalent explicit value (`"sqeuclidean"` for `TINTO`, `"manhattan"` for `DeepInsight`/`Fotomics`) is intended to give the same cost.
  - Other metrics can produce a different layout, and therefore different images, than the default. `"sqeuclidean"` is a squared cost, not a strict metric, and its optimum can differ from the one for `"euclidean"`. Costs of different metrics are not comparable. In `DeepInsight`/`Fotomics` the relevance weight multiplies the chosen distance once and is never rescaled.
  - A metric other than `None` with `relocate=None` raises `ValueError`. `DeepInsight`/`Fotomics` only evaluate the cost when pixel collisions occur.
  - The metric is a fit setting, not a record of the layout. `transform` and `loadHyperparameters` never recompute the layout; changing the metric after `fit` has no effect until the next `fit`, and a state saved after such an edit keeps the earlier layout. States saved before this parameter load with `relocate_metric=None`.
  - With `relocate="greedy"` the optional backend, its configuration and its limits are unchanged, and no new optimality or determinism guarantee is given.

### Changed

- **Behavior change (`format="both"` destination hardening across all twelve encoders, including the seven from `1.4.1`):** Dual export now validates the full ancestor directory chain before `fit` and directory creation, rejecting non-empty or non-directory targets, lexical `..` path traversal, and symlink ancestors (preserving only macOS system links `/tmp`, `/var`, and `/etc` as non-final ancestors), confining sample files, `<problem>.csv`, `image_exports.csv`, and `features_positions.csv` under the canonical output root, and surfacing rollback failures (`RuntimeError`) instead of hiding them. Callers using symlinked parent paths or `..` segments in `format="both"` must pass a canonical/resolved new or empty directory path.

### Fixed

- **Relocation cost in `DeepInsight` and `Fotomics` (`relocate` active)** (change prepared for `1.4.2`). The cost matrix read its columns in the wrong order, so the feature index was used as the weight. Relocation now minimizes the relevance-weighted Manhattan distance from each displaced feature to its new pixel (`"lsa"` finds the minimum; `"greedy"` remains an approximation). New fits that have pixel collisions can produce different layouts than before, with either solver; fits without collisions and `relocate=None` are not affected.
- **Explicit capacity limit for active relocation.** With `relocate` active and more features than `image_dim * image_dim` pixels, `fit` and `fit_transform` now raise `ValueError` (`CAPACITY_EXCEEDED`) before any assignment solver runs. Previously `"lsa"` returned a layout that still had collisions, and `"greedy"` failed later inside its backend. The internal relevance assigner also rejects non-finite or out-of-range input and incomplete solver output.
- **Saved states are not recomputed.** Previously fitted objects keep their stored positions when loaded and transformed, including layouts with remaining collisions; the new rules apply only when fitting again.

### Deprecated

- **Boolean `relocate` and the `algorithm_opt` parameter in `DeepInsight` and `Fotomics`** (change prepared for `1.4.2`). The canonical API is `relocate=None`, `"lsa"` or `"greedy"`. Legacy arguments keep working with the same effective configuration and the same errors, and a valid legacy call to either constructor now emits one `FutureWarning` (subject to Python's standard warning filters). No removal version or date has been set. `fit`, `transform`, `saveHyperparameters` and `loadHyperparameters`, including loading older saved states, emit no migration warning. `TINTO` is unaffected.

#### Migration notes

The same replacements apply to `Fotomics`:

| Before | After |
| --- | --- |
| `DeepInsight(image_dim=8, relocate=True)` | `DeepInsight(image_dim=8, relocate="lsa")` |
| `DeepInsight(image_dim=8, relocate=True, algorithm_opt="greedy")` | `DeepInsight(image_dim=8, relocate="greedy")` |
| `DeepInsight(image_dim=8, relocate=False)` | `DeepInsight(image_dim=8)` |
| `DeepInsight(image_dim=8, relocate=False, algorithm_opt="lsa")` | `DeepInsight(image_dim=8)` |
| `DeepInsight(image_dim=8, relocate="greedy", algorithm_opt="greedy")` | `DeepInsight(image_dim=8, relocate="greedy")` |

**Exception: `algorithm_opt="greedy"` with `relocate=None` or `False`.** This selects the optimizer of the initial assignment (for example with `assignment_method="pixel_centroids_assigner"`) without enabling relocation. The behavior is retained for compatibility and has no universally equivalent canonical replacement. Do not switch to `relocate="greedy"` just to remove the warning: that enables additional relocation and can change the resulting layout.

### Known Limitations & Scope Notes

- **Preserved historical behaviors (not altered in `1.4.2`, tracked in maintenance backlog):**
  - `BarGraph` and channel G of `Combination` can wrap negative bar heights via Python negative slicing when `transform`/holdout values fall below `TRAIN` minima under default `MinMaxScaler(clip=False)`.
  - `FeatureWrap` retains its pre-existing internal preprocessor refit inside `transform` (batch-dependent) and base numeric-only input validation.
  - `SuperTML-VF` retains its pre-existing unseeded global `np.random.shuffle` prior to `RandomForest` fitting and silent omission of unplaced text boxes when canvas space is exhausted.
  - Legacy `format="png"` on degenerate constant `DistanceMatrix`/`Combination` rows preserves historical platform-dependent `NaN -> uint8` casting (`RuntimeWarning`).
- **I/O, persistence, and compatibility boundaries:**
  - Files published via `TINTOlib.utils.image_io._atomic_group` (`format="both"`, atomic `npy`, and `image_io` writers) inherit mode `0600` (including on overwrite), and non-destructive publication (`overwrite=False` / `format="both"`) requires filesystem hard-link support (`os.link`).
  - `load_images` enforces the `16,777,216`-element cap across the full stacked batch (approx. 111 `224x224x3` RGB `SuperTML` images).
  - Standalone `format="npy"` guarantees differ across encoder families (five newly enabled encoders: ancestor guard + atomic write; `BIE`/`Clusters`: atomic write without ancestor guard; `MappingMethod`: historical direct `np.save`). Rollback in `format="both"` removes created files and the leaf output directory but may leave newly created empty intermediate parent directories.
  - Third-party `AbstractImageMethod` subclasses (or `MappingMethod` subclasses overriding `_img_to_file`) require `_supports_npy_export() -> True` for `format="npy"` since `1.4.1`. Downgrading `1.4.1`/`1.4.2` pickles saved with `format="npy"` or `"both"` into `1.4.0` is unsupported.
- **Validation profile scope:** Runtime evidence for `1.4.2` (`156/156` synthetic cases + `18` selected unit methods, with `19` unchanged unit methods transferred by impact analysis; `REFINED` transform-only without a new MPI run) was collected exclusively on CPython `3.14.10` / macOS `arm64` (`NumPy 2.5.5`, `Pillow 12.3.0`, without `torch`). Cross-platform, older Python/NumPy, and predictive-performance claims are out of scope.

### Installation

Version `1.4.2` is distributed exclusively via GitHub Release `v1.4.2` (not uploaded to PyPI). Once published, install from the attached GitHub Release wheel or tag; `pip install TINTOlib` from PyPI continues to install `1.4.1`.

## 1.4.1 - 2026-12-06

TINTOlib 1.4.1 adds native numerical NumPy (`.npy`) and separated dual PNG/NPY (`format="both"`) exports across seven encoders, along with explicit single-image/batch conversion, scalar scaling, and array-loading utilities in `TINTOlib.utils.image_io`, while preserving backward compatibility for historical single-format PNG outputs and existing algorithm parameters.

### Added

- **Native NPY and separated dual export (`format="both"`) across seven encoders:** `TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `BIE` (classic `correlated=False` and `cBIE` `correlated=True`), and `Clusters` (monochannel and RGB `mixMethod`).
  - Dual mode writes separated `png/` and `npy/` subtrees from a single `fit` and a single rasterization per sample, records paired routes in `image_exports.csv`, keeps valid relative PNG routes in `<problem>.csv`, preserves `features_positions.csv` strictly for `MappingMethod` subclasses, requires a new or empty regular (non-symlink) destination directory, and rolls back created files on partial export failures.
  - Added keyword-only `format="png"` to `BIE` (preserving all six historical positional parameters and separating IEEE-754 `precision` from `uint8` `{0, 255}` NPY storage).
  - Added keyword-only `format="png"` and `npy_dtype="uint8"` to `Clusters` (preserving all fifteen historical positional parameters, with opt-in `npy_dtype="float64"` for pre-quantization float64 export on `format="npy"`/`"both"` without changing PNG outputs).
  - Historical single-format `format="png"` and `format="npy"` output paths, CSV schemas, and encoding algorithms are preserved; synthetic differential checks against v1.4.0 verified matching outputs and serialized-state compatibility on tested synthetic configurations (not universal PNG byte identity across every platform or configuration). `BarGraph`, `DistanceMatrix`, `Combination`, `FeatureWrap`, and `SuperTML` remain PNG-only natively, keeping their historical constructor signatures without a `format` parameter and rejecting unsupported `format` values assigned on the instance with `ValueError` before export.
- **New `TINTOlib.utils.image_io` module:**
  - Single-image and controlled batch directory conversion: `png_to_npy`, `npy_to_png`, and `convert_images` (requires explicit `target_format`, deterministic sorted ordering, optional `recursive=True` preserving relative hierarchy, pre-flight collision detection, `overwrite=False` default, non-destructive source preservation, structured conversion/error reports).
  - Explicit serialization and NumPy loading: `save_raster`, `load_image`, and `load_images` with explicit `HW`/`HWC`/`CHW` layouts, explicit channel replication and opaque-alpha removal, explicit `divisor`, zero-valued bottom/right `padding`, and non-clipping `value_range` validation.
  - Optional `RasterScale` utility for TRAIN-only global bounds (or explicit `from_bounds`), supporting `raw`, `normalized` (`F0`), `clipped` (`F1`), and `quantized` (`P8`) representations with `float32`/`float64` precision control, exceedance diagnostics, declarative JSON state (`to_dict`/`from_dict`), and approximate affine `inverse_transform`.
  - Strict reversibility controls: exact `PNG uint8 <-> NPY uint8` decoded pixel round-trips (`L`, `RGB`, `RGBA`), explicit `mode="linear"` with `bounds` and opt-in `out_of_range="clip"` for float-to-PNG, strict `exact=True` mode enforcing exact numerical round-trip equality in the original dtype via the same affine inverse as `png_to_npy` (without integer truncation or clipping, distinct from PNG byte/metadata identity), and rejection of unsupported PNG modes, colormapped scalar inversion, NaN/Inf, invalid bounds, and unsafe/pickled NPY headers.
- **Documentation and example:** Added `docs/image_io.md` and `examples/export_io_r2_example.py`.

### Changed

- Added `/docs/image_io.md` and `/examples/export_io_r2_example.py` to `[tool.hatch.build.targets.sdist]` in `pyproject.toml` so source distributions include the referenced numerical I/O documentation and example script without bundling site-build assets.

### Fixed

- Enforced full ancestor-chain symlink and root-confinement validation across destination roots, nested subdirectories, sidecars, and explicit/implicit manifests in `convert_images` (allowing pre-existing regular explicit manifests only with `overwrite=True`), and moved per-file directory preparation inside the per-file error handler so `stop_on_error=False` records ordinary directory errors and continues converting remaining files.
- Added best-effort backup-and-restore rollback (syncing backup copies before restoring file permissions) for existing targets in `TINTOlib.utils.image_io._atomic_group` when `overwrite=True` fails mid-group during ordinary single-process execution.
- Resolved missing `npy_dtype` in legacy `Clusters.loadHyperparameters` state dictionaries to `default_npy_dtype` (`"uint8"`) before applying state, independent of the receiving instance's previous settings.
- Quantized `Clusters` `mixMethod` channels to `uint8` before stacking on default PNG and `uint8` NPY/`both` paths, reserving full `float64` RGB tensor stacking for explicit `npy_dtype="float64"`.
- Saturated finite lower out-of-range arguments in `TINTOlib.utils.LogScaler.transform` (`z = X + abs(min_by_feature) + 1`) at `1` before `np.log`, mapping finite `z <= 0` (e.g., holdout values below training minima in `Fotomics` NPY/`both` exports) to `0.0` without `NaN` or `RuntimeWarning` while remaining mathematically identical for all finite `z > 0`, preserving `NaN`/`-inf` propagation (not masking non-finite lower inputs as `0.0`), and retaining preexisting upper clipping (`[0, 1]`), fitted state, and pickle schema.

## 1.4.0 - 2026-11-21

TINTOlib 1.4.0 integrates correlated Binary Image Encoding (cBIE, from Javier López's PR #30) into `BIE` with an explicit opt-out to the original BIE ordering, while retaining all TINTOlib 1.3.4 fixes and declaring Python 3.14 in package classifiers.

### Changed

- **Behavior change in `BIE()` (supervised default):** `BIE()` and `BIE(correlated=True)` now use the Pearson/greedy feature-ordering algorithm for supervised `classification` and `regression`. Feature ordering is learned only during `fit` and reused during `transform` as a deterministic transformation of observations (it does not generate new observations and does not claim default predictive-performance gains).
- Added final parameter `correlated: bool = True` to `BIE(...)`, preserving all previous parameter positions. Pass `BIE(correlated=False)` to retain the original IEEE-754 feature order without computing Pearson correlations.
- `BIE(problem="unsupervised")` always preserves the original feature order and X-only (`y=None`) export regardless of `correlated`.
- Callers remain responsible for numeric preprocessing of `X` and external numeric encoding of classification targets `y`; no internal label encoder, no new feature-schema validation, and no value imputation are introduced. Undefined/non-finite Pearson correlations (e.g., constant training features or target) raise a descriptive `ValueError` only in supervised `correlated=True` mode.
- Added `"Programming Language :: Python :: 3.14"` to `pyproject.toml` classifiers. Optional runtime requirements (notably MPI for `REFINED`) remain platform-dependent.

### Fixed

- Aligned transformed `X` and `y` positionally (`reset_index(drop=True)`) during supervised `BIE._fitAlg` correlation computation so non-consecutive `DataFrame` indices do not misalign features and targets when using `MinMaxScaler`.
- Preserved the historical random MDS initialization in `REFINED` across scikit-learn versions, passing `MDS(init="random")` only where supported to avoid the MDS initialization deprecation warning.

## 1.3.4 - 2026-11-17

TINTOlib 1.3.4 is a maintenance release for collaborator testing. It includes
corrections to tabular-to-image transformations and updates dependency constraints
relative to TINTOlib 1.3.3.

### Changed

- Updated REFINED's parallel Hill-climbing helper to use NumPy reductions. No
  quantitative runtime improvement is claimed.
- Updated optional dependency constraints for `greedy`, `refined` and `all` by
  Python version, including NumPy `>=2.5,<2.6` for REFINED on Python 3.14 and
  `<2.4` on earlier versions.

### Fixed

- Prevented sharing mutable default preprocessing transformers between model
  instances of IGTD, BIE, BarGraph, DistanceMatrix, Combination, FeatureWrap,
  SuperTML and REFINED.
- Corrected missing-label handling in supported unsupervised export workflows;
  SuperTML VF explicitly requires labels.
- Adjusted REFINED's image-pixel assignment to extract a scalar tabular value.

### Installation

For this GitHub pre-release, download the version 1.3.4 wheel from the release
assets and install that local wheel. Version 1.3.4 is not being uploaded to PyPI
as part of the collaborator-testing phase. REFINED requires a system MPI runtime
in addition to `mpi4py`; SuperTML requires an available Arial font.

## 1.3.3 - 2026-11-12

TINTOlib 1.3.3 fixes TINTO and IGTD image generation and feature-coordinate exports, isolates default preprocessing between models, and strengthens Clusters image encoding and saved-state validation.

### Changed

- Clusters clips transformed intensities outside the training range instead of wrapping during `uint8` conversion, so affected image pixels can change.
- Retrain legacy fitted Clusters models that lack their fitted scaler; that preprocessing state cannot be recovered from the saved file.
- Corrected TINTO zoom and non-submatrix intensity scaling can change image dimensions or intensities relative to earlier artifacts.

### Deprecated

- Emit a deprecation warning when Clusters receives `normalize`; it has no effect because Clusters always applies `StandardScaler`.

### Fixed

- Give each `TINTO`, `DeepInsight`, and `Fotomics` instance its own default transformer, preventing one model's fit from changing another model's preprocessing. Explicit `transformer=None` remains supported.
- Allow DeepInsight and Fotomics to export images for unsupervised problems without attempting to read missing target values.
- Round and clip Clusters pixel intensities to the range 0–255 before converting to `uint8`, and reject NaN or infinite intensities.
- Validate Clusters image inputs and target lengths before export, including multi-channel input.
- Reject fitted Clusters saved states without an individual fitted `StandardScaler`, before modifying the receiving model.
- Fix IGTD feature-to-pixel coordinates by inverting the optimized feature permutation before exporting the mapping CSV.
- Apply TINTO zoom once instead of twice in the submatrix image-generation path.
- Correct TINTO feature-coordinate exports when `submatrix=False` and remove the extra multiplication by 255 in that image-generation path.
- Raise `ValueError` when IGTD's pixel grid cannot hold all features, and replace removed NumPy `np.str` usage with Python `str` for DataFrame sample identifiers.

### Installation

After this version is published to PyPI:

```bash
pip install TINTOlib==1.3.3
```

## 1.3.2 - 2026-11-03

TINTOlib 1.3.2 fixes Clusters preprocessing and image export, handles identical training rows in RBF encoding, and updates installation dependencies and compatibility constraints.

### Fixed

- Give each `Clusters` instance its own fitted `StandardScaler` and preserve it in newly saved model state.
- Fix `Clusters` unsupervised image export and validate the dimensions and length of label arrays.
- Handle zero-bandwidth RBF encoding for identical training rows. Matching rows have similarity 1 and different rows have similarity 0; these values map to intensities 255 and 0 without division by zero or negative intensities. Positive-bandwidth encoding retains its existing calculation and fitted intensity range.
- Correct the Factor Analysis description, method parameters, classification examples, installation guidance, and README badge links.

### Compatibility and dependencies

- Declare `scikit-image` as a core dependency for automatic cluster selection.
- Restrict NumPy to versions below 2.4 for the `refined` and `all` extras to retain REFINED compatibility. The core package keeps its existing NumPy range.
- Synchronize package, citation, and CodeMeta versions and release links.
- Include the changelog, citation file, and CodeMeta file in the source distribution.

### Validation

- Add regression tests for zero-bandwidth RBF encoding, new-data intensity scaling, automatic cluster selection, and fitted-state save/load.

### Installation

```bash
pip install TINTOlib==1.3.2
```

## 1.3.1 - 2026-08-26

Previous release. See the [v1.3.1 source](https://github.com/oeg-upm/TINTOlib/tree/v1.3.1).
