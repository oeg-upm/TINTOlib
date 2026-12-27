# Changelog

## 1.5.0rc4 - Unreleased

With the same arguments, the files on disk are identical to those of 1.4.3. The only change by default is a summary printed after each fit.

### Added

- **`target`**, keyword-only, in the twelve encoders and in `AbstractImageMethod`, `MappingMethod` and `ParamImageMethod`: the column to predict, as a position (Python indexing) or as its exact name. The default, `-1`, is the last column, as before. An integer is always a position, also when the column names are integers. It is not used with `problem="unsupervised"`. New data may have the target column under another name or position if `target` still selects it; changing `target` after `fit` requires fitting again (`transform` raises `RuntimeError`). It is saved with the model; models saved by earlier versions load with `-1`.
- **`png_channels`**, keyword-only, in `TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `BIE` and `FeatureWrap`: `None` (default) writes the usual RGBA PNG and `1` an 8-bit single-channel PNG (mode `L`) with the same pixels as its R channel. It needs a gray colormap (`REFINED` uses `viridis` by default, so pass `cmap="gray"`) and also applies to the PNG of `format="both"`; the NPY does not change. With `format="npy"` it raises `ValueError`. Models saved by earlier versions load with `None`.
- **`gray_from_rgba`** (keyword-only, default `False`) in `load_image` and `load_images`: reduces an opaque gray RGBA image to its single channel, as if the mode `L` PNG had been loaded. Single-channel images do not change, so folders with both kinds can be read together.
- **`transform_to_arrays(X, *, representation="native", max_batch_bytes=2 * 1024 ** 3)`** in the twelve encoders: returns the synthetic images of a DataFrame in one NumPy array, in row order, without writing files or changing the encoder, apart from a transformer that changes itself when it transforms. `"native"` gives the values, dtype and shape of the NPY files and `"exported"` those read by `load_image` from the PNG files. `X` holds only the features of `fit`, without the target; infinite values and images with NaN raise `ValueError`. Custom encoders need `format="both"` support.
- **`TINTOlib.morphology`**: `analyze_morphology(encoder, X_train)` describes what a fitted encoder does with each feature of your tabular data and each pixel of its synthetic images. It draws through `transform_to_arrays`, writes nothing and does not change the encoder, apart from a transformer that changes itself. It is a diagnostic tool: it does not score or rank methods and does not predict the performance of a model.
  - **What it describes:** the state of every feature, shared pixels, what each pixel holds, the structural, variable and background supports (each with its quality), Moran's I and Geary's C on G, J and S, the average synthetic image and its deviation, whether similar features sit together, a semivariogram, the samples of each cluster of `CLUSTERS`, image sizes to compare, what the PNG does with the values and whether a synthetic image depends on the rows drawn with it. That last check, `order_audit()` and `seed_audit()` compare pixel by pixel: a difference counts as rounding only if no pixel changes by more than about a millionth of its value. A step that would need too much memory is skipped and listed by `not_checked()`.
  - **The report:** `save("report.html")`, `.md` or `.pdf` writes it with its figures; `to_text()`, `to_dict()`, `pixel_map()`, `plot()`, `plot_pixels()`, `plot_average()`, `plot_similarity()`, `plot_semivariogram()`, `plot_clusters()` and `canvas_sizes()` give its parts. `detail="basic"`, in `save()` and `to_text()`, keeps only the essentials, in two or three pages; `"full"`, the default, is the whole report.
  - **Notes:** `good_practices()` says what to look at, how it happens, why it matters, the code to change it and what has been published about it; `not_checked()` lists what was left out.
  - `order_audit()` and `seed_audit()` fit new encoders to see how much the synthetic images change with the order of the columns or with the random seed, and `semivariogram()` describes synthetic images on a domain by distance; it raises `ValueError` for NaN or infinite values inside the domain.

### Changed

- **`fit` and `fit_transform` now print a summary by default.** When the fit ends, a summary of the morphology report of the TRAIN features says what the synthetic images hold, what to look at before training and how to get the complete report. `report=False` (keyword-only) removes it, and the environment variable `TINTOLIB_REPORT=0` removes all of them. The fit takes somewhat longer because of the summary. It has a limit of about 30 seconds; a step that has already started is not cut short, so it can take somewhat longer. The files on disk and the fitted encoder do not change. `transform` and `transform_to_arrays` print nothing.
- **Warning when relocation is not applied for lack of pixels.** `TINTO`, `DeepInsight` and `Fotomics` now emit one `UserWarning` per `fit` or `fit_transform` when `relocate` is omitted and having more features than pixels is the only reason why features are not relocated. The images do not change. Use a larger `image_size`, or `relocate=None` to keep the layout without the warning.
- **The target column needs a unique name.** If another column has the same name, `fit`, `transform` and `fit_transform` raise `ValueError`. Until 1.4.3, when the name of the last column was repeated, the feature with that name was also removed, and with regression this could finish without an error. TINTOlib still accepts repeated names among features, but the transformer may reject them, as scikit-learn 1.9.1 does.
- **Data with only the target column** raise `ValueError` ("at least one feature column") before the transformer runs.

### Fixed

- Documentation of `cmap` in `TINTO`: `cmap=None` uses Matplotlib's default colormap, which is in color, and does not write single-channel images; use `png_channels=1`.
- Documentation of `relocate` in `TINTO`, `DeepInsight` and `Fotomics`: PCA was used in the comparisons of TINTO and DeepInsight, not in those of Fotomics.

## 1.4.3 - 2026-12-24

See the [migration guide](docs/MIGRATION_1.4.3.md) for how to reproduce 1.4.2.

### Changed

- **Relocation is the default in `TINTO`, `DeepInsight` and `Fotomics`.** By default, TINTO, DeepInsight and Fotomics now relocate features so that no two of them share a pixel, using an exact assignment solver (`relocate='lsa'`), whenever the configuration and the data allow it. Relocation improved development-set performance in most of our comparisons (97 of 132), but not in every dataset or architecture. Use `relocate=None` to reproduce the original method. The comparisons used 20x20, PCA and no blur; Fotomics was evaluated with MinMax scaling and `outliers_treatment='max/min'`, not with its defaults (LogScaler and `'zero'`). In TINTO the assignment is global, so features that did not share a pixel can also move; in DeepInsight and Fotomics only features that share a pixel move. When the argument is omitted and relocation is not admissible, the method behaves as with `None`, without error or warning; `relocate_metric` alone asks for `'lsa'`. There is no automatic size limit: the TINTO cost table takes about 8 bytes x features x pixels (about 800 MB for 224x224 and 2000 features). Saved models keep their value. `DeepInsight` and `Fotomics` now expose a `relocate` attribute.
- **New default canvas for `IGTD`.** Without a size, `IGTD` now uses `image_size="squared"`, the square of side `ceil(sqrt(F))`, instead of the fixed 6x6 canvas; `image_size=(6, 6)` reproduces it. With up to 25 features the canvas is smaller than 6x6; with 26 to 36 it is 6x6 as before; above 36 the old default could not hold the features and `fit` raised `ValueError`, while it now succeeds. `REFINED` and `Clusters` keep the square canvas of earlier versions (`"squared"`). Saved models keep their canvas and layout.
- **`TINTO` `train_m` now defaults to `False`.** With `submatrix=False` and `blur=True` each image is drawn on an empty canvas, so it depends only on its own sample; `train_m=True` gives the 1.4.2 images. With `blur=False` the images are unchanged. Saved models keep their value.
- **`transform` requires the TRAIN feature columns.** Every encoder now raises `ValueError`, before the transformer runs and before anything is written, when the feature columns differ from those of `fit` in number, name or order. Code that worked with other names (for example, a CSV read with string headers after fitting a DataFrame with integer labels) now fails. Without this check `Clusters`, `Fotomics` with `LogScaler` and `transformer=None` could place values in the wrong pixels. Correlated `BIE` without a transformer keeps accepting the columns in any order.
- **File permissions.** NPY and CSV files of standalone `format="npy"`, and all files of `format="both"`, now get the user's usual permissions (the umask default; an existing file keeps its own) instead of `0600` where earlier versions used it. An existing read-only NPY is no longer replaced. Standalone NPY exports and their CSV files are not flushed to disk (no `fsync`). `format="png"`, the default, already wrote the same CSV with the usual permissions (also in 1.4.2); use `umask 077` for owner-only files.
- **`load_images` limits the batch by memory.** The 16,777,216-element limit applies to each image; the batch is limited by the new `max_batch_bytes` (2 GiB by default, `None` disables it).

### Added

- **`image_size`**, keyword-only, in `TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `Clusters`, `SuperTML` and `FeatureWrap`: `(height, width)` in pixels, or `"default"`; `IGTD`, `REFINED` and `Clusters` also accept `"auto"` and `"squared"`. Canvases need not be square. `TINTO`, `DeepInsight` and `Fotomics` keep 20x20, `SuperTML` 224x224 and `FeatureWrap` 8x8 by default. `DeepInsight` with t-SNE uses perplexity `min(height, width)` on a non-square canvas, and `TINTO` with `blur=True, submatrix=False` takes the blur radius from the shorter side. `"auto"` gives the most compact layout, which may be rectangular: a rectangle may not fit networks that need square inputs or the patch size of a ViT.
- **`max_batch_bytes`** (keyword-only) in `load_images`.
- **`TINTOlib.__version__`**, read from the installed package metadata (`"unknown"` when not installed).

### Deprecated

- **`pixels` (`TINTO`, `SuperTML`), `scale` (`IGTD`), `image_dim` (`DeepInsight`, `Fotomics`) and `size` (`FeatureWrap`)** are replaced by `image_size`. They keep their position, give the same result and now emit a `FutureWarning` when passed. Combining one of them with `image_size` raises `ValueError`. `image_dim` is now optional.
- **`train_m` (`TINTO`).** It will be removed; passing `True` or `False` emits a `FutureWarning`.

### Fixed

- **REFINED: private temporary directory per fit.** The files exchanged with the MPI hill climbing were written with fixed names in the working directory, so concurrent fits could collide or load each other's mapping. Each fit now uses its own temporary directory, which is removed also when the fit fails or is interrupted, and the loaded mapping is checked against the fitted variables before it is accepted. MDS, seed, MPI command and resulting layout are unchanged.
- **Integer parameter validation.** `BarGraph` (`pixel_width > 0`, `gap >= 0`, `zoom > 0`), `DistanceMatrix` and `Combination` (`zoom > 0`) and `SuperTML` (`pixels > 0`, `font_size > 0`) reject booleans and non-integers with `TypeError` and out-of-range values with `ValueError`, at construction and again before writing. NumPy integers are accepted by all of them (new for `pixel_width` and `gap`). A negative `gap` no longer passes the `BarGraph` constructor. Values that were previously tolerated, such as a float `font_size` or `zoom=True`, are now rejected.
- **SuperTML-VF reproducibility and diagnostics.** The sample shuffle used to compute feature importances now uses a local generator seeded with `random_seed`, so it no longer depends on (or changes) NumPy's global random state; it gives the order the previous version gave after `np.random.seed(random_seed)`. One `UserWarning` per transform now reports samples and features whose text did not fit the image (images are unchanged). All-zero importances raise a clear `ValueError` instead of failing while converting NaN to an integer.
- **FeatureWrap learns from TRAIN only.** Scaling, interval limits and category vocabularies were refitted on every `transform` batch, so the image of a sample depended on the other samples. They are now learned per column by `fit` and only applied by `transform`; `fit_transform` on the same data gives the same images as before. Visible changes: `transform` on new data can differ from 1.4.2 (values outside the TRAIN range fall in the extreme intervals); an insufficient `size` is reported by `fit`; unknown categories, or columns that differ from TRAIN in number, name or order, raise `ValueError`; changing `bins` after `fit` has no effect until refit; models saved with earlier versions must be refitted on TRAIN (`transform` raises `RuntimeError`); and `fitted_state_["layout_unavailable_reason"]` is now `"bit_packed_layout_not_exposed"`.
- **Standalone `format="npy"` destination safety** in `TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `BIE` and `Clusters`, matching the other five encoders. Output folders, subfolders or files reached through a symlink are now refused with `ValueError` (the macOS `/tmp`, `/var` and `/etc` links are still accepted). The mapping encoders now write NPY rasters and `features_positions.csv` atomically, and all seven write the problem CSV atomically, so a failed write leaves no partial file and keeps the previous one. Existing regular files are still overwritten; names, CSV content, dtypes and values are unchanged.
- **`format="both"` on filesystems without hard links** (for example exFAT) now works: each file is created exclusively and written directly under its final name, so an existing file is never replaced. There another process can see a file half written, and a process that dies can leave it incomplete. After a failure the files of the export are removed, checking their identity first; this does not protect against another process modifying the folder at the same time.
- **SuperTML-EF rejects a canvas too small for its cells.** If a cell would be less than one pixel wide or high, `fit` (and `transform`, if the canvas was changed afterwards) now raises `ValueError` ("too small") instead of writing overlapping texts. This includes tiny square canvases, such as `pixels=1` with 4 features, for which 1.4.2 wrote an unusable image. SuperTML-VF and the images of valid canvases are unchanged.
- **No empty parent folders after a failed `format="both"` export:** the missing parents created by the export are removed again if they are still empty.
- **`TINTO` with `train_m=False` and `submatrix=False`** no longer fails with an unassigned variable.
- **`TINTO` with `submatrix=False` and `verbose=True`** no longer fails while exporting.
- **`IGTD`:** an unknown `fea_dist_method` raises `ValueError` listing the allowed values instead of `UnboundLocalError`.
- **`Clusters`:** loading a state without `format` uses the default format instead of keeping the receiver's.
- Documentation of `LogScaler` (offset per feature, one global maximum), of the IGTD distance methods and of TINTO `distance` and `train_m`.

## 1.4.2.post1

New project description and metadata on PyPI. The code and dependencies are the same as in 1.4.2.

## 1.4.2

This cumulative version extends native PNG, NPY and separated dual export to all twelve built-in encoders.

### Added

- **Transversal post-fit inspection (`fitted_state_` and `intensity_bounds_`) across all twelve built-in encoders** (change prepared for `1.4.2`; zero constructor signature changes, zero COORD API removals or additions on `FeatureWrap`/`SuperTML-VF`, zero exposure of raw TRAIN data, live estimators/scalers, or `__dict__` dumps):
  - All twelve concrete encoders (`TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `Clusters`, `BarGraph`, `DistanceMatrix`, `Combination`, `BIE`, `SuperTML`, `FeatureWrap`) expose read-only `@property` attributes `fitted_state_` and `intensity_bounds_` (raising `RuntimeError` before valid `fit`/`fit_transform` or after a failed fit/refit, and `AttributeError` on assignment or deletion).
  - **Unified core schema (9 universal keys) + family/method extensions:** Core keys `method`, `transformer_type` (effective fitted preprocessor captured in private `_fit_transformer_type`; mandatory `StandardScaler` on `Clusters`—documented as `Clusters`'s own input scaler—and `None` when absent in legacy states), `feature_names` (original TRAIN order; `None` for non-KDE `Clusters`, `FeatureWrap`, and legacy states lacking saved names), `spatial_metadata`, `grid_shape` (logical pre-zoom shape), `layout_status`, `layout_unavailable_reason`, `intensity_bounds`, and `intensity_bounds_status`. Exact key counts per encoder: `FeatureWrap` (9), `BarGraph`/`DistanceMatrix`/`Combination` (10), `REFINED` (11), `TINTO` (12), `DeepInsight`/`Fotomics`/`BIE` (13), `IGTD`/`Clusters`/`SuperTML` (14).
  - **Method semantics & compatibility:** `IGTD` preserves its exact 14-key Phase I schema and consolidates `fitted_state_` to a single `_build_coordinates_payload` pass (0 passes when `_coord_layout_available is False`). `DeepInsight` and `Fotomics` report 2-state `feature_relevance_status` (`"available"` / `"unavailable"`, where `"unavailable"` covers both non-relevance fits and uncertified legacy states) while preserving `_features_relevance` and `feature_relevance_` semantics. `BIE` tracks private `_fit_bie_mode` (`"learned_pearson_greedy"` / `"original_order"` / `None`) so partial/legacy states missing `correlated` provenance preserve unknown `order_source=None` across loads and resaves without inheriting receiver config, rejects post-fit `correlated` contradictions against accredited learned state on `fitted_state_` without changing COORD/render, and reports `layout_status="unavailable"` (`"ambiguous_duplicate_feature_names"`, `feature_regions`/`spatial_metadata`/`grid_shape`/`feature_order_indices`/`ordered_feature_names=None`) on duplicate-column supervised `cBIE` while keeping `RuntimeError` on `get_feature_regions()`. `SuperTML` tracks `_fit_variant` (`"EF"`/`"VF"`/`None`), `_vf_feature_names`, and `_vf_importance_estimator`, clearing opposite-mode state on refit/load, pre-validating `_vf_feature_names` labels/cardinality pre-mutation, preserving unknown `_fit_variant=None` (`variant=None`, `layout_status="unavailable"`, `layout_unavailable_reason="fit_variant_unavailable"`) across loads/reads/resaves without reviving from receiver config, conservatively inferring donor variant only from unequivocal valid donor fields, rejecting genuine post-fit EF↔VF config mismatch on snapshot read, and keeping `feature_importances` strictly separate from `feature_relevance` (`"unverified_or_legacy"` with `feature_names=None` on legacy VF pickles).
  - **`intensity_bounds_` contract:** Exposes only encoder-learned TRAIN intensity bounds: `IGTD` global `(lo, hi)` float tuple (or `None` on legacy pickles without bounds) and `Clusters` channel-structured defensive dict (`domain="pre_scale_entity_score"`, `target_scale=(0.0, 255.0)`, `channels` tuple over active channels only, excluding padding and empty RGB channels, mapping mono `kmeans`/`kmedoids` via `ordenClusters`, excluding prescribed zero-width RBF `sigma == 0` as `"not_applicable"`, strictly distinguishing absent legacy `data_min_`/`data_max_` or instance `sigma`/`sigmaArray` (`"unavailable"`) from present invalid/corrupt values including `None`, bools, mixed-bool lists, non-1D/truncated arrays, or non-integer `n_features_in_` (`RuntimeError`) without altering direct COORD, conservatively classifying legacy non-bool `RBFMethod` as unverified/unavailable, supporting `"partial"` in `mixMethod`, and returning `None` overall when zero active channels have TRAIN-learned bounds). `Clusters` tracks private `_fit_cluster_mode` to reject post-fit incompatible config mutations (`algorithm`/`ensamMethod`/`RBFMethod`/`metric`) on `fitted_state_`/`intensity_bounds_` without altering existing COORD or rendering paths. The other ten encoders return `intensity_bounds_ = None` (`intensity_bounds_status="not_applicable"`).
  - **Persistence & receiver hygiene:** Loaders validate `_fitted` (default `False` when absent) and new private S metadata pre-mutation without breaking historical COORD vetoes, deferred COORD validations, `ParamImageMethod` late-overlay invalidation, or unfitted `png_clip` legacy transformer fallback, and clear absent learned state (`sigma`/`sigmaArray`, `SuperTML` opposite-mode attributes, `BIE` `__columns_sorted`, absent layout arrays) so pre-fitted receivers do not leak state across loads or resaves.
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
  - `png_clip=None` remains the default for `TINTO`, `REFINED`, `DeepInsight`, and `Fotomics`, keeping historical per-image PNG scaling. On `IGTD`, omitting `png_clip` resolves via a private non-persisted default to `"auto"` (fixed `(0, 255)` PNG scale) for `format="png"` and `format="both"`, and to `None` for `format="npy"`; passing `png_clip=None` explicitly on `IGTD` selects per-image visual PNG autoscaling only and does not restore batch intensity scaling.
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
  - With `relocate="greedy"`, TINTOlib uses Native Greedy Assignment (based on Brown et al.) on the active displacement cost; it remains a heuristic with no global-optimality guarantee.

### Changed

- **Opt-in bar clipping:** BarGraph and the BarGraph channel of Combination support clip_bars=True, which bounds scaled heights before rasterization. The default False preserves historical negative-slice wraparound for observations below TRAIN minima (F01).
- **Opt-in TINTO relocation:** `relocate=None` preserves the legacy path. The `"lsa"` and `"greedy"` options select global feature-to-pixel assignment for the supported `PCA`/`submatrix` layout. `"lsa"` solves the cost matrix exactly; `"greedy"` uses TINTOlib's Native Greedy Assignment (based on Brown et al.) described below. `relocate_metric` changes the active cost on fit, independent of stored positions reused by `transform`.
- **Canonical feature-identity tie-breaking for active relocation (`RELOCATE-TIE-01`, change prepared for `1.4.2`):**
  - During active relocation fits (`relocate="lsa"` or `"greedy"`) in `TINTO`, `DeepInsight`, and `Fotomics`, assignment rows (and colliding-pixel keeper selection in `DeepInsight`/`Fotomics` when exact relevance ties occur) are ordered ephemerally by a canonical feature identity derived from post-`transformer` TRAIN column content (chunked SHA-256 of exact little-endian numeric values with explicit type/dimension/length header, normalizing `-0.0` to `+0.0` without lossy float casts), using typed feature-label identity as a secondary key only when column contents are equal (falling back deterministically to an allowed typed label key when column content is outside the supported numeric/bool domain, and preserving relative order within truly indistinguishable classes). No new public parameter is added, no cost rounding or epsilon perturbation is applied, and no digests, column values, or canonical ranks are persisted in saved models.
  - **Contract and limits:** Given identical semantic feature identities, coordinates, exact relevances, and unperturbed costs within the same backend/profile and seed, permuting only the input feature order does not alter the identity-mapped assignment. Strictly higher relevance (including representable near-ties) always keeps its pixel without quantization. Destination grids remain in row-major geometric order. This does **not** alter `PCA`, `FFT`, normalization, relevance computation, `PixelsCentroidsAssigner` initial assignment, `DeepInsight`/`Fotomics` additional-relocation no-collision fits (global `TINTO` E2 relocation does not have a no-collision bypass), or `relocate=None`, and does **not** promise end-to-end column-order invariance when upstream `PCA`/`FFT` arithmetic changes coordinates or relevances. Direct unbound utility calls (`RelevanceAssigner.assign` without bound order, `solve_tinto_e2_relocation` without internal `_feature_order`) preserve historical input-row ordering.
  - **Refit layout impact and persistence:** Refitting an active relocation encoder can produce a different layout than earlier builds—for `"lsa"` when multiple optimal assignments tie on minimum cost (preserving the exact same minimum objective of the unperturbed problem), and for `"greedy"` because canonical row ordering can change the heuristic trajectory and cost even without ties (no optimality or universal parity is claimed). Saved fitted layouts are reused on `loadHyperparameters` and `transform` without re-solving, hashing, or changing stored positions.
- **Native Greedy Assignment (based on Brown et al.) for `relocate="greedy"`** in `TINTO` (compatible `PCA`/`submatrix` configuration), `DeepInsight`, and `Fotomics` (change prepared for `1.4.2`):
  - The `"greedy"` selector now runs TINTOlib's own **Native Greedy Assignment (based on Brown et al.)** using greedy initialization and local improvement via swaps of assigned pixels and moves to unused pixels until no strictly improving move remains. It is a heuristic with no global-optimality guarantee; `"lsa"` remains the exact option for the cost matrix.
  - Scientific attribution (citing algorithmic methodology, not use or redistribution of third-party software):
    - Brown, P., Yang, Y., Zhou, Y., & Pullan, W. (2017). A heuristic for the time constrained asymmetric linear sum assignment problem. *Journal of Combinatorial Optimization*, 33(2), 551–566. https://doi.org/10.1007/s10878-015-9979-2
    - Brown, P., Pullan, W., Yang, Y., & Zhou, Y. (2016). Fast and accurate non-sequential protein structure alignment using a new asymmetric linear sum assignment heuristic. *Bioinformatics*, 32(3), 370–377. https://doi.org/10.1093/bioinformatics/btv580
  - Specific tie-breaking policy, exact arithmetic handling, seeding, and descriptor refresh are TINTOlib implementation decisions.
  - **Routes and defaults:** `relocate=None` and `relocate="lsa"` preserve their existing wiring and contracts (without claiming universal equality across all environments), and legacy `algorithm_opt="greedy"` remains supported for initial assignment in `DeepInsight` and `Fotomics` even without `relocate` (retaining the existing `FutureWarning`, with no new deprecations).
  - **Seeding (`random_seed`):** The existing `random_seed` parameter (no new alias) controls the greedy initial search order through a private per-role RNG. For the same canonical cost matrix, role, supported seed or `RandomState` snapshot, and identical numeric profile and version, the solver seeks a reproducible mapping; different seeds may yield the same mapping, and this is not a general guarantee across pixels, layouts, platforms, or upstream encoder randomness. `random_seed=None` uses private entropy without a repeatability guarantee. The solver does not consume the global NumPy RNG and reads a `RandomState` snapshot without advancing it. In `Fotomics`, historically accepted/ignored seed types remain accepted only through the legacy binding when entering greedy search (emitting a `UserWarning` and using private entropy; not guaranteed on other paths or when no greedy solve runs). Historical centroid clustering seed `23` is unchanged.
  - **Dependencies:** The `greedy` extra adds `numba` (with the `pyproject.toml` version ranges and markers) alongside TINTOlib's base and transitive dependencies; `all` retains MPI and NumPy constraints. `numba` is required for any non-empty greedy solve, including on the exact arithmetic path. Loading is lazy: if no greedy solve executes, `numba` is not loaded by that path; without `numba`, entering a non-empty greedy solve raises `ImportError` with installation guidance (not merely constructing or selecting the option when no greedy solve runs) and never silently falls back to `"lsa"`. The former external dependency `asymmetric-greedy-search` is retired in `1.4.2` and is not imported, declared as a dependency, or distributed.
  - **Persistence and synthetic outputs:** Saved fitted positions are reused without re-solving on verified state paths (no universal pickle compatibility or arbitrary state-migration guarantee). Refitting with `"greedy"` may produce a different layout, and therefore different synthetic `PNG`/`NPY` images, compared with earlier releases; `PNG`/`NPY` export contracts are unchanged.
- **IGTD implementation (PR #36 engine adaptation + deliberate `1.4.2` inductive intensity contract):**
  - *Engine adaptation (Javier López, PR #36):* Preserves the feature-distance convention (including `1 - rho`), optimizer/matrix helpers, layout geometry, and COORD/attribution contracts. Historical GO04 recorded exact comparisons for its focal GRID and motor cases; end-to-end and performance claims require separate evidence.
  - *Deliberate `1.4.2` inductive intensity scaling and restored original PNG scale (change prepared for `1.4.2`):* Citing upstream `zhuyitan/IGTD` (`Scripts/IGTD_Functions.py`, fixed `vmin=0`/`vmax=255` grayscale scale and white `255` background) as algorithmic precedent (the batch-rescaling issue belonged to TINTOlib's inductive adaptation contract, not to the original paper), `IGTD` now learns a single global `(lo, hi)` intensity range on post-`transformer` TRAIN data during `fit` (requiring a non-empty 2D finite real numeric matrix with strictly positive finite span) and reuses it inductively during `transform` via `255 - (x - lo) / (hi - lo) * 255` without batch re-estimation. Supported dtypes are `float32` (native `float32` eligibility depends strictly on dtype and fitted bounds; finite `float32` positions are preserved elementwise and only non-finite positions are recomputed in `float64` from their original values and bounds so extreme samples never alter another sample's precision), `float64`, and signed/unsigned integers within `[-2**53, 2**53]` (evaluated in `float64` to eliminate integer overflow and unsigned wraparound without silent lossy 64-bit integer conversion). Unoccupied padding cells are explicitly set to `255.0` (never relying on `NaN` as a background sentinel; anchors whose value equals `255.0` preserve inverted polarity).
  - *PNG default, unclipped NPY, and compatibility:* Omitting `png_clip` on `IGTD` now resolves via a private non-persisted default to `"auto"` (fixed `(0.0, 255.0)` PNG scale) for `format="png"` and `format="both"`, and `None` for `format="npy"`. Native `float64` NPY rasters remain unclipped (shifted inference samples can produce values `< 0` or `> 255`, so new inference NPY outputs are deliberately not promised to equal historical batch-scaled inference outputs). No legacy/batch switch is introduced; passing `png_clip=None` explicitly affects per-image PNG visual autoscaling only, and historical batch-scaled IGTD experiments remain reproducible via the corresponding historical PyPI release. Saved fitted IGTD states with TRAIN bounds validate all essential persisted fields (`transformer`, `scale`, `coordinate`, `index`, `min_id`, `_features_mapping`, `zoom`, `problem`, `format`, `cmap`), COORD availability, and layout coherence before mutating the receiver (preventing partial-state inheritance from previously fitted instances), and `transform` preflights bounds and layout availability before invoking `transformer` or creating output folders. Legacy fitted IGTD pickles lacking saved TRAIN bounds still load for verified COORD inspection without inheriting absent receiver fields (`intensity_bounds_` is `None`, `fitted_state_["intensity_bounds_status"] == "unavailable"`, missing `png_clip` stays `None`) and raise a descriptive `RuntimeError` on `transform` until refitted on the original TRAIN data.
  - *Post-fit inspection:* `IGTD` exposes read-only `@property` views `intensity_bounds_` (immutable `(lo, hi)` float tuple, or `None` when unavailable in a legacy fitted state) and `fitted_state_` (14-key defensive `dict` snapshot with `method`, `transformer_type`, `feature_names`, `coordinates`, `spatial_metadata`, `grid_shape`, `layout_statistics`, `layout_status`, `layout_unavailable_reason`, `intensity_bounds`, `intensity_bounds_status`, `selected_permutation` as pixel-slot → feature index, `best_record_index` as the selected optimization-record index rather than an iteration count, and `objective_value` as the finite `err[min_id]` captured at fit), now generalized across all twelve built-in encoders under the transversal `1.4.2` `fitted_state_`/`intensity_bounds_` contract documented under **Added**.

- **Behavior change (`format="both"` destination hardening across all twelve encoders, including the seven from `1.4.1`):** Dual export now validates the full ancestor directory chain before `fit` and directory creation, rejecting non-empty or non-directory targets, lexical `..` path traversal, and symlink ancestors (preserving only macOS system links `/tmp`, `/var`, and `/etc` as non-final ancestors), confining sample files, `<problem>.csv`, `image_exports.csv`, and `features_positions.csv` under the canonical output root, and surfacing rollback failures (`RuntimeError`) instead of hiding them. Callers using symlinked parent paths or `..` segments in `format="both"` must pass a canonical/resolved new or empty directory path.

### Fixed

- **Relocation cost in `DeepInsight` and `Fotomics` (`relocate` active)** (change prepared for `1.4.2`). The cost matrix read its columns in the wrong order, so the feature index was used as the weight. Relocation now minimizes the relevance-weighted Manhattan distance from each displaced feature to its new pixel (`"lsa"` finds the minimum; `"greedy"` remains an approximation). New fits that have pixel collisions can produce different layouts than before, with either solver; fits without collisions and `relocate=None` are not affected.
- **Explicit capacity limit for active relocation.** With `relocate` active and more features than `image_dim * image_dim` pixels, `fit` and `fit_transform` now raise `ValueError` (`CAPACITY_EXCEEDED`) before any assignment solver runs. Previously `"lsa"` returned a layout that still had collisions, and `"greedy"` failed later inside its backend. The internal relevance assigner also rejects non-finite or out-of-range input and incomplete solver output.
- **Saved states are not recomputed.** Previously fitted objects keep their stored positions when loaded and transformed, including layouts with remaining collisions; the new rules apply only when fitting again.

### Deprecated

- **Boolean `relocate` and the `algorithm_opt` parameter in `DeepInsight` and `Fotomics`** (change prepared for `1.4.2`). The canonical API is `relocate=None`, `"lsa"` or `"greedy"`. Legacy arguments keep working with the same legacy argument normalization and documented invalid-combination errors (corrected capacity/cost checks and dependency/seed errors apply on new fits under their documented contracts), and a valid legacy call to either constructor now emits one `FutureWarning` (subject to Python's standard warning filters). No removal version or date has been set. `fit`, `transform`, `saveHyperparameters` and `loadHyperparameters`, including loading older saved states, emit no migration warning. `TINTO` is unaffected.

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

- **COORD and attribution:** Fitted layout and relevance views are read-only and limited to supported layouts. Available views depend on encoder, fitted state and provenance of older saved states. Layout anchors describe spatial placement. Attribution projection aggregates caller-aligned signed values under explicit budgets and collision policies.
- **FIT and export:** fit_transform fits once before export. transform reuses fitted encoder state. FeatureWrap retains legacy batch-dependent internal preprocessing during transform. SuperTML-VF uses a global NumPy shuffle before one forest-based importance calculation in fit and requires the resolved Arial face; parallelism and font details can change observed pixels.
- **F01/F02/F14:** Legacy bar wraparound remains by default. BOTH rejects unsafe destinations by design. Legacy PNG handling of degenerate DistanceMatrix and Combination observations remains platform dependent; native NPY and BOTH reject non-finite rasters.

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
- **Validation profile scope:**
  - *Cumulative `1.4.2` validation (synthetic data, CPython `3.14.11` / macOS `arm64`):* of the 357 test IDs in the selected census, 297 have passing evidence: 83 passed in the final focal run and 214 passed in an earlier run of the same campaign and were carried over by impact analysis. 56 unaffected IDs were not executed and 4 are deferred. This is not a pass of all 357 tests, a cross-platform guarantee or a performance result.
  - *Native Greedy Assignment focal checks:* Focal synthetic tests for the native greedy solver were executed on CPython `3.14.10` / macOS `arm64` with `Numba 0.68.1` in the `greedy` profile, and in the base profile without Numba for `"lsa"` canaries. This is not a cross-platform or performance guarantee, and the exact arithmetic path can be more costly on non-lattice cost matrices.
  - *Historical `1.4.2` antecedent scope (not re-executed on the native greedy derivative):* The `156/156` synthetic cases + `18` selected unit methods (with `19` unchanged unit methods transferred by impact analysis, not re-executed) belong to antecedent `NPY-R3` on CPython `3.14.10` / macOS `arm64` (`NumPy 2.5.5`, `Pillow 12.3.0`, without `torch`), and are not attributed to the native greedy derivative. Similarly, `7/7` `CP314` foci (`7/14` logical) belong to antecedent `E` (`CP311` on HOLD, `CP315` deferred, limited `COMPAT12` and `MPI7` coverage with no new effective MPI run in `E`, not full acceptance). Cross-platform, older Python/NumPy, and predictive-performance claims remain out of scope.

### Installation

PyPI and GitHub are the distribution channels intended for this version. See the README for installation.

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
