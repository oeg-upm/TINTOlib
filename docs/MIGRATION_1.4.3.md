# Migrating from TINTOlib 1.4.2 to 1.4.3

## 1. What changes if you change nothing

| Method | Without any code change | To get the 1.4.2 result |
| --- | --- | --- |
| `TINTO` | Features are relocated to distinct pixels when admissible. | `relocate=None` |
| `TINTO`, `submatrix=False`, `blur=True` | `train_m` is now `False`: images no longer depend on the batch. | `train_m=True` (and `relocate=None`) |
| `DeepInsight`, `Fotomics` | Features sharing a pixel are relocated when admissible. The canvas can now be omitted (20x20). | `relocate=None` |
| `IGTD` | Canvas is the square of side `ceil(sqrt(F))`, not 6x6. | `image_size=(6, 6)` |
| `REFINED`, `Clusters` | Same canvas (one exception in section 8). | nothing |
| `SuperTML` (VF, `feature_importance=True`) | Sample shuffle seeded with `random_seed` (default 1). | see section 5 |
| `FeatureWrap` | Encoding learned on TRAIN only; old saved models must be refitted. | see section 5 |
| All twelve encoders | `transform` requires the TRAIN feature columns (names and order). | pass the TRAIN columns |
| All twelve encoders | NPY/CSV (`format="npy"`) and all `format="both"` files get your usual permissions instead of `0600` where that was used. | use `umask 077` for owner-only files |

## 2. Relocation (`TINTO`, `DeepInsight`, `Fotomics`)

By default, TINTO, DeepInsight and Fotomics now relocate features so that no two of them share a pixel, using an exact assignment solver (`relocate='lsa'`), whenever the configuration and the data allow it. Relocation improved development-set performance in most of our comparisons (97 of 132), but not in every dataset or architecture. Use `relocate=None` to reproduce the original method. The comparisons used 20x20, PCA and no blur; Fotomics was evaluated with MinMax scaling and `outliers_treatment='max/min'`, not with its defaults (LogScaler and `'zero'`).

In TINTO the assignment is global, so features that did not share a pixel can also move; in DeepInsight and Fotomics only features that share a pixel move.

* An **omitted** `relocate` falls back to the 1.4.2 behaviour, without error or warning, when relocation is not admissible: TINTO with `algorithm` other than `"PCA"`, `submatrix=False`, a canvas side below 2 or another setting an active `relocate` rejects, duplicated feature names, non-finite TRAIN values or fewer than 2 features or samples; DeepInsight with `algorithm_rd` other than `"PCA"`; DeepInsight and Fotomics with `algorithm_opt` given; all three with more features than pixels.
* An **explicit** `None`, `"lsa"` or `"greedy"` behaves as in 1.4.2, with its errors. `relocate_metric` without `relocate` asks for `"lsa"`.
* The choice is made at each `fit`. `relocate` is `None` before `fit` when omitted and holds the applied value afterwards. Assigning it before `fit` makes it explicit.
* Cost: there is no automatic size limit. The TINTO cost table takes about 8 bytes x features x pixels (about 800 MB for 224x224 and 2000 features); `relocate=None` avoids it.

## 3. IGTD canvas

| Features F | 1.4.2 | 1.4.3 without a size | To reproduce 1.4.2 |
| --- | --- | --- | --- |
| up to 25 | 6x6 | side `ceil(sqrt(F))` | `image_size=(6, 6)` |
| 26 to 36 | 6x6 | 6x6 | nothing |
| above 36 | `fit` raised | side `ceil(sqrt(F))` | (failed before) |

An unknown `fea_dist_method` now raises `ValueError`.

## 4. Deprecated parameters (they still work and emit `FutureWarning`)

| Method | Deprecated | Use instead |
| --- | --- | --- |
| `TINTO`, `SuperTML` | `pixels=n` | `image_size=(n, n)` |
| `IGTD` | `scale=[h, w]` | `image_size=(h, w)` |
| `DeepInsight`, `Fotomics` | `image_dim=n` | `image_size=(n, n)` |
| `FeatureWrap` | `size=(h, w)` | `image_size=(h, w)` |
| `TINTO` | `train_m` | omit it (`True` is the only way to get the old batch-dependent images while it exists) |
| `DeepInsight`, `Fotomics` (since 1.4.2) | boolean `relocate`, `algorithm_opt` | `relocate=None`, `"lsa"` or `"greedy"` |

Passing an old size parameter together with `image_size` raises `ValueError`.

## 5. Feature columns, FeatureWrap and SuperTML

**Columns.** `transform` raises `ValueError`, before writing anything, if the feature columns differ from those of `fit` in number, name or order. Labels are compared as values: a model fitted on integer labels rejects the same data read from CSV with string headers. Correlated `BIE` without a transformer still accepts any order.

**FeatureWrap.** Scaling, limits and vocabularies are learned by `fit`. `fit_transform` on the same data gives the 1.4.2 images; `transform` on new data can differ, and the 1.4.2 batch-dependent result cannot be reproduced. **Models saved with 1.4.2 or earlier must be refitted on TRAIN** (`transform` raises `RuntimeError`).

**SuperTML-VF.** 1.4.2 shuffled with NumPy's global generator. If you called `np.random.seed(s)` before fitting, `random_seed=s` gives the same order (`random_seed` also seeds the random forest). Unseeded 1.4.2 runs cannot be reproduced.

**SuperTML-EF.** A canvas that cannot give every cell at least one pixel now raises `ValueError` ("too small") in `fit`, for example `image_size=(1, 80)` with 4 features or `pixels=1`; 1.4.2 wrote unusable images with overlapping texts.

## 6. Saved models

* Models keep their canvas, layout, `relocate` and `train_m`, with no warning and no refit (except `FeatureWrap`). Refitting a loaded 1.4.2 model keeps `relocate` and `train_m` as saved.
* The column check uses the names the old state already holds. States that hold none (for example `Clusters` other than `kde`) are not checked.
* A `Clusters` state without `format` now loads with `"png"`; set `model.format` after loading if you relied on the receiver's.
* Models saved by 1.4.3 are not supported by earlier versions.

## 7. Files and loading

* `load_images`: the element limit is per image; the batch is limited to 2 GiB (`max_batch_bytes`, `None` disables it).
* `format="npy"`: files are no longer flushed to disk; an existing read-only NPY is not replaced; output paths through symlinks are refused.
* `format="both"` now works on filesystems without hard links (for example exFAT), and never replaces an existing file. There each file is written directly under its final name: another process can see it half written, and it can be left incomplete if the process dies. The cleanup after a failure checks identity before deleting, but does not protect against another process modifying the folder at the same time.

## 8. Known limitation

`Clusters` with `algorithm="mixMethod"`, `ensamMethod=["factor"]` and fewer TRAIN samples than `n_clusters` can give a canvas larger than in 1.4.2, with more padding and no loss of information.
