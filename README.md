# TINTOlib: Python Library to convert Tabular Data into Synthetic Images

[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-View%20Benchmarks-brightgreen?logo=github)](https://oeg-upm.github.io/TINTOlib/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/oeg-upm/TINTOlib/blob/main/LICENSE)
[![Python Version](https://shields.io/badge/python-3.9+-blue)](https://pypi.org/project/TINTOlib/)
[![Documentation Status](https://app.readthedocs.org/projects/tintolib/badge/?version=latest)](https://tintolib.readthedocs.io/en/latest/)
[![Open In Colab-CNN](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/Notebooks/Challenge/Regression_CNN.ipynb)
[![Open In Colab-CNN+MLP](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/Notebooks/Challenge/Regression_CNN%2BMLP.ipynb)
[![Open In Colab-ViT](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/Notebooks/Challenge/Regression_ViT.ipynb)
[![Open In Colab-ViT+MLP](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/Notebooks/Challenge/Regression_ViT%2BMLP.ipynb)
[![Ask DeepWiki](https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/deepwiki-badge.svg)](https://deepwiki.com/oeg-upm/TINTOlib)
[![PyPI Downloads](https://static.pepy.tech/badge/tintolib)](https://pepy.tech/projects/tintolib)

**Version 1.4.3.** Installation commands below select the distribution currently available from the package index.


---

<div>
    <p align = "center">
    <img src="https://raw.githubusercontent.com/DCY1117/TEMP-Images/refs/heads/main/TINTOlib-images/logo.svg" alt="TINTO Logo" width="150">
    </p>
</div>

## 📊 Benchmarks & Results

- Explore detailed benchmark results, model comparisons, and performance tables for TINTOlib on various datasets.
- 👉 **See the latest benchmarks:** [TINTOlib Benchmarks (GitHub Pages)](https://oeg-upm.github.io/TINTOlib/)

---

## 🎉 New Free Course on Udemy! (Spanish) 🎉

**We’ve just launched a 100% free course on Udemy** about **using TINTOlib** and developing **Hybrid Neural Networks**.

Learn how to turn tabular data into synthetic images and apply CNNs, ViTs, and hybrid architectures like a pro.

<p align="center">
  <a href="https://www.udemy.com/course/tintolib-deep-learning-tabutar-data-con-imagenes-sinteticas/?referralCode=16B7C59C2E3B0BD249D0" target="_blank">
    <img src="https://img.shields.io/badge/Udemy-Free%20Course-blueviolet?style=for-the-badge&logo=Udemy&logoColor=white" alt="Access the Course on Udemy"/>
  </a>
</p>

---

<!-- ====== Video Card (visible directamente) ====== -->
### 🎬 TINTOlib — Overview Video (English)

https://github.com/user-attachments/assets/96e63eb4-2e06-4eb9-9f72-e1f530ffad37

---

### 📺 VideoTutorial Course (English/Spanish)

🎥 Prefer not to register on Udemy or looking for the English version of the course? No worries — you can follow the full course directly on GitHub!

This hands-on tutorial includes **bilingual videos (English/Spanish)** and **practical notebooks** to help you learn how to use **TINTOlib** with deep learning models like CNNs, ViTs, and hybrid architectures.

<p align="center">
  <a href="https://github.com/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/README.md" target="_blank">
    <img src="https://img.shields.io/badge/GitHub-VideoTutorial%20Course-black?style=for-the-badge&logo=GitHub&logoColor=white" alt="Access the Course on GitHub"/>
  </a>
</p>


---

## 🧠 Overview

**TINTOlib** is a state-of-the-art Python library that transforms **tidy data** (also known as tabular data) into **synthetic images**, enabling the application of advanced deep learning techniques, including **Vision Transformers (ViTs)** and **Convolutional Neural Networks (CNNs)**, to traditionally structured data. This transformation bridges the gap between tabular data and powerful vision-based machine learning models, unlocking new possibilities for tackling regression, classification, and other complex tasks.

<!--
**Citing TINTO**: If you used TINTO in your work, please cite the **[SoftwareX](https://doi.org/10.1016/j.softx.2023.101391)**:

```bib
@article{softwarex_TINTO,
    title = {TINTO: Converting Tidy Data into Image for Classification with 2-Dimensional Convolutional Neural Networks},
    journal = {SoftwareX},
    author = {Manuel Castillo-Cara and Reewos Talla-Chumpitaz and Raúl García-Castro and Luis Orozco-Barbosa},
    volume={22},
    pages={101391},
    year = {2023},
    issn = {2352-7110},
    doi = {https://doi.org/10.1016/j.softx.2023.101391}
}
```

And use-case developed in **[INFFUS Paper](https://doi.org/10.1016/j.inffus.2022.10.011)** 

```bib
@article{inffus_TINTO,
    title = {A novel deep learning approach using blurring image techniques for Bluetooth-based indoor localisation},
    journal = {Information Fusion},
    author = {Reewos Talla-Chumpitaz and Manuel Castillo-Cara and Luis Orozco-Barbosa and Raúl García-Castro},
    volume = {91},
    pages = {173-186},
    year = {2023},
    issn = {1566-2535},
    doi = {https://doi.org/10.1016/j.inffus.2022.10.011}
}
```
-->
---

## 📚 Features
- Input formats: **CSV** or Pandas DataFrame
- Designed for tidy data (**target column last**)
- Output: PNG images, native NPY arrays, and separated dual PNG/NPY exports on supported encoders
- Compatible with **Linux, Windows, macOS**
- Requires **Python 3.9+**

---


## 🧪 Methods
TINTOlib includes a variety of methods for generating synthetic images. Below is a summary of the supported methods and their hyperparameters:

|                                          Methods                                          |        Class         |                                                                                                   Hyperparameters                                                                                                   |
|:-----------------------------------------------------------------------------------------:|:--------------------:|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------:|
|                         [TINTO](https://github.com/oeg-upm/TINTO)                         |      `TINTO()`       |    `problem` `transformer` `verbose` `image_size` `algorithm` `blur` `submatrix` `amplification` `distance` `steps` `option` `times` `zoom` `format` `cmap` `random_seed` `png_clip` `relocate` `relocate_metric`   |
|                         [IGTD](https://github.com/zhuyitan/igtd)                          |       `IGTD()`       |               `problem` `transformer` `verbose` `image_size` `fea_dist_method` `image_dist_method` `error` `max_step` `val_step` `switch_t` `min_gain` `zoom` `format` `cmap` `random_seed` `png_clip`              |
|                    [REFINED](https://github.com/omidbazgirTTU/REFINED)                    |     `REFINED()`      |                                             `problem` `transformer` `verbose` `image_size` `hcIterations` `n_processors` `zoom` `format` `cmap` `random_seed` `png_clip`                                            |
|    [BarGraph](https://github.com/anuraganands/Non-image-data-classification-with-CNN/)    |     `BarGraph()`     |                                                                  `problem` `transformer` `verbose` `pixel_width` `gap` `zoom` `clip_bars` `format`                                                                  |
| [DistanceMatrix](https://github.com/anuraganands/Non-image-data-classification-with-CNN/) |  `DistanceMatrix()`  |                                                                                  `problem` `transformer` `verbose` `zoom` `format`                                                                                  |
|  [Combination](https://github.com/anuraganands/Non-image-data-classification-with-CNN/)   |   `Combination()`    |                                                                            `problem` `transformer` `verbose` `zoom` `clip_bars` `format`                                                                            |
|             [SuperTML](https://github.com/GilesStrong/SuperTML_HiggsML_Test)              |     `SuperTML()`     |                                                        `problem` `transformer` `verbose` `image_size` `feature_importance` `font_size` `random_seed` `format`                                                       |
|       [FeatureWrap](https://link.springer.com/chapter/10.1007/978-3-319-70139-4_87)       |   `FeatureWrap()`    |                                                                        `problem` `transformer` `verbose` `image_size` `bins` `zoom` `format`                                                                        |
|                   [BIE](https://ieeexplore.ieee.org/document/10278393)                    |       `BIE()`        |                                                                            `problem` `transformer` `verbose` `precision` `zoom` `correlated` `format` *(keyword-only)*                                                      |
|          [Fotomics](https://www.biorxiv.org/content/10.1101/2022.07.08.499309v2)          |     `Fotomics()`      | `problem` `transformer` `verbose` `image_size` `outliers` `min_percentile` `max_percentile` `outliers_treatment` `assignment_method` `relocate` `relocate_metric` `group_method` `zoom` `format` `cmap` `random_seed` `png_clip` |
|             [DeepInsight](https://www.nature.com/articles/s41598-019-47765-6)             |   `DeepInsight()`    |                   `problem` `transformer` `verbose` `image_size` `algorithm_rd` `assignment_method` `relocate` `relocate_metric` `group_method` `zoom` `format` `cmap` `random_seed` `png_clip`                   |
|             Clusters                                                                      |   `Clusters()`       |        `problem` `normalize` `verbose` `algorithm` `n_clusters` `random_seed` `n_init` `max_iter` `algorithmMethod` `covariance_type` `ensamMethod` `bandwidth` `kernel` `metric` `RBFMethod` `format` *(keyword-only)* `npy_dtype` *(keyword-only)* `image_size` *(keyword-only)*        |

**BIE/cBIE since TINTOlib 1.4.0 (default behavior change relative to 1.3.4):** The default `BIE()` / `BIE(correlated=True)` uses the Pearson/greedy feature-ordering algorithm from Javier López's PR #30 for supervised `classification` and `regression`; it learns the ordering only in `fit` (with positional X/y alignment) and reuses it in `transform` as a transformation of observations without generating new observations or claiming default predictive-performance improvement. Select `BIE(correlated=False)` to obtain the original binary image encoding and preserve the feature order (no correlation calculation); this is also the behavior of `problem="unsupervised"` regardless of `correlated`. The user controls preprocessing of X and y, including any external numeric encoding of classification targets; no internal label encoder is introduced. Multiclass numeric encodings can change the learned spatial layout. Only in correlated supervised mode, undefined/non-finite Pearson correlations (e.g., constant training features or target) raise a descriptive `ValueError`; no values are imputed or substituted. Since 1.4.3, `transform` requires the feature columns of `fit`, with the same names and order (correlated `BIE` without a transformer accepts any order). The default `MinMaxScaler` remains isolated per instance, and unsupervised X-only exports remain supported as in 1.3.4. Since 1.4.1, `BIE(format="both")` (keyword-only `format`) also supports native `uint8` `{0, 255}` `.npy` and dual export. See [cBIE](https://doi.org/10.6339/24-JDS1122).

```python
from TINTOlib.bie import BIE
bie_correlated = BIE()  # Equivalent to BIE(correlated=True)
bie_classic = BIE(correlated=False)  # Original BIE feature order
```

---

<a id="platform-specific-notes"></a>
## ⚠️ Platform-Specific Requirements for Certain Transformation Methods

Some transformation methods in TINTOlib have specific system requirements or limitations when used on platforms such as Google Colab, Windows, Linux, or macOS.

### REFINED

This method relies on `mpi4py` and an MPI runtime for parallel computation. Since TINTOlib 1.3.4 (retained in 1.4.0 and 1.4.1), the `refined` and `all` extras constrain NumPy to `<2.4` for Python below 3.14 and `>=2.5,<2.6` for Python 3.14 or later; these metadata constraints are not a universal compatibility guarantee. Running MPI does not inherently require administrator permissions; permissions depend on how the runtime is installed. See the [mpi4py installation guide](https://mpi4py.readthedocs.io/en/stable/install.html) for supported environments.

- **Linux**:
  REFINED currently launches `mpirun` with Open MPI options. On Debian/Ubuntu, install Open MPI:

    ```bash
      sudo apt install openmpi-bin libopenmpi-dev
    ```
  Once MPI is installed:

    ```bash
      pip install "TINTOlib[refined]"
    ```
- **macOS:** Install Open MPI (for example, `brew install open-mpi`), then install `TINTOlib[refined]` in your Python environment.
- **Windows:** Install an MPI runtime supported by `mpi4py`, such as Microsoft MPI, and ensure `mpiexec` is available on `PATH`. Then install the Python extra:

    ```bash
      pip install "TINTOlib[refined]"
    ```

On **Google Colab** or other hosted notebooks, REFINED requires a compatible MPI runtime and permission to launch subprocesses. Availability depends on the notebook environment.

### SuperTML

The **SuperTML** method generates text-based synthetic images and loads the **Arial** font using `ImageFont.truetype("arial.ttf", ...)`. Ensure that `arial.ttf` is discoverable by Pillow.

- On **Windows**, Arial is typically installed with the operating system.
- On **Linux** and **macOS**, check that Arial is installed and that Pillow can locate the file under the name `arial.ttf`.

#### Font Installation

- **Linux**: Install Microsoft Core Fonts:
  
    ```bash
      sudo apt install ttf-mscorefonts-installer
    ```

You can check font availability in any environment, including **Google Colab**, with:

```python
from PIL import ImageFont
ImageFont.truetype("arial.ttf", 10)
```

If this raises `OSError`, install Arial where permitted or place a legally obtained `arial.ttf` file in the working directory.

## 📄 Getting Started

- You can install TINTOlib using **[Pypi](https://pypi.org/project/TINTOlib/)**:
    ```bash
      pip install TINTOlib
    ```

Installing TINTOlib installs its core Python dependencies automatically. Optional methods require the extras and system resources described below.

Optional methods can be installed using dependency extras:

```bash
pip install "TINTOlib[greedy]"  # Adds Numba (plus base/transitive deps) for Native Greedy Assignment
pip install "TINTOlib[refined]" # REFINED and mpi4py
pip install "TINTOlib[all]"     # All optional methods (Numba, mpi4py, and NumPy constraints)
```

In `1.4.2`, the `greedy` extra adds `numba` (subject to the `pyproject.toml` version ranges and markers) alongside TINTOlib's base and transitive dependencies for **Native Greedy Assignment (based on Brown et al.)**; the former external `asymmetric-greedy-search` dependency is retired and is not imported or distributed. Paths without a non-empty greedy solve (including the default `relocate="lsa"`) do not require `numba`, while legacy `algorithm_opt="greedy"` can request greedy initial assignment even with `relocate=None` when applicable.

### Tested Python 3.14 environments (TINTOlib 1.3.4, 1.4.0, and 1.4.1 synthetic validation)

The package declares `requires-python = ">=3.9"` and TINTOlib 1.4.0/1.4.1 list Python 3.9–3.14 in package classifiers. Python 3.14 is intended to be supported without an OS-specific restriction in package metadata; optional runtime requirements (notably MPI for REFINED) remain platform-dependent. The following is **tested environment evidence**, not a guarantee that every version, platform, method option, or workflow behaves identically:

The maintainer also reports successful use with Python 3.14 on a server on 19 November 2026. The server operating system, dependency versions, method coverage, and execution receipts have not been independently inspected for this report; do not present this statement as a cross-platform test-matrix certification.

| Environment | Evidence available | Scope |
| --- | --- | --- |
| CPython 3.14.9, macOS ARM64, core dependencies | R13-S9, 16 November 2026: 12/12 small tabular-to-PNG `fit_transform` cases and 144/144 readable PNG files | TINTO, IGTD, BIE, BarGraph, DistanceMatrix, Combination, FeatureWrap, SuperTML-EF/VF, CLUSTERS-kmeans, DeepInsight-PCA and Fotomics; not every hyperparameter or CLUSTERS backend |
| CPython 3.14.9, macOS ARM64, `refined` / `all` extras | G4-S3B/S3C, 16 November 2026: clean extra installations and successful synthetic REFINED fit/transform, with MPI invoked | Functional evidence for tested REFINED configurations; MPI worker count was not independently established from the receipts |
| CPython 3.14.10, macOS ARM64, core dependencies (1.4.0 source tree) | G2-FUNCTIONAL-31410-R2, 20 November 2026: 14/14 synthetic BIE/cBIE integration tests PASS (0 fail, 0 error, 0 skip) | Supervised cBIE default, classic `correlated=False`, unsupervised X-only, positional index invariance, persistence, and error contracts; source-tree only, not packaged wheel/sdist, MPI, or cross-platform certification |
| CPython 3.14.10, macOS ARM64, core + isolated Open MPI 5.0.11 / `mpi4py` 4.1.2 (1.4.1 source candidate) | Consolidated synthetic validation runs, 6 December 2026: 86 non-MPI + 1 synthetic MPI REFINED test = 87 PASS (0 fail, 0 error; 1 historical R3 skip preserved and not counted as PASS) | `image_io`, 7-encoder NPY/dual exports, differential v1.4.0 parity on synthetic configurations, cBIE, R3 isolation/regression, Clusters RBF, and isolated 2-rank REFINED MPI dual export; source-tree synthetic scope on macOS ARM64 only, not universal PNG byte identity or cross-platform certification |

The tested base profile used NumPy 2.5.5, pandas 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1, Matplotlib 3.11.2, Pillow 12.3.0, bitstring 4.4.0, scikit-image 0.26.0 and tqdm 4.70.1. The tested REFINED extra also included mpi4py 4.1.2. These versions are **verified**, not proven *optimal* by a dependency-version comparison.

For these two environments, the source repository provides complete *version-pin snapshots* (direct and transitive Python dependencies) in:

- [`requirements-tested-py314-macos-arm64-base.txt`](https://github.com/oeg-upm/TINTOlib/blob/main/requirements-tested-py314-macos-arm64-base.txt)
- [`requirements-tested-py314-macos-arm64-refined.txt`](https://github.com/oeg-upm/TINTOlib/blob/main/requirements-tested-py314-macos-arm64-refined.txt)

From a checkout of the **1.3.4** source on a compatible macOS ARM64 system, these files can be used as *pip constraints* (they do not by themselves install TINTOlib):

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e . -c requirements-tested-py314-macos-arm64-base.txt
# OR, in a separate fresh environment after installing an MPI runtime:
python -m pip install -e ".[refined]" -c requirements-tested-py314-macos-arm64-refined.txt
python -m pip check
```

Choose one installation profile per fresh virtual environment. The commands above are installation guidance for a future checkout, **not a newly executed reproducibility test**. Exact Python-package versions reduce resolution variability but do not pin wheel hashes, operating-system libraries or MPI binaries. The two snapshots are version-controlled for source-checkout users; the current `pyproject.toml` source-distribution whitelist does not include them in the sdist or wheel. Ordinary users may install the released package with `pip install "TINTOlib[refined]"` and should consult the package metadata for supported version ranges.

**REFINED / MPI:** REFINED needs `mpi4py` *and a separate working MPI runtime*, such as Open MPI on macOS (`brew install open-mpi`, `mpirun --version`). Python dependency files cannot install or configure that system runtime. The G4-S3C evidence confirms successful REFINED execution in the tested environments but does not establish a universal MPI version requirement. On Windows/Linux and hosted notebook services, verify the runtime and compatibility separately.

**SuperTML / fonts:** The tested macOS ARM64 system had Arial available to Pillow at `/System/Library/Fonts/Supplemental/Arial.ttf`. SuperTML requests `arial.ttf` by name. Use a legally installed, discoverable font; do not redistribute font binaries with the package or test receipts.

For Python **below 3.14**, the `refined` and `all` extras (introduced in 1.3.4 and retained in 1.4.0/1.4.1) constrain NumPy to `<2.4`; for Python **3.14 or later**, their NumPy constraint is `>=2.5,<2.6`. These are dependency-resolution conditions, not a claim of runtime testing across every Python version or operating system.

However, if you prefer manual installation or want to explore the full environment:

- The repository includes a `requirements.txt` file that installs TINTOlib and its core dependencies in editable mode for local development.
- **mpi4py** is installed by the `refined` extra and is only required for **REFINED**; an MPI runtime must also be installed as described in the [platform-specific notes](#platform-specific-notes).
- **Other notebooks**, which include training deep learning models on the generated images, require additional libraries. From the repository root, install the extended dependencies with `pip install -r requirements-example.txt`.

---

## 🧩 Importing a Specific Model

- To use a specific image transformation model, import it directly. For example, to use **TINTO**:

    ```python
      from TINTOlib.tinto import TINTO
    ```

- To import a specific model use: 
    ```python
      from TINTOlib.tinto import TINTO
    ```

- Create the model. If you don't set any hyperparameter, the model will use the default values, refer to the **[Methods Section](#-methods)** or the **[TINTO Documentation](https://tintolib.readthedocs.io/en/latest/)**.

    ```python
      model = TINTO(problem="classification", blur=True)
    ```

---

## 🔧 Generating Synthetic Images
To generate synthetic images, use the following workflow with the `fit`, `transform`, and `fit_transform` methods:

**Parameters**:
- **data**: A path to a CSV file or a Pandas DataFrame  (target column must be the last column).
- **folder**: Path to the folder where the synthetic images will be saved.

#### Sintaxis

1. The `fit` method trains the model on the tabular data and prepares it for image generation.
    ```python
      model.fit(data)
    ```

2. The `transform` method generates and saves synthetic images in a specified folder. It requires the model to be fitted first.
    ```python
      model.transform(data, folder)
    ```

3. The `fit_transform` method combines the training and image generation steps. It fits the model to the data and generates synthetic images in one step.

  ```python
    model.fit_transform(data, folder)
  ```

#### Notes:
- **The model must be fitted** before using the `transform` method. If the model isn't fitted, a `RuntimeError` will be raised.

### Layout options

- clip_bars=True bounds the BarGraph and Combination bar channels; False preserves legacy negative-slice behavior below TRAIN minima.
- png_clip=None keeps legacy per-image PNG scaling for `TINTO`, `REFINED`, `DeepInsight`, and `Fotomics`, while `IGTD` defaults to fixed `(0.0, 255.0)` PNG scale (`png_clip="auto"`) for `format="png"` and `format="both"` (and `None` for `format="npy"`; passing `png_clip=None` explicitly on `IGTD` selects per-image visual PNG autoscaling only and does not restore batch intensity scaling). `"auto"` uses supported nominal bounds and a finite `(lo, hi)` tuple selects explicit PNG bounds. NPY retains native unclipped values; active clipping requires a PNG output.
- Since 1.4.3, TINTO applies `relocate="lsa"` by default when the configuration and data allow it (`relocate=None` preserves the original method; `"lsa"` solves the cost matrix exactly; `"greedy"` runs Native Greedy Assignment). Both `"lsa"` and `"greedy"` accept the documented `relocate_metric` settings. `DeepInsight` and `Fotomics` retain legacy argument normalization (`relocate` boolean and `algorithm_opt`, including `algorithm_opt="greedy"` for initial assignment without relocation) with the existing `FutureWarning`; corrected collision costs, capacity checks, and dependency/seed contracts apply on new fits, while saved states retain their fitted positions on verified state paths. Active relocation fits in `TINTO`, `DeepInsight`, and `Fotomics` canonicalize assignment row order (and exact-tie keeper selection on colliding pixels) from ephemeral post-`transformer` TRAIN column content (with typed label identity as secondary key, falling back deterministically to an allowed typed label key when column content is outside the supported numeric/bool domain) without new public parameters, cost rounding, or persisted hashes: given identical semantic identities, coordinates, exact relevances, and costs within the same backend/profile and seed, permuting input column order preserves the identity-mapped assignment. The no-collision bypass applies only to `DeepInsight`/`Fotomics` additional relocation (not to global `TINTO` E2 relocation). Refitting with active relocation can change layouts relative to earlier builds on tied `"lsa"` optima (same unperturbed minimum objective) or under `"greedy"` (heuristic trajectory depends on row order even without ties); saved layouts are unchanged on load/transform, and end-to-end invariance across upstream `PCA`/`FFT` numerical differences is not promised.
- Supported fitted layouts expose read-only COORD views and post hoc spatial attribution projection with explicit limits; available views depend on the encoder, layout, and saved-state provenance. `DeepInsight` and `Fotomics` expose fitted relevance when provenance is available. These APIs associate spatial values with fitted features.
- `IGTD` incorporates the compatible engine/layout adaptation from Javier López (PR #36; feature-distance convention, optimizer/layout helpers, and historical GO04 focal evidence preserved) followed by a deliberate `1.4.2` inductive intensity contract: `IGTD` learns one global `(lo, hi)` intensity range on post-`transformer` TRAIN data during `fit`, reuses it inductively in `transform` without batch re-estimation (restoring the original upstream `zhuyitan/IGTD` `[0, 255]` PNG scale and white `255` unoccupied background semantics by default for `png`/`both`), keeps native `float64` NPY unclipped (values outside `[0, 255]` are preserved on shifted inference), and exposes its global `(lo, hi)` bounds through `intensity_bounds_` and `fitted_state_` (`intensity_bounds_` is `None` and `fitted_state_["intensity_bounds_status"] == "unavailable"` for legacy pickles loaded without saved bounds, which must be refitted before `transform`). No legacy/batch switch is added; reproduce historical batch-scaled IGTD experiments with the corresponding historical PyPI release.
- **Transversal post-fit inspection (`fitted_state_` and `intensity_bounds_` across all twelve built-in encoders):** Every concrete built-in encoder (`TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `Clusters`, `BarGraph`, `DistanceMatrix`, `Combination`, `BIE`, `SuperTML`, and `FeatureWrap`) exposes read-only `@property` views `fitted_state_` (fresh defensive `dict` snapshot) and `intensity_bounds_` without adding constructor parameters, altering existing COORD APIs (e.g., `FeatureWrap` has no COORD attributes and `SuperTML-VF` keeps `NotImplementedError` on `get_feature_regions()`/`spatial_metadata_`), or exposing raw TRAIN samples, live estimators/scalers, or full `__dict__` dumps. Both properties raise `RuntimeError` before a valid `fit`/`fit_transform` (or after a failed fit/refit) and `AttributeError` on assignment or deletion.
  - **Universal core keys (9 keys on all 12 encoders):** `method`, `transformer_type` (fitted input preprocessor descriptor, or `Clusters`'s mandatory `StandardScaler`—documented as `Clusters`'s own input scaler—and `None` when unfitted/absent in legacy state), `feature_names` (original TRAIN order, or `None` for non-KDE `Clusters`, `FeatureWrap`, and legacy states lacking names), `spatial_metadata`, `grid_shape` (logical pre-zoom shape), `layout_status` (`"available"`, `"unavailable"`, or `"not_applicable"`), `layout_unavailable_reason`, `intensity_bounds`, and `intensity_bounds_status` (`"available"`, `"partial"`, `"unavailable"`, or `"not_applicable"`).
  - **Family & method keys:** `TINTO` (12 keys: +`coordinates`, `layout_statistics`, `relocate_fit_mode`); `IGTD` (14 keys: +`coordinates`, `layout_statistics`, `selected_permutation`, `best_record_index`, `objective_value`); `REFINED` (11 keys: +`coordinates`, `layout_statistics`); `DeepInsight` and `Fotomics` (13 keys: +`coordinates`, `layout_statistics`, `feature_relevance`, `feature_relevance_status` in `{"available", "unavailable"}` where `"unavailable"` covers both non-relevance fits and uncertified legacy states); `Clusters` (14 keys: +`entity_coordinates`, `algorithm`, `n_entities_by_channel`, `cluster_order`, `rbf_bandwidths`); `BarGraph`, `DistanceMatrix`, and `Combination` (10 keys: +`feature_regions`); `BIE` (13 keys: +`feature_regions`, `order_source`, `feature_order_indices`, `ordered_feature_names`, preserving unknown `order_source=None` when legacy/partial state lacks `correlated` provenance, rejecting post-fit `correlated` contradictions against accredited learned order on `fitted_state_` without changing COORD/render, and reporting `layout_status="unavailable"` / `"ambiguous_duplicate_feature_names"` on duplicate-column supervised `cBIE` while keeping `RuntimeError` on `get_feature_regions()`); `SuperTML` (14 keys: +`feature_regions`, `variant`, `grid_columns`, `feature_importances`, `feature_importances_source`, preserving unknown `variant=None` (`layout_status="unavailable"`, `layout_unavailable_reason="fit_variant_unavailable"`) when variant provenance is absent/ambiguous, and keeping RF importances strictly separate from `DeepInsight`/`Fotomics` `feature_relevance`); `FeatureWrap` (9 core keys only, `layout_status="not_applicable"`).
  - **`intensity_bounds_` semantics:** Returns genuinely TRAIN-learned encoder intensity bounds ONLY for `IGTD` (`(lo, hi)` float 2-tuple, or `None` on legacy pickles without bounds) and `Clusters` (fresh dict `{"domain": "pre_scale_entity_score", "target_scale": (0.0, 255.0), "channels": (...)}` over active channels only, excluding padding and empty RGB channels, mapping mono `kmeans`/`kmedoids` via `ordenClusters`, excluding prescribed zero-width RBF `sigma == 0` as `"not_applicable"`, distinguishing absent legacy scaler/RBF attributes as `"unavailable"` from present invalid/corrupt values raising `RuntimeError`, returning `"partial"` when a `mixMethod` combines available and unavailable/prescribed channels, and `None` overall when zero active channels have TRAIN-learned bounds). The other ten encoders always return `None` (`intensity_bounds_status="not_applicable"`). These views do not imply tabular invertibility or causal attribution.

```python
from TINTOlib.igtd import IGTD
from TINTOlib.clusters import Clusters
from TINTOlib.supertml import SuperTML

igtd = IGTD(problem="unsupervised", image_size=(2, 2), format="both")
igtd.fit(train_df)
igtd_bounds = igtd.intensity_bounds_      # (lo, hi) global TRAIN tuple (or None if legacy without bounds)
igtd_state = igtd.fitted_state_           # 14-key defensive dict (coordinates, grid_shape, bounds, permutation, objective)

clu = Clusters(problem="unsupervised", algorithm="kmeans", n_clusters=4)
clu.fit(train_df)
clu_bounds = clu.intensity_bounds_        # per-active-channel pre-scale score bounds (or None if prescribed sigma==0)
clu_state = clu.fitted_state_             # 14-key defensive dict (entity_coordinates, cluster_order, bounds, bandwidths)

vf = SuperTML(problem="classification", feature_importance=True)
vf.fit(cls_df)
vf_state = vf.fitted_state_               # 14-key defensive dict (variant="VF", feature_importances aligned 0..d-1)
```

### Native Greedy Assignment (based on Brown et al.)

In `1.4.2`, selecting `relocate="greedy"` in `TINTO` (compatible `PCA`/`submatrix` layout), `DeepInsight`, or `Fotomics`—as well as legacy `algorithm_opt="greedy"` for initial assignment in `DeepInsight` and `Fotomics`—executes TINTOlib's **Native Greedy Assignment (based on Brown et al.)**.

- **Algorithm and attribution:** Greedy initialization followed by local improvement using swaps of assigned pixels and moves to unused pixels until no strictly improving move remains. It is a heuristic with no global-optimality guarantee (`"lsa"` remains exact for the cost matrix). Specific tie-breaking policy, exact arithmetic handling, seeding, and descriptor refresh are TINTOlib implementation decisions. Scientific references (methodology attribution only; does not imply use or redistribution of third-party software):
  - Brown, P., Yang, Y., Zhou, Y., & Pullan, W. (2017). A heuristic for the time constrained asymmetric linear sum assignment problem. *Journal of Combinatorial Optimization*, 33(2), 551–566. https://doi.org/10.1007/s10878-015-9979-2
  - Brown, P., Pullan, W., Yang, Y., & Zhou, Y. (2016). Fast and accurate non-sequential protein structure alignment using a new asymmetric linear sum assignment heuristic. *Bioinformatics*, 32(3), 370–377. https://doi.org/10.1093/bioinformatics/btv580
- **Seeding (`random_seed`):** The existing `random_seed` parameter controls the greedy search order through a private per-role RNG. For the same canonical cost matrix, role, supported seed or `RandomState` snapshot, and identical numeric profile/version, the solver seeks a reproducible mapping (different seeds may produce the same mapping; this is not a general guarantee across pixels, layouts, platforms, or upstream encoder randomness). `random_seed=None` uses private entropy without a repeatability guarantee. The solver does not consume the global NumPy RNG and reads a `RandomState` snapshot without advancing it. In `Fotomics`, historically accepted/ignored seed types remain accepted only through the legacy binding when entering greedy search (emitting a `UserWarning` and using private entropy; not guaranteed on other paths or when no greedy solve runs). Historical centroid clustering seed `23` is unchanged.
- **Dependencies, persistence, and scope:** Non-empty greedy solves require `numba` (including on the exact arithmetic path); loading is lazy so paths without a greedy solve do not load `numba`, and missing `numba` raises `ImportError` with installation guidance without silently falling back to `"lsa"`. `asymmetric-greedy-search` is no longer a dependency and is not imported or distributed. Saved fitted positions are reused without re-solving on verified state paths (no universal pickle compatibility guarantee); refitting with `"greedy"` may yield a different layout and therefore different synthetic `PNG`/`NPY` images than earlier releases. Focal synthetic validation of the native greedy solver ran on CPython `3.14.10` / macOS `arm64` with `Numba 0.68.1` (and the base profile without Numba for `"lsa"` canaries), which is not a cross-platform or performance guarantee; the exact arithmetic path can be more costly.

### Numerical Image Export (`png` / `npy` / `both`) and Format Conversion

All twelve built-in encoders support native PNG, NPY and separated dual output. PNG remains the default. See the [encoder dtype and layout table](docs/image_io.md#1-supported-encoders-and-compatibility-matrix).

- When `format="both"` is used on a **new or empty regular (non-symlink)** output directory, images are separated cleanly into `png/` and `npy/` subtrees with identical class/`images/` hierarchy and identifiers (`000000.png` ↔ `000000.npy`). The historical `<problem>.csv` retains valid relative PNG routes (`png/...`), `image_exports.csv` maps `sample_index`, `png`, and `npy`, and `features_positions.csv` is generated only for `MappingMethod` encoders. On failure the exporter rolls back files it created and surfaces rollback failures. BOTH rejects lexical .., nonempty targets and symlinks except the documented non-final macOS system ancestors. Parent folders created by the export are removed again if they are still empty.
- **`BIE` / cBIE** exports `uint8` NPY arrays with exact binary levels `{0, 255}` while preserving IEEE-754 encoding width (`precision=32` or `64`) and learned `correlated=True/False` ordering.
- **`Clusters`** exports `uint8` NPY arrays (`HW` monochannel or `HWC` RGB) matching the PNG raster by default, and offers an opt-in `npy_dtype="float64"` mode (`format="npy"` or `format="both"`) to export the pre-quantization `float64` tensor on the `[0, 255]` training `MinMaxScaler` scale before clipping/rounding, without altering PNG outputs (values before clipping may lie outside `[0, 255]` and are not original tabular features).
- **BarGraph, DistanceMatrix, Combination, FeatureWrap and SuperTML** add native NPY and BOTH in 1.4.2. BarGraph and FeatureWrap export HW uint8; SuperTML exports HWC RGB uint8. DistanceMatrix (HW) and Combination (HWC) export float64 before PNG quantization.

The **`TINTOlib.utils.image_io`** module provides single-image and controlled directory conversion (`png_to_npy`, `npy_to_png`, `convert_images`), explicit serialization/loading (`save_raster`, `load_image`, `load_images`), and optional TRAIN-fitted scalar scaling (`RasterScale` for `raw`, `normalized` F0, `clipped` F1, and `quantized` P8 representations). Decoded `uint8` pixels (`L`, `RGB`, `RGBA`) convert losslessly between PNG and NPY (PNG file bytes/chunks are not preserved), whereas floating-point rasters quantized to 8-bit linear PNGs are approximate in general and colormapped PNGs (such as `REFINED` `viridis`) cannot be inverted to scalar rasters. When `RasterScale` is used in a supervised or predictive workflow, fit its bounds exclusively on TRAIN rasters. See [Numerical Image I/O](docs/image_io.md) and [`examples/export_io_r2_example.py`](examples/export_io_r2_example.py) for details, reversibility boundaries, and limitations.


### Iris dataset Example
To get started with **TINTOlib**, a dedicated **[Crash Course Repository](https://github.com/oeg-upm/TINTOlib-Crash_Course)** is available. It includes videoturials, slides and Jupyter Notebooks that demonstrate how to apply state-of-the-art vision models like Vision Transformers (ViTs), Convolutional Neural Networks (CNNs) and Hybrid Neural Networks to problems.
<!--It includes:

- **Slides and Jupyter notebooks** demonstrating how to:
  - Transform tabular data into images using **TINTOlib**.
  - Apply state-of-the-art vision models like **Vision Transformers (ViTs)** and **Convolutional Neural Networks (CNNs)** to classification and regression problems.

- Integration of **Hybrid Neural Networks (HyNNs)**, where:
  - **One branch** (MLP) processes the original tabular data.
  - **Another branch** (CNN or ViT) processes synthetic images.

This architecture leverages the strengths of both tabular and image-based data representations, enabling improved performance on complex machine learning tasks. The repository is ideal for those looking to integrate image-based deep learning techniques into tabular data workflows.
-->

For example, the following table shows a classic example of the [IRIS CSV dataset](https://archive.ics.uci.edu/ml/datasets/iris) as it should look like for the run:


| sepal length | sepal width | petal length | petal width | target |
|--------------|-------------|--------------|-------------|--------|
| 4.9 | 3.0 | 1.4 | 0.2 | 1 |
| 7.0 | 3.2 | 4.7 | 1.4 | 2 |
| 6.3 | 3.3 | 6.0 | 2.5 | 3 |

Since 1.4.3, `TINTO`, `DeepInsight` and `Fotomics` apply `relocate="lsa"` when `relocate` is omitted and the configuration and data allow it; `relocate=None` reproduces the original method. The older size parameters (`pixels`, `scale`, `image_dim`, `size`) and `TINTO`'s `train_m` are deprecated.


- The following example shows how to execute TINTOlib using the TINTO method and then display the synthetic image generated for the first row:

    ```python
      model = TINTO(problem="classification", image_size=(30, 30), algorithm="t-SNE", steps=5, blur=True)
      model.fit_transform("iris.csv", "synthetic_images")
    ```

<!--
- **Blurring (-B)**: Create the images with blurring technique.
- **Dimensional Reduction Algorithm (-alg)**: t-SNE is used.
- **Blurring option (-oB)**: Create de images with maximum value of overlaping pixel
- **Image size (-px)**: 30x30 pixels
- **Blurring steps (-sB)**: Expand 5 pixels the blurring.
-->
<div>
<p align = "center">
<kbd><img src="https://raw.githubusercontent.com/DCY1117/TEMP-Images/refs/heads/main/TINTOlib-images/blurring.png" alt="TINTO blurring" width="250"></kbd>
</p>
</div>

---

## 🚀 Vision-based Neural Network Architectures

Using synthetic images, experiment with either vision models like CNNs or ViTs, and explore hybrid models. Below are the architectures that will be presented, and the ones you will modify and use during the session:

- **Synthetic images using CNN**  
  ![Tabular-to-Image CNN](imgs/Tabular-to-image-CNN.jpg)

- **Synthetic images using Hybrid Neural Network with ViT (HyViT)**  
  ![Tabular-to-Image HyNNViT](imgs/HybridViT.png)

---

## 💬 More information

- For more detailed information, refer to the **[TINTOlib ReadTheDocs](https://tintolib.readthedocs.io/en/latest/)**.  
- GitHub repository: **[TINTOlib Documentation](https://github.com/oeg-upm/TINTOlib-Documentation)**.
- PyPI: **[PyPI](https://pypi.org/project/TINTOlib/)**.
- Release notes: **[Changelog](https://github.com/oeg-upm/TINTOlib/blob/main/CHANGELOG.md)**.

---

## 📖 Citation

If you use TINTOlib in your research, please cite our papers: 

- [SoftwareX journal](https://doi.org/10.1016/j.softx.2025.102444):

```bibtex
  @article{LIU2025102444,
    title = {TINTOlib: A Python library for transforming tabular data into synthetic images for deep neural networks},
    journal = {SoftwareX},
    volume = {32},
    pages = {102444},
    year = {2025},
    issn = {2352-7110},
    doi = {https://doi.org/10.1016/j.softx.2025.102444}
  }
```


- [Information Fusion journal](https://doi.org/10.1016/j.inffus.2025.104088):

```
@article{LIU2026104088,
    title = {A comprehensive benchmark of spatial encoding methods for tabular data with deep neural networks},
    journal = {Information Fusion},
    volume = {130},
    pages = {104088},
    year = {2026},
    doi = {10.1016/j.inffus.2025.104088}
  }
```

---

## 🛡️ License

TINTOlib is available under the **[Apache License 2.0](https://github.com/oeg-upm/TINTOlib/blob/main/LICENSE)**.

---

## 👥 Authors
- **[Manuel Castillo-Cara](https://github.com/manwestc)**
- **[Raúl García-Castro](https://github.com/rgcmme)**
- **[David González Fernández](https://github.com/DavidGonzalezFernandez)**
- **[Jiayun Liu](https://github.com/DCY1117)**
- **[Javier López](https://github.com/javilecrin)**
- **Salvador Martínez-Moreno**
---

## 🏛️ Contributors

<div>
<p align = "center">
<kbd><img src="https://raw.githubusercontent.com/DCY1117/TEMP-Images/refs/heads/main/TINTOlib-images/logo-oeg.png" alt="Ontology Engineering Group" width="150"></kbd> <kbd><img src="https://raw.githubusercontent.com/DCY1117/TEMP-Images/refs/heads/main/TINTOlib-images/logo-upm.png" alt="Universidad Politécnica de Madrid" width="150"></kbd> <kbd><img src="https://raw.githubusercontent.com/DCY1117/TEMP-Images/refs/heads/main/TINTOlib-images/logo-uned-.jpg" alt="Universidad Nacional de Educación a Distancia" width="231"></kbd> <kbd><img src="https://raw.githubusercontent.com/DCY1117/TEMP-Images/refs/heads/main/TINTOlib-images/logo-uclm.png" alt="Universidad de Castilla-La Mancha" width="115"></kbd> 
</p>
</div>
