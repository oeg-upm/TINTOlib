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
|                         [TINTO](https://github.com/oeg-upm/TINTO)                         |      `TINTO()`       |                    `problem` `transformer` `verbose` `pixels` `algorithm` `blur` `submatrix` `amplification` `distance` `steps` `option` `times` `train_m` `zoom` `format` `cmap` `random_seed`                     |
|                         [IGTD](https://github.com/zhuyitan/igtd)                          |       `IGTD()`       |                      `problem` `transformer` `verbose` `scale` `fea_dist_method` `image_dist_method` `error` `max_step` `val_step` `switch_t` `min_gain` `zoom` `format` `cmap` `random_seed`                       |
|                    [REFINED](https://github.com/omidbazgirTTU/REFINED)                    |     `REFINED()`      |                                                        `problem` `transformer` `verbose` `hcIterations` `n_processors` `zoom` `format` `cmap` `random_seed`                                                         |
|    [BarGraph](https://github.com/anuraganands/Non-image-data-classification-with-CNN/)    |     `BarGraph()`     |                                                                            `problem` `transformer` `verbose` `pixel_width` `gap` `zoom`                                                                             |
| [DistanceMatrix](https://github.com/anuraganands/Non-image-data-classification-with-CNN/) |  `DistanceMatrix()`  |                                                                                      `problem` `transformer` `verbose` `zoom`                                                                                       |
|  [Combination](https://github.com/anuraganands/Non-image-data-classification-with-CNN/)   |   `Combination()`    |                                                                                      `problem` `transformer` `verbose` `zoom`                                                                                       |
|             [SuperTML](https://github.com/GilesStrong/SuperTML_HiggsML_Test)              |     `SuperTML()`     |                                                              `problem` `transformer` `verbose` `pixels` `feature_importance` `font_size` `random_seed`                                                              |
|       [FeatureWrap](https://link.springer.com/chapter/10.1007/978-3-319-70139-4_87)       |   `FeatureWrap()`    |                                                                               `problem` `transformer` `verbose` `size` `bins` `zoom`                                                                                |
|                   [BIE](https://ieeexplore.ieee.org/document/10278393)                    |       `BIE()`        |                                                                            `problem` `transformer` `verbose` `precision` `zoom` `correlated` `format` *(keyword-only)*                                                      |
|          [Fotomics](https://www.biorxiv.org/content/10.1101/2022.07.08.499309v2)          |     `Fotomics()`      | `image_dim` `problem` `transformer` `verbose` `outliers` `min_percentile` `max_percentile`  `outliers_treatment` `assignment_method` `relocate` `algorithm_opt` `group_method` `zoom` `format` `cmap` `random_seed` |
|             [DeepInsight](https://www.nature.com/articles/s41598-019-47765-6)             |   `DeepInsight()`    |                          `image_dim` `problem` `transformer` `verbose` `algorithm_rd` `assignment_method` `relocate` `algorithm_opt` `group_method` `zoom` `format` `cmap` `random_seed`                          |
|             Clusters                                                                      |   `Clusters()`       |                       `problem` `normalize` `verbose` `algorithm` `n_clusters` `random_seed` `n_init` `max_iter` `algorithmMethod` `covariance_type` `ensamMethod` `bandwidth` `kernel` `metric` `RBFMethod` `format` *(keyword-only)* `npy_dtype` *(keyword-only)*                       |

**BIE/cBIE since TINTOlib 1.4.0 (default behavior change relative to 1.3.4):** The default `BIE()` / `BIE(correlated=True)` uses the Pearson/greedy feature-ordering algorithm from Javier López's PR #30 for supervised `classification` and `regression`; it learns the ordering only in `fit` (with positional X/y alignment) and reuses it in `transform` as a transformation of observations without generating new observations or claiming default predictive-performance improvement. Select `BIE(correlated=False)` to obtain the original binary image encoding and preserve the feature order (no correlation calculation); this is also the behavior of `problem="unsupervised"` regardless of `correlated`. The user controls preprocessing of X and y, including any external numeric encoding of classification targets; no internal label encoder is introduced. Multiclass numeric encodings can change the learned spatial layout. Only in correlated supervised mode, undefined/non-finite Pearson correlations (e.g., constant training features or target) raise a descriptive `ValueError`; no values are imputed or substituted. **No new feature-schema validation is introduced:** callers remain responsible for consistent feature columns across `fit` and `transform`; pre-existing pandas/scikit-learn errors may still occur for incompatible inputs. The default `MinMaxScaler` remains isolated per instance, and unsupervised X-only exports remain supported as in 1.3.4. Since 1.4.1, `BIE(format="both")` (keyword-only `format`) also supports native `uint8` `{0, 255}` `.npy` and dual export. See [cBIE](https://doi.org/10.6339/24-JDS1122).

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
pip install "TINTOlib[greedy]"  # Greedy feature-to-pixel assignment
pip install "TINTOlib[refined]" # REFINED and mpi4py
pip install "TINTOlib[all]"     # All optional methods
```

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

### Numerical Image Export (`png` / `npy` / `both`) and Format Conversion

The seven encoders **`TINTO`, `IGTD`, `REFINED`, `DeepInsight`, `Fotomics`, `BIE` (classic and cBIE), and `Clusters`** support native `format="png"` (default, unchanged legacy behavior), `format="npy"`, and opt-in `format="both"` (dual export from a single `fit` and a single rasterization per sample).

- When `format="both"` is used on a **new or empty regular (non-symlink)** output directory, images are separated cleanly into `png/` and `npy/` subtrees with identical class/`images/` hierarchy and identifiers (`000000.png` ↔ `000000.npy`). The historical `<problem>.csv` retains valid relative PNG routes (`png/...`), `image_exports.csv` maps `sample_index`, `png`, and `npy`, and `features_positions.csv` is generated only for `MappingMethod` encoders. Any failure mid-export triggers rollback of files created during that export.
- **`BIE` / cBIE** exports `uint8` NPY arrays with exact binary levels `{0, 255}` while preserving IEEE-754 encoding width (`precision=32` or `64`) and learned `correlated=True/False` ordering.
- **`Clusters`** exports `uint8` NPY arrays (`HW` monochannel or `HWC` RGB) matching the PNG raster by default, and offers an opt-in `npy_dtype="float64"` mode (`format="npy"` or `format="both"`) to export the pre-quantization `float64` tensor on the `[0, 255]` training `MinMaxScaler` scale before clipping/rounding, without altering PNG outputs (values before clipping may lie outside `[0, 255]` and are not original tabular features).
- **`BarGraph`, `DistanceMatrix`, `Combination`, `FeatureWrap`, and `SuperTML`** remain PNG-only natively (their constructors keep their historical signatures without a native `format` keyword; assigning `model.format = "npy"` or `"both"` is rejected with `ValueError` before export); their generated PNG outputs can be converted pixel-for-pixel via `TINTOlib.utils.image_io`.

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


- The following example shows how to execute TINTOlib using the TINTO method and then display the synthetic image generated for the first row:

    ```python
      model = TINTO(problem="classification", pixels=30, algorithm="t-SNE", steps=5, blur=True)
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
