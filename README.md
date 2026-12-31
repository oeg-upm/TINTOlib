<p align="center">
  <img src="imgs/pypi/header.png" alt="TINTOlib. From Tabular Data to Synthetic Images. A unified Python framework for tabular-to-images encoding, computer vision and hybrid neural networks." width="720">
</p>

<p align="center">
  <a href="https://pypi.org/project/TINTOlib/"><img src="https://img.shields.io/pypi/v/TINTOlib?color=7a0033" alt="PyPI version"></a>
  <a href="https://pypi.org/project/TINTOlib/"><img src="https://img.shields.io/badge/python-3.9+-blue" alt="Python 3.9 or later"></a>
  <a href="https://pepy.tech/projects/tintolib"><img src="https://static.pepy.tech/badge/tintolib" alt="PyPI downloads"></a>
  <a href="https://tintolib.readthedocs.io/en/latest/"><img src="https://app.readthedocs.org/projects/tintolib/badge/?version=latest" alt="Documentation status"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue" alt="Apache License 2.0"></a>
  <a href="https://doi.org/10.1016/j.softx.2025.102444"><img src="https://img.shields.io/badge/SoftwareX-10.1016%2Fj.softx.2025.102444-ff0055" alt="SoftwareX article"></a>
  <a href="https://deepwiki.com/oeg-upm/TINTOlib"><img src="imgs/deepwiki-badge.svg" alt="Ask DeepWiki"></a>
</p>

<p align="center">
  <b><a href="https://tintolib.readthedocs.io/en/latest/">Documentation</a></b> ·
  <b><a href="#-learn-tintolib">Courses</a></b> ·
  <b><a href="https://www.manuelcastillo.eu/blog/">Blog and tutorials</a></b> ·
  <b><a href="https://oeg-upm.github.io/TINTOlib/">Benchmark</a></b> ·
  <b><a href="#-publications">Publications</a></b> ·
  <b><a href="#-how-to-cite">Cite</a></b>
</p>

**TINTOlib** is a Python library that turns each row of your tabular data into a synthetic image, so that you can use Convolutional Neural Networks (CNN), Vision Transformers (ViT) and hybrid neural networks with it. It has twelve encoders with the same interface, for classification, regression and unsupervised problems.

```bash
pip install TINTOlib
```

<p align="center">
  <img src="imgs/pypi/workflow.png" alt="Tabular data splits into a TINTOlib encoding branch followed by a CNN or ViT, and a feature-vector branch followed by an MLP. Both branches enter fusion before prediction." width="760">
</p>

## 💡 Why turn tables into images?

In a table, the order of the columns usually carries no meaning. Images are different: pixels that are close to each other are related, and Convolutional Neural Networks and Vision Transformers are designed to use that. A tabular-to-images encoder builds such a spatial structure from your data, so that each row becomes a picture and computer vision models can read it.

Whether this helps depends on the dataset, the encoder and the model. Treat it as a representation to compare experimentally with your tabular baselines, not as a guaranteed improvement. The article [What is TINTOlib and why should we transform tabular data into synthetic images?](https://www.manuelcastillo.eu/blog/2026/05/02-what-is-it-tintolib-synthetic-images/) explains the idea in detail.

## 🎓 Learn TINTOlib

| | Resource | What you will find | Language |
|:-:|---|---|---|
| 🎬 | **[Free course on Udemy](https://www.udemy.com/course/tintolib-deep-learning-tabutar-data-con-imagenes-sinteticas/?referralCode=16B7C59C2E3B0BD249D0)** | From tabular data to CNN, ViT and hybrid neural networks, step by step | Spanish |
| 📺 | **[Video tutorial course](https://github.com/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/README.md)** | Theory and practice videos, slides and five notebooks, without registration | English and Spanish |
| 📓 | **[Crash Course](https://github.com/oeg-upm/TINTOlib-Crash_Course)** | Slides, datasets and notebooks in PyTorch and TensorFlow | English and Spanish |
| ✍️ | **[Blog and tutorials](https://www.manuelcastillo.eu/blog/)** | Articles with code, from the first image to a complete experiment | English |
| 🎤 | **[Seminar on Canal UNED](https://canal.uned.es/series/6aec47392477260040014253)** | Improving Deep Learning on Tabular Data by Exploiting Synthetic Images | Spanish |
| 📖 | **[Documentation](https://tintolib.readthedocs.io/en/latest/)** | User guide, every encoder and the API reference | English |

**Try it in your browser with Google Colab:**
[CNN](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/1.Regression_CNN.ipynb) ·
[CNN + MLP](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/2.Binary_CNN%2BMLP.ipynb) ·
[ViT](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/3.Regression_ViT.ipynb) ·
[ViT + MLP](https://colab.research.google.com/github/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/4.Binary_hybrid_vision_transformer.ipynb)

### Overview video

https://github.com/user-attachments/assets/96e63eb4-2e06-4eb9-9f72-e1f530ffad37

### Selected articles

- **Start here:** [What is TINTOlib and why should we transform tabular data into synthetic images?](https://www.manuelcastillo.eu/blog/2026/05/02-what-is-it-tintolib-synthetic-images/)
- **Hybrid neural networks:** [Part I, CNN, ViT and hybrid models](https://www.manuelcastillo.eu/blog/2026/10/28-tintolib-hands-on-hybrid-networks-part-1/) · [Part II, evaluation and explainability](https://www.manuelcastillo.eu/blog/2026/10/28-tintolib-hands-on-hybrid-networks-part-2/)
- **Encoding methods:** [TINTO, REFINED and IGTD compared](https://www.manuelcastillo.eu/blog/2026/06/27-tinto-vs-refined-vs-igtd-comparison/) · [From BIE to correlated BIE](https://www.manuelcastillo.eu/blog/2026/12/12-tintolib-bie-cbie/)
- **Clusters series:** [1. Introduction](https://www.manuelcastillo.eu/blog/2026/07/20-clusters-to-pixels-unsupervised-synthetic-images/) · [2. Distances](https://www.manuelcastillo.eu/blog/2026/07/24-distance-based-encodings-kmeans-kmedoids-aggloknn/) · [3. Probabilities, densities and factors](https://www.manuelcastillo.eu/blog/2026/08/06-probabilities-densities-latent-factors-gaussianmix-kde-factor/) · [4. RGB fusion](https://www.manuelcastillo.eu/blog/2026/08/08-rgb-fusion-structural-stability-mixmethod-ssim/)
- **Files and pixel values:** [Native numerical export](https://www.manuelcastillo.eu/blog/2026/12/13-tintolib-native-image-export/) · [Pixel values, precision and data types](https://www.manuelcastillo.eu/blog/2026/12/14-tintolib-pixel-values-precision/)

[See all the articles →](https://www.manuelcastillo.eu/blog/)

## 🚀 Quickstart

Put the column to predict last. Fit the encoder on the training data only, and then transform each split.

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from TINTOlib.tinto import TINTO

X, y = load_breast_cancer(return_X_y=True, as_frame=True)
data = X.assign(target=y)
train, val = train_test_split(data, test_size=0.2, stratify=y, random_state=42)

model = TINTO(problem="classification", image_size=(32, 32), blur=True)
model.fit(train)
model.transform(train, "images/train")
model.transform(val, "images/val")
```

The synthetic images are saved as PNG. Use `format="npy"` to save NumPy arrays, or `format="both"` to save the two. The [Quickstart](https://tintolib.readthedocs.io/en/latest/quickstart.html) continues with a classifier in PyTorch.

## 🧠 How it works

| Step | What you do | What happens |
|:-:|---|---|
| 1 | Split your data into training, validation and test sets | The test set stays untouched until the end |
| 2 | `fit` the encoder on the training set | The encoder learns what it needs from these rows only, such as scaling or where each feature goes |
| 3 | `transform` every set | Each row becomes one synthetic image, built with what was learned in step 2 |
| 4 | Train a neural network | A CNN or ViT reads the images, alone or together with the original features |

**Tips for a sound experiment**

- Never fit the encoder with validation or test rows: that leaks information.
- Choose the encoder, the image size and the other settings with the validation set.
- Include a tabular model as a baseline, and repeat the experiment with several random seeds.
- If two features fall on the same pixel, the image loses information. See [pixel collisions and feature relocation](https://tintolib.readthedocs.io/en/latest/learned_feature_layouts.html#feature-relocation).

## 🧩 Encoders

| Encoder | Original work | How to import it |
|---|---|---|
| **Learned Feature Layouts** | | |
| [TINTO](https://tintolib.readthedocs.io/en/latest/tinto.html) | [Article](https://doi.org/10.1016/j.softx.2023.101391) · [Code](https://github.com/oeg-upm/TINTO) | `from TINTOlib.tinto import TINTO` |
| [IGTD](https://tintolib.readthedocs.io/en/latest/igtd.html) | [Code](https://github.com/zhuyitan/igtd) | `from TINTOlib.igtd import IGTD` |
| [REFINED](https://tintolib.readthedocs.io/en/latest/refined.html) | [Code](https://github.com/omidbazgirTTU/REFINED) | `from TINTOlib.refined import REFINED` |
| [DeepInsight](https://tintolib.readthedocs.io/en/latest/deepInsight.html) | [Article](https://www.nature.com/articles/s41598-019-47765-6) | `from TINTOlib.deepInsight import DeepInsight` |
| [Fotomics](https://tintolib.readthedocs.io/en/latest/fotomics.html) | [Preprint](https://www.biorxiv.org/content/10.1101/2022.07.08.499309v2) | `from TINTOlib.fotomics import Fotomics` |
| [BIE and correlated BIE](https://tintolib.readthedocs.io/en/latest/bie.html) | [Article](https://ieeexplore.ieee.org/document/10278393) | `from TINTOlib.bie import BIE` |
| **Instance-Centric Encoding** | | |
| [Clusters](https://tintolib.readthedocs.io/en/latest/clusters.html), with seven strategies | [Preprint](https://hal.science/hal-05755301/) · [Code](https://github.com/DCY1117/CLUSTERS) | `from TINTOlib.clusters import Clusters` |
| **Direct Encoding** | | |
| [BarGraph](https://tintolib.readthedocs.io/en/latest/bargraph.html) | [Code](https://github.com/anuraganands/Non-image-data-classification-with-CNN/) | `from TINTOlib.barGraph import BarGraph` |
| [DistanceMatrix](https://tintolib.readthedocs.io/en/latest/distancematrix.html) | [Code](https://github.com/anuraganands/Non-image-data-classification-with-CNN/) | `from TINTOlib.distanceMatrix import DistanceMatrix` |
| [Combination](https://tintolib.readthedocs.io/en/latest/combination.html) | [Code](https://github.com/anuraganands/Non-image-data-classification-with-CNN/) | `from TINTOlib.combination import Combination` |
| [FeatureWrap](https://tintolib.readthedocs.io/en/latest/featureWrap.html) | [Chapter](https://link.springer.com/chapter/10.1007/978-3-319-70139-4_87) | `from TINTOlib.featureWrap import FeatureWrap` |
| [SuperTML](https://tintolib.readthedocs.io/en/latest/supertml.html) | [Code](https://github.com/GilesStrong/SuperTML_HiggsML_Test) | `from TINTOlib.supertml import SuperTML` |

No encoder is the best for every dataset: compare several of them, and include a tabular baseline. The page of each encoder in the documentation describes all its parameters. You can also [write your own encoder](https://tintolib.readthedocs.io/en/latest/custom_encoders.html).

### Three families of encoders

- **Learned Feature Layouts** learn from the training data where to place each feature, or in which order. A two-dimensional layout can put related features near one another.
- **Instance-Centric Encoding** describes each row with respect to structures fitted on the training data, such as centroids, mixture components or densities.
- **Direct Encoding** draws the values of a row with a predefined visual construction, such as bars, differences, bits or text.

## 🔗 Hybrid neural networks

A hybrid model reads each row along two paths: a CNN or ViT processes the synthetic image, and an MLP processes the feature vector. The two representations are joined before the prediction. Keep the images and the original rows aligned, and fit any scaling of the tabular branch on the training set only.

The [model integration guide](https://tintolib.readthedocs.io/en/latest/model_integration.html) shows how to build these models, and the [hands-on tutorial](https://www.manuelcastillo.eu/blog/2026/10/28-tintolib-hands-on-hybrid-networks-part-1/) includes a complete notebook.

## ⚙️ Installation

TINTOlib needs Python 3.9 or later. Some encoders need something else:

| To use | Install | Also needed |
|---|---|---|
| The basic encoders | `pip install TINTOlib` | |
| Greedy placement of features | `pip install "TINTOlib[greedy]"` | |
| `REFINED` | `pip install "TINTOlib[refined]"` | An MPI runtime, such as Open MPI |
| `SuperTML` | `pip install TINTOlib` | The Arial font (`arial.ttf`) |
| Everything | `pip install "TINTOlib[all]"` | The MPI runtime and the Arial font |

The [installation guide](https://tintolib.readthedocs.io/en/latest/installation.html) has the steps for each operating system. If you are updating from 1.4.2, read the [migration guide](https://tintolib.readthedocs.io/en/latest/migration_1_4_3.html). The [changelog](CHANGELOG.md) lists the changes of every version.

To work on the code:

```bash
git clone https://github.com/oeg-upm/TINTOlib.git
cd TINTOlib
pip install -r requirements.txt
```

## 📊 Benchmark

The [interactive benchmark](https://oeg-upm.github.io/TINTOlib/) compares the encoders, with CNN, ViT and hybrid neural networks, against tabular models on regression, binary and multiclass datasets. The [article in Information Fusion](https://doi.org/10.1016/j.inffus.2025.104088) explains the method, and its [code](https://github.com/manwestc/TINTOlib-benchmark) is public.

## 📚 Publications

**Main articles**

- Liu, J., González-Fernández, D., Castillo-Cara, M., & García-Castro, R. (2025). **TINTOlib: A Python library for transforming tabular data into synthetic images for deep neural networks.** *SoftwareX, 32*, 102444. [https://doi.org/10.1016/j.softx.2025.102444](https://doi.org/10.1016/j.softx.2025.102444)
- Liu, J., Castillo-Cara, M., & García-Castro, R. (2026). **A comprehensive benchmark of spatial encoding methods for tabular data with deep neural networks.** *Information Fusion, 130*, 104088. [https://doi.org/10.1016/j.inffus.2025.104088](https://doi.org/10.1016/j.inffus.2025.104088) · [Code](https://github.com/manwestc/TINTOlib-benchmark) · [Results](https://oeg-upm.github.io/TINTOlib/)

**Interpretability**

- Mondragon-Ruiz, G., Liu, J., Castillo-Cara, M., & García-Castro, R. (2026). Interpretable CNN–KAN hybrid architectures for tabular data with synthetic image encoding. *Information Processing & Management, 63*(8), 104954. [https://doi.org/10.1016/j.ipm.2026.104954](https://doi.org/10.1016/j.ipm.2026.104954) · [Code](https://github.com/DCY1117/Interpretable-CNN-KAN)
- Escalera-González, F., Castillo-Cara, M., Rincón-Zamorano, M., & Orozco-Barbosa, L. (2026). PermGrad: Interpretable hybrid neural networks with synthetic images for tabular data. *Knowledge-Based Systems, 350*, 116507. [https://doi.org/10.1016/j.knosys.2026.116507](https://doi.org/10.1016/j.knosys.2026.116507) · [Code](https://github.com/manwestc/PermGrad)

**Applications**

- Liu, J., Castillo-Cara, M., García-Castro, R., & Orozco-Barbosa, L. (2026). Interpretable hybrid Vision Transformer architectures for MIMO-based indoor localization using synthetic spatial representations. *IEEE Internet of Things Journal, 13*(15), 33954–33966. [https://doi.org/10.1109/JIOT.2026.3696106](https://doi.org/10.1109/JIOT.2026.3696106) · [Code](https://github.com/manwestc/HyNN-MIMO-Localization)
- Castillo-Cara, M., Martínez-Gómez, J., Ballesteros-Jerez, J., García-Varea, I., García-Castro, R., & Orozco-Barbosa, L. (2025). MIMO-based indoor localisation with hybrid neural networks: Leveraging synthetic images from tidy data for enhanced deep learning. *IEEE Journal of Selected Topics in Signal Processing, 19*(3), 559–571. [https://doi.org/10.1109/JSTSP.2025.3555067](https://doi.org/10.1109/JSTSP.2025.3555067) · [Code](https://github.com/manwestc/MIMO-indoor-localization-with-HybridNN-TINTOlib)

**Encoding methods of the team**

- Martínez-Moreno, S., Liu, J., Castillo-Cara, M., Suni-Lopez, F., & García-Castro, R. (2026). CLUSTERS: Instance-centric synthetic images for tabular learning and functional analysis of hybrid fusion. Preprint, *HAL Open Science*. [https://hal.science/hal-05755301/](https://hal.science/hal-05755301/) · [Code](https://github.com/DCY1117/CLUSTERS)
- Castillo-Cara, M., Talla-Chumpitaz, R., García-Castro, R., & Orozco-Barbosa, L. (2023). TINTO: Converting tidy data into image for classification with 2-dimensional convolutional neural networks. *SoftwareX, 22*, 101391. [https://doi.org/10.1016/j.softx.2023.101391](https://doi.org/10.1016/j.softx.2023.101391) · [Code](https://github.com/oeg-upm/TINTO)
- Talla-Chumpitaz, R., Castillo-Cara, M., Orozco-Barbosa, L., & García-Castro, R. (2023). A novel deep learning approach using blurring image techniques for Bluetooth-based indoor localisation. *Information Fusion, 91*, 173–186. [https://doi.org/10.1016/j.inffus.2022.10.011](https://doi.org/10.1016/j.inffus.2022.10.011)

**Thesis**

- Martínez Moreno, S. (2026). *Generación de imágenes sintéticas mediante métodos no supervisados para la librería TINTOlib*. Master's thesis, Universidad Nacional de Educación a Distancia. [https://hdl.handle.net/20.500.14468/33233](https://hdl.handle.net/20.500.14468/33233)

## 📝 How to cite

If you use TINTOlib in your research, please cite the SoftwareX article:

```bibtex
@article{liu2025tintolib,
  author  = {Liu, Jiayun and González-Fernández, David and
             Castillo-Cara, Manuel and García-Castro, Raúl},
  title   = {TINTOlib: A Python library for transforming tabular data
             into synthetic images for deep neural networks},
  journal = {SoftwareX},
  volume  = {32},
  pages   = {102444},
  year    = {2025},
  doi     = {10.1016/j.softx.2025.102444}
}
```

If you use the benchmark or compare encoders, please also cite the Information Fusion article:

```bibtex
@article{liu2026benchmark,
  author  = {Liu, Jiayun and Castillo-Cara, Manuel and García-Castro, Raúl},
  title   = {A comprehensive benchmark of spatial encoding methods
             for tabular data with deep neural networks},
  journal = {Information Fusion},
  volume  = {130},
  pages   = {104088},
  year    = {2026},
  doi     = {10.1016/j.inffus.2025.104088}
}
```

The [publications page](https://tintolib.readthedocs.io/en/latest/publications.html) has the BibTeX of the others.

## 👥 Authors and license

[Manuel Castillo-Cara](https://github.com/manwestc) · [Raúl García-Castro](https://github.com/rgcmme) · [David González Fernández](https://github.com/DavidGonzalezFernandez) · [Jiayun Liu](https://github.com/DCY1117) · [Javier López](https://github.com/javilecrin) · Salvador Martínez-Moreno

Questions and problems are welcome in [Issues](https://github.com/oeg-upm/TINTOlib/issues). TINTOlib is released under the [Apache License 2.0](LICENSE).

<p align="center">
  <a href="https://www.uclm.es/"><img src="imgs/pypi/institution-uclm.png" alt="Universidad de Castilla-La Mancha" width="30%"></a>
  <a href="https://www.uned.es/"><img src="imgs/pypi/institution-uned.png" alt="Universidad Nacional de Educación a Distancia" width="30%"></a>
  <a href="https://www.upm.es/"><img src="imgs/pypi/institution-upm.png" alt="Universidad Politécnica de Madrid" width="30%"></a>
</p>
