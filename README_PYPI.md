<p align="center">
  <img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/header.png" alt="TINTOlib. From Tabular Data to Synthetic Images. A unified Python framework for tabular-to-images encoding, computer vision and hybrid neural networks." width="100%">
</p>

```bash
pip install TINTOlib
```

[Blog & Tutorials](https://www.manuelcastillo.eu/blog/) · [Documentation](https://tintolib.readthedocs.io/en/latest/) · [GitHub](https://github.com/oeg-upm/TINTOlib) · [Benchmark](https://oeg-upm.github.io/TINTOlib/) · [Primary software citation](https://doi.org/10.1016/j.softx.2025.102444)

TINTOlib provides twelve Python encoder classes across three families. Each synthetic image represents an input observation. The library supports classification, regression and unsupervised workflows.

<p align="center">
  <img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/workflow.png" alt="Tabular data splits into a TINTOlib encoding branch followed by a CNN or ViT, and a feature-vector branch followed by an MLP. Both branches enter fusion before prediction." width="100%">
</p>

*Conceptual hybrid model. TINTOlib encodes tabular data as synthetic images for the visual branch. The MLP receives a separate feature vector. A CNN or ViT can also be used on its own.*

## Explore the manual

<p align="center">
  <a href="https://tintolib.readthedocs.io/en/latest/quickstart.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/card-getting-started.png" alt="Getting Started: install TINTOlib and encode a training and validation split" width="33%"></a><a href="https://tintolib.readthedocs.io/en/latest/index.html#encoder-families"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/card-encoders.png" alt="Image Encoders: choose a family and compare encoding mechanisms" width="33%"></a><a href="https://tintolib.readthedocs.io/en/latest/user_guide.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/card-user-guide.png" alt="User Guide: export, convert and scale rasters for model input" width="33%"></a>
</p>

<p align="center">
  <a href="https://tintolib.readthedocs.io/en/latest/api.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/card-api.png" alt="API Reference: find encoder classes, shared methods and raster utilities" width="33%"></a><a href="https://tintolib.readthedocs.io/en/latest/publications.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/card-research.png" alt="Publications: cite the library and find associated publications" width="33%"></a><a href="https://tintolib.readthedocs.io/en/latest/resources.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/card-tutorials.png" alt="Tutorials and Courses: find notebooks, videos and hands-on courses" width="33%"></a>
</p>

## Learn TINTOlib

- **[Free course on Udemy](https://www.udemy.com/course/tintolib-deep-learning-tabutar-data-con-imagenes-sinteticas/?referralCode=16B7C59C2E3B0BD249D0)**, in Spanish: from tabular data to CNN, ViT and hybrid neural networks.
- **[Video tutorial course](https://github.com/oeg-upm/TINTOlib-Crash_Course/blob/main/5_TINTOlib%20Videotutorial%20course/README.md)**, in English and Spanish: theory and practice videos with five notebooks.
- **[Crash Course](https://github.com/oeg-upm/TINTOlib-Crash_Course)**: slides, datasets and notebooks in PyTorch and TensorFlow.
- **[Blog and tutorials](https://www.manuelcastillo.eu/blog/)**: articles with code, from the first image to a complete experiment.
- **[Seminar on Canal UNED](https://canal.uned.es/series/6aec47392477260040014253)**, in Spanish.

## Encoder families

<p align="center">
  <a href="https://tintolib.readthedocs.io/en/latest/learned_feature_layouts.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/family-learned.png" alt="Learned Feature Layouts: TINTO, IGTD, REFINED, DeepInsight, Fotomics and BIE / cBIE" width="33%"></a><a href="https://tintolib.readthedocs.io/en/latest/instance_centric_encoding.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/family-instance.png" alt="Instance-Centric Encoding: Clusters, with seven strategies" width="33%"></a><a href="https://tintolib.readthedocs.io/en/latest/direct_encoding.html"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/family-direct.png" alt="Direct Encoding: BarGraph, DistanceMatrix, Combination, FeatureWrap and SuperTML" width="33%"></a>
</p>

## Quickstart

Put the target in the last column. Fit on the training data only, then transform each split.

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

Images are saved as PNG by default. Use `format="npy"` for NumPy arrays or `format="both"` for the two together.

## Optional dependencies

| Feature | Install | Also needed |
| --- | --- | --- |
| Greedy feature placement | `pip install "TINTOlib[greedy]"` | |
| REFINED | `pip install "TINTOlib[refined]"` | An MPI runtime |
| SuperTML | `pip install TINTOlib` | The Arial font (`arial.ttf`) |
| All of the above | `pip install "TINTOlib[all]"` | The MPI runtime and the Arial font |

## Citation

If you use TINTOlib in your research, please cite the [SoftwareX article](https://doi.org/10.1016/j.softx.2025.102444):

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

If you use the benchmark or compare encoding methods, please also cite the [Information Fusion article](https://www.sciencedirect.com/science/article/pii/S1566253525011509):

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

The [list of publications](https://github.com/oeg-upm/TINTOlib#-publications) has all the articles about TINTOlib, with their code.

## Participating Institutions

<p align="center">
  <a href="https://www.uclm.es/"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/institution-uclm.png" alt="Universidad de Castilla-La Mancha" width="33%"></a><a href="https://www.uned.es/"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/institution-uned.png" alt="Universidad Nacional de Educación a Distancia" width="33%"></a><a href="https://www.upm.es/"><img src="https://raw.githubusercontent.com/oeg-upm/TINTOlib/main/imgs/pypi/institution-upm.png" alt="Universidad Politécnica de Madrid" width="33%"></a>
</p>

## Authors and license

Manuel Castillo-Cara, Raúl García-Castro, David González Fernández, Jiayun Liu, Javier López and Salvador Martínez-Moreno.

TINTOlib is released under the [Apache License 2.0](https://github.com/oeg-upm/TINTOlib/blob/main/LICENSE). See the [changelog](https://github.com/oeg-upm/TINTOlib/blob/main/CHANGELOG.md) or report a problem in [GitHub Issues](https://github.com/oeg-upm/TINTOlib/issues).
