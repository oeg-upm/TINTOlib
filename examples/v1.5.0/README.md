# Review notebooks for TINTOlib 1.5.0

These six notebooks explain what is new in TINTOlib 1.5.0 and check it on your computer. They are written for developers who review the release candidate `1.5.0rc3`, which is not on PyPI: it is in the branch `release/v1.5.0`.

| Notebook | What it explains |
|---|---|
| [1. Target column and gray PNG](01_target_and_gray_png.ipynb) | `target`, PNG files with one channel, a new warning and the comparison with 1.4.3 |
| [2. Synthetic images in memory](02_synthetic_images_in_memory.ipynb) | `transform_to_arrays()`: the synthetic images as an array, without files |
| [3. Your first morphology report](03_first_morphology_report.ipynb) | `analyze_morphology()`: the report, its figures and its formats |
| [4. Reading the measures](04_reading_the_measures.ipynb) | what each measure means, computed again by hand |
| [5. From a note to a change](05_from_notes_to_fixes.ipynb) | the advice of the report, run and checked, and the audits of order and seed |
| [6. The twelve methods and your own](06_twelve_methods_and_your_own.ipynb) | every method side by side, a custom encoder and the known limits |

If you have little time, read notebook 3 and the last two sections of notebook 6.

The notebooks include their output and a comment on it, so you can read them on GitHub without running anything.

## 1. Install the release candidate

Use Python 3.9 or later. On macOS or Linux:

```bash
git clone --depth 1 --branch release/v1.5.0 https://github.com/oeg-upm/TINTOlib.git TINTOlib-1.5.0
cd TINTOlib-1.5.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install . jupyterlab
```

On Windows, with PowerShell, the third and fourth lines are `py -m venv .venv` and `.venv\Scripts\Activate.ps1`.

To use the release candidate in a project of yours, without the notebooks:

```bash
python -m pip install "TINTOlib @ git+https://github.com/oeg-upm/TINTOlib.git@release/v1.5.0"
```

Two methods need something else, only in notebook 6, which leaves them out if it is missing:

- `REFINED` needs MPI. Install it first (on macOS, `brew install open-mpi`) and then run `python -m pip install ".[refined]"`.
- `SuperTML` needs the Arial font.

## 2. Run the notebooks

```bash
jupyter lab examples/v1.5.0
```

Open one and choose *Run > Run All Cells*. The first cell stops if the installed version is not the release candidate. The notebooks are independent, and each one takes seconds or a few minutes. Everything that they write goes to `runs/`, which Git ignores.

## 3. Compare with 1.4.3 (optional)

Notebook 1 compares the output of the two versions if you run this script first. The second environment uses the same versions of the other packages. From the root of the repository, with the environment of the release candidate active:

```bash
cd examples/v1.5.0
python fingerprints.py runs/fingerprints_1.5.0.json
python -m pip freeze --exclude TINTOlib > runs/packages.txt

python -m venv runs/env_143
runs/env_143/bin/python -m pip install TINTOlib==1.4.3 -c runs/packages.txt
runs/env_143/bin/python fingerprints.py runs/fingerprints_1.4.3.json
```

## 4. What to send back

Comment on the pull request with:

1. your operating system and your Python version, which the second cell of every notebook prints;
2. the notebooks that you ran and any error, complete;
3. your answers to the questions at the end of each notebook, above all what is wrong or hard to understand.

The release candidate has been tested only on macOS, so a run on Linux or Windows is especially useful.

## Reference

Liu, Gonzalez-Fernandez, Castillo-Cara and Garcia-Castro (2025). TINTOlib: A Python library for transforming tabular data into synthetic images for deep neural networks. *SoftwareX* 32, 102444. <https://doi.org/10.1016/j.softx.2025.102444>

- Examples and tutorials: <https://www.manuelcastillo.eu/blog/>
- Documentation: <https://tintolib.readthedocs.io/en/latest/>
- Source code: <https://github.com/oeg-upm/TINTOlib>
- Python package: <https://pypi.org/project/TINTOlib/>
