# Try TINTOlib 1.5.0

Four short notebooks to try the new version on your computer, before it is published. It is the release candidate `1.5.0rc4`, in the branch `release/v1.5.0`. It is not on PyPI yet.

| Notebook | What you will do |
|---|---|
| [1. Your first report](01_your_first_report.ipynb) | read the summary that TINTOlib prints and generate the complete report of your synthetic images, in HTML and PDF |
| [2. Understand the report](02_understand_the_report.ipynb) | see what each part means, with simple examples |
| [3. Fix a problem and compare methods](03_fix_and_compare.ipynb) | follow the advice of the report and generate the report of ten methods |
| [4. New options of the encoders](04_new_options_of_the_encoders.ipynb) | hide the summary, choose the column to predict, get synthetic images in memory and save lighter PNG files |

Start with the first one. If you only have ten minutes, it is enough.

## 1. Install

You need Python 3.9 or later and Git. Copy these lines in a terminal.

**macOS or Linux**

```bash
git clone --depth 1 --branch release/v1.5.0 https://github.com/oeg-upm/TINTOlib.git TINTOlib-1.5.0
cd TINTOlib-1.5.0
python3 -m venv .venv
source .venv/bin/activate
python -m pip install . jupyterlab
```

**Windows (PowerShell)**

```powershell
git clone --depth 1 --branch release/v1.5.0 https://github.com/oeg-upm/TINTOlib.git TINTOlib-1.5.0
cd TINTOlib-1.5.0
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install . jupyterlab
```

**If you already installed `1.5.0rc3`**, open a terminal in the folder `TINTOlib-1.5.0`, activate its environment as above and run the lines below. The first one discards the changes that you made in these notebooks, so copy them first if you want to keep them.

```bash
git checkout -- examples/v1.5.0
git pull
python -m pip install .
```

## 2. Run the notebooks

```bash
jupyter lab examples/v1.5.0
```

Open a notebook and choose *Run > Run All Cells*. The reports are saved in the folder `examples/v1.5.0/reports`: open them with your browser or your PDF reader.

You can also use Visual Studio Code. Open the folder `TINTOlib-1.5.0` and choose the Python of `.venv` as the kernel.

## 3. Tell us what you think

Each notebook ends with a few questions. Write your answers in the [pull request](https://github.com/oeg-upm/TINTOlib/pull/42), and tell us:

- your operating system and your version of Python;
- any error, complete;
- anything that is wrong or hard to understand.

We have tested it only on macOS, so it is especially useful if you use Linux or Windows.

## Optional

- To include `REFINED` in notebook 3, install MPI (on macOS, `brew install open-mpi`) and then run `python -m pip install ".[refined]"`.
- To use this version in a project of yours: `python -m pip install "TINTOlib @ git+https://github.com/oeg-upm/TINTOlib.git@release/v1.5.0"`

---

[Examples and tutorials](https://www.manuelcastillo.eu/blog/) · [Documentation](https://tintolib.readthedocs.io/en/latest/) · [Source code](https://github.com/oeg-upm/TINTOlib) · [Python package](https://pypi.org/project/TINTOlib/)

Reference: Liu, Gonzalez-Fernandez, Castillo-Cara and Garcia-Castro (2025). TINTOlib: A Python library for transforming tabular data into synthetic images for deep neural networks. *SoftwareX* 32, 102444. <https://doi.org/10.1016/j.softx.2025.102444>
