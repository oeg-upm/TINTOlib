"""Morphology diagnosis of the synthetic images of a fitted TINTOlib encoder.

It describes what each feature of the tabular data does to the synthetic image: nothing is
scored or ranked, and the report does not predict the performance of a model.

``analyze_morphology(encoder, X_train)`` returns the report; ``report.save("report.html")``
writes it with its figures.

TINTOlib: Liu, Gonzalez-Fernandez, Castillo-Cara and Garcia-Castro (2025). TINTOlib: A Python
library for transforming tabular data into synthetic images for deep neural networks.
SoftwareX 32, 102444. https://doi.org/10.1016/j.softx.2025.102444

- Examples and tutorials: https://www.manuelcastillo.eu/blog/
- Documentation: https://tintolib.readthedocs.io/en/latest/
- Source code: https://github.com/oeg-upm/TINTOlib
- Python package: https://pypi.org/project/TINTOlib/
"""

from TINTOlib.morphology._audits import order_audit, seed_audit
from TINTOlib.morphology._report import MorphologyReport, analyze_morphology
from TINTOlib.morphology._semivariogram import semivariogram

__all__ = [
    "MorphologyReport", "analyze_morphology", "order_audit", "seed_audit", "semivariogram",
]
