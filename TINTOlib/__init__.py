"""TINTOlib: turn tabular data into synthetic images."""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version("TINTOlib")
except _PackageNotFoundError:  # not installed, e.g. imported through PYTHONPATH
    __version__ = "unknown"
