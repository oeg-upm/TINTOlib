"""Shared helpers for the ``image_size`` tests (1.4.3, synthetic data only)."""

from __future__ import annotations


def is_size_notice(warning) -> bool:
    """True for the deprecation notice of an old size argument (``pixels``, ``image_dim``...)."""
    return issubclass(warning.category, FutureWarning) and "use `image_size=" in str(warning.message)


def without_size_notices(caught) -> list:
    """Recorded warnings that are not about the old size arguments."""
    return [warning for warning in caught if not is_size_notice(warning)]
