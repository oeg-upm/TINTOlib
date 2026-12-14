"""Conservative spatial accounting for caller-supplied signed attribution maps."""

import math
import sys
from fractions import Fraction

import numpy as np
import pandas as pd

from TINTOlib.utils import constants
from TINTOlib.utils._coord_queries import _integer, _literal, _numpy_storage
from TINTOlib.utils.coordinates import strict_int


_ITEM_LIMIT = 1_000_000
_FEATURE_LIMIT = 16_384
_INDEX_MAX = int(min(np.iinfo(np.intp).max, np.iinfo(np.int64).max))
_UNIT_DIVISOR = 1 << 1074
_MASS_NAMES = ("signed", "positive", "negative", "absolute")
_RESIDUAL_CATEGORIES = ("no_anchor", "ambiguous_anchor")


def _scaled(value):
    """Express a finite float exactly in units of the smallest subnormal."""
    numerator, denominator = value.as_integer_ratio()
    return numerator << (1075 - denominator.bit_length())


_MAX_MASS = _scaled(sys.float_info.max)


def _magnitudes(positive, negative):
    return positive - negative, positive, negative, positive + negative


def _round_units(numerator, divisor=1):
    rounded = float(Fraction(numerator, _UNIT_DIVISOR * divisor))
    return rounded if rounded else 0.0


def _round_magnitudes(magnitudes, divisor=1):
    rounded = tuple(_round_units(x, divisor) for x in magnitudes)
    if divisor > 1 and any(magnitudes[i] and not rounded[i] for i in (1, 2)):
        raise ArithmeticError("Uniform attribution sharing underflows a nonzero signed mass.")
    return rounded


def _array_header(value, name, shape, *, integer=False):
    if type(value) is not np.ndarray or value.shape != shape:
        raise RuntimeError(f"Spatial state {name} requires an ndarray of shape {shape}; refit the encoder.")
    if integer and value.dtype.kind not in ("i", "u"):
        raise RuntimeError(f"Spatial state {name} requires integer coordinates; refit the encoder.")


class AttributionProjection:
    """One bounded query over the existing defensive coordinate payload."""

    def __init__(self, heatmap, space, max_items, collision):
        _literal(space, "space", ("logical", "exported"))
        _literal(collision, "collision", ("residual", "uniform"))
        self.max_items = _integer(max_items, "max_items")
        if not 1 <= self.max_items <= _ITEM_LIMIT:
            raise ValueError(f"max_items must be from 1 to {_ITEM_LIMIT}.")
        _numpy_storage(heatmap)
        if not heatmap.dtype.isnative or heatmap.dtype not in (np.dtype("float32"), np.dtype("float64")):
            raise TypeError("heatmap must have native float32 or float64 dtype.")
        if heatmap.ndim != 2 or not all(heatmap.shape):
            raise ValueError("heatmap must be a nonempty HW array.")
        self.n_pixels = int(heatmap.shape[0]) * int(heatmap.shape[1])
        if self.n_pixels > _INDEX_MAX:
            raise OverflowError("Heatmap size exceeds the platform index range.")
        if self.n_pixels > self.max_items:
            raise ValueError("max_items is smaller than the heatmap pixel count.")
        self.heatmap = heatmap
        self.space = space
        self.collision = collision

    def check_encoder(self, encoder):
        from TINTOlib.deepInsight import DeepInsight
        from TINTOlib.fotomics import Fotomics
        from TINTOlib.igtd import IGTD
        from TINTOlib.refined import REFINED
        from TINTOlib.tinto import TINTO

        self.encoder_type = type(encoder)
        if self.encoder_type not in (TINTO, IGTD, REFINED, DeepInsight, Fotomics):
            raise NotImplementedError("Attribution projection requires an accredited concrete anchor encoder.")

    def mapping_header(self, mapping):
        if not isinstance(mapping, pd.DataFrame):
            raise RuntimeError("Spatial layout requires a learned feature mapping DataFrame; refit the encoder.")
        features, columns = mapping.shape
        if features > _FEATURE_LIMIT or self.n_pixels + features > self.max_items:
            raise ValueError("Feature count or requested pixels plus features exceed the projection limit.")
        if columns > _FEATURE_LIMIT:
            raise RuntimeError("Spatial mapping has too many columns to validate within the projection limit.")

    def state_headers(self, encoder, features):
        kind = self.encoder_type.__name__
        if kind == "TINTO":
            p = strict_int(encoder.pixels, "pixels", minimum=1)
            _array_header(getattr(encoder, "m", None), "TINTO.m", (p, p))
            _array_header(getattr(encoder, "pos_pixel_caract", None), "TINTO.pos_pixel_caract", (features, 2))
            submatrix = getattr(encoder, "submatrix", None)
            blur = getattr(encoder, "blur", None)
            if not all(isinstance(flag, (bool, np.bool_)) for flag in (submatrix, blur)):
                raise RuntimeError("TINTO submatrix and blur state must be boolean; refit the encoder.")
            if not submatrix or blur or encoder.algorithm != constants.pca_algorithm:
                raise NotImplementedError("TINTO projection requires PCA, submatrix=True and blur=False.")
        elif kind == "IGTD":
            index = getattr(encoder, "index", None)
            if type(index) is not np.ndarray or index.ndim != 2 or index.shape[0] < 1:
                raise RuntimeError("Spatial state IGTD.index requires a nonempty 2D ndarray; refit the encoder.")
            _array_header(index, "IGTD.index", (index.shape[0], features))
            minimum = strict_int(getattr(encoder, "min_id", None), "IGTD.min_id", minimum=0)
            if minimum >= index.shape[0]:
                raise RuntimeError("Spatial state IGTD.min_id is outside the learned history; refit the encoder.")
            coordinate = getattr(encoder, "coordinate", None)
            if type(coordinate) is not tuple or len(coordinate) != 2:
                raise RuntimeError("Spatial state IGTD.coordinate requires a pair of index vectors.")
            for axis, vector in enumerate(coordinate):
                _array_header(vector, f"IGTD.coordinate[{axis}]", (features,), integer=True)
        elif kind == "REFINED":
            grid = getattr(encoder, "map_in_int_MDS", None)
            if type(grid) is not np.ndarray or grid.ndim != 2 or grid.shape[0] != grid.shape[1]:
                raise RuntimeError("Spatial state REFINED.map_in_int_MDS requires a square ndarray.")
            _array_header(getattr(encoder, "coords_MDS", None), "REFINED.coords_MDS",
                          (features, 2), integer=True)
            names = getattr(encoder, "gene_names_MDS", None)
            if not isinstance(names, (list, tuple, range, np.ndarray, pd.Index)) or len(names) != features:
                raise RuntimeError("Spatial state REFINED.gene_names_MDS requires one positional key per feature.")
        else:
            _array_header(getattr(encoder, "_features_positions", None), f"{kind}._features_positions",
                          (features, 2))
            if getattr(encoder, "_group_method", None) == constants.relevance_option:
                _array_header(getattr(encoder, "_features_relevance", None), f"{kind}._features_relevance",
                              (features, 1))

    def check_grid(self, height, width, zoom, features):
        if isinstance(zoom, (int, np.integer)) and not isinstance(zoom, (bool, np.bool_)):
            if int(zoom) > _INDEX_MAX:
                raise OverflowError("Spatial zoom exceeds the platform index range.")
        h = strict_int(height, "height", minimum=1)
        w = strict_int(width, "width", minimum=1)
        z = strict_int(zoom, "zoom", minimum=1)
        exported = (h * z, w * z)
        expected = (h, w) if self.space == "logical" else exported
        if max(*exported, expected[0] * expected[1], h * w, features * 13 * 8) > _INDEX_MAX:
            raise OverflowError("Spatial geometry or output size exceeds the platform index range.")
        if self.heatmap.shape != expected:
            raise ValueError(f"Heatmap shape {self.heatmap.shape} does not match {expected} in {self.space} space.")
        self.step = 1 if self.space == "logical" else z

    def result(self, coordinates, layout):
        rule = layout["collision_rule"]
        if layout["blur_requested"] or layout["blur_active"]:
            raise NotImplementedError("Attribution projection supports only unblurred anchors.")
        if rule not in ("none", "avg", "rev", "last_write_wins"):
            raise RuntimeError(f"Unsupported learned anchor collision rule {rule!r}.")
        keys = list(zip(coordinates["row"], coordinates["column"]))
        groups = {}
        for key, size in zip(keys, coordinates["collision_group_size"]):
            if key not in groups:
                groups[key] = (int(size), [0, 0])
        masses, residual, pixels = self._scan(groups)
        group_output, residual_output, diagnostics = self._summarize(groups, masses, residual, pixels)

        feature_rows = [group_output[key] for key in keys]
        features = pd.DataFrame({
            "feature_index": coordinates["feature_index"].to_numpy(copy=True),
            "feature": coordinates["feature"].copy(deep=True),
            "anchor_pixels": np.array([row[0] for row in feature_rows], dtype=np.int64),
            **{name: np.array([row[i] for row in feature_rows], dtype=np.float64)
               for i, name in enumerate(_MASS_NAMES, 1)},
        })
        residual_table = pd.DataFrame({
            "category": pd.Series(_RESIDUAL_CATEGORIES, dtype=object),
            "pixels": np.array(pixels, dtype=np.int64),
            **{name: np.array([row[i] for row in residual_output], dtype=np.float64)
               for i, name in enumerate(_MASS_NAMES)},
        })
        metadata = {
            "schema_version": 1,
            "encoder": layout["encoder"],
            "space": self.space,
            "layout": "HW",
            "logical_shape": layout["logical_shape"],
            "exported_shape": layout["exported_shape"],
            "heatmap_shape": self.heatmap.shape,
            "zoom": layout["zoom"],
            "collision": self.collision,
            "encoder_collision_rule": rule,
            "support": "unblurred_anchor",
            "attribution_source": "caller",
            "alignment_verified": False,
            "causal_attribution_guaranteed": False,
        }
        return {"features": features, "residual": residual_table, "metadata": metadata,
                "diagnostics": diagnostics}

    def _scan(self, groups):
        area = self.step * self.step
        ambiguous = sum(size > 1 for size, _ in groups.values()) * area
        pixels = (self.n_pixels - len(groups) * area, ambiguous if self.collision == "residual" else 0)
        residual = [[0, 0], [0, 0]]
        totals = [0, 0]
        for r, row in enumerate(self.heatmap):
            logical_row = r // self.step
            for c, scalar in enumerate(row):
                value = float(scalar)
                if not math.isfinite(value):
                    raise ValueError("Every heatmap value must be finite.")
                group = groups.get((logical_row, c // self.step))
                if group is None:
                    bucket = residual[0]
                elif group[0] > 1 and self.collision == "residual":
                    bucket = residual[1]
                else:
                    bucket = group[1]
                side = int(value < 0.0)
                units = _scaled(abs(value))
                totals[side] += units
                bucket[side] += units
        if sum(totals) > _MAX_MASS:
            raise OverflowError("Total absolute attribution exceeds the maximum finite float64.")
        return totals, residual, pixels

    def _summarize(self, groups, totals, residual, pixels):
        area = self.step * self.step
        ideal = _magnitudes(*totals)
        unassigned = _magnitudes(*(sum(parts) for parts in zip(*residual)))
        assigned = tuple(in_mass - out_mass for in_mass, out_mass in zip(ideal, unassigned))
        residual_output = [_round_magnitudes(_magnitudes(*pair)) for pair in residual]
        emitted = [sum(_scaled(value) for value in column) for column in zip(*residual_output)]
        group_output = {}
        ambiguous = 0
        for key, (size, pair) in groups.items():
            ambiguous += int(size > 1) * area
            eligible = size == 1 or self.collision == "uniform"
            rounded = _round_magnitudes(_magnitudes(*pair), size)
            group_output[key] = (area if eligible else 0, *rounded)
            for i, value in enumerate(rounded):
                emitted[i] += size * _scaled(value)
        rounded_ideal = _round_magnitudes(ideal)
        total_absolute = rounded_ideal[3]
        tolerance = max(4 * math.ulp(total_absolute), (2 ** -50) * total_absolute) if total_absolute else 0.0
        errors = tuple(target - actual for target, actual in zip(ideal, emitted))
        if any(abs(error) > _scaled(tolerance) for error in errors):
            raise ArithmeticError("Attribution conservation error exceeds the rounding tolerance.")
        anchors = len(groups) * area
        allocated = self.n_pixels - sum(pixels)
        diagnostics = {
            "input": dict(zip(_MASS_NAMES, rounded_ideal)),
            "assigned": dict(zip(_MASS_NAMES, _round_magnitudes(assigned))),
            "unassigned": dict(zip(_MASS_NAMES, _round_magnitudes(unassigned))),
            "closure_error": dict(zip(_MASS_NAMES, _round_magnitudes(errors))),
            "closure_tolerance": tolerance,
            "input_pixels": self.n_pixels,
            "anchor_pixels": anchors,
            "ambiguous_pixels": ambiguous,
            "assigned_pixels": allocated,
            "anchor_coverage": anchors / self.n_pixels,
            "assigned_geometry_coverage": allocated / self.n_pixels,
            "assigned_mass_coverage": assigned[3] / ideal[3] if ideal[3] else None,
        }
        return group_output, residual_output, diagnostics
