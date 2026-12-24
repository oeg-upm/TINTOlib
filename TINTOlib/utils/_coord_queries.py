"""Private read-only helpers for the learned-anchor COORD queries."""

from collections import Counter
from fractions import Fraction
import math

import numpy as np
import pandas as pd

from TINTOlib.utils.coordinates import (
    coerce_exact_int_vector,
    copy_label,
    validate_feature_names,
    validate_features_mapping_structure,
)


_INTEGERS = (int, np.int8, np.int16, np.int32, np.int64, np.longlong,
             np.uint8, np.uint16, np.uint32, np.uint64, np.ulonglong)
_FLOATS = (float, np.float16, np.float32, np.float64, np.longdouble)
_BOOLS = (bool, np.bool_)
_INDEX_MAX = min(int(np.iinfo(np.intp).max), int(np.iinfo(np.int64).max))
_SLICE_BLOCK = 65_536


def _integer(value, name):
    if type(value) not in _INTEGERS:
        raise TypeError(f"{name} must be an integer (excluding booleans).")
    return int(value)


def _literal(value, name, choices):
    if type(value) is not str:
        raise TypeError(f"{name} must be a string.")
    if value not in choices:
        raise ValueError(f"{name} must be one of {choices!r}.")


def _index(value, extent, name):
    if value < 0 or value >= extent:
        raise IndexError(f"{name} {value} is outside [0, {extent}).")
    return value


def _allocation(rows, bytes_per_row):
    if rows * bytes_per_row > _INDEX_MAX:
        raise OverflowError("COORD query output size exceeds the platform index range.")


def validate_grid(height, width, zoom, features):
    height, width, zoom = (
        _integer(value, name)
        for value, name in ((height, "height"), (width, "width"), (zoom, "zoom"))
    )
    if min(height, width, zoom) < 1:
        raise ValueError("COORD layout dimensions and zoom must be positive.")
    if max(height * zoom, width * zoom) > _INDEX_MAX:
        raise OverflowError("COORD exported intervals exceed the platform index range.")
    _allocation(features, 13 * 8)
    return height, width, zoom


def _float64_exact(value, name):
    kind = type(value)
    if kind not in (*_INTEGERS, *_FLOATS, Fraction):
        raise TypeError(f"{name} must be an ordinary real scalar (excluding booleans).")
    try:
        # Python int avoids NumPy's mixed-type comparison rounding an integer.
        original = int(value) if kind in _INTEGERS else value
        result = float(original)
    except OverflowError as error:
        raise ValueError(f"{name} is outside the float64 range.") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite and representable as float64.")
    if kind in _FLOATS:
        exact = kind(result) == original
    else:
        exact = result == original
    if not exact:
        raise ValueError(f"{name} is not exactly representable as float64.")
    return result


def _label_key(label):
    kind = type(label)
    if label is None:
        return ("none",)
    if kind in _BOOLS:
        return "bool", bool(label)
    if kind in _INTEGERS:
        return "int", int(label)
    if kind in _FLOATS:
        try:
            return "float", _float64_exact(label, "Label")
        except ValueError as error:
            raise TypeError("Float label must be finite and exactly representable.") from error
    if kind in (str, np.str_):
        return "str", str(label)
    if kind in (bytes, np.bytes_):
        return "bytes", bytes(label)
    if kind is tuple:
        return "tuple", tuple(_label_key(value) for value in label)
    raise TypeError(f"Unsupported COORD label type {kind.__name__}; use by='index'.")


def _lookup_key(label):
    try:
        return _label_key(label)
    except TypeError:
        # Unsupported stored labels are still present in COORD and accessible by index.
        return None


def feature_selector(feature, by):
    _literal(by, "by", ("label", "index"))
    return _integer(feature, "feature index") if by == "index" else _label_key(feature)


def feature_positions(coordinates, feature, by, key):
    if by == "index":
        position = _index(key, len(coordinates), "feature index")
    else:
        matches = [i for i, label in enumerate(coordinates["feature"]) if _lookup_key(label) == key]
        if not matches:
            raise KeyError(feature)
        if len(matches) != 1:
            raise ValueError("Feature label is ambiguous; use by='index'.")
        position = matches[0]
    return coordinates.iloc[position:position + 1].reset_index(drop=True)


def pixel_selector(row, column, space):
    _literal(space, "space", ("logical", "exported"))
    return _integer(row, "row"), _integer(column, "column")


def pixel_features(coordinates, metadata, row, column, space):
    shape = metadata["logical_shape"] if space == "logical" else metadata["exported_shape"]
    _index(row, shape[0], "row")
    _index(column, shape[1], "column")
    if space == "exported":
        row //= metadata["zoom"]
        column //= metadata["zoom"]
    matches = (coordinates["row"] == row) & (coordinates["column"] == column)
    return coordinates.loc[matches].reset_index(drop=True)


def layout_statistics(coordinates, metadata):
    groups = Counter(zip(coordinates["row"], coordinates["column"]))
    multiplicities = [size for size in groups.values() if size > 1]
    area = math.prod(metadata["logical_shape"])
    features = len(coordinates)
    occupied = len(groups)
    return {
        "n_features": features,
        "n_anchor_pixels": occupied,
        "n_logical_pixels": area,
        "n_collisions": features - occupied,
        "occupancy": occupied / area,
        "n_unanchored_pixels": area - occupied,
        "n_collision_groups": len(multiplicities),
        "n_features_in_collisions": sum(multiplicities),
        "max_multiplicity": max(groups.values()),
    }


def _numpy_storage(image):
    if type(image) is not np.ndarray:
        raise TypeError("Expected a plain ndarray with in-memory NumPy or immutable bytes storage.")
    node = image
    seen = set()
    while type(node) is np.ndarray:
        if id(node) in seen:
            raise TypeError("Cyclic ndarray storage is not supported.")
        seen.add(id(node))
        if node.flags.owndata:
            return
        node = node.base
    if type(node) is not bytes:
        raise TypeError("Array storage must terminate in an owning ndarray or immutable bytes.")



def _learned_array_storage(array):
    """Allow the in-band bytearray buffer of a trusted numerical pickle."""
    try:
        _numpy_storage(array)
        return
    except TypeError as error:
        node = array
        for _ in range(8):
            if type(node) is not np.ndarray:
                break
            node = node.base
        if type(node) is memoryview:
            node = node.obj
        if type(array) is np.ndarray and type(node) is bytearray:
            return
        raise error


def relevance_values(value, features, *, copy=True):
    try:
        _learned_array_storage(value)
        if value.shape != (features, 1) or value.dtype.kind not in "iuf":
            raise ValueError("expected a real numeric column with shape (F, 1)")
        # Prove exact float64 conversion before returning any values.
        for item in value[:, 0]:
            if _float64_exact(item, "Encoder relevance") <= 0:
                raise ValueError("weights must be strictly positive")
        if copy:
            return value[:, 0].astype(np.float64, copy=True)
    except (TypeError, ValueError, OverflowError) as error:
        raise RuntimeError(f"Invalid current COORD relevance: {error}.") from error
    return None


def relevance_provenance(mode, group):
    if mode is not None and (type(mode) is not str or mode not in ("lsa", "greedy")):
        return None
    if type(group) is not str or group not in ("avg", "rev"):
        return None
    return (1, mode, group) if mode is not None or group == "rev" else None


def provenance_matches(marker, mode, group):
    expected = relevance_provenance(mode, group)
    if expected is None or type(marker) is not tuple or len(marker) != 3:
        return False
    version, saved_mode, saved_group = marker
    return (
        type(version) is int and version == 1
        and (saved_mode is None or type(saved_mode) is str)
        and type(saved_group) is str and marker == expected
    )


def loaded_relevance_provenance(variables):
    required = (
        "_fitted", "_coord_layout_available", "zoom", "_image_dim", "_relocate",
        "_group_method", "_features_mapping", "_features_positions",
        "_features_relevance", "_coord02_relevance_provenance",
    )
    if not all(name in variables for name in required):
        return None
    if not all(type(variables[name]) in _BOOLS and bool(variables[name])
               for name in ("_fitted", "_coord_layout_available")):
        return None
    marker = variables["_coord02_relevance_provenance"]
    if not provenance_matches(marker, variables["_relocate"], variables["_group_method"]):
        return None
    from TINTOlib.utils.image_size import joined_shape

    try:
        mapping = validate_features_mapping_structure(variables["_features_mapping"], owner="COORD relevance")
        count = len(mapping)
        rows, columns = joined_shape(variables["_image_dim"], variables.get("_image_shape"))
        rows, columns, _ = validate_grid(rows, columns, variables["zoom"], count)
        positions = variables["_features_positions"]
        _learned_array_storage(positions)
        if positions.shape != (count, 2):
            return None
        validate_feature_names(mapping["feature"], owner="COORD relevance", expected_len=count)
        for axis, key in enumerate(("row", "column")):
            vector = coerce_exact_int_vector(positions[:, axis], key)
            mapped = coerce_exact_int_vector(mapping[key].to_numpy(copy=True), key)
            limit = (rows, columns)[axis]
            if np.any(vector < 0) or np.any(vector >= limit) or not np.array_equal(vector, mapped):
                return None
        relevance_values(variables["_features_relevance"], count, copy=False)
    except (RuntimeError, ValueError, TypeError, OverflowError, AttributeError):
        return None
    return marker


def _missing(value):
    return value is None or value is pd.NA or (type(value) in _FLOATS and bool(np.isnan(value)))


def _raw_value(value):
    if _missing(value):
        return pd.NA
    kind = type(value)
    if kind in _FLOATS:
        if not bool(np.isfinite(value)):
            raise ValueError("raw sample value must be finite or missing.")
    elif kind not in (*_INTEGERS, *_BOOLS, str, bytes, np.str_, np.bytes_):
        raise TypeError("raw sample values must be ordinary immutable scalars.")
    return value


def _sample_values(sample, labels, name, converter):
    if sample is None:
        return [pd.NA] * len(labels)
    if len(sample) != len(labels):
        raise ValueError(f"{name} must contain exactly the fitted features in fitted order.")
    try:
        actual = [_label_key(label) for label in sample.index]
        wanted = [_label_key(label) for label in labels]
    except TypeError as error:
        raise ValueError(f"{name} has an index outside the lookup label domain.") from error
    if actual != wanted or len(set(actual)) != len(actual):
        raise ValueError(f"{name} must contain unique labels in exact fitted order and types.")
    return [converter(value) for value in sample]


class ImageQuery:
    """One bounded observation, with no reference retained by the encoder."""

    def __init__(self, image, representation, space, max_rows, region, channel, sample, effective_sample):
        _literal(representation, "representation", ("native_scalar", "decoded_png8"))
        _literal(space, "space", ("logical", "exported"))
        self.max_rows = _integer(max_rows, "max_rows")
        if self.max_rows < 1:
            raise ValueError("max_rows must be positive.")
        _numpy_storage(image)
        if region is not None:
            if type(region) is not tuple:
                raise TypeError("region must be a tuple.")
            if len(region) != 4:
                raise ValueError("region must contain four bounds.")
            region = tuple(_integer(v, "region bound") for v in region)
        if channel is not None:
            channel = _integer(channel, "channel")
        for value, name in ((sample, "sample"), (effective_sample, "effective_sample")):
            if value is not None and not isinstance(value, pd.Series):
                raise TypeError(f"{name} must be a pandas Series.")
        self.image = image
        self.representation = representation
        self.space = space
        self.region = region
        self.channel = channel
        self.sample = sample
        self.effective_sample = effective_sample

    def check_layout(self, height, width, zoom, features):
        height, width, zoom = validate_grid(height, width, zoom, features)
        self.zoom = zoom if self.space == "exported" else 1
        h, w = height * self.zoom, width * self.zoom
        image = self.image
        if self.representation == "native_scalar":
            if image.ndim != 2 or image.dtype != np.dtype("float64"):
                raise ValueError("native_scalar requires a native float64 HW array.")
            channel_names = ("scalar",)
        else:
            if self.space != "exported" or image.ndim != 3 or image.dtype != np.dtype("uint8"):
                raise ValueError("decoded_png8 requires an exported uint8 HWC array.")
            if image.shape[2] not in (3, 4):
                raise ValueError("decoded_png8 requires exactly three or four components.")
            channel_names = ("R", "G", "B", "A")[:image.shape[2]]
        if image.shape[:2] != (h, w):
            raise ValueError(f"Image spatial shape {image.shape[:2]} does not match {(h, w)}.")
        if self.region is None:
            self.region = (0, h, 0, w)
        r0, r1, c0, c1 = self.region
        if not (0 <= r0 <= h and 0 <= r1 <= h and 0 <= c0 <= w and 0 <= c1 <= w):
            raise IndexError("region is outside the selected raster space.")
        if r0 >= r1 or c0 >= c1:
            raise ValueError("region must be a nonempty half-open rectangle.")
        channels = tuple(range(len(channel_names)))
        if self.channel is not None:
            channels = (_index(self.channel, len(channel_names), "channel"),)
        self.channels = channels
        self.channel_names = channel_names
        self.width = w
        self.pixel_rows = (r1 - r0) * (c1 - c0) * len(channels)
        if h * w * len(channel_names) - 1 > _INDEX_MAX:
            raise OverflowError("Raster pixel IDs exceed the platform index range.")
        if self.pixel_rows + features > self.max_rows:
            raise ValueError("max_rows is smaller than the number of pixel and feature rows.")
        _allocation(self.pixel_rows, 9 * 8 + 1)
        _allocation(features, 5 * 8 + 2)

    def _anchor_mask(self, coordinates):
        if self.channels == (3,):
            return np.zeros(len(coordinates), dtype=bool)
        r0, r1, c0, c1 = self.region
        rows, cols = coordinates["row"], coordinates["column"]
        return rows.between(r0 // self.zoom, (r1 - 1) // self.zoom) & cols.between(
            c0 // self.zoom, (c1 - 1) // self.zoom
        )

    def _check_finite(self):
        if self.representation == "native_scalar":
            r0, r1, c0, c1 = self.region
            for row in range(r0, r1):
                for start in range(c0, c1, _SLICE_BLOCK):
                    if not np.isfinite(self.image[row, start:min(c1, start + _SLICE_BLOCK)]).all():
                        raise ValueError("Selected native_scalar raster values must be finite.")

    def _pixels(self, counts):
        size = self.pixel_rows
        ids, rows, cols, channels, lr, lc, multiplicity = (
            np.empty(size, dtype=np.int64) for _ in range(7)
        )
        values = np.empty(size, dtype=self.image.dtype)
        alpha = np.empty(size, dtype=np.bool_)
        correspondence = np.empty(size, dtype=object)
        r0, r1, c0, c1 = self.region
        total_channels = len(self.channel_names)
        i = 0
        for row in range(r0, r1):
            logical_row = row // self.zoom
            for col in range(c0, c1):
                logical_col = col // self.zoom
                count = counts.get((logical_row, logical_col), 0)
                for channel in self.channels:
                    component_alpha = channel == 3
                    ids[i] = (row * self.width + col) * total_channels + channel
                    rows[i], cols[i], channels[i] = row, col, channel
                    lr[i], lc[i] = logical_row, logical_col
                    values[i] = self.image[row, col] if total_channels == 1 else self.image[row, col, channel]
                    alpha[i] = component_alpha
                    multiplicity[i] = count
                    correspondence[i] = "nonrepresentational_alpha" if component_alpha else (
                        "anchor" if count else "no_anchor"
                    )
                    i += 1
        return pd.DataFrame({
            "pixel_id": ids, "row": rows, "column": cols, "raster_channel": channels,
            "logical_row": lr, "logical_column": lc, "raster_value": values,
            "n_anchors": pd.arrays.IntegerArray(multiplicity, alpha),
            "correspondence": correspondence,
        })

    def result(self, coordinates, layout, get_relevance):
        mask = self._anchor_mask(coordinates)
        count = int(mask.sum())
        features = len(coordinates)
        if self.pixel_rows + features + count > self.max_rows:
            raise ValueError("max_rows is smaller than the total pixel, feature and anchor rows.")
        _allocation(count, 13 * 8)
        labels = coordinates["feature"]
        raw = _sample_values(self.sample, labels, "sample", _raw_value)
        effective = _sample_values(
            self.effective_sample, labels, "effective_sample",
            lambda value: pd.NA if _missing(value) else _float64_exact(value, "effective sample value"),
        )
        self._check_finite()
        weights, relevance_status = get_relevance(coordinates)
        anchors = coordinates.loc[mask].reset_index(drop=True)
        counts = Counter(zip(anchors["row"], anchors["column"]))
        return {
            "pixels": self._pixels(counts),
            "anchors": anchors,
            "features": pd.DataFrame({
                "feature_index": coordinates["feature_index"].to_numpy(copy=True),
                "feature": pd.Series([copy_label(label) for label in labels], dtype=object),
                "raw_value_observed": pd.Series(raw, dtype=object),
                "effective_value_supplied": pd.array(effective, dtype="Float64"),
                "encoder_relevance": pd.array(weights if weights is not None else [pd.NA] * features,
                                              dtype="Float64"),
            }),
            "metadata": {
                "schema_version": 1,
                "representation": self.representation,
                "space": self.space,
                "channel_layout": "HW" if len(self.channel_names) == 1 else "HWC",
                "raster_channels": self.channel_names,
                "region": self.region,
                "selected_channels": self.channels,
                "logical_shape": layout["logical_shape"],
                "observed_shape": self.image.shape,
                "zoom": layout["zoom"],
                "feature_relation": "logical_anchor_membership",
                "image_layout_match": "shape_dtype_only",
                "image_sample_correspondence": (
                    "unverified" if self.sample is not None or self.effective_sample is not None else "sample_absent"
                ),
                "raw_source": "caller_supplied" if self.sample is not None else "absent",
                "effective_source": "caller_supplied" if self.effective_sample is not None else "absent",
                "encoder_relevance_status": relevance_status,
            },
        }
