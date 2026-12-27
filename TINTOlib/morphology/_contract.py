"""What the fitted state of each method proves before any image is drawn.

Methods are recognised by the exact class of the encoder. A class outside the table gets no
coordinates, no confirmed background and no proven loss.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from sklearn.preprocessing import MaxAbsScaler, MinMaxScaler, RobustScaler, StandardScaler

from TINTOlib.utils.LogScaler import LogScaler

_METHODS = {
    ("TINTOlib.tinto", "TINTO"): "TINTO",
    ("TINTOlib.igtd", "IGTD"): "IGTD",
    ("TINTOlib.refined", "REFINED"): "REFINED",
    ("TINTOlib.deepInsight", "DeepInsight"): "DeepInsight",
    ("TINTOlib.fotomics", "Fotomics"): "Fotomics",
    ("TINTOlib.clusters", "Clusters"): "Clusters",
    ("TINTOlib.barGraph", "BarGraph"): "BarGraph",
    ("TINTOlib.distanceMatrix", "DistanceMatrix"): "DistanceMatrix",
    ("TINTOlib.combination", "Combination"): "Combination",
    ("TINTOlib.bie", "BIE"): "BIE",
    ("TINTOlib.supertml", "SuperTML"): "SuperTML",
    ("TINTOlib.featureWrap", "FeatureWrap"): "FeatureWrap",
}

MAPPING_METHODS = ("TINTO", "IGTD", "REFINED", "DeepInsight", "Fotomics")
# The transformers known to treat each column on its own: these classes, not their subclasses.
_SEPARABLE = (MinMaxScaler, StandardScaler, MaxAbsScaler, RobustScaler, LogScaler)
_RELOCATING = ("TINTO", "DeepInsight", "Fotomics")


def _same(*names):
    return tuple((name, name) for name in names)


_COMMON = _same("problem", "target", "format")
_PARAM_IMAGE = (
    ("assignment_method", "_assignment_method"),
    ("relocate", "_relocate"),
    ("relocate_metric", "_relocate_metric"),
    ("algorithm_opt", "_algorithm_opt"),
    ("group_method", "_group_method"),
    ("random_seed", "_random_seed"),
) + _same("zoom", "cmap", "png_clip", "png_channels")
_PARAMETERS = {
    "TINTO": _same(
        "pixels", "algorithm", "blur", "submatrix", "amplification", "distance", "steps",
        "option", "times", "train_m", "zoom", "cmap", "random_seed", "png_clip", "relocate",
        "relocate_metric", "png_channels",
    ),
    "IGTD": _same(
        "scale", "fea_dist_method", "image_dist_method", "error", "max_step", "val_step",
        "switch_t", "min_gain", "zoom", "cmap", "random_seed", "png_clip", "png_channels",
    ),
    "REFINED": _same(
        "hcIterations", "n_processors", "zoom", "cmap", "random_seed", "png_clip", "png_channels"
    ),
    "DeepInsight": (("algorithm_rd", "_DeepInsight__algorithm_rd"),) + _PARAM_IMAGE,
    "Fotomics": (
        ("outliers", "_Fotomics__outliers"),
        ("min_percentile", "_Fotomics__min_percentile"),
        ("max_percentile", "_Fotomics__max_percentile"),
        ("outliers_treatment", "_Fotomics__outliers_treatment"),
    ) + _PARAM_IMAGE,
    "Clusters": _same(
        "algorithm", "n_clusters", "random_seed", "n_init", "max_iter", "algorithmMethod",
        "covariance_type", "ensamMethod", "bandwidth", "kernel", "metric", "RBFMethod",
        "npy_dtype",
    ),
    "BarGraph": _same("pixel_width", "gap", "zoom", "clip_bars"),
    "DistanceMatrix": _same("zoom"),
    "Combination": _same("zoom", "clip_bars"),
    "BIE": _same("precision", "zoom", "correlated", "png_channels"),
    "FeatureWrap": _same("size", "bins", "zoom", "png_channels"),
    "SuperTML": _same("feature_importance", "font_size", "random_seed", "image_pixels"),
}


class Contract:
    """Facts read from the encoder. Nothing here comes from a drawn image."""

    def __init__(self, encoder, frame):
        kind = type(encoder)
        self.method = _METHODS.get((kind.__module__, kind.__qualname__))
        self.name = kind.__name__
        self.n_features = frame.shape[1]
        self.unavailable = []
        names = encoder._train_feature_labels()
        self.feature_names = None if names is None else tuple(names)
        if self.feature_names is None:
            self.unavailable.append("feature_names")
        self.labels = list(frame.columns)
        self.parameters = self._read_parameters(encoder)
        self.variant = None
        self.relocation = None
        self.blur = None
        self.collision_rule = None
        transformer = encoder.transformer
        self.separable = transformer is None or type(transformer) in _SEPARABLE
        self.position_kind = "none"
        self.footprint_quality = "estimated"
        self.batch_dependent = False
        self.coordinates = None  # (rows, columns), one pixel per feature
        self.logical_shape = None
        self.losses = {}  # feature index -> reason
        self.overwritten_by = {}  # feature index -> feature index that keeps the pixel
        self.influence_reason = "unknown"
        self._background = None  # function (height, width, channels) -> mask
        self.background_reason = "no_confirmed_background_for_method"
        if self.method is not None:
            reader = "_read_mapping" if self.method in MAPPING_METHODS else "_read_" + self.method
            getattr(self, reader)(encoder, frame)
        if (not self.separable and self.method in MAPPING_METHODS
                and self.footprint_quality == "exact"):
            # Moving one feature can move others in other rows: what was seen is a minimum.
            self.footprint_quality = "lower_bound"

    def _read_parameters(self, encoder):
        found = {}
        for public, attribute in _COMMON + _PARAMETERS.get(self.method, ()):
            if attribute in encoder.__dict__:
                found[public] = copy.deepcopy(encoder.__dict__[attribute])
            else:
                self.unavailable.append("parameters." + public)
        return found

    def background(self, height, width, channels):
        """Cells that the contract proves empty, as a (height, width, channels) mask, or None."""
        if self._background is None:
            return None
        return self._background(height, width, channels)

    def _state(self, encoder):
        """``fitted_state_`` with an available layout, or None."""
        try:
            state = encoder.fitted_state_
        except (RuntimeError, ValueError, TypeError):
            state = {"layout_status": "unavailable"}
        if state.get("layout_status") == "unavailable":
            self.unavailable.append("layout")
            self.background_reason = "layout_unavailable"
            return None
        return state

    def _set_regions(self, state):
        self.position_kind = "region"
        self.logical_shape = tuple(state["grid_shape"][:2]) if state else None

    # ------------------------------------------------------------- mapping methods

    def _read_mapping(self, encoder, frame):
        self.position_kind = "pixel"
        self.footprint_quality = "exact"
        if self.method in _RELOCATING:
            self._read_relocation(encoder, frame)
        if self.method == "TINTO":
            self._read_tinto_blur(encoder)
        elif self.method in ("DeepInsight", "Fotomics"):
            self.variant = self.parameters.get("group_method")

        state = self._state(encoder)
        if state is None:
            return
        meta = state["spatial_metadata"]
        table = state["coordinates"]
        rows = table["row"].to_numpy(dtype=np.int64)
        columns = table["column"].to_numpy(dtype=np.int64)
        self.coordinates = (rows, columns)
        self.logical_shape = tuple(meta["logical_shape"])
        self.collision_rule = meta["collision_rule"]

        requested = bool(meta["blur_requested"])
        if not requested and self.collision_rule == "last_write_wins":
            last = {}
            for index, cell in enumerate(zip(rows.tolist(), columns.tolist())):
                last[cell] = index
            for index, cell in enumerate(zip(rows.tolist(), columns.tolist())):
                if last[cell] != index:
                    self.overwritten_by[index] = last[cell]
                    self.losses[index] = "overwritten"

        anchors = self.coordinates
        if not requested:
            self._background = lambda h, w, c: _outside_anchors(anchors, 0, h, w)
        elif meta["blur_active"] and meta["blur_mode"] == "submatrix":
            radius = meta["blur_radius_logical"]
            self._background = lambda h, w, c: _outside_anchors(anchors, radius, h, w)
        else:
            self.background_reason = "blur_without_confirmed_background"

    def _read_tinto_blur(self, encoder):
        meta = encoder._get_blur_metadata()
        requested, active = bool(meta["blur_requested"]), bool(meta["blur_active"])
        option = self.parameters.get("option")
        self.blur = {
            "requested": requested,
            "active": active,
            "mode": meta["blur_mode"],
            "radius": meta["blur_radius_logical"],
            "option": option,
        }
        if not requested:
            relocated = self.relocation["applied"] is not None
            self.variant = "no_blur_relocated" if relocated else "no_blur"
        elif not active:
            self.variant, self.footprint_quality = "blur_inactive", "estimated"
        elif meta["blur_mode"] == "submatrix":
            self.variant = "blur_submatrix_" + str(option)
            self.footprint_quality = "lower_bound" if option == "maximum" else "estimated"
        else:
            self.variant, self.footprint_quality = "blur_full", "estimated"
            self.batch_dependent = bool(self.parameters.get("train_m"))
        if active and option == "maximum":
            self.influence_reason = "possible_maximum_masking"

    def _read_relocation(self, encoder, frame):
        key = "relocate" if self.method == "TINTO" else "_relocate"
        applied_key = "_relocate_fit_mode" if self.method == "TINTO" else "_relocate"
        if applied_key not in encoder.__dict__:
            self.unavailable.append("relocation.applied")
        applied = encoder.__dict__.get(applied_key)
        omitted = bool(encoder.__dict__.get("_relocate_omitted", False))
        requested = "omitted" if omitted else encoder.__dict__.get(key)
        if applied is not None:
            reason = "applied"
        elif requested is None:
            reason = "not_requested"
        else:
            canvas = (
                encoder._relocate_canvas(frame) if self.method == "TINTO"
                else encoder._relocate_canvas()
            )
            too_few = canvas is not None and self.n_features > canvas[0] * canvas[1]
            reason = (
                "more_features_than_pixels" if omitted and too_few
                else "configuration_or_data_not_admitted"
            )
        self.relocation = {"requested": requested, "applied": applied, "reason": reason}

    # ------------------------------------------------------------- other methods

    def _read_Clusters(self, encoder, frame):
        algorithm = self.parameters.get("algorithm")
        self.variant = algorithm
        self.footprint_quality = "lower_bound"
        self.influence_reason = "possible_quantization"
        if algorithm == "kde":
            self.position_kind = "pixel"
        try:
            table = encoder.get_entity_coordinates(include_padding=True, include_empty_channels=True)
        except (RuntimeError, ValueError, TypeError):
            self.unavailable.append("layout")
            self.background_reason = "layout_unavailable"
            return
        entity = table[table["cell_status"] == "entity"]
        if algorithm == "kde":
            by_feature = entity.sort_values("feature_index")
            self.coordinates = (
                by_feature["row"].to_numpy(dtype=np.int64),
                by_feature["column"].to_numpy(dtype=np.int64),
            )
        self.logical_shape = (int(table["row"].max()) + 1, int(table["column"].max()) + 1)
        empty = table[table["cell_status"] != "entity"]
        cells = (
            empty["row"].to_numpy(dtype=np.int64),
            empty["column"].to_numpy(dtype=np.int64),
            empty["channel"].to_numpy(dtype=np.int64),
        )

        def background(height, width, channels):
            mask = np.zeros((height, width, channels), dtype=bool)
            mask[cells] = True
            return mask

        self._background = background

    def _read_BarGraph(self, encoder, frame):
        self.footprint_quality = "value_dependent"
        self.influence_reason = "possible_same_bar_height"
        state = self._state(encoder)
        self._set_regions(state)
        if state is None:
            return
        details = state["spatial_metadata"]["encoder_details"]
        clipped = bool(details["clip_bars"])
        if details["max_bar_height_effective"] == 0 and (
            clipped or details["max_bar_height_raw"] == 0
        ):
            self.losses = {index: "zero_bar_height" for index in range(self.n_features)}
        if not clipped:
            self.background_reason = "clip_bars_false"
            return
        regions = state["feature_regions"]
        boxes = regions[
            ["logical_row_start", "logical_row_end", "logical_col_start", "logical_col_end"]
        ].to_numpy(dtype=np.int64)

        def background(height, width, channels):
            mask = np.ones((height, width, channels), dtype=bool)
            for top, bottom, left, right in boxes.tolist():
                mask[top:bottom, left:right] = False
            return mask

        self._background = background

    def _read_DistanceMatrix(self, encoder, frame):
        self._state(encoder)

    def _read_Combination(self, encoder, frame):
        self._set_regions(self._state(encoder))

    def _read_BIE(self, encoder, frame):
        mode = encoder.__dict__.get("_fit_bie_mode")
        self.variant = {"learned_pearson_greedy": "correlated"}.get(mode, mode)
        self.footprint_quality = "value_dependent"
        self._set_regions(self._state(encoder))

    def _read_SuperTML(self, encoder, frame):
        variant = encoder.__dict__.get("_fit_variant")
        if variant is None:
            variant = "VF" if self.parameters.get("feature_importance") else "EF"
        self.variant = variant
        self.influence_reason = "possible_same_text_or_unplaced"
        state = self._state(encoder)
        if variant == "VF":
            self.footprint_quality = "lower_bound"
        else:
            self.footprint_quality = "value_dependent"
            self._set_regions(state)

    def _read_FeatureWrap(self, encoder, frame):
        self.footprint_quality = "value_dependent"
        self.influence_reason = "possible_same_interval"
        state = encoder.__dict__.get("_fw_fit_state")
        if state is None:
            self.unavailable.append("layout")
            self.background_reason = "layout_unavailable"
            return
        columns = state["columns"]
        for index, spec in enumerate(columns):
            if spec["kind"] == "numeric" and len(spec["edges"]) <= 2:
                self.losses[index] = "single_interval_at_fit"
        used = math.ceil(sum(spec["width"] for spec in columns) / 8)  # bytes, row by row

        def background(height, width, channels):
            mask = np.zeros(height * width, dtype=bool)
            mask[used:] = True
            return np.repeat(mask.reshape(height, width, 1), channels, axis=2)

        self._background = background


def _outside_anchors(anchors, radius, height, width):
    """Cells farther than ``radius`` (Euclidean) from every anchor, as (height, width, 1)."""
    rows, columns = np.ogrid[:height, :width]
    outside = np.ones((height, width), dtype=bool)
    for row, column in set(zip(anchors[0].tolist(), anchors[1].tolist())):
        outside &= (rows - row) ** 2 + (columns - column) ** 2 > radius ** 2
    return outside[:, :, None]
