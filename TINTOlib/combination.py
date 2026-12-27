# Standard library imports
import os
from pathlib import Path
import shutil

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image

# Typing imports
from typing import Any, Dict, Iterator, List, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.abstractImageMethod import AbstractImageMethod
import TINTOlib.utils.constants as constants

###########################################################
################    Combination    ########################
###########################################################

_DEFAULT_TRANSFORMER = object()

class Combination(AbstractImageMethod):
    """
    Combination: Combines the Distance Matrix and BarGraph representations.

    This method generates a hybrid visualization by combining the outputs of the 
    Distance Matrix and BarGraph methods into a single image representation.

    There is no ``image_size`` parameter: the number of variables fixes the image shape.

    Parameters:
    ----------
    problem : str, optional
        The type of problem, defining how the images are grouped. 
        Default is 'classification'. Valid values: ['classification', 'unsupervised', 'regression'].
  transformer : CustomTransformer, optional
        Preprocessing transformations like scaling, normalization,etc.
        Default is MinMaxScaler.
        Valid: Scikit Learn transformers or custom implementation using inheritance over CustomTransformer class.
    verbose : bool, optional
        Show execution details in the terminal. 
        Default is False. Valid values: [True, False].
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Default is 1. Valid values: integer > 0.
    format : str, keyword-only, optional
        Output format: 'png' (default, legacy Pillow RGB uint8 via truncation), 'npy'
        (pre-quantization float64 HWC 3-channel raster), or 'both' (paired legacy PNG in
        ``png/`` and float64 HWC NPY in ``npy/`` from a single rasterization, with
        ``image_exports.csv``). Non-finite rasters (e.g., constant zero-range observations)
        raise ``ValueError`` in ``'npy'`` and ``'both'`` modes without imputing values.
    clip_bars : bool, keyword-only, optional
        If True, validate finiteness of post-preprocessing sample fractions before
        Level-1/Level-3 calculations and clip a non-mutating copy to ``[0, 1]``
        (preserving input numeric dtype) for Level-2 (G channel) bars only; no
        bars are lit when ``max_bar_height <= 0``. Level-1 (R) and Level-3 (B)
        continue to use the unmodified sample vector. Default is False (exact
        legacy behavior).
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
    """
    ###### Default values ###############
    default_zoom = 1  # Rescale factor for saving the image
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')

    def __init__(
        self,
        problem = None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose = None,
        zoom=default_zoom,
        *,
        format: str = default_format,
        clip_bars: bool = False,
        target: Union[int, str] = -1,
    ):
        from TINTOlib.utils.image_io import _int, _strict_bool

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            problem=problem, verbose=verbose, transformer=transformer, format=format, target=target
        )
        _strict_bool(clip_bars, "clip_bars")

        self.zoom = _int(zoom, "zoom", 1)
        self.clip_bars = clip_bars
        self._coord_feature_names = None
        self._coord_state_available = False

    def _prepare_export_destination(self, folder):
        from TINTOlib.utils.image_io import _strict_bool

        self._validate_format(self.format)
        _strict_bool(self.clip_bars, "clip_bars")
        self._validate_int_params()
        return super()._prepare_export_destination(folder)

    def _validate_int_params(self) -> None:
        """Check the integer parameters again, in case they changed after construction."""
        from TINTOlib.utils.image_io import _int

        _int(self.zoom, "zoom", 1)

    def fit_transform(self, data, folder, *, report=True):
        # Reject before the base class invalidates the fitted state.
        self._validate_int_params()
        return super().fit_transform(data, folder, report=report)

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._coord_state_available = False

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.image_io import _load_hyperparameters_dict, _strict_bool

        raw_variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in raw_variables:
            loaded_format = raw_variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        loaded_clip_bars = raw_variables["clip_bars"] if "clip_bars" in raw_variables else False
        _strict_bool(loaded_clip_bars, "clip_bars")

        variables = self._normalize_loaded_s_metadata(
            raw_variables, raw_variables=raw_variables
        )

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
        self.clip_bars = loaded_clip_bars
        from TINTOlib.utils.coordinates import (
            check_persisted_coord_flag,
            safe_copy_coord_payload,
        )

        persisted_flag = check_persisted_coord_flag(raw_variables, "_coord_state_available")
        loaded_names = (
            safe_copy_coord_payload(raw_variables["_coord_feature_names"])
            if "_coord_feature_names" in raw_variables
            else None
        )
        self._coord_feature_names = loaded_names
        if persisted_flag is False:
            self._coord_state_available = False
        else:
            loaded_fitted = bool(variables["_fitted"])
            loaded_geom_ok = "zoom" in raw_variables
            self._coord_state_available = bool(
                loaded_fitted and loaded_geom_ok and loaded_names is not None
            )

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")

    def _supports_npy_export(self) -> bool:
        return True

    def _supports_dual_export(self) -> bool:
        return True

    def _strict_npy_destination_guard(self) -> bool:
        return True

    def _img_to_files(self, image_matrix, png_file, npy_file):
        from TINTOlib.utils.image_io import _write_encoder_pair

        def _write_pil_png(p):
            img = Image.fromarray(np.uint8(np.squeeze(image_matrix) * 255))
            img.save(p, format="PNG")

        _write_encoder_pair(
            image_matrix,
            _write_pil_png,
            png_file,
            npy_file,
            expected_layout="HWC3",
            expected_dtype=np.float64,
            name="Combination",
        )

    def _img_to_file(self, image_matrix, file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_encoder_npy

            _write_encoder_npy(
                image_matrix,
                file,
                expected_layout="HWC3",
                expected_dtype=np.float64,
                name="Combination",
                overwrite=True,
            )
            return
        img = Image.fromarray(np.uint8(np.squeeze(image_matrix) * 255))
        img.save(file)

    
    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """
        Fit method for stateless transformers. Records compact feature schema metadata and returns self.
        """
        self._coord_feature_names = tuple(x.columns)
        self._coord_state_available = True
        return self

    def _build_feature_regions_payload(self):
        from TINTOlib.utils.coordinates import (
            build_feature_regions_df,
            build_region_spatial_metadata,
            is_flag_strict_true,
            strict_int,
            validate_feature_names,
        )

        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)
        if not is_flag_strict_true(self, "_coord_state_available") or self._coord_feature_names is None:
            raise RuntimeError(
                "Combination spatial region metadata is unavailable or invalidated (e.g., legacy or "
                "incomplete loaded state); refit the encoder to query get_feature_regions()."
            )
        features = validate_feature_names(self._coord_feature_names, owner="Combination")
        zoom = strict_int(self.zoom, "zoom", minimum=1)
        d = len(features)
        clipped = bool(self.clip_bars)
        g_max_raw = d - 2
        g_max_eff = max(0, g_max_raw)
        g_r0 = 1
        g_r1 = 1 + g_max_eff
        r_sem = "exact_deterministic_sample_normalized_pairwise"
        g_sem = (
            "nominal_upper_bound_clipped_sample_dependent"
            if clipped
            else "nominal_unclipped_legacy_may_overflow_or_wrap"
        )
        b_sem = "exact_deterministic_sample_normalized_row"

        records = []
        for k, feat in enumerate(features):
            records.append(
                {
                    "feature_index": k,
                    "feature": feat,
                    "channel_index": 0,
                    "channel_name": "R",
                    "role": "pair_row_axis",
                    "correspondence_type": "axis_of_ordered_pairs",
                    "support_semantics": r_sem,
                    "exclusive_ownership": False,
                    "logical_row_start": k,
                    "logical_row_end": k + 1,
                    "logical_col_start": 0,
                    "logical_col_end": d,
                    "row_start": k * zoom,
                    "row_end": (k + 1) * zoom,
                    "col_start": 0,
                    "col_end": d * zoom,
                }
            )
            records.append(
                {
                    "feature_index": k,
                    "feature": feat,
                    "channel_index": 0,
                    "channel_name": "R",
                    "role": "pair_col_axis",
                    "correspondence_type": "axis_of_ordered_pairs",
                    "support_semantics": r_sem,
                    "exclusive_ownership": False,
                    "logical_row_start": 0,
                    "logical_row_end": d,
                    "logical_col_start": k,
                    "logical_col_end": k + 1,
                    "row_start": 0,
                    "row_end": d * zoom,
                    "col_start": k * zoom,
                    "col_end": (k + 1) * zoom,
                }
            )
            records.append(
                {
                    "feature_index": k,
                    "feature": feat,
                    "channel_index": 1,
                    "channel_name": "G",
                    "role": "bar_column_nominal",
                    "correspondence_type": "one_to_region_nominal",
                    "support_semantics": g_sem,
                    "exclusive_ownership": True,
                    "logical_row_start": g_r0,
                    "logical_row_end": g_r1,
                    "logical_col_start": k,
                    "logical_col_end": k + 1,
                    "row_start": g_r0 * zoom,
                    "row_end": g_r1 * zoom,
                    "col_start": k * zoom,
                    "col_end": (k + 1) * zoom,
                }
            )
            records.append(
                {
                    "feature_index": k,
                    "feature": feat,
                    "channel_index": 2,
                    "channel_name": "B",
                    "role": "repeated_row",
                    "correspondence_type": "one_to_row_exact",
                    "support_semantics": b_sem,
                    "exclusive_ownership": True,
                    "logical_row_start": k,
                    "logical_row_end": k + 1,
                    "logical_col_start": 0,
                    "logical_col_end": d,
                    "row_start": k * zoom,
                    "row_end": (k + 1) * zoom,
                    "col_start": 0,
                    "col_end": d * zoom,
                }
            )

        df = build_feature_regions_df(records)
        meta = build_region_spatial_metadata(
            encoder_name="Combination",
            logical_shape=(d, d, 3),
            exported_shape=(d * zoom, d * zoom, 3),
            layout="HWC",
            zoom=zoom,
            n_features=d,
            n_region_rows=len(records),
            channels=[
                {
                    "channel_index": 0,
                    "channel_name": "R",
                    "role_summary": "ordered_pair_row_and_col_axes",
                    "support_semantics": r_sem,
                },
                {
                    "channel_index": 1,
                    "channel_name": "G",
                    "role_summary": "bar_column_nominal",
                    "support_semantics": g_sem,
                },
                {
                    "channel_index": 2,
                    "channel_name": "B",
                    "role_summary": "repeated_row",
                    "support_semantics": b_sem,
                },
            ],
            encoder_details={
                "clip_bars_channel": "G",
                "g_pixel_width": 1,
                "g_gap": 0,
                "g_top_padding": 1,
                "g_bottom_padding": 1,
                "g_max_bar_height_raw": g_max_raw,
                "g_max_bar_height_effective": g_max_eff,
                "clip_bars": clipped,
                "g_nominal_bounds_guaranteed": clipped,
                "r_and_b_sample_normalized": True,
            },
        )
        return df, meta

    def get_feature_regions(self) -> pd.DataFrame:
        """Return compact O(d) DataFrame (4*d rows) of Combination R/G/B feature regions and axes."""
        df, _ = self._build_feature_regions_payload()
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing Combination 3-channel geometry and semantics."""
        _, meta = self._build_feature_regions_payload()
        return meta

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of Combination fitted schema and 3-channel regions."""
        from TINTOlib.utils.coordinates import copy_label

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", False)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid Combination._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        if not flag_val:
            return {
                "method": "Combination",
                "transformer_type": transformer_type,
                "feature_names": None,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "coord_state_unavailable",
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
            }
        df, meta = self._build_feature_regions_payload()
        return {
            "method": "Combination",
            "transformer_type": transformer_type,
            "feature_names": tuple(copy_label(v) for v in df["feature"].iloc[::4]),
            "feature_regions": df,
            "spatial_metadata": meta,
            "grid_shape": tuple(int(v) for v in meta["logical_shape"]),
            "layout_status": "available",
            "layout_unavailable_reason": None,
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
        }
    
    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        imagesRoutesArr = []

        n_columns = X.shape[1]
        # Matrix for level 1 calculations
        imgI = np.empty((n_columns, n_columns))

        pixel_width, gap = 1, 0
        assert (pixel_width*n_columns + (n_columns+1)*gap) == n_columns
        top_padding, bottom_padding = pixel_width, pixel_width
        max_bar_height = n_columns - (bottom_padding + top_padding)
        step_column = gap + pixel_width

        # Matrix for level 2 calculations
        imgage = np.zeros([n_columns, n_columns, 1])

        # Matrix for level 3 calculations
        lvl3img = np.empty((n_columns, n_columns))

        if self.clip_bars:
            from TINTOlib.utils.image_io import _compute_clipped_bar_heights

        # for each instance
        for ins,dataInstance in enumerate(X):
            if self.clip_bars:
                clipped_bar_heights = _compute_clipped_bar_heights(
                    dataInstance, max_bar_height
                )

            """LEVEL - 1 (MATRIX)"""
            for i in range(n_columns):
                for j in range(n_columns):
                    imgI[i][j] = dataInstance[i] - dataInstance[j]
            # Normalize matrix
            image_norm = (imgI - np.min(imgI)) / (np.max(imgI) - np.min(imgI))
            # Apply zoom
            imgI1 = np.repeat(np.repeat(image_norm, self.zoom, axis=0), self.zoom, axis=1)

            """LEVEL - 2 (BARS)"""
            # TODO: reorder the columns
            imgage = np.zeros([n_columns, n_columns, 1])
            if self.clip_bars:
                if max_bar_height > 0:
                    for i_bar, val_bar in enumerate(clipped_bar_heights):
                        imgage[
                            top_padding : (top_padding + val_bar),
                            (gap + (step_column * i_bar)) : (gap + (step_column * i_bar)) + pixel_width
                        ] = 1
            else:
                bar_heights = np.floor(X[ins] * max_bar_height).astype(np.int64)
                for i_bar,val_bar in enumerate(bar_heights):
                    imgage[
                        top_padding : (top_padding + val_bar),                              # The height of the column
                        (gap+(step_column*i_bar)) : (gap+(step_column*i_bar)) + pixel_width # The width of the column
                    ] = 1
            # Apply zoom
            imgI2 = np.repeat(np.repeat(imgage, self.zoom, axis=0), self.zoom, axis=1)

            """LEVEL - 3"""
            # Fill the matrix
            lvl3img[:, :] = dataInstance[:, np.newaxis]
            # Normalize the matrix
            lvl3 = (lvl3img - np.min(lvl3img)) / (np.max(lvl3img) - np.min(lvl3img))
            # Apply zoom
            imgI3 = np.repeat(np.repeat(lvl3, self.zoom, axis=0), self.zoom, axis=1)

            # Combine ALL img
            imgFinal = np.dstack((imgI1,imgI2,imgI3))

            target = None if Y is None else Y[ins]
            self._save_image(imgFinal,target,ins)
