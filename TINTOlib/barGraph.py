# Standard library imports
import os
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MinMaxScaler

# Typing imports
from typing import Any, Dict, Optional, Union

# Local application/library imports
from TINTOlib.abstractImageMethod import AbstractImageMethod
import TINTOlib.utils.constants as constants

###########################################################
################    BarGraph    ###########################
###########################################################

_DEFAULT_TRANSFORMER = object()

class BarGraph(AbstractImageMethod):
    """
    BarGraph: Represents normalized variable values within [0, 1] in a bar graph format.

    This method visualizes data as a bar graph, where each variable is represented as a bar with a configurable 
    width and gap between bars.

    There is no ``image_size`` parameter: the number of variables, ``pixel_width`` and
    ``gap`` fix the image shape.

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
    pixel_width : int, optional
        The width of each bar in pixels. 
        Default is 1. Valid values: integer > 0.
    gap : int, optional
        The gap between bars in pixels. 
        Default is 0. Valid values: integer >= 0.
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Default is 1. Valid values: integer > 0.
    format : str, keyword-only, optional
        Output format: 'png' (default, legacy Pillow L uint8), 'npy' (uint8 HW {0, 255}
        raster extracted directly from the resized in-memory PIL image), or 'both'
        (paired legacy PNG in ``png/`` and uint8 NPY in ``npy/`` from a single
        rasterization and resize, with ``image_exports.csv`` manifest).
    clip_bars : bool, keyword-only, optional
        If True, validate finiteness of post-preprocessing bar fractions and
        clip a non-mutating copy to ``[0, 1]`` (preserving input numeric dtype)
        before computing ``floor(s * max_bar_height)``; no bars are lit when
        ``max_bar_height <= 0``. Default is False (exact legacy behavior).
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
    """
    ###### Default values ###############
    default_pixel_width = 1  # Width of the bars in pixels
    default_gap = 0  # Gap between the bars
    default_zoom = 1  # Rescale factor for saving the image
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')

    def __init__(
        self,
        problem = None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose = None,

        pixel_width: int = default_pixel_width,
        gap: int = default_gap,
        zoom: int = default_zoom,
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

        self.pixel_width = _int(pixel_width, "pixel_width", 1)
        self.gap = _int(gap, "gap", 0)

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

        _int(self.pixel_width, "pixel_width", 1)
        _int(self.gap, "gap", 0)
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
            loaded_geom_ok = all(k in raw_variables for k in ("pixel_width", "gap", "zoom"))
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

    def _build_pil_image(self, image_matrix):
        img = Image.fromarray(np.uint8(np.squeeze(image_matrix) * 255))
        return img.resize(
            size=(img.size[0] * self.zoom, img.size[1] * self.zoom),
            resample=Image.Resampling.NEAREST,
        )

    def _extract_binary_uint8(self, image_matrix):
        raw = np.asarray(image_matrix)
        if not np.isfinite(raw).all():
            raise ValueError("Non-finite values (NaN or Inf) detected in BarGraph raster")
        img = self._build_pil_image(image_matrix)
        npy_arr = np.asarray(img, dtype=np.uint8)
        if not np.all((npy_arr == 0) | (npy_arr == 255)):
            raise ValueError("BarGraph binary raster must contain only levels 0 and 255")
        return img, npy_arr

    def _img_to_files(self, image_matrix, png_file, npy_file):
        from TINTOlib.utils.image_io import _write_encoder_pair

        img, npy_arr = self._extract_binary_uint8(image_matrix)
        _write_encoder_pair(
            npy_arr,
            lambda p: img.save(p, format="PNG"),
            png_file,
            npy_file,
            expected_layout="HW",
            expected_dtype=np.uint8,
            value_bounds=(0, 255),
            name="BarGraph",
        )

    def _img_to_file(self, image_matrix, file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_encoder_npy

            _, npy_arr = self._extract_binary_uint8(image_matrix)
            _write_encoder_npy(
                npy_arr,
                file,
                expected_layout="HW",
                expected_dtype=np.uint8,
                value_bounds=(0, 255),
                name="BarGraph",
                overwrite=True,
            )
            return
        img = self._build_pil_image(image_matrix)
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
                "BarGraph spatial region metadata is unavailable or invalidated (e.g., legacy or "
                "incomplete loaded state); refit the encoder to query get_feature_regions()."
            )
        features = validate_feature_names(self._coord_feature_names, owner="BarGraph")
        pw = strict_int(self.pixel_width, "pixel_width", minimum=1)
        gap = strict_int(self.gap, "gap", minimum=0)
        zoom = strict_int(self.zoom, "zoom", minimum=1)
        d = len(features)
        image_size = pw * d + (d + 1) * gap
        if image_size < 1:
            raise ValueError(f"BarGraph logical image_size must be >= 1 (got {image_size})")
        top_pad = pw
        bottom_pad = pw
        max_bar_height_raw = image_size - (bottom_pad + top_pad)
        max_bar_height_eff = max(0, max_bar_height_raw)
        step = gap + pw
        clipped = bool(self.clip_bars)
        support_sem = (
            "nominal_upper_bound_clipped_sample_dependent"
            if clipped
            else "nominal_unclipped_legacy_may_overflow_or_wrap"
        )

        records = []
        r0 = top_pad
        r1 = top_pad + max_bar_height_eff
        for j, feat in enumerate(features):
            c0 = gap + step * j
            c1 = c0 + pw
            records.append(
                {
                    "feature_index": j,
                    "feature": feat,
                    "channel_index": 0,
                    "channel_name": "L",
                    "role": "bar_column_nominal",
                    "correspondence_type": "one_to_region_nominal",
                    "support_semantics": support_sem,
                    "exclusive_ownership": True,
                    "logical_row_start": r0,
                    "logical_row_end": r1,
                    "logical_col_start": c0,
                    "logical_col_end": c1,
                    "row_start": r0 * zoom,
                    "row_end": r1 * zoom,
                    "col_start": c0 * zoom,
                    "col_end": c1 * zoom,
                }
            )
        df = build_feature_regions_df(records)
        meta = build_region_spatial_metadata(
            encoder_name="BarGraph",
            logical_shape=(image_size, image_size),
            exported_shape=(image_size * zoom, image_size * zoom),
            layout="HW",
            zoom=zoom,
            n_features=d,
            n_region_rows=len(records),
            channels=[
                {
                    "channel_index": 0,
                    "channel_name": "L",
                    "role_summary": "bar_column_nominal",
                    "support_semantics": support_sem,
                }
            ],
            encoder_details={
                "pixel_width": pw,
                "gap": gap,
                "top_padding": top_pad,
                "bottom_padding": bottom_pad,
                "bar_growth_direction": "top_to_bottom_from_top_padding",
                "max_bar_height_raw": max_bar_height_raw,
                "max_bar_height_effective": max_bar_height_eff,
                "clip_bars": clipped,
                "nominal_bounds_guaranteed": clipped,
            },
        )
        return df, meta

    def get_feature_regions(self) -> pd.DataFrame:
        """Return defensive DataFrame of nominal BarGraph column regions per original feature."""
        df, _ = self._build_feature_regions_payload()
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing BarGraph nominal geometry and bar clipping semantics."""
        _, meta = self._build_feature_regions_payload()
        return meta

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of BarGraph fitted schema and nominal regions."""
        from TINTOlib.utils.coordinates import copy_label

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", False)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid BarGraph._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        if not flag_val:
            return {
                "method": "BarGraph",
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
            "method": "BarGraph",
            "transformer_type": transformer_type,
            "feature_names": tuple(copy_label(v) for v in df["feature"]),
            "feature_regions": df,
            "spatial_metadata": meta,
            "grid_shape": tuple(int(v) for v in meta["logical_shape"]),
            "layout_status": "available",
            "layout_unavailable_reason": None,
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
        }
    
    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        x = x.values
        Y = y.values if y is not None else None

        # Image variables
        n_columns = x.shape[1]
        
        # There is a gap before the first column and after all the columns (n_columns columns & n_colums+1 gaps)
        image_size = self.pixel_width*n_columns + (n_columns+1)*self.gap
        # Add a padding on top and bottom
        top_padding, bottom_padding = self.pixel_width, self.pixel_width
        max_bar_height = image_size - (bottom_padding + top_padding)
        # Step of column (width + gap)
        step_column = self.gap + self.pixel_width

        if self.clip_bars:
            from TINTOlib.utils.image_io import _compute_clipped_bar_heights

        for i,sample in enumerate(x):
            # Create the image (the image is squared)
            image = np.zeros([image_size, image_size, 1])
            if self.clip_bars:
                bar_heights = _compute_clipped_bar_heights(sample, max_bar_height)
                if max_bar_height > 0:
                    for i_bar, val_bar in enumerate(bar_heights):
                        image[
                            top_padding : (top_padding + val_bar),
                            (self.gap + (step_column * i_bar)) : (self.gap + (step_column * i_bar)) + self.pixel_width
                        ] = 1
            else:
                # Multiply the values in the sample time the height of the bar
                bar_heights = np.floor(sample * max_bar_height).astype(np.int64)
                for i_bar,val_bar in enumerate(bar_heights):
                    image[
                        top_padding : (top_padding + val_bar),                                         # The height of the column
                        (self.gap+(step_column*i_bar)) : (self.gap+(step_column*i_bar)) + self.pixel_width # The width of the column
                    ] = 1
                
            target = None if Y is None else Y[i]
            self._save_image(image,target,i)
