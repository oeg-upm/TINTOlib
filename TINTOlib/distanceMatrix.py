# Standard library imports
import os
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image

# Typing imports
from typing import Any, Dict, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.abstractImageMethod import AbstractImageMethod
import TINTOlib.utils.constants as constants

###########################################################
################    Distance Matrix    ####################
###########################################################

_DEFAULT_TRANSFORMER = object()

class DistanceMatrix(AbstractImageMethod):
    """
    DistanceMatrix: Represents a distance matrix of all normalized variables within the range [0, 1].

    This method constructs a distance matrix for the given data and represents it as an image. 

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
        Output format: 'png' (default, legacy Pillow L uint8 via truncation), 'npy'
        (pre-quantization float64 HW raster), or 'both' (paired legacy PNG in ``png/``
        and float64 NPY in ``npy/`` from a single rasterization, with ``image_exports.csv``).
        Non-finite rasters (e.g., constant zero-range observations) raise ``ValueError``
        in ``'npy'`` and ``'both'`` modes without imputing values.
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
    """
    default_zoom = 1  # Rescale factor for saving the image              
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')

    def __init__(
        self,
        problem = None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose = None,
        zoom: int = default_zoom,
        *,
        format: str = default_format,
        target: Union[int, str] = -1,
    ):
        from TINTOlib.utils.image_io import _int

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            problem=problem, verbose=verbose, transformer=transformer, format=format, target=target
        )

        self.zoom = _int(zoom, "zoom", 1)
        self._coord_feature_names = None
        self._coord_state_available = False

    def _prepare_export_destination(self, folder):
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
        from TINTOlib.utils.image_io import _load_hyperparameters_dict

        raw_variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in raw_variables:
            loaded_format = raw_variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        variables = self._normalize_loaded_s_metadata(
            raw_variables, raw_variables=raw_variables
        )

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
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
            expected_layout="HW",
            expected_dtype=np.float64,
            name="DistanceMatrix",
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
                expected_layout="HW",
                expected_dtype=np.float64,
                name="DistanceMatrix",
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
                "DistanceMatrix spatial region metadata is unavailable or invalidated (e.g., legacy or "
                "incomplete loaded state); refit the encoder to query get_feature_regions()."
            )
        features = validate_feature_names(self._coord_feature_names, owner="DistanceMatrix")
        zoom = strict_int(self.zoom, "zoom", minimum=1)
        d = len(features)
        support_sem = "exact_deterministic_sample_normalized_pairwise"
        records = []
        for k, feat in enumerate(features):
            records.append(
                {
                    "feature_index": k,
                    "feature": feat,
                    "channel_index": 0,
                    "channel_name": "L",
                    "role": "pair_row_axis",
                    "correspondence_type": "axis_of_ordered_pairs",
                    "support_semantics": support_sem,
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
                    "channel_name": "L",
                    "role": "pair_col_axis",
                    "correspondence_type": "axis_of_ordered_pairs",
                    "support_semantics": support_sem,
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
        df = build_feature_regions_df(records)
        meta = build_region_spatial_metadata(
            encoder_name="DistanceMatrix",
            logical_shape=(d, d),
            exported_shape=(d * zoom, d * zoom),
            layout="HW",
            zoom=zoom,
            n_features=d,
            n_region_rows=len(records),
            channels=[
                {
                    "channel_index": 0,
                    "channel_name": "L",
                    "role_summary": "ordered_pair_row_and_col_axes",
                    "support_semantics": support_sem,
                }
            ],
            encoder_details={
                "antisymmetric_signed_diff": True,
                "pair_formula": "x_i - x_j",
                "sample_normalized": True,
                "compact_axis_representation": "2d_rows_not_d_squared",
            },
        )
        return df, meta

    def get_feature_regions(self) -> pd.DataFrame:
        """Return compact O(d) DataFrame of DistanceMatrix ordered-pair row and column axes."""
        df, _ = self._build_feature_regions_payload()
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing DistanceMatrix axis geometry."""
        _, meta = self._build_feature_regions_payload()
        return meta

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of DistanceMatrix fitted schema and nominal axes."""
        from TINTOlib.utils.coordinates import copy_label

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", False)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid DistanceMatrix._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        if not flag_val:
            return {
                "method": "DistanceMatrix",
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
            "method": "DistanceMatrix",
            "transformer_type": transformer_type,
            "feature_names": tuple(copy_label(v) for v in df["feature"].iloc[::2]),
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
        N,d=X.shape

        #Create matrix (only once, then reuse it)
        imgI = np.empty((d,d))

        #For each instance
        for ins,dataInstance in enumerate(X):
            for i in range(d):
                for j in range(d):
                    imgI[i][j] = dataInstance[i]-dataInstance[j]

            #Normalize matrix
            image_norm = (imgI - np.min(imgI)) / (np.max(imgI) - np.min(imgI))
            image = np.repeat(np.repeat(image_norm, self.zoom, axis=0), self.zoom, axis=1)

            target = None if Y is None else Y[ins]
            self._save_image(image,target,ins)