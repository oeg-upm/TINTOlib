# Standard library imports
import os
from pathlib import Path
import shutil

# Third-party library imports
import bitstring
import matplotlib
import matplotlib.image
import numpy as np
import pandas as pd

# Typing imports
from typing import Any, Dict, Iterator, List, Optional, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.abstractImageMethod import (
    AbstractImageMethod,
    _FittedStatePreMutationError,
)
import TINTOlib.utils.constants as constants

###########################################################
################    Binary Image Encoding    ##############
###########################################################

default_precision = 32
default_zoom = 1
default_format = constants.png_format

_DEFAULT_TRANSFORMER = object()

class BIE(AbstractImageMethod):
    """
    BIE: Generates 1-channel images by encoding the floating-point representation of numeric values.

    Each feature's value is converted to its binary representation, which is then used to create rows in the image. 
    This method preserves precise numeric information but may not effectively capture relationships between features.

    There is no ``image_size`` parameter: the data fix the image shape, which is
    (variables, precision), one row per variable and one column per bit.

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
    precision : int, optional
        Determines the precision of the binary encoding. 
        Default is 32. Valid values: [32, 64].
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Default is 1. Valid values: integer > 0.
    correlated : bool, optional
        If True (default), learn a Pearson/greedy correlated feature order for supervised
        BIE. If False, preserve the original BIE feature order. In unsupervised
        mode the original input feature order is always used.
    format : str, keyword-only, optional
        Output format: 'png' (default, legacy matplotlib grayscale PNG), 'npy'
        (uint8 HW array preserving binary levels {0, 255} and IEEE-754 bit
        encoding width ``precision``), or 'both' (paired legacy PNG in ``png/``
        and uint8 NPY in ``npy/`` with ``image_exports.csv`` manifest).
        Note that ``precision`` controls IEEE-754 bit encoding width (32 or 64
        columns before zoom), distinct from the uint8 storage dtype of NPY.
    png_channels : None or 1, keyword-only, optional
        Channels of the PNG files. ``None`` (default) writes the usual RGBA PNG. ``1``
        writes an 8-bit single-channel PNG (mode ``L``) whose pixels are the R channel
        of the usual one with the same settings. It also applies to the PNG of
        ``format='both'``; the NPY does not change. With ``format='npy'`` it raises
        ``ValueError``.
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
    """
    ###### Default values ###############
    default_precision = 32  # Precision for binary encoding
    default_zoom = 1  # Rescale factor for saving the image
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')

    def __init__(
        self,
        problem = None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose = None,
        precision: int = default_precision,
        zoom: int = default_zoom,
        correlated: bool = True,
        *,
        format: str = default_format,
        png_channels: Optional[int] = None,
        target: Union[int, str] = -1,
    ):
        from TINTOlib.utils.image_io import _check_png_channels

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            problem=problem, verbose=verbose, transformer=transformer, format=format, target=target
        )

        if not isinstance(precision, int):
            raise TypeError(f"precision must be of type int (got {type(precision)})")
        configurable_precisions = [32, 64]
        if precision not in configurable_precisions:
            raise ValueError(f"precision must have one of this values {configurable_precisions}. Instead, got {precision}")
        
        if not isinstance(zoom, int):
            raise TypeError(f"zoom must be of type int (got {type(zoom)})")
        if zoom <= 0:
            raise ValueError(f"zoom must be positive. Instead, got {zoom}")
        
        if not isinstance(correlated, bool):
            raise TypeError(f"correlated must be of type bool (got {type(correlated)})")

        self.correlated = correlated
        self.precision = precision

        self.zoom = zoom
        self.png_channels = _check_png_channels(png_channels, self.format)
        
        self.ones, self.zeros = 255, 0

        self.__columns_sorted = []
        self._coord_feature_names = None
        self._coord_order_indices = None
        self._coord_state_available = False
        self._fit_bie_mode = None

    _ALLOWED_FIT_BIE_MODES = (
        "learned_pearson_greedy",
        "original_order",
    )

    def _accepts_feature_order(self, expected, received) -> bool:
        # cBIE selects its columns by name, so their order is free. A transformer may work
        # by position, so this holds only without one.
        if not (self.correlated and len(self.__columns_sorted) > 0 and self.transformer is None):
            return False
        # A permutation: unique names, same count, same set.
        return len(set(expected)) == len(expected) == len(received) and set(expected) == set(received)

    def _prepare_export_destination(self, folder):
        from TINTOlib.utils.image_io import _check_png_channels

        self._validate_format(self.format)
        _check_png_channels(getattr(self, "png_channels", None), self.format)
        return super()._prepare_export_destination(folder)

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._coord_state_available = False
        self._fit_bie_mode = None

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.image_io import _check_png_channels, _load_hyperparameters_dict

        raw_variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in raw_variables:
            loaded_format = raw_variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format
        # A state without the field gets None, never the receiver's value.
        loaded_png_channels = _check_png_channels(raw_variables.get("png_channels"), loaded_format)

        variables = self._normalize_loaded_s_metadata(
            raw_variables, raw_variables=raw_variables
        )

        if "_fit_bie_mode" in raw_variables:
            raw_mode = raw_variables["_fit_bie_mode"]
            if raw_mode is not None and (
                type(raw_mode) is not str or raw_mode not in self._ALLOWED_FIT_BIE_MODES
            ):
                raise _FittedStatePreMutationError(
                    "Invalid saved BIE state: '_fit_bie_mode' must be one of "
                    f"{self._ALLOWED_FIT_BIE_MODES} or None (got {raw_mode!r})."
                )
            loaded_bie_mode = raw_mode
            if loaded_bie_mode == "learned_pearson_greedy":
                if "correlated" in raw_variables:
                    raw_corr = raw_variables["correlated"]
                    if not isinstance(raw_corr, (bool, np.bool_)) or not bool(raw_corr):
                        raise _FittedStatePreMutationError(
                            "Invalid saved BIE state: '_fit_bie_mode'='learned_pearson_greedy' "
                            f"conflicts with correlated={raw_corr!r}."
                        )
                if "_BIE__columns_sorted" not in raw_variables:
                    if variables["_fitted"]:
                        raise _FittedStatePreMutationError(
                            "Invalid saved BIE state: fitted '_fit_bie_mode'='learned_pearson_greedy' "
                            "is missing required '_BIE__columns_sorted'."
                        )
                else:
                    raw_cs = raw_variables["_BIE__columns_sorted"]
                    if not isinstance(raw_cs, list) or len(raw_cs) == 0:
                        raise _FittedStatePreMutationError(
                            "Invalid saved BIE state: '_fit_bie_mode'='learned_pearson_greedy' "
                            "requires a non-empty '_BIE__columns_sorted' list."
                        )
            elif loaded_bie_mode == "original_order":
                if "_BIE__columns_sorted" in raw_variables:
                    raw_cs = raw_variables["_BIE__columns_sorted"]
                    if isinstance(raw_cs, list) and len(raw_cs) > 0:
                        raise _FittedStatePreMutationError(
                            "Invalid saved BIE state: '_fit_bie_mode'='original_order' "
                            "conflicts with non-empty '_BIE__columns_sorted'."
                        )
            legacy_clear_inactive_sorted = False
        elif variables["_fitted"]:
            legacy_clear_inactive_sorted = False
            if "correlated" not in raw_variables:
                loaded_bie_mode = None
            else:
                raw_corr = raw_variables["correlated"]
                if not isinstance(raw_corr, (bool, np.bool_)):
                    loaded_bie_mode = None
                elif not bool(raw_corr):
                    loaded_bie_mode = "original_order"
                    legacy_clear_inactive_sorted = True
                elif "_BIE__columns_sorted" not in raw_variables:
                    loaded_bie_mode = None
                else:
                    raw_cs = raw_variables["_BIE__columns_sorted"]
                    if isinstance(raw_cs, list) and len(raw_cs) > 0:
                        loaded_bie_mode = "learned_pearson_greedy"
                    elif isinstance(raw_cs, list) and len(raw_cs) == 0:
                        loaded_bie_mode = "original_order"
                    else:
                        loaded_bie_mode = None
        else:
            loaded_bie_mode = None
            legacy_clear_inactive_sorted = False

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
        self.png_channels = loaded_png_channels
        if not variables["_fitted"]:
            if "_BIE__columns_sorted" not in raw_variables:
                self.__columns_sorted = []
            self._fit_transformer_type = None
            self._fit_bie_mode = None
            self._coord_feature_names = None
            self._coord_order_indices = None
            self._coord_state_available = False
        else:
            if "_BIE__columns_sorted" not in raw_variables or legacy_clear_inactive_sorted:
                self.__columns_sorted = []
            if "correlated" not in raw_variables and loaded_bie_mode == "learned_pearson_greedy":
                self.correlated = True
            self._fit_bie_mode = loaded_bie_mode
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
            loaded_order = (
                safe_copy_coord_payload(raw_variables["_coord_order_indices"])
                if "_coord_order_indices" in raw_variables
                else None
            )
            self._coord_feature_names = loaded_names
            self._coord_order_indices = loaded_order
            if persisted_flag is False or loaded_bie_mode is None:
                self._coord_state_available = False
            else:
                loaded_fitted = bool(variables["_fitted"])
                loaded_cfg_ok = all(
                    k in raw_variables for k in ("precision", "zoom", "correlated", "_BIE__columns_sorted")
                )
                self._coord_state_available = bool(
                    loaded_fitted
                    and loaded_cfg_ok
                    and loaded_names is not None
                    and loaded_order is not None
                )

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")

    def _supports_npy_export(self) -> bool:
        return True

    def _supports_dual_export(self) -> bool:
        return True

    def _strict_npy_destination_guard(self) -> bool:
        return True

    def _npy_legacy_destination_compat(self) -> bool:
        return True

    def __convert_samples_to_binary(self, data: np.ndarray) -> Iterator[List[List[int]]]:
        def process_sample(sample):
            return [[self.ones if b=='1' else self.zeros for b in bitstring.BitArray(float=feat, length=self.precision).bin] for feat in sample]
        return map(process_sample, data)

    def __save_images(self, matrices: Iterator[List[List[int]]], y, num_elems):
        for (i,matrix) in enumerate(matrices):
            # Scale the matrix
            matrix = np.repeat(np.repeat(matrix, self.zoom, axis=0), self.zoom, axis=1)
            target = None if y is None else y[i]
            self._save_image(matrix,target,i)

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """Learn Pearson/greedy order only when correlated=True and a target exists."""
        self.__columns_sorted = []
        self._coord_feature_names = None
        self._coord_order_indices = None
        self._coord_state_available = False
        self._fit_bie_mode = None
        if self.correlated and y is not None:
            # Match each transformed feature row to its target by position.
            df = pd.concat([x.reset_index(drop=True), y.reset_index(drop=True)], axis=1)
            corr = df.corr().abs().to_numpy()
            n_features = x.shape[1]
            # Pearson can be undefined for constant features or a constant target
            # even when the original input contains no NaNs. Never impute values.
            if not np.isfinite(corr).all():
                raise ValueError(
                    "cBIE requires finite, defined Pearson correlations during fit; "
                    "check constant training features or target and preprocess them "
                    "before fitting. No input values were replaced."
                )
            # Javier PR #30: original Pearson/greedy ordering for defined inputs.
            # After concat the target is the last column
            target_col = n_features
            # Start from the feature most correlated with the target
            order = [int(np.argmax(corr[:n_features, target_col]))]
            visited = np.zeros(n_features, dtype=bool)
            visited[order[0]] = True
            feat_corr = corr[:n_features, :n_features]
            for _ in range(n_features - 1):
                last = order[-1]
                cand = feat_corr[:, last].copy()
                cand[visited] = -1.0
                order.append(int(np.argmax(cand)))
                visited[order[-1]] = True
            self.__columns_sorted = [x.columns[i] for i in order]
            self._coord_order_indices = tuple(int(i) for i in order)
            self._fit_bie_mode = "learned_pearson_greedy"
        else:
            self._coord_order_indices = tuple(range(x.shape[1]))
            self._fit_bie_mode = "original_order"
        self._coord_feature_names = tuple(x.columns)
        self._coord_state_available = True
        return self

    def _build_feature_regions_payload(self, *, allow_ambiguous_duplicates: bool = False):
        from TINTOlib.utils.coordinates import (
            build_feature_regions_df,
            build_region_spatial_metadata,
            is_flag_strict_true,
            strict_int,
            validate_feature_names,
            validate_permutation,
        )

        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)
        if (
            not is_flag_strict_true(self, "_coord_state_available")
            or self._coord_feature_names is None
            or self._coord_order_indices is None
        ):
            raise RuntimeError(
                "BIE spatial region metadata is unavailable or invalidated (e.g., legacy or "
                "incomplete loaded state); refit the encoder to query get_feature_regions()."
            )
        features = validate_feature_names(self._coord_feature_names, owner="BIE")
        d = len(features)
        prec = strict_int(self.precision, "precision")
        if prec not in (32, 64):
            raise ValueError(f"BIE precision must be 32 or 64 (got {prec})")
        zoom = strict_int(self.zoom, "zoom", minimum=1)
        order = validate_permutation(self._coord_order_indices, d, name="BIE._coord_order_indices")

        cols_sorted = getattr(self, "_BIE__columns_sorted", [])
        use_learned = bool(self.correlated and len(cols_sorted) > 0)
        if use_learned:
            if len(cols_sorted) != d:
                raise RuntimeError(
                    f"BIE __columns_sorted length ({len(cols_sorted)}) disagrees with feature count ({d})."
                )
            expected_sorted = [features[int(idx)] for idx in order.tolist()]
            if list(cols_sorted) != expected_sorted:
                raise RuntimeError(
                    "BIE _coord_order_indices is inconsistent with __columns_sorted."
                )
            if len(set(features)) != d:
                if allow_ambiguous_duplicates:
                    return (
                        None,
                        None,
                        features,
                        "learned_pearson_greedy",
                        None,
                        "ambiguous_duplicate_feature_names",
                    )
                raise RuntimeError(
                    "Supervised cBIE cannot guarantee a 1-to-1 row mapping when training column names "
                    "are duplicated because transform reindexes columns by name (x[__columns_sorted]). "
                    "Use unique column names or correlated=False / unsupervised mode."
                )
            order_source = "learned_pearson_greedy"
            row_feature_indices = order.tolist()
        else:
            order_source = "original_order"
            row_feature_indices = list(range(d))

        role = f"bit_row_ieee754_f{prec}"
        support_sem = "exact_deterministic_ieee754_msb_bits"
        records = []
        for row_idx, feat_idx in enumerate(row_feature_indices):
            records.append(
                {
                    "feature_index": int(feat_idx),
                    "feature": features[int(feat_idx)],
                    "channel_index": 0,
                    "channel_name": "L",
                    "role": role,
                    "correspondence_type": "one_to_row_exact",
                    "support_semantics": support_sem,
                    "exclusive_ownership": True,
                    "logical_row_start": row_idx,
                    "logical_row_end": row_idx + 1,
                    "logical_col_start": 0,
                    "logical_col_end": prec,
                    "row_start": row_idx * zoom,
                    "row_end": (row_idx + 1) * zoom,
                    "col_start": 0,
                    "col_end": prec * zoom,
                }
            )
        df = build_feature_regions_df(records)
        meta = build_region_spatial_metadata(
            encoder_name="BIE",
            logical_shape=(d, prec),
            exported_shape=(d * zoom, prec * zoom),
            layout="HW",
            zoom=zoom,
            n_features=d,
            n_region_rows=len(records),
            channels=[
                {
                    "channel_index": 0,
                    "channel_name": "L",
                    "role_summary": role,
                    "support_semantics": support_sem,
                }
            ],
            encoder_details={
                "precision": prec,
                "bit_order": "ieee754_msb_first",
                "correlated": bool(self.correlated),
                "order_source": order_source,
            },
        )
        if allow_ambiguous_duplicates:
            return df, meta, features, order_source, row_feature_indices, None
        return df, meta

    def get_feature_regions(self) -> pd.DataFrame:
        """Return defensive DataFrame mapping each BIE/cBIE IEEE-754 bit row to its original feature."""
        df, _ = self._build_feature_regions_payload()
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing BIE/cBIE bit-row geometry and ordering source."""
        _, meta = self._build_feature_regions_payload()
        return meta

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of BIE/cBIE fitted bit-row layout and ordering."""
        from TINTOlib.utils.coordinates import copy_label

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", False)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid BIE._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        corr_flag = getattr(self, "correlated", None)
        if not isinstance(corr_flag, (bool, np.bool_)):
            raise RuntimeError(
                f"Invalid BIE.correlated flag (expected bool, got {type(corr_flag).__name__})."
            )
        bie_mode = self.__dict__.get("_fit_bie_mode", None)
        if bie_mode is not None and (
            type(bie_mode) is not str or bie_mode not in self._ALLOWED_FIT_BIE_MODES
        ):
            raise RuntimeError(f"Invalid BIE._fit_bie_mode: {bie_mode!r}.")

        if bie_mode is None:
            return {
                "method": "BIE",
                "transformer_type": transformer_type,
                "feature_names": None,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "coord_state_unavailable",
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
                "order_source": None,
                "feature_order_indices": None,
                "ordered_feature_names": None,
            }

        cols_sorted = getattr(self, "_BIE__columns_sorted", [])
        if not isinstance(cols_sorted, list):
            raise RuntimeError(
                f"Invalid BIE.__columns_sorted (expected list, got {type(cols_sorted).__name__})."
            )
        if bie_mode == "learned_pearson_greedy":
            if not bool(corr_flag) or len(cols_sorted) == 0:
                raise RuntimeError(
                    "BIE configuration mismatch: fitted with learned Pearson/greedy order, "
                    "but current correlated flag or __columns_sorted contradicts learned state; "
                    "refit the encoder."
                )
        elif bie_mode == "original_order":
            if bool(corr_flag) and len(cols_sorted) > 0:
                raise RuntimeError(
                    "BIE configuration mismatch: fitted with original feature order, "
                    "but current correlated=True with non-empty __columns_sorted contradicts "
                    "fit state; refit the encoder."
                )

        if not flag_val:
            if bie_mode == "learned_pearson_greedy":
                order_source = "learned_pearson_greedy"
                try:
                    unique_sorted = len(set(cols_sorted)) == len(cols_sorted)
                except TypeError:
                    unique_sorted = False
                ordered_names = (
                    tuple(copy_label(v) for v in cols_sorted) if unique_sorted else None
                )
            else:
                order_source = "original_order"
                ordered_names = None
            return {
                "method": "BIE",
                "transformer_type": transformer_type,
                "feature_names": None,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "coord_state_unavailable",
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
                "order_source": order_source,
                "feature_order_indices": None,
                "ordered_feature_names": ordered_names,
            }

        df, meta, features, order_source, row_indices, unavail_reason = (
            self._build_feature_regions_payload(allow_ambiguous_duplicates=True)
        )
        orig_names = tuple(copy_label(v) for v in features)
        if unavail_reason is not None:
            return {
                "method": "BIE",
                "transformer_type": transformer_type,
                "feature_names": orig_names,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": unavail_reason,
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
                "order_source": order_source,
                "feature_order_indices": None,
                "ordered_feature_names": None,
            }

        return {
            "method": "BIE",
            "transformer_type": transformer_type,
            "feature_names": orig_names,
            "feature_regions": df,
            "spatial_metadata": meta,
            "grid_shape": tuple(int(v) for v in meta["logical_shape"]),
            "layout_status": "available",
            "layout_unavailable_reason": None,
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "order_source": order_source,
            "feature_order_indices": tuple(int(i) for i in row_indices),
            "ordered_feature_names": tuple(copy_label(features[int(i)]) for i in row_indices),
        }

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        if self.correlated and len(self.__columns_sorted) > 0:
            x = x[self.__columns_sorted]
        x = x.values
        y = y.values if y is not None else None

        matrices = self.__convert_samples_to_binary(x)
        self.__save_images(matrices, y, num_elems=x.shape[0])

    def _img_to_files(self, image_matrix, png_file, npy_file):
        from TINTOlib.utils.image_io import _write_bie_pair

        _write_bie_pair(
            image_matrix, png_file, npy_file, zoom=self.zoom,
            png_channels=getattr(self, "png_channels", None),
        )

    def _img_to_file(self, image_matrix, file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_bie_npy

            _write_bie_npy(image_matrix, file, overwrite=True)
            return
        from TINTOlib.utils.image_io import _png_saver

        _png_saver(
            lambda p: matplotlib.image.imsave(
                p, image_matrix, cmap='gray', format='png', dpi=self.zoom, vmin=0, vmax=1
            ),
            getattr(self, "png_channels", None),
        )(file)
