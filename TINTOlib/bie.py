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
from typing import Iterator, List, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.abstractImageMethod import AbstractImageMethod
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
        format: str = default_format
    ):
        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(problem=problem, verbose=verbose, transformer=transformer, format=format)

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
        
        self.ones, self.zeros = 255, 0

        self.__columns_sorted = []
        self._coord_feature_names = None
        self._coord_order_indices = None
        self._coord_state_available = False

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.image_io import _load_hyperparameters_dict

        variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in variables:
            loaded_format = variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
        from TINTOlib.utils.coordinates import (
            check_persisted_coord_flag,
            safe_copy_coord_payload,
        )

        persisted_flag = check_persisted_coord_flag(variables, "_coord_state_available")
        loaded_names = (
            safe_copy_coord_payload(variables["_coord_feature_names"])
            if "_coord_feature_names" in variables
            else None
        )
        loaded_order = (
            safe_copy_coord_payload(variables["_coord_order_indices"])
            if "_coord_order_indices" in variables
            else None
        )
        self._coord_feature_names = loaded_names
        self._coord_order_indices = loaded_order
        if persisted_flag is False:
            self._coord_state_available = False
        else:
            raw_fitted = variables.get("_fitted", False)
            loaded_fitted = isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)
            loaded_cfg_ok = all(
                k in variables for k in ("precision", "zoom", "correlated", "_BIE__columns_sorted")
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
        else:
            self._coord_order_indices = tuple(range(x.shape[1]))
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
            if len(set(features)) != d:
                raise RuntimeError(
                    "Supervised cBIE cannot guarantee a 1-to-1 row mapping when training column names "
                    "are duplicated because transform reindexes columns by name (x[__columns_sorted]). "
                    "Use unique column names or correlated=False / unsupervised mode."
                )
            if len(cols_sorted) != d:
                raise RuntimeError(
                    f"BIE __columns_sorted length ({len(cols_sorted)}) disagrees with feature count ({d})."
                )
            expected_sorted = [features[int(idx)] for idx in order.tolist()]
            if list(cols_sorted) != expected_sorted:
                raise RuntimeError(
                    "BIE _coord_order_indices is inconsistent with __columns_sorted."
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

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        if self.correlated and len(self.__columns_sorted) > 0:
            x = x[self.__columns_sorted]
        x = x.values
        y = y.values if y is not None else None

        matrices = self.__convert_samples_to_binary(x)
        self.__save_images(matrices, y, num_elems=x.shape[0])

    def _img_to_files(self, image_matrix, png_file, npy_file):
        from TINTOlib.utils.image_io import _write_bie_pair

        _write_bie_pair(image_matrix, png_file, npy_file, zoom=self.zoom)

    def _img_to_file(self, image_matrix, file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_bie_npy

            _write_bie_npy(image_matrix, file, overwrite=True)
            return
        matplotlib.image.imsave(file, image_matrix, cmap='gray', format='png', dpi=self.zoom, vmin=0, vmax=1)
