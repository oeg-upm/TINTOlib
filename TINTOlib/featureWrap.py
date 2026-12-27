# Standard library imports
import os
from pathlib import Path
import shutil

# Third-party library imports
import matplotlib.image
import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer, MinMaxScaler, OneHotEncoder

# Typing imports
from typing import Any, Dict, Literal, Optional, Tuple, Union

# Local application/library imports
from TINTOlib.abstractImageMethod import (
    AbstractImageMethod,
    _FittedStatePreMutationError,
)
import TINTOlib.utils.constants as constants
from TINTOlib.utils.image_size import (
    DEFAULT_IMAGE_SIZE,
    UNSET,
    check_image_size,
    reject_legacy_conflict,
    request_for,
    warn_legacy,
)

###########################################################
################    FeatureWrap    ########################
###########################################################

_DEFAULT_TRANSFORMER = object()

class FeatureWrap(AbstractImageMethod):
    """
    FeatureWrap: A method that transforms feature values into binary vectors and arranges them into 2D images.

    This method converts features into fixed-length binary strings, representing both numerical and categorical 
    data, which are then arranged to form a 2D image.

    ``fit`` learns one encoding per column from the training data only: its kind,
    scale, interval limits or category vocabulary and encoded width. ``transform``
    applies that state, so the image of a sample does not depend on the other
    samples of the batch. A numeric value outside the training range falls in the
    nearest extreme interval. A column that is constant in training always falls in
    the first interval. A category that was not seen in training raises
    ``ValueError``. Categorical columns can only be produced by a user
    ``transformer``, because input data must be numeric. The canvas must hold all
    encoded bits, which is checked by ``fit``. States saved before version 1.4.3
    lack the training limits and must be refitted.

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
    size : tuple of int, optional
        Deprecated: use ``image_size``. ``size=(a, b)`` gives the same result as
        ``image_size=(a, b)`` and emits a ``FutureWarning``. The attribute ``size``
        stays readable as ``(rows, columns)``, square or not. Do not change it after
        ``fit``: ``transform`` reads it, so a new value changes the image shape.
    bins : int, optional
        The number of bins or intervals used for grouping numeric data. 
        Default is 10. Valid values: integer > 1.
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Default is 1. Valid values: integer > 0.
    format : str, keyword-only, optional
        Output format: 'png' (default, legacy matplotlib gray RGBA PNG with vmin=0, vmax=255),
        'npy' (uint8 HW packed byte raster 0..255 extracted before matplotlib colormapping),
        or 'both' (paired legacy PNG in ``png/`` and uint8 HW NPY in ``npy/`` from a single
        rasterization, with ``image_exports.csv``).
    image_size : 'default' or (height, width), keyword-only, optional
        Image size in pixels (rows, columns) before ``zoom``. ``'default'`` means
        ``(8, 8)``. ``height * width * 8`` must be at least the number of encoded
        bits.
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

    Attributes:
    ----------
    bits_per_pixel : int
        Fixed at 8 bits for binary representation.
    """
    ###### Default values ###############
    default_size = DEFAULT_IMAGE_SIZE["FeatureWrap"]  # Image dimensions (rows x columns)

    default_bins = 10  # Number of bins for grouping numeric data

    default_zoom = 1  # Rescale factor for saving the image        
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')

    def __init__(
        self,
        problem = None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose = None,
        size: tuple = UNSET,
        bins: int = default_bins,
        zoom: int = default_zoom,
        *,
        format: str = default_format,
        image_size: Union[Tuple[int, int], Literal["default"]] = "default",
        png_channels: Optional[int] = None,
        target: Union[int, str] = -1,
    ):
        from TINTOlib.utils.image_io import _check_png_channels

        checked_size = check_image_size(image_size, "FeatureWrap")
        legacy_size = size is not UNSET
        if legacy_size:
            reject_legacy_conflict("size", checked_size)
        else:
            size = request_for("FeatureWrap", checked_size)

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            problem=problem, verbose=verbose, transformer=transformer, format=format, target=target
        )

        # Validation for `size`
        try:
            _ = len(size)
            _ = size[0]
        except (TypeError, IndexError, AttributeError):
            raise TypeError(f"`size` must be a tuple (or similar) of with len == 2")
        if len(size) != 2:
            raise ValueError(f"`size` must have a length of 2 (got {len(size)})")
        for elem in size:
            if not isinstance(elem, int):
                raise TypeError(f"The elements in `size` parameter must be of type int (got {type(elem)}).")
            if elem <= 0:
                raise ValueError(f"The elements in `size` must be positive (got {elem})")
        
        # Validation for `bins`
        if not isinstance(bins, int) or bins <= 1:
            raise ValueError("`bins` must be an integer greater than 1.")
        
        # Validation for `zoom`
        if not isinstance(zoom, int) or zoom <= 0:
            raise ValueError("`zoom` must be a positive integer.")

        self.normalize = False # FeatureWrap has normalization implemented in the method

        self.size = tuple(size[::])

        self.bins = bins
        self.bits_per_pixel = 8

        self.zoom = zoom
        self.png_channels = _check_png_channels(png_channels, self.format)
        self._fw_fit_state = None

        if legacy_size:
            warn_legacy("size", self.size)

    def _prepare_export_destination(self, folder):
        from TINTOlib.utils.image_io import _check_png_channels

        self._validate_format(self.format)
        _check_png_channels(getattr(self, "png_channels", None), self.format)
        return super()._prepare_export_destination(folder)

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._fw_fit_state = None

    @staticmethod
    def _validate_loaded_column_state(state):
        """Check a persisted column state before the receiver is modified."""
        if state is None:
            return None
        required = {
            "numeric": {"scale", "offset", "edges", "width"},
            "categorical": {"categories", "width"},
        }
        valid = (
            isinstance(state, dict)
            and state.get("version") == 1
            and isinstance(state.get("feature_names"), tuple)
            and isinstance(state.get("columns"), tuple)
            and len(state["feature_names"]) == len(state["columns"])
            and all(
                isinstance(spec, dict)
                and spec.get("kind") in ("numeric", "categorical")
                and required[spec["kind"]] <= spec.keys()
                for spec in state["columns"]
            )
        )
        if not valid:
            raise _FittedStatePreMutationError(
                "Invalid saved FeatureWrap state: '_fw_fit_state' is malformed."
            )
        return state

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
        loaded_state = self._validate_loaded_column_state(raw_variables.get("_fw_fit_state"))

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
        self.png_channels = loaded_png_channels
        # A state without column limits must not inherit the receiver's own.
        self._fw_fit_state = loaded_state

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")

    def _train_feature_labels(self):
        # None without the fitted column state: _transformAlg then asks for a refit.
        state = getattr(self, "_fw_fit_state", None)
        return None if state is None else state["feature_names"]

    def _supports_npy_export(self) -> bool:
        return True

    def _supports_dual_export(self) -> bool:
        return True

    def _strict_npy_destination_guard(self) -> bool:
        return True

    def __save_images(self, matrices, y, num_elems):
        for (i,matrix) in enumerate(matrices):
            # Scale the matrix
            matrix = np.repeat(np.repeat(matrix, self.zoom, axis=0), self.zoom, axis=1)
            target = None if y is None else y[i]
            self._save_image(matrix,target,i)

    def _img_to_files(self, image, png_file, npy_file):
        from TINTOlib.utils.image_io import _png_saver, _write_encoder_pair

        _write_encoder_pair(
            image,
            _png_saver(
                lambda p: matplotlib.image.imsave(
                    p, image, cmap='gray', format='png', dpi=self.zoom, vmin=0, vmax=255
                ),
                getattr(self, "png_channels", None),
            ),
            png_file,
            npy_file,
            expected_layout="HW",
            expected_dtype=np.uint8,
            value_bounds=(0, 255),
            integer_exact=True,
            name="FeatureWrap",
        )

    def _img_to_file(self,image,file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_encoder_npy

            _write_encoder_npy(
                image,
                file,
                expected_layout="HW",
                expected_dtype=np.uint8,
                value_bounds=(0, 255),
                integer_exact=True,
                name="FeatureWrap",
                overwrite=True,
            )
            return
        from TINTOlib.utils.image_io import _png_saver

        _png_saver(
            lambda p: matplotlib.image.imsave(
                p, image, cmap='gray', format='png', dpi=self.zoom, vmin=0, vmax=255
            ),
            getattr(self, "png_channels", None),
        )(file)

    def __binary_vector_to_matrix(self, binary_vector):
        # Calculate the total number of pixels in the image
        total_pixels = self.size[0] * self.size[1]
        required_size = total_pixels * self.bits_per_pixel

        if required_size - binary_vector.shape[0] < 0:
            raise Exception("the current size is too small for the amount of embeddings. Consider a larger `image_size` or reducing the value of `bins`.")

        # Pad the vector with zeros
        padded_vector = np.pad(
            array = binary_vector,
            pad_width = (0, required_size - binary_vector.shape[0]),
            mode = 'constant',
            constant_values = 0   
        )
        # Group the bits to form bytes
        grouped_elems = padded_vector.reshape(-1, self.bits_per_pixel)
        # Transform the group of bits into numbers
        numbers = grouped_elems.dot(2**np.arange(self.bits_per_pixel)[::-1])
        # Reshape the numbers into the desired shape
        matrix = np.array(numbers).reshape(self.size)
        return matrix

    def __fit_column(self, column: pd.Series) -> Dict[str, Any]:
        """Learn the encoding of one TRAIN column."""
        values = column.to_numpy().reshape(-1, 1)
        if pd.api.types.is_string_dtype(column):
            categories = OneHotEncoder(sparse_output=False).fit(values).categories_[0]
            return {"kind": "categorical", "categories": tuple(categories.tolist()), "width": len(categories)}

        scaler = MinMaxScaler()
        discretizer = KBinsDiscretizer(n_bins=self.bins, encode='ordinal', strategy='uniform', subsample=None)
        discretizer.fit(scaler.fit_transform(values))
        return {
            "kind": "numeric",
            "scale": scaler.scale_.copy(),
            "offset": scaler.min_.copy(),
            "edges": np.array(discretizer.bin_edges_[0], dtype=np.float64),
            "width": self.bins,
        }

    @staticmethod
    def __encode_column(column: pd.Series, spec: Dict[str, Any], name: object) -> np.ndarray:
        """One-hot encode a column with its fitted state; nothing is learned here."""
        encoded = np.zeros((len(column), spec["width"]))
        if spec["kind"] == "categorical":
            lookup = {category: index for index, category in enumerate(spec["categories"])}
            for row, value in enumerate(column):
                if value not in lookup:
                    raise ValueError(
                        f"FeatureWrap column {name!r} has a category that was not present in TRAIN."
                    )
                encoded[row, lookup[value]] = 1
            return encoded

        if pd.api.types.is_string_dtype(column):
            raise ValueError(f"FeatureWrap column {name!r} was numeric in TRAIN but now holds text.")
        values = np.array(column.to_numpy(), copy=True)
        if values.dtype.kind != "f":
            values = values.astype(np.float64)
        if not np.isfinite(values).all():
            raise ValueError(f"FeatureWrap column {name!r} has non-finite values.")
        # Same arithmetic as the fitted MinMaxScaler and uniform KBinsDiscretizer.
        # Values outside the TRAIN range fall in the first or last interval.
        values *= spec["scale"]
        values += spec["offset"]
        bin_index = np.searchsorted(spec["edges"][1:-1], values, side="right")
        encoded[np.arange(len(column)), bin_index] = 1
        return encoded

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of FeatureWrap fit metadata (no estimators or TRAIN data)."""
        self._require_public_fitted()
        return {
            "method": "FeatureWrap",
            "transformer_type": self._resolve_fitted_transformer_type(),
            "feature_names": None,
            "spatial_metadata": None,
            "grid_shape": None,
            "layout_status": "not_applicable",
            "layout_unavailable_reason": "bit_packed_layout_not_exposed",
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
        }

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """
        Learn the per-column encoding from TRAIN. ``y`` is not used.
        """
        columns = tuple(self.__fit_column(x.iloc[:, j]) for j in range(x.shape[1]))
        required_bits = sum(spec["width"] for spec in columns)
        capacity = self.size[0] * self.size[1] * self.bits_per_pixel
        if required_bits > capacity:
            raise ValueError(
                "the current size is too small for the amount of embeddings "
                f"({required_bits} bits required, image_size={self.size} holds {capacity}). "
                "Consider a larger `image_size` or reducing the value of `bins`."
            )
        self._fw_fit_state = {"version": 1, "feature_names": tuple(x.columns), "columns": columns}
        return self
    
    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        y = y.values if y is not None else None
        
        state = getattr(self, "_fw_fit_state", None)
        if state is None:
            raise RuntimeError(
                "This FeatureWrap state has no TRAIN column limits (it was saved by a version "
                "earlier than 1.4.3). Refit it on the TRAIN data with fit() or fit_transform()."
            )
        names = state["feature_names"]
        if tuple(x.columns) != names:
            raise ValueError("FeatureWrap columns must match the TRAIN columns in name and order.")
        binary_vectors = np.hstack(
            [self.__encode_column(x.iloc[:, j], spec, names[j]) for j, spec in enumerate(state["columns"])]
        )

        # Turn binary vectors into images
        matrices = map(self.__binary_vector_to_matrix, binary_vectors)
        self.__save_images(matrices, y, num_elems=x.shape[0])
