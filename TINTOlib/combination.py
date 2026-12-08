# Standard library imports
import os
from pathlib import Path
import shutil

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image

# Typing imports
from typing import Iterator, List, Union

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
    ):
        from TINTOlib.utils.image_io import _strict_bool

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(problem=problem, verbose=verbose, transformer=transformer, format=format)
        _strict_bool(clip_bars, "clip_bars")

        self.zoom = zoom
        self.clip_bars = clip_bars

    def _prepare_export_destination(self, folder):
        from TINTOlib.utils.image_io import _strict_bool

        self._validate_format(self.format)
        _strict_bool(self.clip_bars, "clip_bars")
        return super()._prepare_export_destination(folder)

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.image_io import _load_hyperparameters_dict, _strict_bool

        variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in variables:
            loaded_format = variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        loaded_clip_bars = variables["clip_bars"] if "clip_bars" in variables else False
        _strict_bool(loaded_clip_bars, "clip_bars")

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
        self.clip_bars = loaded_clip_bars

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
        Fit method for stateless transformers. Does nothing and returns self.
        """
        return self
    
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
