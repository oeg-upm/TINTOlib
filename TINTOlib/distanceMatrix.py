# Standard library imports
import os
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image

# Typing imports
from typing import Union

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
    ):
        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(problem=problem, verbose=verbose, transformer=transformer, format=format)

        self.zoom = zoom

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
        Fit method for stateless transformers. Does nothing and returns self.
        """
        return self
    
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