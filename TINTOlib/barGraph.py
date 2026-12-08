# Standard library imports
import os
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.preprocessing import MinMaxScaler

# Typing imports
from typing import Optional, Union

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
    ):
        from TINTOlib.utils.image_io import _strict_bool

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(problem=problem, verbose=verbose, transformer=transformer, format=format)
        _strict_bool(clip_bars, "clip_bars")

        if not isinstance(pixel_width, int):
            raise TypeError(f"pixel_width must be of type int (got {type(pixel_width)})")
        if pixel_width <= 0:
            raise ValueError(f"pixel_width must be positive (got {pixel_width})")
        if not isinstance(gap, int):
            raise TypeError(f"gap must be of type int (got {type(gap)})")
        if pixel_width < 0:
            raise ValueError(f"gap cannot be negative (got {gap})")
        
        self.pixel_width = pixel_width
        self.gap = gap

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
        Fit method for stateless transformers. Does nothing and returns self.
        """
        return self
    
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
