# Future imports
from __future__ import division

# Standard library imports
import math
import os
from pathlib import Path

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Typing imports
from typing import Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.abstractImageMethod import AbstractImageMethod
import TINTOlib.utils.constants as constants

###########################################################
################    SuperTML    ###########################
###########################################################

_DEFAULT_TRANSFORMER = object()

class SuperTML(AbstractImageMethod):
    """
    SuperTML: A method for transforming tabular data into synthetic images inspired by natural language processing techniques.

    This method draws data values directly onto a 1-channel image where each feature is assigned a region and represented in text.
    It supports two approaches:
    - SuperTML_EF: Each feature has an equal-sized region and font size.
    - SuperTML_VF: Each feature has a region and font size proportional to its relevance, with relevance calculated using Random Forest feature importance.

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
    image_pixels : int, optional
        The number of pixels used to create the image (one side). 
        Total pixels = pixels * pixels. Default is 224. Valid values: integer.
    feature_importance : bool, optional
        If False, SuperTML-EF is used (Equal Font), where all features are displayed with equal font sizes. 
        If True, SuperTML-VF is used (Variable Font), where the font size of each feature is proportional to its importance. 
        Default is False. Valid values: [True, False].
    font_size : int, optional
        The size of the font used to render text on the generated images. 
        Default is 10. Valid values: integer.
    random_seed : int, optional
        Seed for reproducibility. The method uses random forest for feature importance.
        Default is 1. Valid values: integer.
    format : str, keyword-only, optional
        Output format: 'png' (default, legacy Pillow RGB uint8), 'npy' (uint8 HWC
        RGB array extracted directly from the rendered PIL Image), or 'both'
        (paired legacy PNG in ``png/`` and uint8 HWC NPY in ``npy/`` from a single
        PIL rendering, with ``image_exports.csv``).
    """
    ###### default values ###############
    default_pixels = 224  # Default image size (width and height in pixels)

    default_feature_importance = False  # Use feature importance (False = SuperTML-EF, True = SuperTML-VF)
    default_font_size = 10  # Default font size

    default_random_seed = 1  # Default random seed for reproducibility
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')
    
    def __init__(
        self,
        problem=None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose=None,
        pixels=default_pixels,
        feature_importance=default_feature_importance,
        font_size=default_font_size,
        random_seed=default_random_seed,
        *,
        format=default_format,
    ):
        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(problem=problem, verbose=verbose, transformer=transformer, format=format)

        self.image_pixels = pixels

        self.feature_importance = feature_importance
        self.font_size = font_size

        self.random_seed = random_seed

    def check_overlap(self, x, y, text_width, text_height, positions):
        for px, py, pw, ph in positions:
            if not (x + text_width < px or x > px + pw or y + text_height < py or y > py + ph):
                return True
        return False

    def __event2img(self,event: np.ndarray):
        # SuperTML-VF

        if self.feature_importance:
            padding = 5     # Padding around the texts

            feature_importances = self.feature_importances
            max_feature_importances = max(feature_importances.tolist())

            img = Image.fromarray(np.zeros([self.image_pixels, self.image_pixels, 3], dtype=np.uint8), 'RGB')
            draw = ImageDraw.Draw(img)

            sorted_features = sorted(zip(event, feature_importances), key=lambda x: x[1], reverse=True)
            positions = []

            for i,(feature,importance) in enumerate(sorted_features):
                # The font size of this feature is relative to the ratio of this importante vs the most important feature
                ratio = (importance / max_feature_importances)
                font_size = max(int(self.font_size * ratio), 1)
                font = ImageFont.truetype("arial.ttf", font_size)

                text = f'{feature:.3f}'

                bbox = draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                placed = False
                for y in range(0, self.image_pixels - text_height, 1):
                    if placed:
                        break
                    for x in range(0, self.image_pixels - text_width, 1):
                        if not self.check_overlap(x, y, text_width, text_height, positions):
                            positions.append((x, y, text_width+padding, text_height+padding))
                            draw.text((x, y), text, fill=(255, 255, 255), font=font)
                            placed = True
                            break

            return img

        # SuperTML-EF
        else:

            cell_width = self.image_pixels // self.columns
            rows = math.ceil(len(event) / self.columns)
            cell_height = self.image_pixels // rows
            font = ImageFont.truetype("arial.ttf", self.font_size)
            img = Image.fromarray(
                np.zeros([self.image_pixels, self.image_pixels, 3], dtype=np.uint8),
                'RGB'
            )
            draw = ImageDraw.Draw(img)
            for i, f in enumerate(event):
                x = ((i % self.columns)) * cell_width
                y = (i // self.columns) * cell_height

                text = f'{f:.3f}'
                
                bbox = draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                text_x = x + (cell_width - text_width) / 2
                text_y = y + (cell_height - text_height) / 2

                draw.text(
                    (text_x, text_y),
                    text,
                    fill=(255, 255, 255),
                    font=font,
                )

            return img

    def calculate_feature_importances(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Calculates feature importances using a Random Forest model.

        Arguments
        ---------
        X: np.ndarray
            Feature array
        y: np.ndarray
            Targets array
        """

        max_selection = 100_000

        indices = np.arange(X.shape[0])
        np.random.shuffle(indices)

        # Split the data into training and testing sets
        if self.problem in ['supervised','classification']:
            model = RandomForestClassifier(random_state=self.random_seed, n_jobs=-1)
        else:
            model = RandomForestRegressor(random_state=self.random_seed, n_jobs=-1)

        # Fit the model
        model.fit(X[indices][:max_selection], y[indices][:max_selection])

        # Update the feature importances
        self.feature_importances = model.feature_importances_

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        if self.feature_importance:
            # SuperTML-VF needs the targets to fit the Random Forest that provides the feature importances
            if Y is None:
                raise ValueError(
                    "SuperTML with feature_importance=True (SuperTML-VF) requires targets (y) to compute "
                    "the feature importances during fit; it cannot be used with problem='unsupervised'. "
                    "Use feature_importance=False (SuperTML-EF) for data without targets."
                )
            # Calculate the feature importance for SuperTML-VF
            self.calculate_feature_importances(X, Y)
        else:
            # Calculate the number of columns
            self.columns = math.ceil(math.sqrt(X.shape[1]))

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        for i in range(X.shape[0]):
            image = self.__event2img(X[i])
            target = None if Y is None else Y[i]
            self._save_image(image,target,i)

    def _supports_npy_export(self) -> bool:
        return True

    def _supports_dual_export(self) -> bool:
        return True

    def _strict_npy_destination_guard(self) -> bool:
        return True

    def _extract_rgb_array(self, image):
        if not isinstance(image, Image.Image):
            raise TypeError(
                f"SuperTML expects a PIL.Image.Image instance (got {type(image).__name__})"
            )
        if image.mode != "RGB":
            raise ValueError(
                f"SuperTML expects an RGB PIL Image (got mode={image.mode!r})"
            )
        return np.asarray(image, dtype=np.uint8)

    def _img_to_files(self, image, png_file, npy_file):
        from TINTOlib.utils.image_io import _write_encoder_pair

        rgb = self._extract_rgb_array(image)
        _write_encoder_pair(
            rgb,
            lambda p: image.save(p, format="PNG"),
            png_file,
            npy_file,
            expected_layout="HWC3",
            expected_dtype=np.uint8,
            name="SuperTML",
        )

    def _img_to_file(self,image,file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_encoder_npy

            rgb = self._extract_rgb_array(image)
            _write_encoder_npy(
                rgb,
                file,
                expected_layout="HWC3",
                expected_dtype=np.uint8,
                name="SuperTML",
                overwrite=True,
            )
            return
        image.save(file)
