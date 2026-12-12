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
        self._coord_feature_names = None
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
        self._coord_feature_names = loaded_names
        if persisted_flag is False:
            self._coord_state_available = False
        else:
            raw_fitted = variables.get("_fitted", False)
            loaded_fitted = isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)
            loaded_fi_present = "feature_importance" in variables
            loaded_fi = bool(variables.get("feature_importance", False))
            loaded_cfg_ok = all(
                k in variables for k in ("columns", "image_pixels", "font_size")
            )
            self._coord_state_available = bool(
                loaded_fitted
                and loaded_fi_present
                and (not loaded_fi)
                and loaded_cfg_ok
                and loaded_names is not None
            )

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")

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
            self._coord_feature_names = None
            self._coord_state_available = False
        else:
            # Calculate the number of columns
            self.columns = math.ceil(math.sqrt(X.shape[1]))
            self._coord_feature_names = tuple(x.columns)
            self._coord_state_available = True

    def _build_feature_regions_payload(self):
        from TINTOlib.utils.coordinates import (
            build_feature_regions_df,
            build_region_spatial_metadata,
            is_flag_strict_true,
            strict_int,
            validate_feature_names,
        )

        if bool(getattr(self, "feature_importance", False)):
            raise NotImplementedError(
                "SuperTML-VF (feature_importance=True) uses dynamic, observation- and font-dependent "
                "greedy text placement with possible silent feature omission; fixed spatial regions "
                "and spatial_metadata_ are not supported (deferred to STML-REPRO-01)."
            )
        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)
        if not is_flag_strict_true(self, "_coord_state_available") or self._coord_feature_names is None:
            raise RuntimeError(
                "SuperTML-EF spatial region metadata is unavailable or invalidated (e.g., legacy or "
                "incomplete loaded state); refit the encoder to query get_feature_regions()."
            )
        features = validate_feature_names(self._coord_feature_names, owner="SuperTML-EF")
        d = len(features)
        pixels = strict_int(self.image_pixels, "image_pixels", minimum=1)
        cols_attr = getattr(self, "columns", None)
        cols = strict_int(cols_attr, "columns", minimum=1)
        expected_cols = math.ceil(math.sqrt(d))
        if cols != expected_cols:
            raise RuntimeError(
                f"SuperTML-EF self.columns ({cols}) disagrees with ceil(sqrt({d}))={expected_cols}."
            )
        rows = math.ceil(d / cols)
        cell_width = pixels // cols
        cell_height = pixels // rows
        if cell_width < 1 or cell_height < 1:
            raise ValueError(
                f"SuperTML-EF image_pixels={pixels} is too small for {rows}x{cols} nominal grid "
                f"(cell_width={cell_width}, cell_height={cell_height})."
            )
        support_sem = "nominal_cell_font_and_value_dependent_may_overflow"
        records = []
        for i, feat in enumerate(features):
            r0 = (i // cols) * cell_height
            r1 = r0 + cell_height
            c0 = (i % cols) * cell_width
            c1 = c0 + cell_width
            records.append(
                {
                    "feature_index": i,
                    "feature": feat,
                    "channel_index": pd.NA,
                    "channel_name": "RGB",
                    "role": "nominal_text_cell",
                    "correspondence_type": "nominal_text_cell",
                    "support_semantics": support_sem,
                    "exclusive_ownership": False,
                    "logical_row_start": r0,
                    "logical_row_end": r1,
                    "logical_col_start": c0,
                    "logical_col_end": c1,
                    "row_start": r0,
                    "row_end": r1,
                    "col_start": c0,
                    "col_end": c1,
                }
            )
        df = build_feature_regions_df(records)
        meta = build_region_spatial_metadata(
            encoder_name="SuperTML",
            logical_shape=(pixels, pixels, 3),
            exported_shape=(pixels, pixels, 3),
            layout="HWC",
            zoom=1,
            n_features=d,
            n_region_rows=len(records),
            channels=[
                {
                    "channel_index": None,
                    "channel_name": "RGB",
                    "role_summary": "nominal_text_cell_rendered_white_across_rgb",
                    "support_semantics": support_sem,
                }
            ],
            encoder_details={
                "variant": "EF",
                "grid_columns": cols,
                "grid_rows": rows,
                "cell_width": cell_width,
                "cell_height": cell_height,
                "empty_grid_cells": (rows * cols) - d,
                "remainder_right_pixels": pixels - (cols * cell_width),
                "remainder_bottom_pixels": pixels - (rows * cell_height),
                "font_size": self.font_size,
                "nominal_cells_only": True,
                "glyph_bbox_not_guaranteed": True,
            },
        )
        return df, meta

    def get_feature_regions(self) -> pd.DataFrame:
        """Return defensive DataFrame of nominal grid cells for SuperTML-EF (NotImplementedError for VF)."""
        df, _ = self._build_feature_regions_payload()
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing SuperTML-EF nominal grid geometry (NotImplementedError for VF)."""
        _, meta = self._build_feature_regions_payload()
        return meta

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
