# Future imports
from __future__ import division

# Standard library imports
import math
import os
from pathlib import Path
import warnings

# Third-party library imports
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

# Typing imports
from typing import Any, Dict, Literal, Tuple, Union

from sklearn.preprocessing import MinMaxScaler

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
    check_loaded_shape,
    reject_legacy_conflict,
    request_for,
    split_shape,
    warn_legacy,
)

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
    pixels : int, optional
        Deprecated: use ``image_size``. ``pixels=n`` gives the same result as
        ``image_size=(n, n)`` and emits a ``FutureWarning``. The attribute
        ``image_pixels`` is the side of a square canvas and is ``None`` on a
        non-square one (read ``spatial_metadata_['logical_shape']`` there). Do not
        change it after ``fit``: ``transform`` and the region queries read it, so a
        new value moves the text cells. Assigning it sets a square canvas, also over
        a non-square ``image_size``.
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
    image_size : 'default' or (height, width), keyword-only, optional
        Image size in pixels (rows, columns). ``'default'`` means ``(224, 224)``.
        SuperTML-EF splits the width in columns and the height in rows; SuperTML-VF
        places text within both sides. Font and font size do not change with it.
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
    """
    ###### default values ###############
    default_pixels = DEFAULT_IMAGE_SIZE["SuperTML"][0]  # Default image size (width and height in pixels)

    default_feature_importance = False  # Use feature importance (False = SuperTML-EF, True = SuperTML-VF)
    default_font_size = 10  # Default font size

    default_random_seed = 1  # Default random seed for reproducibility
    default_format = constants.png_format  # Output format ('png', 'npy', 'both')
    
    def __init__(
        self,
        problem=None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose=None,
        pixels=UNSET,
        feature_importance=default_feature_importance,
        font_size=default_font_size,
        random_seed=default_random_seed,
        *,
        format=default_format,
        image_size: Union[Tuple[int, int], Literal["default"]] = "default",
        target: Union[int, str] = -1,
    ):
        from TINTOlib.utils.image_io import _int

        checked_size = check_image_size(image_size, "SuperTML")
        legacy_size = pixels is not UNSET
        if legacy_size:
            reject_legacy_conflict("pixels", checked_size)

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            problem=problem, verbose=verbose, transformer=transformer, format=format, target=target
        )

        # ``image_pixels`` is the side of a square image; ``_image_shape`` the
        # (height, width) of a non-square one.
        if legacy_size:
            self.image_pixels = _int(pixels, "pixels", 1)
            self._image_shape = None
        else:
            self.image_pixels, self._image_shape = split_shape(request_for("SuperTML", checked_size))

        self.feature_importance = feature_importance
        self.font_size = _int(font_size, "font_size", 1)

        self.random_seed = random_seed
        self._coord_feature_names = None
        self._coord_state_available = False
        self._fit_variant = None
        self._vf_feature_names = None
        self._vf_importance_estimator = None

        if legacy_size:
            warn_legacy("pixels", (self.image_pixels, self.image_pixels))

    def _canvas(self):
        """Image ``(height, width)``; ``image_pixels`` is the side of a square one."""
        if self.image_pixels is None:
            shape = self.__dict__.get("_image_shape")
            if shape is not None:
                return shape
        return (self.image_pixels, self.image_pixels)

    _ALLOWED_VF_IMPORTANCE_ESTIMATORS = (
        "random_forest_classifier",
        "random_forest_regressor",
    )

    @staticmethod
    def _is_valid_positive_int(value: Any) -> bool:
        return (
            not isinstance(value, (bool, np.bool_))
            and isinstance(value, (int, np.integer))
            and 1 <= int(value) <= ((1 << 63) - 1)
        )

    @staticmethod
    def _normalize_feature_importance_selector(value: Any):
        """Normalize historically valid SuperTML feature_importance selectors without arbitrary truthiness.

        Accepts Python/NumPy booleans and exact integer 0/1 (Python int or NumPy integer).
        Returns True, False, or None for unsupported/unaccredited values.
        """
        if isinstance(value, (bool, np.bool_)):
            return bool(value)
        if isinstance(value, (int, np.integer)):
            iv = int(value)
            if iv == 0:
                return False
            if iv == 1:
                return True
        return None

    @staticmethod
    def _validate_vf_importances_array(raw_imp: Any) -> np.ndarray:
        if raw_imp is None or isinstance(raw_imp, (str, bytes, dict, bool, np.bool_)):
            raise RuntimeError(
                "SuperTML-VF fitted state is missing valid feature_importances."
            )
        if isinstance(raw_imp, np.ndarray):
            arr = raw_imp
            if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in ("i", "u", "f"):
                raise RuntimeError(
                    f"SuperTML-VF feature_importances must be a non-empty 1D real numeric array "
                    f"(got shape={arr.shape}, dtype={arr.dtype!r})."
                )
            out = np.array(arr, dtype=np.float64, order="C", copy=True)
        else:
            try:
                seq = list(raw_imp)
            except TypeError as exc:
                raise RuntimeError(
                    f"SuperTML-VF feature_importances is not a valid 1D sequence "
                    f"(got {type(raw_imp).__name__})."
                ) from exc
            if len(seq) == 0:
                raise RuntimeError("SuperTML-VF feature_importances must be non-empty.")
            vals = []
            for elem in seq:
                if isinstance(elem, (bool, np.bool_)) or not isinstance(
                    elem, (int, float, np.integer, np.floating)
                ):
                    raise RuntimeError(
                        "SuperTML-VF feature_importances entries must be real numbers "
                        f"(got {type(elem).__name__})."
                    )
                try:
                    fval = float(elem)
                except OverflowError as exc:
                    raise RuntimeError(
                        "SuperTML-VF feature_importances contains integer value too large for float64."
                    ) from exc
                vals.append(fval)
            out = np.array(vals, dtype=np.float64, order="C", copy=True)

        if not np.isfinite(out).all() or np.any(out < 0.0):
            raise RuntimeError(
                "SuperTML-VF feature_importances must contain finite non-negative values."
            )
        return out

    def _prepare_export_destination(self, folder):
        self._validate_int_params()
        return super()._prepare_export_destination(folder)

    def _validate_int_params(self) -> None:
        """Check the integer parameters again, in case they changed after construction."""
        from TINTOlib.utils.image_io import _int

        shape = self.__dict__.get("_image_shape")
        if self.image_pixels is None and shape is not None:
            _int(shape[0], "image_size height", 1)
            _int(shape[1], "image_size width", 1)
        else:
            _int(self.image_pixels, "image_size (image_pixels)", 1)
        _int(self.font_size, "font_size", 1)

    def fit_transform(self, data, folder, *, report=True):
        # Reject before the base class invalidates the fitted state.
        self._validate_int_params()
        return super().fit_transform(data, folder, report=report)

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._coord_state_available = False
        self._fit_variant = None
        self._vf_feature_names = None
        self._vf_importance_estimator = None

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.coordinates import (
            _InvalidCoordMetadata,
            check_persisted_coord_flag,
            safe_copy_coord_payload,
            validate_feature_names,
        )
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

        if "_fit_variant" in raw_variables:
            raw_fv = raw_variables["_fit_variant"]
            if raw_fv is not None and (type(raw_fv) is not str or raw_fv not in ("EF", "VF")):
                raise _FittedStatePreMutationError(
                    "Invalid saved SuperTML state: '_fit_variant' must be 'EF', 'VF', or None "
                    f"(got {raw_fv!r})."
                )
            loaded_fit_variant = raw_fv
        elif variables["_fitted"]:
            if "feature_importance" in raw_variables:
                norm_fi = self._normalize_feature_importance_selector(
                    raw_variables["feature_importance"]
                )
                if norm_fi is not None:
                    loaded_fit_variant = "VF" if norm_fi else "EF"
                else:
                    loaded_fit_variant = None
            else:
                has_cols = "columns" in raw_variables
                has_imp = "feature_importances" in raw_variables
                has_vf_meta = (
                    raw_variables.get("_vf_feature_names") is not None
                    or raw_variables.get("_vf_importance_estimator") is not None
                )
                has_ef_coord = (
                    raw_variables.get("_coord_feature_names") is not None
                    or raw_variables.get("_coord_state_available") is True
                )
                if has_imp and not has_cols and not has_ef_coord:
                    try:
                        self._validate_vf_importances_array(raw_variables["feature_importances"])
                    except RuntimeError:
                        loaded_fit_variant = None
                    else:
                        loaded_fit_variant = "VF"
                elif has_cols and not has_imp and not has_vf_meta:
                    loaded_fit_variant = (
                        "EF" if self._is_valid_positive_int(raw_variables["columns"]) else None
                    )
                else:
                    loaded_fit_variant = None
        else:
            loaded_fit_variant = None

        if "_vf_importance_estimator" in raw_variables:
            raw_est = raw_variables["_vf_importance_estimator"]
            if raw_est is not None and (
                type(raw_est) is not str or raw_est not in self._ALLOWED_VF_IMPORTANCE_ESTIMATORS
            ):
                raise _FittedStatePreMutationError(
                    "Invalid saved SuperTML state: '_vf_importance_estimator' must be one of "
                    f"{self._ALLOWED_VF_IMPORTANCE_ESTIMATORS} or None (got {raw_est!r})."
                )
            loaded_vf_est = raw_est
        else:
            loaded_vf_est = None

        if "_vf_feature_names" in raw_variables:
            raw_vf_names = raw_variables["_vf_feature_names"]
            if raw_vf_names is None:
                loaded_vf_names = None
            else:
                if not isinstance(raw_vf_names, (tuple, list)) or len(raw_vf_names) == 0:
                    raise _FittedStatePreMutationError(
                        "Invalid saved SuperTML state: '_vf_feature_names' must be a non-empty "
                        f"tuple/list or None (got {type(raw_vf_names).__name__})."
                    )
                if any(isinstance(elem, _InvalidCoordMetadata) for elem in raw_vf_names):
                    raise _FittedStatePreMutationError(
                        "Invalid saved SuperTML state: '_vf_feature_names' contains invalid COORD metadata sentinel."
                    )
                expected_vf_len = None
                if (
                    "feature_importances" in raw_variables
                    and raw_variables["feature_importances"] is not None
                ):
                    raw_imp = raw_variables["feature_importances"]
                    if isinstance(raw_imp, np.ndarray):
                        if raw_imp.ndim != 1 or raw_imp.size == 0:
                            raise _FittedStatePreMutationError(
                                "Invalid saved SuperTML state: '_vf_feature_names' cannot match "
                                f"non-1D or empty feature_importances (shape={raw_imp.shape})."
                            )
                        expected_vf_len = int(raw_imp.shape[0])
                    elif isinstance(raw_imp, (list, tuple)):
                        if len(raw_imp) == 0:
                            raise _FittedStatePreMutationError(
                                "Invalid saved SuperTML state: '_vf_feature_names' cannot match empty feature_importances."
                            )
                        expected_vf_len = len(raw_imp)
                    else:
                        raise _FittedStatePreMutationError(
                            "Invalid saved SuperTML state: '_vf_feature_names' cannot match "
                            f"invalid feature_importances of type {type(raw_imp).__name__}."
                        )
                try:
                    validated_vf_names = validate_feature_names(
                        raw_vf_names,
                        owner="saved SuperTML state",
                        expected_len=expected_vf_len,
                    )
                except Exception as exc:
                    raise _FittedStatePreMutationError(
                        f"Invalid saved SuperTML state '_vf_feature_names': {exc}"
                    ) from exc
                loaded_vf_names = tuple(validated_vf_names)
        else:
            loaded_vf_names = None

        if loaded_fit_variant != "VF" and (
            loaded_vf_est is not None or loaded_vf_names is not None
        ):
            raise _FittedStatePreMutationError(
                "Invalid saved SuperTML state: VF importance metadata requires variant 'VF'."
            )
        if (
            "_fit_variant" in raw_variables
            and loaded_fit_variant is not None
            and "feature_importance" in raw_variables
        ):
            raw_fi = raw_variables["feature_importance"]
            norm_fi = self._normalize_feature_importance_selector(raw_fi)
            if norm_fi is None:
                raise _FittedStatePreMutationError(
                    "Invalid saved SuperTML state: 'feature_importance' must be a bool or "
                    f"exact 0/1 integer when '_fit_variant' is {loaded_fit_variant!r} "
                    f"(got {raw_fi!r})."
                )
            expected_fv = "VF" if norm_fi else "EF"
            if loaded_fit_variant != expected_fv:
                raise _FittedStatePreMutationError(
                    f"Invalid saved SuperTML state: '_fit_variant'={loaded_fit_variant!r} "
                    f"conflicts with feature_importance={raw_fi!r}."
                )

        try:
            loaded_image_shape = check_loaded_shape(raw_variables.get("_image_shape"), "SuperTML")
        except ValueError as exc:
            raise _FittedStatePreMutationError(str(exc)) from exc

        for key, val in variables.items():
            setattr(self, key, val)
        # States saved before image_size are square: never keep the receiver's rectangle.
        self._image_shape = loaded_image_shape
        self.format = loaded_format
        if not variables["_fitted"]:
            if "columns" not in raw_variables:
                self.__dict__.pop("columns", None)
            if "feature_importances" not in raw_variables:
                self.__dict__.pop("feature_importances", None)
            self._fit_transformer_type = None
            self._fit_variant = None
            self._vf_importance_estimator = None
            self._vf_feature_names = None
            self._coord_feature_names = None
            self._coord_state_available = False
        else:
            if "feature_importance" not in raw_variables and loaded_fit_variant in ("EF", "VF"):
                self.feature_importance = (loaded_fit_variant == "VF")
            if "columns" not in raw_variables:
                self.__dict__.pop("columns", None)
            if "feature_importances" not in raw_variables:
                self.__dict__.pop("feature_importances", None)
            self._fit_variant = loaded_fit_variant
            self._vf_importance_estimator = loaded_vf_est
            self._vf_feature_names = loaded_vf_names

            persisted_flag = check_persisted_coord_flag(raw_variables, "_coord_state_available")
            loaded_names = (
                safe_copy_coord_payload(raw_variables["_coord_feature_names"])
                if "_coord_feature_names" in raw_variables
                else None
            )
            self._coord_feature_names = loaded_names
            if persisted_flag is False or loaded_fit_variant != "EF":
                self._coord_state_available = False
            else:
                loaded_fitted = bool(variables["_fitted"])
                loaded_fi_present = "feature_importance" in raw_variables
                loaded_fi_norm = self._normalize_feature_importance_selector(
                    raw_variables.get("feature_importance")
                )
                loaded_cfg_ok = all(
                    k in raw_variables for k in ("columns", "image_pixels", "font_size")
                )
                self._coord_state_available = bool(
                    loaded_fitted
                    and loaded_fi_present
                    and (loaded_fi_norm is False)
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

    def __event2img(self,event: np.ndarray, unplaced=None):
        # SuperTML-VF
        # ``unplaced`` collects the positions of the features that did not fit the canvas.
        height, width = self._canvas()

        if self.feature_importance:
            padding = 5     # Padding around the texts

            feature_importances = self.feature_importances
            max_feature_importances = max(feature_importances.tolist())

            img = Image.fromarray(np.zeros([height, width, 3], dtype=np.uint8), 'RGB')
            draw = ImageDraw.Draw(img)

            sorted_features = sorted(zip(event, feature_importances, range(len(event))), key=lambda x: x[1], reverse=True)
            positions = []

            for i,(feature,importance,feature_index) in enumerate(sorted_features):
                # The font size of this feature is relative to the ratio of this importante vs the most important feature
                ratio = (importance / max_feature_importances)
                font_size = max(int(self.font_size * ratio), 1)
                font = ImageFont.truetype("arial.ttf", font_size)

                text = f'{feature:.3f}'

                bbox = draw.textbbox((0, 0), text, font=font)
                text_width = bbox[2] - bbox[0]
                text_height = bbox[3] - bbox[1]

                placed = False
                for y in range(0, height - text_height, 1):
                    if placed:
                        break
                    for x in range(0, width - text_width, 1):
                        if not self.check_overlap(x, y, text_width, text_height, positions):
                            positions.append((x, y, text_width+padding, text_height+padding))
                            draw.text((x, y), text, fill=(255, 255, 255), font=font)
                            placed = True
                            break
                if not placed and unplaced is not None:
                    unplaced.append(feature_index)

            return img

        # SuperTML-EF
        else:

            cell_width = width // self.columns
            rows = math.ceil(len(event) / self.columns)
            cell_height = height // rows
            font = ImageFont.truetype("arial.ttf", self.font_size)
            img = Image.fromarray(
                np.zeros([height, width, 3], dtype=np.uint8),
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
        # Local generator: same order as the legacy global shuffle after
        # np.random.seed(random_seed), without reading or changing global state.
        np.random.RandomState(self.random_seed).shuffle(indices)

        # Split the data into training and testing sets
        if self.problem in ['supervised','classification']:
            model = RandomForestClassifier(random_state=self.random_seed, n_jobs=-1)
        else:
            model = RandomForestRegressor(random_state=self.random_seed, n_jobs=-1)

        # Fit the model
        model.fit(X[indices][:max_selection], y[indices][:max_selection])

        # Update the feature importances
        self.feature_importances = model.feature_importances_

    @staticmethod
    def _ef_cells(height, width, n_features, columns):
        """SuperTML-EF cell grid ``(rows, cell_width, cell_height)``; every cell needs a pixel."""
        rows = math.ceil(n_features / columns)
        cell_width = width // columns
        cell_height = height // rows
        if cell_width < 1 or cell_height < 1:
            raise ValueError(
                f"SuperTML-EF image_size ({height}, {width}) is too small for {rows}x{columns} nominal grid "
                f"(cell_width={cell_width}, cell_height={cell_height}). "
                f"{n_features} features need {rows} rows and {columns} columns."
            )
        return rows, cell_width, cell_height

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        if not self.feature_importance:
            # Before any state is stored: the cells would otherwise be empty and overlap.
            self._ef_cells(*self._canvas(), X.shape[1], math.ceil(math.sqrt(X.shape[1])))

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
            self.__dict__.pop("columns", None)
            self._coord_feature_names = None
            self._coord_state_available = False
            self._fit_variant = "VF"
            self._vf_feature_names = tuple(x.columns)
            self._vf_importance_estimator = (
                "random_forest_classifier"
                if self.problem in ["supervised", "classification"]
                else "random_forest_regressor"
            )
        else:
            # Calculate the number of columns
            self.columns = math.ceil(math.sqrt(X.shape[1]))
            self.__dict__.pop("feature_importances", None)
            self._coord_feature_names = tuple(x.columns)
            self._coord_state_available = True
            self._fit_variant = "EF"
            self._vf_feature_names = None
            self._vf_importance_estimator = None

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
        canvas = self._canvas()
        height = strict_int(canvas[0], "image_pixels", minimum=1)
        width = strict_int(canvas[1], "image_pixels", minimum=1)
        cols_attr = getattr(self, "columns", None)
        cols = strict_int(cols_attr, "columns", minimum=1)
        expected_cols = math.ceil(math.sqrt(d))
        if cols != expected_cols:
            raise RuntimeError(
                f"SuperTML-EF self.columns ({cols}) disagrees with ceil(sqrt({d}))={expected_cols}."
            )
        rows, cell_width, cell_height = self._ef_cells(height, width, d, cols)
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
            logical_shape=(height, width, 3),
            exported_shape=(height, width, 3),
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
                "remainder_right_pixels": width - (cols * cell_width),
                "remainder_bottom_pixels": height - (rows * cell_height),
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

    def _validate_vf_importances(self) -> np.ndarray:
        return self._validate_vf_importances_array(
            self.__dict__.get("feature_importances", None)
        )

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of SuperTML-EF nominal layout or SuperTML-VF importances."""
        from TINTOlib.utils.coordinates import (
            _InvalidCoordMetadata,
            copy_label,
            strict_int,
            validate_feature_names,
        )

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        fv = self.__dict__.get("_fit_variant", None)
        if fv is None:
            return {
                "method": "SuperTML",
                "transformer_type": transformer_type,
                "feature_names": None,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "fit_variant_unavailable",
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
                "variant": None,
                "grid_columns": None,
                "feature_importances": None,
                "feature_importances_source": None,
            }
        if type(fv) is not str or fv not in ("EF", "VF"):
            raise RuntimeError(f"Invalid SuperTML._fit_variant: {fv!r}.")
        raw_fi = getattr(self, "feature_importance", None)
        norm_fi = self._normalize_feature_importance_selector(raw_fi)
        if norm_fi is None:
            raise RuntimeError(
                "Invalid SuperTML.feature_importance flag (expected bool or exact 0/1 integer, "
                f"got {raw_fi!r})."
            )
        cfg_variant = "VF" if norm_fi else "EF"
        if fv != cfg_variant:
            raise RuntimeError(
                f"SuperTML configuration mismatch: fitted as variant {fv!r} but current "
                f"feature_importance={self.feature_importance!r} selects {cfg_variant!r}; "
                "refit the encoder."
            )
        variant = fv

        if variant == "VF":
            imp = self._validate_vf_importances()
            raw_vf_names = self.__dict__.get("_vf_feature_names", None)
            if raw_vf_names is not None:
                if not isinstance(raw_vf_names, (tuple, list)) or any(
                    isinstance(elem, _InvalidCoordMetadata) for elem in raw_vf_names
                ):
                    raise RuntimeError(
                        "Invalid SuperTML._vf_feature_names metadata."
                    )
                validated_names = validate_feature_names(
                    raw_vf_names, owner="SuperTML-VF", expected_len=int(imp.shape[0])
                )
                feature_names = tuple(copy_label(v) for v in validated_names)
            else:
                feature_names = None

            raw_est = self.__dict__.get("_vf_importance_estimator", None)
            if raw_est is None:
                imp_source = "unverified_or_legacy"
            elif type(raw_est) is str and raw_est in self._ALLOWED_VF_IMPORTANCE_ESTIMATORS:
                imp_source = raw_est
            else:
                raise RuntimeError(
                    f"Invalid SuperTML._vf_importance_estimator: {raw_est!r}."
                )
            return {
                "method": "SuperTML",
                "transformer_type": transformer_type,
                "feature_names": feature_names,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "not_applicable",
                "layout_unavailable_reason": "dynamic_observation_dependent_layout",
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
                "variant": "VF",
                "grid_columns": None,
                "feature_importances": imp,
                "feature_importances_source": imp_source,
            }

        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", False)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid SuperTML._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        if not flag_val:
            raw_cols = self.__dict__.get("columns", None)
            grid_cols = strict_int(raw_cols, "columns", minimum=1) if raw_cols is not None else None
            return {
                "method": "SuperTML",
                "transformer_type": transformer_type,
                "feature_names": None,
                "feature_regions": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "coord_state_unavailable",
                "intensity_bounds": None,
                "intensity_bounds_status": "not_applicable",
                "variant": "EF",
                "grid_columns": grid_cols,
                "feature_importances": None,
                "feature_importances_source": None,
            }

        df, meta = self._build_feature_regions_payload()
        return {
            "method": "SuperTML",
            "transformer_type": transformer_type,
            "feature_names": tuple(copy_label(v) for v in df["feature"]),
            "feature_regions": df,
            "spatial_metadata": meta,
            "grid_shape": tuple(int(v) for v in meta["logical_shape"]),
            "layout_status": "available",
            "layout_unavailable_reason": None,
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
            "variant": "EF",
            "grid_columns": int(meta["encoder_details"]["grid_columns"]),
            "feature_importances": None,
            "feature_importances_source": None,
        }

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        if self.feature_importance:
            importances = np.asarray(self.feature_importances)
            if importances.size and np.all(importances == 0):
                raise ValueError(
                    "SuperTML-VF cannot size the text because every feature importance is zero "
                    "(for example, a constant target or constant features in TRAIN). Refit on "
                    "informative data or use feature_importance=False (SuperTML-EF)."
                )
        else:
            # The canvas may have changed since fit: check before the first image is written.
            self._ef_cells(*self._canvas(), X.shape[1], self.columns)

        affected_samples = 0
        omitted = set()
        for i in range(X.shape[0]):
            unplaced = []
            image = self.__event2img(X[i], unplaced)
            if unplaced:
                affected_samples += 1
                omitted.update(unplaced)
            target = None if Y is None else Y[i]
            self._save_image(image,target,i)

        if affected_samples:
            self._warn_unplaced_features(x.columns, sorted(omitted), affected_samples, X.shape[0])

    def _warn_unplaced_features(self, columns, positions, affected_samples, n_samples):
        """Emit one bounded diagnostic per transform; it lists names, never values."""
        limit = 10
        names = ", ".join(str(columns[j]) for j in positions[:limit])
        if len(positions) > limit:
            names += f" and {len(positions) - limit} more"
        height, width = self._canvas()
        warnings.warn(
            f"SuperTML-VF: {affected_samples} of {n_samples} samples have values that do not fit "
            f"the {height}x{width} (height x width) image and were not drawn. Affected "
            f"features ({len(positions)}): {names}. Consider a larger `image_size` (height "
            "and width) or a smaller `font_size`.",
            UserWarning,
            stacklevel=4,
        )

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
