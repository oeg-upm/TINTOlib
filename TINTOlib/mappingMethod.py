import os
from pathlib import Path
from typing import Optional, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from TINTOlib.abstractImageMethod import AbstractImageMethod
import TINTOlib.utils.constants as constants

###########################################################
################    MappingMethod    ##############################
###########################################################

default_format='png'
default_zoom=1

class MappingMethod(AbstractImageMethod):
    """
       MappingMethod: Abstract class that group similar functionality about mapping methods. Mapping methods are those that assign a pixel to each feature like
       TINTO,IGTD,REFINED,FOTOMIC and DEEPINSIGHT. This class inherits from AbstractImageMethod.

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
       format : str, optional
           Output format: 'png' (default, matplotlib image with cmap), 'npy' (float64 raster),
           or 'both' (paired legacy PNG in ``png/`` and float64 NPY in ``npy/`` from a single
           rasterization, with ``image_exports.csv`` manifest).
       cmap : str, optional
           color map to use with matplotlib.
       png_clip : bool, keyword-only, optional
           If True, render PNG outputs on fixed nominal bounds with explicit
           clipping instead of matplotlib per-image autoscale. Default is False
           (exact legacy behavior). Forbidden with ``format='npy'``.
       png_range : tuple of (float, float), keyword-only, optional
           Explicit nominal ``(lo, hi)`` display bounds for PNG rendering when
           ``png_clip=True`` (forbidden when ``png_clip=False``). When omitted
           with ``png_clip=True``, inferred only from exact ``MinMaxScaler``,
           exact ``LogScaler``, or ``(0.0, 255.0)`` for ``IGTD``.

       Attributes:
       ----------
       error_pos : bool
           Indicates overlap of characteristic pixels during image creation.
       """
    def __init__(
        self,
        problem,
        verbose=False,
        transformer=None,
        format=default_format,
        zoom=default_zoom,
        cmap=None,
        *,
        png_clip: bool = False,
        png_range: Optional[Tuple[float, float]] = None,
    ):
        super().__init__(problem=problem, verbose=verbose, transformer=transformer,format=format)
        self._features_mapping = None
        self._coord_layout_available = False
        self.cmap=cmap
        self.zoom=zoom
        if(self.cmap!=None and self.cmap not in plt.colormaps()):
            raise Exception('cmap must be in matplotlib colormaps')
        canonical_range = self._validate_png_clip_config(
            format_val=self.format,
            png_clip=png_clip,
            png_range=png_range,
            transformer=self.transformer,
        )
        self.png_clip = png_clip
        self.png_range = canonical_range

    def _resolve_default_png_nominal_bounds(self, transformer):
        from sklearn.preprocessing import MinMaxScaler
        from TINTOlib.utils.LogScaler import LogScaler
        from TINTOlib.utils.image_io import RasterScale

        if type(transformer) is MinMaxScaler:
            return RasterScale.from_bounds(transformer.feature_range).bounds
        if type(transformer) is LogScaler:
            return (0.0, 1.0)
        raise ValueError(
            f"png_clip=True requires explicit png_range=(lo, hi) for {type(self).__name__} "
            f"when transformer is {type(transformer).__name__ if transformer is not None else 'None'} "
            "(automatic nominal bounds are inferred only for exact MinMaxScaler or LogScaler)."
        )

    def _validate_png_clip_config(self, *, format_val, png_clip, png_range, transformer):
        from TINTOlib.utils.image_io import RasterScale, _strict_bool

        _strict_bool(png_clip, "png_clip")
        if not png_clip:
            if png_range is not None:
                raise ValueError(
                    "png_range cannot be set when png_clip=False; "
                    "set png_clip=True to enable fixed-bounds PNG clipping."
                )
            return None
        if format_val == constants.npy_format:
            raise ValueError(
                "png_clip=True cannot be combined with format='npy' "
                "(no PNG output is produced in 'npy' mode)."
            )
        if png_range is not None:
            return RasterScale.from_bounds(png_range).bounds
        self._resolve_default_png_nominal_bounds(transformer)
        return None

    def _resolve_png_bounds(self):
        canonical = self._validate_png_clip_config(
            format_val=self.format,
            png_clip=self.png_clip,
            png_range=self.png_range,
            transformer=self.transformer,
        )
        if not self.png_clip:
            return None
        if canonical is not None:
            return canonical
        return self._resolve_default_png_nominal_bounds(self.transformer)

    def _prepare_export_destination(self, folder):
        self._validate_format(self.format)
        canonical_range = self._validate_png_clip_config(
            format_val=self.format,
            png_clip=self.png_clip,
            png_range=self.png_range,
            transformer=self.transformer,
        )
        self.png_range = canonical_range
        return super()._prepare_export_destination(folder)

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        """Pre-mutation hook to validate/normalize a loaded pickle dictionary before setattr."""
        return variables

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.image_io import _load_hyperparameters_dict

        variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in variables:
            loaded_format = variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        loaded_png_clip = variables["png_clip"] if "png_clip" in variables else False
        loaded_png_range = variables["png_range"] if "png_range" in variables else None
        loaded_transformer = (
            variables["transformer"] if "transformer" in variables else self.transformer
        )

        canonical_range = self._validate_png_clip_config(
            format_val=loaded_format,
            png_clip=loaded_png_clip,
            png_range=loaded_png_range,
            transformer=loaded_transformer,
        )

        variables = self._normalize_loaded_hyperparameters(variables)

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format
        self.png_clip = loaded_png_clip
        self.png_range = canonical_range
        from TINTOlib.utils.coordinates import check_persisted_coord_flag

        persisted_flag = check_persisted_coord_flag(variables, "_coord_layout_available")
        if persisted_flag is False:
            self._coord_layout_available = False
        else:
            raw_fitted = variables.get("_fitted", False)
            loaded_fitted = isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)
            raw_map = variables.get("_features_mapping")
            loaded_has_map = (
                isinstance(raw_map, pd.DataFrame)
                and len(raw_map) > 0
                and all(c in raw_map.columns for c in ("feature", "row", "column"))
            )
            loaded_has_zoom = "zoom" in variables
            self._coord_layout_available = bool(
                loaded_fitted
                and loaded_has_map
                and loaded_has_zoom
                and self._coord_loaded_state_complete(variables)
            )

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")

    def _supports_npy_export(self) -> bool:
        return type(self)._img_to_file is MappingMethod._img_to_file

    def _supports_dual_export(self) -> bool:
        return type(self)._img_to_file is MappingMethod._img_to_file

    def _build_features_mapping(self, features, features_positions):
        """
        This method builds a dataframe with the name of each column and its position on the image
        Args:
            features: Features Names
            features_positions: Pixel for each feature

        Returns:

        """
        self._features_mapping = pd.DataFrame(
            {"feature": features, "row": features_positions[:, 0], "column": features_positions[:, 1]})
        self._coord_layout_available = True

    def _coord_loaded_state_complete(self, variables) -> bool:
        """Verify subclass-specific learned layout fields are present in loaded pickle dict."""
        return True

    def _get_logical_grid_shape(self) -> Tuple[int, int]:
        raise RuntimeError(
            f"{type(self).__name__} does not define a logical grid shape for coordinates_."
        )

    def _get_collision_rule(self) -> str:
        return "none"

    def _get_blur_metadata(self) -> dict:
        return {
            "blur_requested": False,
            "blur_active": False,
            "blur_mode": "none",
            "blur_radius_logical": None,
            "blur_parameters": None,
            "blur_support_semantics": "none",
        }

    def _validate_coord_mapping_state(self) -> None:
        """Validate subclass-specific layout integrity before building coordinates_."""
        return None

    def _build_coordinates_payload(self):
        from TINTOlib.utils.coordinates import (
            build_mapping_coordinates_and_metadata,
            is_flag_strict_true,
            validate_features_mapping_structure,
        )

        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)
        if not is_flag_strict_true(self, "_coord_layout_available", default_if_absent=True):
            raise RuntimeError(
                f"Spatial layout metadata is incomplete, invalidated, or unavailable for {type(self).__name__} "
                "(e.g., incomplete/vetoed loaded state); refit the encoder before querying coordinates_."
            )
        validate_features_mapping_structure(self._features_mapping, owner=type(self).__name__)
        self._validate_coord_mapping_state()
        logical_h, logical_w = self._get_logical_grid_shape()
        blur_meta = self._get_blur_metadata()
        return build_mapping_coordinates_and_metadata(
            encoder_name=type(self).__name__,
            features_mapping=self._features_mapping,
            logical_height=logical_h,
            logical_width=logical_w,
            zoom=self.zoom,
            collision_rule=self._get_collision_rule(),
            **blur_meta,
        )

    @property
    def coordinates_(self) -> pd.DataFrame:
        """Read-only defensive DataFrame mapping each original feature to its learned anchor pixel."""
        df, _ = self._build_coordinates_payload()
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing logical/exported grid geometry and layout semantics."""
        _, meta = self._build_coordinates_payload()
        return meta

    def _features_mapping_to_csv(self):
        """
        This method creates a csv file with the names of each column and its position on the image
        Returns:

        """
        if self.format == constants.both_format:
            from TINTOlib.utils.image_io import _atomic_group

            filepath = self._validate_dual_relpath(
                "features_positions.csv", require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _atomic_group(
                [(filepath, lambda p: self._features_mapping.to_csv(p, index=False))],
                overwrite=False,
            )
            self._register_dual_artifact(filepath)
        else:
            filepath = os.path.join(self.folder, "features_positions.csv")
            self._features_mapping.to_csv(filepath, index=False)

    def _get_features_mapping(self, features=None, columns_names=True):
        """
        This method return the positions in the image for the features specified.
        Args:
            features: List of features to get its positions
            columns_names: Indicate if input is a list of feature names or features positions on dataset

        Returns:
            dataframe of features positions
        """
        if (self._fitted == True and not self._features_mapping is None):
            if(features == None):
                return self._features_mapping
            else:
                if(columns_names):
                    return self._features_mapping[self._features_mapping.iloc[:,0].isin(features)]
                else:
                    return self._features_mapping.iloc[features]

    def _img_to_files(self, image_matrix, png_file, npy_file):
        from TINTOlib.utils.image_io import _validate_native_dual, _write_native_pair

        bounds = self._resolve_png_bounds() if self.png_clip else None
        image_matrix = _validate_native_dual(image_matrix, self.zoom)
        if self.zoom != 1:
            image_matrix = np.repeat(
                np.repeat(image_matrix, self.zoom, axis=0), self.zoom, axis=1
            )
        _write_native_pair(
            image_matrix, png_file, npy_file, cmap=self.cmap, png_bounds=bounds
        )

    def _img_to_file(self,image_matrix,file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return

        if(self.zoom!=1):
            image_matrix = np.repeat(np.repeat(image_matrix, self.zoom, axis=0), self.zoom, axis=1)


        if(self.format=='npy'):
            np.save(file, image_matrix.astype(np.float64))
        elif self.png_clip:
            from TINTOlib.utils.image_io import _write_native_png

            bounds = self._resolve_png_bounds()
            _write_native_png(image_matrix, file, cmap=self.cmap, png_bounds=bounds)
        else:
            plt.imsave(file, image_matrix, cmap=self.cmap, format=self.format)