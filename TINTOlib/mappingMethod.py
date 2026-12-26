import os
from pathlib import Path
from typing import Any, Dict, Literal, Optional, Tuple, Union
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
       png_clip : None, 'auto' or tuple of (float, float), keyword-only, optional
           Fixed-scale clipping of the PNG output. ``None`` (default) keeps the
           historical rendering. ``'auto'`` uses the nominal bounds of an
           exact ``MinMaxScaler`` (its ``feature_range``) or exact ``LogScaler``
           ``(0.0, 1.0)``, and ``(0.0, 255.0)`` for ``IGTD``.
           A ``(lo, hi)`` tuple sets the bounds explicitly. The NPY raster is never
           clipped; active clipping is rejected with ``format='npy'``.
       png_channels : None or 1, keyword-only, optional
           Channels of the PNG files. ``None`` (default) writes the usual RGBA PNG. ``1``
           writes an 8-bit single-channel PNG (mode ``L``) whose pixels are the R channel
           of the usual one with the same settings. It needs a gray ``cmap`` such as
           ``'gray'``; other colormaps and ``cmap=None`` raise ``ValueError``. It also
           applies to the PNG of ``format='both'``; the NPY does not change. With
           ``format='npy'`` it raises ``ValueError``.
       target : int or str, keyword-only, optional
           Column to predict: its position (Python indexing, so ``0`` is the first
           column and ``-1`` the last) or its exact name. Default is ``-1``, the last
           column. An integer is always a position, also when the column names are
           integers. The column is removed from the features before preprocessing.
           Not used with ``problem='unsupervised'``, where every column is a feature.
           Changing it after ``fit`` requires fitting again.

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
        png_clip: Optional[Union[Literal["auto"], Tuple[float, float]]] = None,
        png_channels: Optional[int] = None,
        target: Union[int, str] = -1,
    ):
        super().__init__(
            problem=problem, verbose=verbose, transformer=transformer, format=format, target=target
        )
        self._features_mapping = None
        self._coord_layout_available = False
        self.cmap=cmap
        self.zoom=zoom
        if(self.cmap!=None and self.cmap not in plt.colormaps()):
            raise Exception('cmap must be in matplotlib colormaps')
        self.png_clip = self._validate_png_clip_config(
            format_val=self.format,
            png_clip=png_clip,
            transformer=self.transformer,
        )
        self.png_channels = self._validate_png_channels_config(self.format, png_channels, self.cmap)

    @staticmethod
    def _validate_png_channels_config(format_val, png_channels, cmap):
        """Canonical ``png_channels`` (``None`` or ``1``); ``1`` needs a gray ``cmap``."""
        from TINTOlib.utils.image_io import _check_png_channels, _require_gray_cmap

        channels = _check_png_channels(png_channels, format_val)
        if channels is not None:
            _require_gray_cmap(cmap)
        return channels

    def _resolve_default_png_nominal_bounds(self, transformer):
        from sklearn.preprocessing import MinMaxScaler
        from TINTOlib.utils.LogScaler import LogScaler
        from TINTOlib.utils.image_io import RasterScale

        if type(transformer) is MinMaxScaler:
            return RasterScale.from_bounds(transformer.feature_range).bounds
        if type(transformer) is LogScaler:
            return (0.0, 1.0)
        raise ValueError(
            f"png_clip='auto' cannot infer bounds for {type(self).__name__} "
            f"when transformer is {type(transformer).__name__ if transformer is not None else 'None'}; "
            "pass png_clip=(lo, hi) (automatic nominal bounds are inferred only for exact "
            "MinMaxScaler or LogScaler)."
        )

    def _validate_png_clip_config(self, *, format_val, png_clip, transformer):
        """Validate ``png_clip`` and return its canonical value.

        Canonical values are ``None`` (inactive), ``'auto'`` (nominal bounds of the
        method) and a ``(lo, hi)`` tuple of floats.
        """
        from TINTOlib.utils.image_io import RasterScale

        if png_clip is None:
            return None
        is_auto = type(png_clip) is str and png_clip == "auto"
        if not is_auto:
            if type(png_clip) is str:
                raise ValueError(
                    f"png_clip must be None, 'auto' or a (lo, hi) tuple (got the string {png_clip!r})."
                )
            if not isinstance(png_clip, tuple):
                raise TypeError(
                    "png_clip must be None, 'auto' or a (lo, hi) tuple "
                    f"(got {type(png_clip).__name__})."
                )
        if format_val == constants.npy_format:
            raise ValueError(
                f"png_clip={png_clip!r} cannot be combined with format='npy' "
                "(no PNG output is produced in 'npy' mode)."
            )
        if is_auto:
            self._resolve_default_png_nominal_bounds(transformer)
            return "auto"
        try:
            return RasterScale.from_bounds(png_clip).bounds
        except (TypeError, ValueError) as exc:
            raise type(exc)(f"Invalid png_clip bounds {png_clip!r}: {exc}") from exc

    @staticmethod
    def _png_clip_from_state(variables):
        """Express the PNG fields of a saved dictionary as a ``png_clip`` value.

        Current states store ``png_clip`` only. States written with the earlier
        unreleased form store a Python bool ``png_clip`` plus ``png_range``, and
        states without either field keep clipping inactive. The result is still
        to be validated by ``_validate_png_clip_config``.
        """
        if "png_clip" not in variables:
            if variables.get("png_range") is not None:
                raise ValueError(
                    "Invalid saved PNG state: 'png_range' is set but 'png_clip' is missing."
                )
            return None
        selector = variables["png_clip"]
        if type(selector) is bool:
            bounds = variables.get("png_range")
            if not selector:
                if bounds is not None:
                    raise ValueError(
                        "Invalid saved PNG state: 'png_range' is set while png_clip=False."
                    )
                return None
            if bounds is None:
                return "auto"
            if not isinstance(bounds, (tuple, list)):
                raise ValueError(
                    "Invalid saved PNG state: 'png_range' must be a (lo, hi) pair "
                    f"(got {type(bounds).__name__})."
                )
            return tuple(bounds)
        if "png_range" in variables and (selector is None or isinstance(selector, (str, tuple))):
            raise ValueError(
                "Invalid saved PNG state: a single-parameter 'png_clip' value cannot be "
                "combined with the 'png_range' field."
            )
        return selector

    def _resolve_png_bounds(self):
        """Return the effective ``(lo, hi)`` display bounds, or ``None`` when inactive."""
        canonical = self._validate_png_clip_config(
            format_val=self.format,
            png_clip=self.png_clip,
            transformer=self.transformer,
        )
        if canonical is None:
            return None
        if type(canonical) is str:
            return self._resolve_default_png_nominal_bounds(self.transformer)
        return canonical

    def _prepare_export_destination(self, folder):
        self._validate_format(self.format)
        self.png_clip = self._validate_png_clip_config(
            format_val=self.format,
            png_clip=self.png_clip,
            transformer=self.transformer,
        )
        self._validate_png_channels_config(
            self.format, getattr(self, "png_channels", None), self.cmap
        )
        return super()._prepare_export_destination(folder)

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._coord_layout_available = False

    def _legacy_fit_feature_labels(self):
        mapping = getattr(self, "_features_mapping", None)
        if isinstance(mapping, pd.DataFrame) and "feature" in mapping.columns and len(mapping) > 0:
            return tuple(mapping["feature"])
        return None

    def _clear_absent_loaded_layout_state(self, raw_variables: dict) -> None:
        if "_features_mapping" not in raw_variables:
            self._features_mapping = None

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        """Pre-mutation hook to validate/normalize a loaded pickle dictionary before setattr."""
        return variables

    def _on_load_overlay_failure(self) -> None:
        """Hook for a load that fails after the receiver has started to be overwritten."""

    def loadHyperparameters(self, filename='objs.pkl'):
        """Load saved hyperparameters from a trusted pickle file (single deserialization)."""
        from TINTOlib.utils.image_io import _load_hyperparameters_dict

        raw_variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in raw_variables:
            loaded_format = raw_variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        loaded_transformer = (
            raw_variables["transformer"] if "transformer" in raw_variables else self.transformer
        )

        loaded_png_clip = self._validate_png_clip_config(
            format_val=loaded_format,
            png_clip=self._png_clip_from_state(raw_variables),
            transformer=loaded_transformer,
        )
        # A state without the field gets None, never the receiver's value.
        loaded_png_channels = self._validate_png_channels_config(
            loaded_format,
            raw_variables.get("png_channels"),
            raw_variables["cmap"] if "cmap" in raw_variables else self.cmap,
        )

        variables = dict(self._normalize_loaded_hyperparameters(raw_variables))
        variables = self._normalize_loaded_s_metadata(
            variables, raw_variables=raw_variables
        )
        variables.pop("png_range", None)
        variables["png_clip"] = loaded_png_clip
        variables["png_channels"] = loaded_png_channels

        # Everything above only reads the receiver. From here on it is being overwritten.
        try:
            for key, val in variables.items():
                setattr(self, key, val)
            self.format = loaded_format
            self.__dict__.pop("png_range", None)
            from TINTOlib.utils.coordinates import check_persisted_coord_flag

            persisted_flag = check_persisted_coord_flag(variables, "_coord_layout_available")
            if persisted_flag is False:
                self._coord_layout_available = False
            else:
                loaded_fitted = bool(variables["_fitted"])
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

            if not self._coord_layout_available:
                self._clear_absent_loaded_layout_state(raw_variables)

            if self.verbose:
                print(f"Hyperparameters successfully loaded from {filename}.")
        except BaseException:
            self._on_load_overlay_failure()
            raise

    def _supports_npy_export(self) -> bool:
        return type(self)._img_to_file is MappingMethod._img_to_file

    def _supports_dual_export(self) -> bool:
        return type(self)._img_to_file is MappingMethod._img_to_file

    def _strict_npy_destination_guard(self) -> bool:
        return True

    def _npy_legacy_destination_compat(self) -> bool:
        return True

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

    def _build_coordinates_payload(self, *, preflight=None, projection_guard=None):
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
        if projection_guard is not None:
            projection_guard.mapping_header(getattr(self, "_features_mapping", None))
        validate_features_mapping_structure(self._features_mapping, owner=type(self).__name__)
        if projection_guard is not None:
            projection_guard.state_headers(self, len(self._features_mapping))
        if preflight is not None:
            logical_h, logical_w = self._get_logical_grid_shape()
            preflight(logical_h, logical_w, self.zoom, len(self._features_mapping))
        self._validate_coord_mapping_state()
        if preflight is None:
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

    def _coord02_query_payload(self):
        from TINTOlib.utils._coord_queries import validate_grid

        return self._build_coordinates_payload(preflight=validate_grid)

    @property
    def feature_names_(self) -> Tuple[object, ...]:
        """Defensive feature labels in effective fitted order."""
        coordinates, _ = self._coord02_query_payload()
        return tuple(coordinates["feature"])

    @property
    def layout_statistics_(self) -> Dict[str, Union[int, float]]:
        """Counts and occupancy of logical anchors, independent of raster values."""
        from TINTOlib.utils._coord_queries import layout_statistics

        coordinates, layout = self._coord02_query_payload()
        return layout_statistics(coordinates, layout)

    def _snapshot_mapping_layout(self) -> Dict[str, Any]:
        """Build all Family A1 spatial snapshot views from a single COORD payload pass."""
        from TINTOlib.utils._coord_queries import layout_statistics
        from TINTOlib.utils.coordinates import copy_label

        has_flag = hasattr(self, "_coord_layout_available")
        flag_val = getattr(self, "_coord_layout_available", True)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid {type(self).__name__}._coord_layout_available flag "
                f"(expected bool, got {type(flag_val).__name__})."
            )
        if has_flag and flag_val is False:
            return {
                "feature_names": None,
                "coordinates": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_statistics": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "coord_layout_unavailable",
            }

        coordinates, spatial_metadata = self._coord02_query_payload()
        feature_names = tuple(copy_label(v) for v in coordinates["feature"])
        grid_shape = tuple(int(v) for v in spatial_metadata["logical_shape"])
        stats = layout_statistics(coordinates, spatial_metadata)
        return {
            "feature_names": feature_names,
            "coordinates": coordinates,
            "spatial_metadata": spatial_metadata,
            "grid_shape": grid_shape,
            "layout_statistics": stats,
            "layout_status": "available",
            "layout_unavailable_reason": None,
        }

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of fitted mapping layout and metadata."""
        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        bundle = self._snapshot_mapping_layout()
        return {
            "method": type(self).__name__,
            "transformer_type": transformer_type,
            "feature_names": bundle["feature_names"],
            "coordinates": bundle["coordinates"],
            "spatial_metadata": bundle["spatial_metadata"],
            "grid_shape": bundle["grid_shape"],
            "layout_statistics": bundle["layout_statistics"],
            "layout_status": bundle["layout_status"],
            "layout_unavailable_reason": bundle["layout_unavailable_reason"],
            "intensity_bounds": None,
            "intensity_bounds_status": "not_applicable",
        }

    def get_feature_coordinates(
        self, feature: object, *, by: Literal["label", "index"] = "label"
    ) -> pd.DataFrame:
        """Return one COORD row by its typed label or fitted positional index."""
        from TINTOlib.utils._coord_queries import feature_positions, feature_selector

        key = feature_selector(feature, by)
        coordinates, _ = self._coord02_query_payload()
        return feature_positions(coordinates, feature, by, key)

    def get_pixel_features(
        self, row: int, column: int, *, space: Literal["logical", "exported"] = "logical"
    ) -> pd.DataFrame:
        """Return all anchors at a pixel, in fitted order."""
        from TINTOlib.utils._coord_queries import pixel_features, pixel_selector

        row, column = pixel_selector(row, column, space)
        coordinates, layout = self._coord02_query_payload()
        return pixel_features(coordinates, layout, row, column, space)

    def _coord02_relevance_for(self, coordinates):
        return None, "not_applicable"

    def get_image_mapping(
        self,
        image: np.ndarray,
        *,
        representation: Literal["native_scalar", "decoded_png8"],
        space: Literal["logical", "exported"],
        max_rows: int,
        region: Optional[Tuple[int, int, int, int]] = None,
        channel: Optional[int] = None,
        sample: Optional[pd.Series] = None,
        effective_sample: Optional[pd.Series] = None,
    ) -> Dict[str, object]:
        """Relate a caller-supplied raster to fitted anchors without rendering or inference."""
        from TINTOlib.utils._coord_queries import ImageQuery

        query = ImageQuery(image, representation, space, max_rows, region, channel, sample, effective_sample)
        coordinates, layout = self._build_coordinates_payload(preflight=query.check_layout)
        return query.result(coordinates, layout, self._coord02_relevance_for)

    def project_attributions(
        self,
        heatmap: np.ndarray,
        *,
        space: Literal["logical", "exported"],
        max_items: int,
        collision: Literal["residual", "uniform"] = "residual",
    ) -> Dict[str, object]:
        """Project a caller-aligned signed HW attribution map onto fitted anchors.

        Use logical or exported coordinates and an explicit budget of pixels
        plus features. Shared anchors go to the residual unless uniform sharing
        is requested. The result reports signed and absolute mass separately.
        """
        from TINTOlib.utils._attribution_projection import AttributionProjection

        projection = AttributionProjection(heatmap, space, max_items, collision)
        projection.check_encoder(self)
        coordinates, layout = self._build_coordinates_payload(
            preflight=projection.check_grid, projection_guard=projection
        )
        return projection.result(coordinates, layout)

    def _features_mapping_to_csv(self):
        """
        This method creates a csv file with the names of each column and its position on the image
        Returns:

        """
        if self._active_capture() is not None:
            return  # transform_to_arrays() writes nothing
        if self.format == constants.both_format:
            from TINTOlib.utils.image_io import _atomic_new_group

            filepath = self._validate_dual_relpath(
                "features_positions.csv", require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _atomic_new_group(
                [(filepath, lambda p: self._features_mapping.to_csv(p, index=False))]
            )
            self._register_dual_artifact(filepath)
        elif self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_standalone

            filepath = self._validate_npy_relpath(
                "features_positions.csv", require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _write_standalone(
                filepath, lambda p: self._features_mapping.to_csv(p, index=False), overwrite=True
            )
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

        bounds = self._resolve_png_bounds() if self.png_clip is not None else None
        image_matrix = _validate_native_dual(image_matrix, self.zoom)
        if self.zoom != 1:
            image_matrix = np.repeat(
                np.repeat(image_matrix, self.zoom, axis=0), self.zoom, axis=1
            )
        _write_native_pair(
            image_matrix, png_file, npy_file, cmap=self.cmap, png_bounds=bounds,
            png_channels=getattr(self, "png_channels", None),
        )

    def _img_to_file(self,image_matrix,file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return

        if(self.zoom!=1):
            image_matrix = np.repeat(np.repeat(image_matrix, self.zoom, axis=0), self.zoom, axis=1)


        if(self.format=='npy'):
            from TINTOlib.utils.image_io import _write_mapping_npy

            _write_mapping_npy(image_matrix.astype(np.float64), file)
        elif self.png_clip is not None or getattr(self, "png_channels", None) is not None:
            from TINTOlib.utils.image_io import _write_native_png

            bounds = self._resolve_png_bounds()
            _write_native_png(
                image_matrix, file, cmap=self.cmap, png_bounds=bounds,
                png_channels=getattr(self, "png_channels", None),
            )
        else:
            plt.imsave(file, image_matrix, cmap=self.cmap, format=self.format)