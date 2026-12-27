from abc import abstractmethod
from typing import Any, Dict, Literal, Optional, Tuple, Union
import numpy as np
import pandas as pd
from TINTOlib.utils.assigner import AssignerFactory
import TINTOlib.utils.constants as constants
from TINTOlib.utils.image_size import check_loaded_shape, joined_shape
from TINTOlib.utils.relocate_metric import (
    normalize_relocate_metric,
    require_active_relocate_for_metric,
)
from TINTOlib.utils.relocate import (
    _DEFAULT_ALGORITHM_OPT,
    _canonical_feature_order,
    _warn_canvas_too_small,
    normalize_param_relocate_and_opt,
)
from TINTOlib.mappingMethod import MappingMethod
from sklearn.preprocessing import MinMaxScaler

###########################################################
################    ParamImageMethod    ##############################
###########################################################

default_random_seed = 1
default_zoom=1
default_cmap = 'gray'  # Default cmap image output
group_methods_allowed=[constants.avg_option,constants.relevance_option]
opt_algorithms_allowed=[constants.linear_sum_assigner,constants.greedy_assigner]
assigners_allowed=[constants.bin_assigner,constants.bin_digitize_assigner,constants.quantile_assigner,constants.pixel_centroids_assigner]

class ParamImageMethod(MappingMethod):
    """
       MappingMethod: Abstract class that group similar functionality about mapping parametric methods. Mapping parametric methods are those that assign a pixel to each feature using
        an extraction features coordinates process following by a mapping process like FOTOMIC and DEEPINSIGHT. This class inherits from MappingMethod and AbstractImageMethod.

       Parameters:
       ----------
       dim : int
           Order size for a square matrix image. Encoders with a rectangular canvas
           pass None and then set ``_image_shape`` to (height, width).
       problem : str, optional
           The type of problem, defining how the images are grouped.
           Default is 'classification'. Valid values: ['classification', 'unsupervised', 'regression'].
      transformer : CustomTransformer, optional
           Preprocessing transformations like scaling, normalization,etc.
           Default is LogScaler custom transformer.
           Valid: Scikit Learn transformers or custom implementation using inheritance over CustomTransformer class.
       verbose : bool, optional
           Show execution details in the terminal.
           Default is False. Valid values: [True, False].
       assignment_method : str, optional
           Using to apply different techniques to mapping features with pixels. Default is 'bin'.
       relocate : {'lsa', 'greedy'} or None, optional
           Canonical feature-to-pixel relocation selector. ``None`` (default)
           disables additional relocation (using internal ``'lsa'`` when the
           initial assigner optimizes). Legacy boolean values are accepted
           exclusively via the transitional compatibility layer.
       algorithm_opt : str, optional
           Transitional legacy parameter preserved for backward compatibility
           with historical calls (including independent initial-assignment
           optimization when ``relocate`` is ``None``/``False``). Not part of
           the new canonical API.
       group_method : str, optional
           Using to apply different techniques to calculate pixels values that share multiples features. Default is 'avg'.
       zoom : int, optional
            Multiplication factor determining the size of the saved image relative to the original size.
            Default is 1. Valid values: integer > 0.
       format : str, optional
           Output format: 'png' (default, matplotlib image with cmap), 'npy' (float64 raster),
           or 'both' (paired legacy PNG in ``png/`` and float64 NPY in ``npy/`` with
           ``image_exports.csv`` manifest).
       cmap : str, optional
           color map to use with matplotlib.
           Default is gray
       random_seed : int, optional
           Seed for reproducibility.
           Default is 1. Valid values: integer.
       png_clip : None, 'auto' or tuple of (float, float), keyword-only, optional
           Fixed-scale clipping of the PNG output. ``None`` (default) keeps the
           historical rendering. ``'auto'`` uses the nominal bounds of an
           exact ``MinMaxScaler`` (its ``feature_range``) or exact ``LogScaler``
           ``(0.0, 1.0)``.
           A ``(lo, hi)`` tuple sets the bounds explicitly. The NPY raster is never
           clipped; active clipping is rejected with ``format='npy'``.
       relocate_metric : None, str or ('minkowski', p), keyword-only, optional
           Geometric cost of the displacement made when ``relocate`` is active
           (only the features that share a pixel with a more relevant one move).
           ``None`` (default) keeps the native cost, the relevance-weighted
           Manhattan distance. Valid values: ``"manhattan"``, ``"euclidean"``,
           ``"sqeuclidean"`` (squared cost, not a strict metric), ``"chebyshev"``
           or the tuple ``("minkowski", p)`` with a real ``1 <= p <= 64``
           (``p=1`` and ``p=2`` become ``"manhattan"`` and ``"euclidean"``; the
           bound 64 is an API policy and is not exactly Chebyshev). The
           relevance weight multiplies the chosen distance once. Only this cost
           changes: the projection, the initial assignment, the selection of the
           displaced features and their weights do not. A metric other than
           ``None`` with ``relocate`` inactive raises ``ValueError``. It is a fit
           setting, not a record of the layout: ``transform`` does not use it and
           changing it after ``fit`` changes nothing until the next ``fit``.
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
       """
    def __init__(self,
            dim,
            problem=None,
            transformer=None,
            verbose=None,
            assignment_method=constants.bin_assigner,
            relocate: Optional[Literal["lsa", "greedy"]] = None,
            algorithm_opt=_DEFAULT_ALGORITHM_OPT,
            group_method=constants.avg_option,
            zoom=default_zoom,
            format=constants.png_format,
            cmap=default_cmap,
            random_seed=default_random_seed,
            *,
            png_clip: Optional[Union[Literal["auto"], Tuple[float, float]]] = None,
            relocate_metric=None,
            png_channels: Optional[int] = None,
            target: Union[int, str] = -1,
    ):
        if (assignment_method not in assigners_allowed):
            raise ValueError(f"Algorithm_rd parameter must be in {assigners_allowed}")

        relocate_mode, effective_opt = normalize_param_relocate_and_opt(
            relocate,
            algorithm_opt,
            allow_legacy_bool=True,
            context=type(self).__name__,
        )

        if (group_method not in group_methods_allowed):
            raise ValueError(f"Group method must be in {group_methods_allowed}")

        super().__init__(
            problem=problem,
            verbose=verbose,
            transformer=transformer,
            format=format,
            zoom=zoom,
            cmap=cmap,
            png_clip=png_clip,
            png_channels=png_channels,
            target=target,
        )
        # Checked after every pre-existing configuration error and before any new state is stored.
        canonical_metric = normalize_relocate_metric(
            relocate_metric, context=f"{type(self).__name__}.relocate_metric"
        )
        require_active_relocate_for_metric(relocate_mode, canonical_metric, context=type(self).__name__)
        self._image_dim = dim
        self._image_shape = None  # (height, width), only for a non-square canvas
        self._algorithm_opt = effective_opt
        self._random_seed = random_seed
        self._assignment_method = assignment_method
        self._relocate = relocate_mode
        self._relocate_metric = canonical_metric
        self._group_method=group_method


    def _set_canvas(self, side, shape) -> None:
        """Store the canvas: a square ``side`` (as before image_size) or a rectangle."""
        self._image_dim = side
        self._image_shape = shape

    def _canvas_dim(self):
        """The canvas as the assigners take it: an int (square) or (height, width)."""
        if self._image_dim is None:
            shape = self.__dict__.get("_image_shape")
            if shape is not None:
                return shape
        return self._image_dim

    def _relocate_for_fit(self, x):
        """``relocate`` to apply to this TRAIN set, without changing the encoder.

        An explicit value is returned as stored. When the caller omitted it, the choice
        is made again on every fit: ``'lsa'`` if the configuration and data admit it,
        otherwise ``None``. A ``relocate_metric`` asks for ``'lsa'`` in any case.
        """
        if not self.__dict__.get("_relocate_omitted", False):
            return self._relocate
        if getattr(self, "_relocate_metric", None) is not None:
            return constants.linear_sum_assigner
        return constants.linear_sum_assigner if self._relocate_admitted(x) else None

    def _relocate_canvas(self):
        """Canvas ``(height, width)`` if omitted relocation only needs enough pixels, else None."""
        dim = self._canvas_dim()
        sides = dim if isinstance(dim, tuple) else (dim, dim)
        try:
            height, width = (int(side) for side in sides)
        except (TypeError, ValueError):
            return None
        return height, width

    def _relocate_admitted(self, x) -> bool:
        """Whether omitted relocation can be applied: at most one feature per pixel."""
        canvas = self._relocate_canvas()
        return canvas is not None and x.shape[1] <= canvas[0] * canvas[1]

    def _warn_if_only_pixels_are_missing(self, x) -> None:
        """Warn, once per fit, when omitted relocation is not applied only for lack of pixels."""
        if not self.__dict__.get("_relocate_omitted", False):
            return
        if getattr(self, "_relocate_metric", None) is not None:
            return
        canvas = self._relocate_canvas()
        if canvas is not None and x.shape[1] > canvas[0] * canvas[1]:
            _warn_canvas_too_small(type(self).__name__, x.shape[1], *canvas)

    def _resolve_relocate_metric(self, relocate_mode):
        """Validate the stored ``relocate_metric`` against the canonical ``relocate`` mode, without mutating."""
        metric = normalize_relocate_metric(
            getattr(self, "_relocate_metric", None),
            context=f"{type(self).__name__}.relocate_metric",
        )
        require_active_relocate_for_metric(relocate_mode, metric, context=type(self).__name__)
        return metric

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """
               Mapping each feature with a pixel in a image with a specific size. The final matrix is assigned to class variable to use later in transform process.
               Args:
                   x: independent variables set (features)
                   y: class variable

               Returns:

               """
        relocate_mode, effective_opt = normalize_param_relocate_and_opt(
            self._relocate_for_fit(x),
            self._algorithm_opt,
            allow_legacy_bool=True,
            context=type(self).__name__,
        )
        # Validate the metric before this method mutates anything: an invalid selector leaves the state untouched.
        relocate_metric = self._resolve_relocate_metric(relocate_mode)
        # Only here: DeepInsight also asks _relocate_for_fit before calling this method.
        self._warn_if_only_pixels_are_missing(x)
        self._relocate = relocate_mode
        self._algorithm_opt = effective_opt
        self._relocate_metric = relocate_metric

        # Relocation needs one pixel per feature: fail before any feature extraction or solver.
        if self._relocate is not None:
            dim = self._canvas_dim()
            if isinstance(dim, np.integer):
                dim = int(dim)  # a narrow NumPy integer would overflow when squared
            height, width = dim if isinstance(dim, tuple) else (dim, dim)
            if x.shape[1] > height * width:
                raise ValueError(
                    f"CAPACITY_EXCEEDED: F={x.shape[1]} features exceed "
                    f"P={height * width} pixels (dim={dim}) "
                    f"with relocate={self._relocate!r}."
                )

        from TINTOlib.utils._coord_queries import relevance_provenance

        self._coord02_relevance_provenance = None
        x_transposed = x.T
        self._features_coord=self._get_features_coords(x_transposed)
        computed_relevance = self._relocate is not None or self._group_method == constants.relevance_option
        if computed_relevance:
            self._features_relevance = self._compute_relevance(x,self._features_coord)

        # Mapping features coordinates with image
        self._mapping_features(x)
        self._build_features_mapping(x.columns,self._features_positions)
        if computed_relevance:
            self._coord02_relevance_provenance = relevance_provenance(self._relocate, self._group_method)

    def _mapping_features(self,x):
        relocate_mode, effective_opt = normalize_param_relocate_and_opt(
            self._relocate,
            self._algorithm_opt,
            allow_legacy_bool=True,
            context=type(self).__name__,
        )
        self._relocate = relocate_mode
        self._algorithm_opt = effective_opt

        assigner = AssignerFactory.get_assigner(self._assignment_method,
                                                algorithm=self._algorithm_opt)
        if (
            effective_opt == constants.greedy_assigner
            and self._assignment_method == constants.pixel_centroids_assigner
        ):
            self._bind_native_greedy_seed(assigner)
        self._features_positions = assigner.assign(self._features_coord, self._canvas_dim())
        if (self._relocate is not None):
            if (self._duplicated(self._features_positions)):
                optimizer = AssignerFactory.get_assigner(
                    constants.relevance_assigner,
                    algorithm=self._algorithm_opt,
                    relocate_metric=getattr(self, "_relocate_metric", None),
                )
                if effective_opt == constants.greedy_assigner:
                    self._bind_native_greedy_seed(optimizer)
                optimizer._bind_feature_order(_canonical_feature_order(x))
                self._features_positions = optimizer.assign(np.hstack((self._features_positions,self._features_relevance)), self._canvas_dim())

    def _bind_native_greedy_seed(self, assigner):
        # Fotomics' FFT path historically accepted and ignored undocumented seed values.
        legacy_fotomics = any(
            base.__module__ == "TINTOlib.fotomics" and base.__qualname__ == "Fotomics"
            for base in type(self).__mro__
        )
        assigner._bind_greedy_seed(
            getattr(self, "_random_seed", default_random_seed), allow_legacy_seed=legacy_fotomics
        )

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        out = dict(variables)
        raw_relocate = out.get("_relocate", None)
        raw_opt = out["_algorithm_opt"] if "_algorithm_opt" in out else _DEFAULT_ALGORITHM_OPT
        relocate_mode, effective_opt = normalize_param_relocate_and_opt(
            raw_relocate,
            raw_opt,
            allow_legacy_bool=True,
            context=type(self).__name__,
        )
        out["_relocate"] = relocate_mode
        out["_algorithm_opt"] = effective_opt
        # A missing key is an explicit None: the receiver's metric is never inherited.
        loaded_metric = normalize_relocate_metric(
            out["_relocate_metric"] if "_relocate_metric" in out else None,
            context=f"{type(self).__name__}.relocate_metric",
        )
        require_active_relocate_for_metric(relocate_mode, loaded_metric, context=type(self).__name__)
        out["_relocate_metric"] = loaded_metric
        # States saved before image_size are square: never inherit the receiver's rectangle.
        out["_image_shape"] = check_loaded_shape(out.get("_image_shape"), type(self).__name__)
        from TINTOlib.utils._coord_queries import loaded_relevance_provenance

        out["_coord02_relevance_provenance"] = loaded_relevance_provenance(variables)
        if isinstance(getattr(type(self), "relocate", None), property):
            out.pop("relocate", None)  # '_relocate' is the persisted value
        # States saved before 1.4.3 carry no flag: their value stays explicit on refit.
        out["_relocate_omitted"] = bool(out.pop("_relocate_omitted", False))
        return out

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._coord02_relevance_provenance = None

    def _clear_absent_loaded_layout_state(self, raw_variables: dict) -> None:
        super()._clear_absent_loaded_layout_state(raw_variables)
        for key in ("_features_coord", "_features_positions", "_features_relevance"):
            if key not in raw_variables:
                setattr(self, key, None)

    def _on_load_overlay_failure(self) -> None:
        # A partially overwritten receiver loses its certified relevance view; a rejected load keeps it.
        self._coord02_relevance_provenance = None

    def _coord02_relevance_for(self, coordinates):
        from TINTOlib.utils._coord_queries import provenance_matches, relevance_values

        marker = getattr(self, "_coord02_relevance_provenance", None)
        if not provenance_matches(marker, self._relocate, self._group_method):
            return None, "unavailable"
        return relevance_values(getattr(self, "_features_relevance", None), len(coordinates)), "available"

    @property
    def feature_relevance_(self) -> Optional[pd.DataFrame]:
        """Defensive weights from a certified fit, or None for an available layout without them."""
        coordinates, _ = self._coord02_query_payload()
        values, _ = self._coord02_relevance_for(coordinates)
        if values is None:
            return None
        result = coordinates[["feature_index", "feature"]].copy()
        result["encoder_relevance"] = values
        return result

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of fitted layout and certified encoder relevance."""
        from TINTOlib.utils.coordinates import copy_label

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        bundle = self._snapshot_mapping_layout()
        if bundle["layout_status"] == "available":
            values, rel_status = self._coord02_relevance_for(bundle["coordinates"])
            if values is not None and rel_status == "available":
                feature_relevance = pd.DataFrame(
                    {
                        "feature_index": bundle["coordinates"]["feature_index"].to_numpy(
                            dtype=np.int64, copy=True
                        ),
                        "feature": pd.Series(
                            [copy_label(v) for v in bundle["coordinates"]["feature"]],
                            dtype=object,
                        ),
                        "encoder_relevance": np.array(values, dtype=np.float64, copy=True),
                    }
                )
                feature_relevance_status = "available"
            else:
                feature_relevance = None
                feature_relevance_status = "unavailable"
        else:
            feature_relevance = None
            feature_relevance_status = "unavailable"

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
            "feature_relevance": feature_relevance,
            "feature_relevance_status": feature_relevance_status,
        }


    def _duplicated(self, features_positions):
        """

        Args:
            features_positions: array with pixels positions by feature

        Returns:
            Boolean indicating if features positions are duplicated
        """
        df_feature_pos = pd.DataFrame(features_positions)
        return df_feature_pos.duplicated().any()



    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """

        Args:
            x: Pandas Dataframe with feature tabular data
            y: Pandas Dataframe with class tabular data

        """
        imgs_coord = self._calculate_pixels_values(x)
        # Create and Save Images
        self._create_images(imgs_coord, y)
        self._features_mapping_to_csv()


    def _calculate_pixels_values(self,x):
        """
        Calls the specified method for calculating the value of each pixel.
        Args:
            x: Dataset

        Returns:
            imgs_coord: Matrix with pixel values by averaging features values
        """
        if self._group_method == constants.avg_option:
            return self._avg_features_by_pixels(x)
        elif self._group_method == constants.relevance_option:
            return self._rev_features_by_pixels(x)
        else:
            return self._avg_features_by_pixels(x)


    def _avg_features_by_pixels(self,x):
        """
        Calculate the pixel values by averaging features values that correspond to each pixel
        Args:
            x: Dataset

        Returns:
            imgs_coord: Matrix with pixel values by averaging features values
        """
        imgs_coord = (pd.DataFrame(np.vstack((self._features_positions.T,x)).T)
                      .groupby([0, 1], as_index=False).mean())
        return imgs_coord

    def _rev_features_by_pixels(self,x):
        """
        Calculate the pixel values by relevance weighted average of the features values
        Args:
            x:Dataset

        Returns:
            pixel_values: Dataframe with pixel values calculated and its positions
        """
        features_info=np.hstack((self._features_positions, self._features_relevance))
        features_dot_rev=(x.T)*(features_info[:,2].reshape(-1,1))
        rev_sum = (pd.DataFrame(features_info).groupby([0, 1], as_index=False).transform('sum')).to_numpy()
        features_rev=features_dot_rev/rev_sum
        pixels_values=(pd.DataFrame(np.hstack((self._features_positions, features_rev))).groupby([0, 1], as_index=False).sum())
        return pixels_values


    def _create_images(self,imgs_coord,y):
        """
        Create images matrix by fill the pixel coordinates without feature assigned to 0. In other case, fill the calculate value. Save the image file and create
        csv file.
        Args:
            imgs_coord: Matrix with pixel values by averaging features values
            y: class variable

        Returns:

        """
        canvas = joined_shape(self._image_dim, self.__dict__.get("_image_shape"))
        for m in range(2,imgs_coord.shape[1]):
            i=m-2
            img=np.zeros(canvas)
            img[imgs_coord[0].astype(int),imgs_coord[1].astype(int)]=imgs_coord[m]
            
            # Support unsupervised problems
            target = None if y is None else y.iloc[i]
            self._save_image(img, target, i)

    @abstractmethod
    def _get_features_coords(self,x):
        raise NotImplementedError("Subclasses must implement _fit_alg.")

    @abstractmethod
    def _compute_relevance(self, x=None,features_coord=None):
        raise NotImplementedError("Subclasses must implement _compute_relevance.")

    def _coord_loaded_state_complete(self, variables) -> bool:
        if not (
            "_image_dim" in variables
            and "_features_positions" in variables
            and variables["_features_positions"] is not None
            and "_group_method" in variables
        ):
            return False
        gm = variables["_group_method"]
        if gm not in (constants.avg_option, constants.relevance_option):
            return False
        if gm == constants.relevance_option:
            return (
                "_features_relevance" in variables
                and variables["_features_relevance"] is not None
            )
        return True

    def _get_logical_grid_shape(self) -> Tuple[int, int]:
        from TINTOlib.utils.coordinates import strict_int

        shape = self.__dict__.get("_image_shape")
        if self._image_dim is None and shape is not None:
            height = strict_int(shape[0], "_image_shape[0]", minimum=1)
            return (height, strict_int(shape[1], "_image_shape[1]", minimum=1))
        dim = strict_int(self._image_dim, "_image_dim", minimum=1)
        return (dim, dim)

    def _validate_coord_mapping_state(self) -> None:
        from TINTOlib.utils.coordinates import coerce_exact_int_vector

        if self._group_method not in (constants.avg_option, constants.relevance_option):
            raise RuntimeError(
                f"{type(self).__name__} has invalid _group_method {self._group_method!r}."
            )
        pos = getattr(self, "_features_positions", None)
        if pos is None:
            raise RuntimeError(f"{type(self).__name__} fitted state is missing _features_positions.")
        pos_arr = np.asarray(pos)
        d = len(self._features_mapping)
        if pos_arr.ndim != 2 or pos_arr.shape != (d, 2):
            raise RuntimeError(
                f"{type(self).__name__} _features_positions shape {pos_arr.shape} does not match ({d}, 2)."
            )
        if self._group_method == constants.relevance_option:
            rev = getattr(self, "_features_relevance", None)
            if rev is None:
                raise RuntimeError(
                    f"{type(self).__name__} with group_method='rev' is missing _features_relevance."
                )
            rev_arr = np.asarray(rev)
            if rev_arr.ndim != 2 or rev_arr.shape != (d, 1) or not np.isfinite(rev_arr).all():
                raise RuntimeError(
                    f"{type(self).__name__} _features_relevance shape/values invalid for d={d}."
                )
        exp_r = coerce_exact_int_vector(pos_arr[:, 0], f"{type(self).__name__}.pos_row")
        exp_c = coerce_exact_int_vector(pos_arr[:, 1], f"{type(self).__name__}.pos_col")
        map_r = coerce_exact_int_vector(self._features_mapping["row"].to_numpy(copy=True), f"{type(self).__name__}.map_row")
        map_c = coerce_exact_int_vector(self._features_mapping["column"].to_numpy(copy=True), f"{type(self).__name__}.map_column")
        if not (np.array_equal(exp_r, map_r) and np.array_equal(exp_c, map_c)):
            raise RuntimeError(
                f"{type(self).__name__} _features_mapping does not match _features_positions."
            )

    def _get_collision_rule(self) -> str:
        if self._group_method == constants.relevance_option:
            return "rev"
        if self._group_method == constants.avg_option:
            return "avg"
        raise RuntimeError(f"Unsupported _group_method: {self._group_method!r}")
