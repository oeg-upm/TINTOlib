import warnings
from typing import Literal, Optional, Tuple, Union
import numpy as np
from sklearn.decomposition import PCA, KernelPCA
from sklearn.manifold import TSNE
from TINTOlib.utils.geometry import get_minimum_rectangle
from TINTOlib.paramImageMethod import ParamImageMethod
from sklearn.preprocessing import MinMaxScaler
import TINTOlib.utils.constants as constants
from TINTOlib.utils.image_size import (
    UNSET,
    check_image_size,
    reject_legacy_conflict,
    request_for,
    split_shape,
    warn_legacy,
)
from TINTOlib.utils.relocate import (
    _DEFAULT_ALGORITHM_OPT,
    _OMITTED_RELOCATE,
    _param_relocate_migration_message,
    _public_relocate_property,
    normalize_param_relocate_and_opt,
)

###########################################################
################    DeepInsight    ##############################
###########################################################

_DEFAULT_TRANSFORMER = object()

default_random_seed = 1
default_zoom=1
default_cmap = 'gray'  # Default cmap image output


class DeepInsight(ParamImageMethod):
    """
    DeepInsight: A class for transforming tabular data into synthetic images by projecting it into a two-dimensional space
    using DeepInsight method. The original implementation github repository is https://github.com/alok-ai-lab/pyDeepInsight/tree/master.
    We allow using a different bin discretization method and using an optimizer to resolve pixels shared based on relevance when PCA its selected as features coordinates
    extractor method.

    Parameters:
    ----------
    image_dim : int, optional
        Deprecated: use ``image_size``. ``image_dim=n`` (also as first positional
        argument) gives the same result as ``image_size=(n, n)`` and emits a
        ``FutureWarning``.
    problem : str, optional
        The type of problem, defining how the images are grouped.
        Default is 'classification'. Valid values: ['classification', 'unsupervised', 'regression'].
   transformer : CustomTransformer, optional
        Preprocessing transformations like scaling, normalization,etc.
        Default is None
        Valid: Scikit Learn transformers or custom implementation using inheritance over CustomTransformer class.
    verbose : bool, optional
        Show execution details in the terminal.
        Default is False. Valid values: [True, False].
    assignment_method : str, optional
        Using to apply different techniques to mapping features with pixels. Default is 'bin'.
    relocate : {'lsa', 'greedy'} or None, optional
        By default, TINTO, DeepInsight and Fotomics now relocate features so that no two of them
        share a pixel, using an exact assignment solver (``relocate='lsa'``), whenever the
        configuration and the data allow it. Relocation improved development-set performance in
        most of our comparisons (97 of 132), but not in every dataset or architecture. The
        comparisons used 20x20 and no blur, with PCA in TINTO and DeepInsight; Fotomics was
        evaluated with MinMax scaling and ``outliers_treatment='max/min'``, not with its defaults
        (LogScaler and ``'zero'``). Use ``relocate=None`` to reproduce the original method. In
        TINTO the assignment is global, so features that did not share a pixel can also move; in
        DeepInsight and Fotomics only features that share a pixel move.
        ``None`` disables additional relocation (using internal ``'lsa'`` when the initial
        assigner optimizes). Boolean values are deprecated since 1.4.2: still accepted for
        temporary compatibility, with a ``FutureWarning``.
        When the argument is omitted, ``'lsa'`` is applied only if it is admissible; otherwise the
        method behaves as with ``None``, without error. That is the case with ``algorithm_rd``
        other than ``'PCA'``, ``algorithm_opt`` given, or more features than pixels. Each ``fit``
        emits a ``UserWarning`` only when having more features than pixels is the single cause.
        ``relocate_metric`` without ``relocate`` asks for ``'lsa'`` and raises if that is
        impossible. The choice is made at every ``fit`` from TRAIN; ``transform`` does not change
        it.
        The attribute ``relocate`` is ``None`` before ``fit`` when the argument is omitted
        (``'lsa'`` if ``relocate_metric`` is given); after ``fit`` it holds what was
        applied. Assigning the attribute before ``fit`` makes the value explicit. Saved
        models keep their value.
        Assigning it is equivalent to constructing the encoder with that value and
        without ``algorithm_opt``.
    algorithm_opt : str, optional
        Deprecated since 1.4.2 (passing it emits a ``FutureWarning``); preserved
        for historical calls and not part of the canonical API.
        ``algorithm_opt='greedy'`` with ``relocate=None/False`` keeps the
        independent initial-assignment optimizer, which has no universally
        equivalent canonical replacement: ``relocate='greedy'`` additionally
        enables relocation.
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
        ``None`` and ``"auto"`` gave similar accuracy in our tests. Use ``"auto"`` when
        absolute intensity matters or isolated outliers are expected. Consider ``None`` when
        all features may drift together.
    relocate_metric : None, str or ('minkowski', p), keyword-only, optional
        Geometric cost of the displacement made when ``relocate`` is active (only the
        features that share a pixel with a more relevant one move). ``None`` (default)
        keeps the native relevance-weighted Manhattan cost. Valid values:
        ``"manhattan"``, ``"euclidean"``, ``"sqeuclidean"`` (squared cost, not a strict
        metric), ``"chebyshev"`` or ``("minkowski", p)`` with a real ``1 <= p <= 64``
        (``p=1`` and ``p=2`` become ``"manhattan"`` and ``"euclidean"``; the bound 64 is
        an API policy and is not exactly Chebyshev). The relevance multiplies the chosen
        distance once. The projection, the initial assignment, the selection of the
        displaced features and their weights do not change. A metric other than
        ``None`` with ``relocate`` inactive raises ``ValueError``. It is a fit setting,
        not a record of the layout: ``transform`` does not use it, and changing it after
        ``fit`` changes nothing until the next ``fit``.
    image_size : 'default' or (height, width), keyword-only, optional
        Canvas in pixels (rows, columns) before ``zoom``. ``'default'`` means
        ``(20, 20)``. With ``relocate`` active ``height * width`` must be at least the
        number of features F. With ``algorithm_rd='t-SNE'`` the perplexity is the side
        of a square canvas, as in earlier versions; on a non-square canvas it is
        ``min(height, width)`` and F must be greater than that. The perplexity rule
        is not a layout criterion.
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

    relocate = _public_relocate_property("_relocate")

    def __init__(
            self,
            image_dim=UNSET,
            problem=None,
            transformer=_DEFAULT_TRANSFORMER,
            verbose=None,
            algorithm_rd=constants.pca_algorithm,
            assignment_method=constants.bin_assigner,
            relocate: Optional[Literal["lsa", "greedy"]] = _OMITTED_RELOCATE,
            algorithm_opt=_DEFAULT_ALGORITHM_OPT,
            group_method=constants.avg_option,
            zoom=default_zoom,
            format=constants.png_format,
            cmap=default_cmap,
            random_seed=default_random_seed,
            *,
            png_clip: Optional[Union[Literal["auto"], Tuple[float, float]]] = None,
            relocate_metric=None,
            image_size: Union[Tuple[int, int], Literal["default"]] = "default",
            png_channels: Optional[int] = None,
            target: Union[int, str] = -1,
    ):
        checked_size = check_image_size(image_size, "DeepInsight")
        legacy_size = image_dim is not UNSET
        if legacy_size:
            reject_legacy_conflict("image_dim", checked_size)
            side, shape = image_dim, None
        else:
            side, shape = split_shape(request_for("DeepInsight", checked_size))

        if (algorithm_rd not in [constants.pca_algorithm, constants.tsne_algorithm,constants.kpca_algorithm]):
            raise TypeError(f"Algorithm_rd parameter must be in {[constants.pca_algorithm, constants.tsne_algorithm,constants.kpca_algorithm]}")

        # Omitted: decided at fit. A metric is a request for 'lsa'; passing
        # algorithm_opt keeps the behaviour of earlier versions (no relocation).
        omitted = relocate is _OMITTED_RELOCATE
        if omitted:
            relocate = constants.linear_sum_assigner if relocate_metric is not None else None

        relocate_mode, effective_opt = normalize_param_relocate_and_opt(
            relocate,
            algorithm_opt,
            allow_legacy_bool=True,
            context="DeepInsight",
        )
        
        if(algorithm_rd != constants.pca_algorithm and (relocate_mode is not None or group_method == constants.relevance_option or assignment_method == constants.relevance_assigner)):
            raise TypeError(f"PCA extract method is required to optimize or group using features relevance based on loadings")

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            side,
            problem,
            transformer,
            verbose,
            assignment_method,
            relocate_mode,
            effective_opt,
            group_method,
            zoom,
            format,
            cmap,
            random_seed,
            png_clip=png_clip,
            relocate_metric=relocate_metric,
            png_channels=png_channels,
            target=target,
        )

        self.__algorithm_rd = algorithm_rd
        self._set_canvas(side, shape)
        self._relocate_omitted = omitted and algorithm_opt is _DEFAULT_ALGORITHM_OPT

        # Last step, so that invalid calls fail without a migration warning.
        message = _param_relocate_migration_message(
            "DeepInsight", relocate, algorithm_opt, relocate_mode, effective_opt
        )
        if message is not None:
            warnings.warn(message, FutureWarning, stacklevel=2)
        if legacy_size:
            warn_legacy("image_dim", (image_dim, image_dim))

    def _relocate_canvas(self):
        return super()._relocate_canvas() if self.__algorithm_rd == constants.pca_algorithm else None

    def _fitAlg(self, x, y):
        relocate_mode, effective_opt = normalize_param_relocate_and_opt(
            self._relocate_for_fit(x),
            self._algorithm_opt,
            allow_legacy_bool=True,
            context="DeepInsight",
        )
        if (
            self.__algorithm_rd != constants.pca_algorithm
            and (
                relocate_mode is not None
                or self._group_method == constants.relevance_option
                or self._assignment_method == constants.relevance_assigner
            )
        ):
            raise TypeError(
                "PCA extract method is required to optimize or group using features relevance based on loadings"
            )
        # Validate the metric before the assignments below: an invalid selector leaves the state untouched.
        self._resolve_relocate_metric(relocate_mode)
        if (
            self.__algorithm_rd == constants.tsne_algorithm
            and self._image_dim is None
            and x.shape[1] <= min(self._image_shape)
        ):
            perplexity = min(self._image_shape)
            raise ValueError(
                f"DeepInsight with algorithm_rd='t-SNE' on a non-square canvas uses "
                f"perplexity=min(height, width)={perplexity} and needs more than {perplexity} "
                f"features (got F={x.shape[1]}); use a smaller shorter side or algorithm_rd='PCA'."
            )
        self._relocate = relocate_mode
        self._algorithm_opt = effective_opt
        super()._fitAlg(x, y)

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        out = super()._normalize_loaded_hyperparameters(variables)
        alg_key = "_DeepInsight__algorithm_rd"
        allowed_rd = (constants.pca_algorithm, constants.tsne_algorithm, constants.kpca_algorithm)
        if alg_key in out:
            if out[alg_key] not in allowed_rd:
                raise TypeError(
                    f"Algorithm_rd parameter must be in {list(allowed_rd)}"
                )
            if out["_relocate"] is not None and out[alg_key] != constants.pca_algorithm:
                raise TypeError(
                    "PCA extract method is required to optimize or group using features relevance based on loadings"
                )
        elif out["_relocate"] is not None:
            raise ValueError(
                "Loaded DeepInsight state with active relocate is missing '_DeepInsight__algorithm_rd'."
            )
        return out



    def __apply_dimensionality_reduction(self,x):
        """
        Apply a dimensionality reduction technique to get features coordinates
        Args:
            x: features tabular data

        Returns:
            features coordinate matrix
        """
        if self.__algorithm_rd == constants.pca_algorithm:
            return PCA(n_components=2, random_state=self._random_seed).fit_transform(x)
        elif self.__algorithm_rd == constants.tsne_algorithm:
            return TSNE(
                n_components=2,
                metric='cosine',
                random_state=self._random_seed,
                perplexity=min(self._image_shape) if self._image_dim is None else self._image_dim
            ).fit_transform(x)
        elif self.__algorithm_rd == constants.kpca_algorithm:
            return KernelPCA(
                n_components=2,
                kernel='rbf',
                random_state=self._random_seed
            ).fit_transform(x)

    def _compute_relevance(self, x=None,features_coord=None):
        """
               Compute features relevance considering the values of the eigenvector associated with the largest eigenvalue in a PCA transformation.
               Args:
                   x: features dataset not transposed
                   features_coord: features coordinates retrieved using a features extraction method
               Returns:
                   Array that contains features relevance
        """
        pca_fitted=PCA(n_components=2,random_state=self._random_seed).fit(x)
        features_relevance = MinMaxScaler().fit_transform(np.absolute(pca_fitted.components_[0,:].reshape(-1,1))) + 1
        return features_relevance

    def _get_features_coords(self, x):
        """
                This method computes the features coordinates matrix
                Args:
                    x: features tabular data

                Returns:
                    features coordinate matrix
        """
        features_coord = self.__apply_dimensionality_reduction(x)
        # Apply Convex Hull algorithm to get limit points, calculate mimimun rectangle area and rotate
        rotmat, rect_coords, limit_points = get_minimum_rectangle(features_coord)
        return np.dot(rotmat, features_coord.T).T
