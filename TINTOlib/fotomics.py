import warnings
from typing import Literal, Optional, Tuple, Union
import numpy as np
from TINTOlib.abstractImageMethod import AbstractImageMethod
from TINTOlib.utils.LogScaler import LogScaler
from TINTOlib.utils.geometry import get_minimum_rectangle
from TINTOlib.paramImageMethod import ParamImageMethod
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
)

###########################################################
################    Fotomics    ##############################
###########################################################

_DEFAULT_TRANSFORMER = object()

default_random_seed = 1
default_zoom=1
default_cmap = 'gray'  # Default cmap image output
outliers_treatment_allowed=[constants.zero_option,constants.max_min_option,constants.avg_option]

class Fotomics(ParamImageMethod):
    """
    This class implements Fotomics process to transform tidy data in synthetic images using fourier transform. The method was published in the paper:
    Fotomics: fourier transform‑based omics imagification for deep learning‑based cell‑identity mapping using single‑cell omics profiles.
    The original implementations GitHub repository is https://github.com/VafaeeLab/Fotomics-Imagification/blob/main/Fotomics.py
    This implementation extend the original behavior allowing diferent methods to mapping features and pixels, to treat outliers and to calculate pixel values.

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
        Default is LogScaler custom transformer.
        Valid: Scikit Learn transformers or custom implementation using inheritance over CustomTransformer class.
    verbose : bool, optional
        Show execution details in the terminal.
        Default is False. Valid values: [True, False].
    outliers : bool, optional
        Treat outliers after fourier transform. Default is True.
    min_percentile : int, optional
        Minimum percentile for outlier detection. Default is 10.
    max_percentile : int, optional
        Maximum percentile for outlier detection. Default is 90.
    outliers_treatment: str, optional
        Using to apply different techniques to treat outlier. Default is zero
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
        method behaves as with ``None``, without error. That is the case with ``algorithm_opt``
        given, or more features than pixels. Each ``fit`` emits a ``UserWarning`` only when having
        more features than pixels is the single cause. ``relocate_metric`` without ``relocate``
        asks for ``'lsa'`` and raises if that is impossible. The choice is made at every ``fit``
        from TRAIN; ``transform`` does not change it.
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
        number of features F.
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

    def __init__(self,
            image_dim=UNSET,
            problem=None,
            transformer=_DEFAULT_TRANSFORMER,
            verbose=False,
            outliers=True,
            min_percentile=10,
            max_percentile=90,
            outliers_treatment=constants.zero_option,
            assignment_method=constants.bin_digitize_assigner,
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

        checked_size = check_image_size(image_size, "Fotomics")
        legacy_size = image_dim is not UNSET
        if legacy_size:
            reject_legacy_conflict("image_dim", checked_size)
            side, shape = image_dim, None
        else:
            side, shape = split_shape(request_for("Fotomics", checked_size))

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = LogScaler()

        # Omitted: decided at fit. A metric is a request for 'lsa'; passing
        # algorithm_opt keeps the behaviour of earlier versions (no relocation).
        omitted = relocate is _OMITTED_RELOCATE
        if omitted:
            relocate = constants.linear_sum_assigner if relocate_metric is not None else None

        super().__init__(
            side,
            problem,
            transformer,
            verbose,
            assignment_method,
            relocate,
            algorithm_opt,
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
        self._set_canvas(side, shape)
        self._relocate_omitted = omitted and algorithm_opt is _DEFAULT_ALGORITHM_OPT
        self.__min_percentile = min_percentile
        self.__max_percentile = max_percentile
        self.__outliers = outliers

        if (outliers_treatment not in outliers_treatment_allowed):
            raise ValueError(f"Type of outliers treatment must be in {outliers_treatment_allowed}")
        else:
            self.__outliers_treatment = outliers_treatment

        # Last step, so that invalid calls fail without a migration warning.
        message = _param_relocate_migration_message(
            "Fotomics", relocate, algorithm_opt, self._relocate, self._algorithm_opt
        )
        if message is not None:
            warnings.warn(message, FutureWarning, stacklevel=2)
        if legacy_size:
            warn_legacy("image_dim", (image_dim, image_dim))

    def __fourier_transform(self,X):
        """
        This method computes the Fourier Transform of an input set. Then we average the real and imaginary values across all samples by feature.
        Finally return a matrix with averages values by feature as a features coordinates.
        Args:
            X: Input set

        Returns:
            features_coord: Features coordinates matrix
        """
        # Apply fourier transform and shift
        x_fourier = np.fft.fftshift(np.fft.fft(X.to_numpy(), axis=0), axes=0)

        #Split real and imaginary part to different matrices
        x_real = np.real(x_fourier)
        x_imaginary = np.imag(x_fourier)

        #Clean outliers
        if(self.__outliers):
            x_real=self.__clean_outliers(x_real)
            x_imaginary=self.__clean_outliers(x_imaginary)

        #Averaging real and imaginary part across all samples by feature
        x_real_means = np.mean(x_real, axis=1)
        x_imaginary_means = np.mean(x_imaginary, axis=1)

        #Create features coordinate matrix
        features_coord = np.column_stack((x_real_means, x_imaginary_means))
        return features_coord



    def __clean_outliers(self,x):
        """
        This method adjust outliers using avg, max/min or zero substitutions methods for features coordinates
        Args:
            x: features real/imaginary values

        Returns:
            features real/imaginary values with outliers adjusted
        """
        percentiles = np.percentile(x,[self.__min_percentile,self.__max_percentile],axis=0).T
        iqrs = (percentiles[:, 1] - percentiles[:, 0])
        iqrs = iqrs * 1.5
        lower_limits = (percentiles[:, 0] - iqrs).reshape(-1, 1)
        upper_limits = (percentiles[:, 1] + iqrs).reshape(-1, 1)
        x_t = x.T
        if self.__outliers_treatment == constants.avg_option:
            subs = np.tile(np.mean(x, axis=0), (x.shape[0], 1)).T
            x_t = np.where(x_t >= lower_limits, x_t, subs)
            x_t = np.where(x_t <= upper_limits, x_t, subs)
        elif self.__outliers_treatment == constants.max_min_option:
            max = np.tile(lower_limits.T, (x.shape[0], 1)).T
            min = np.tile(upper_limits.T, (x.shape[0], 1)).T
            x_t = np.where(x_t >= lower_limits, x_t, max)
            x_t = np.where(x_t <= upper_limits, x_t, min)
        elif self.__outliers_treatment == constants.zero_option:
            x_t = np.where(x_t >= lower_limits, x_t, 0)
            x_t = np.where(x_t <= upper_limits, x_t, 0)
        return x_t.T

    def _get_features_coords(self,x):
        """
        This method computes the features coordinates matrix
        Args:
            x: features tabular data

        Returns:
            features coordinate matrix
        """
        features_coord = self.__fourier_transform(x)
        # Apply Convex Hull algorithm to get limit points, calculate mimimun rectangle area and rotate
        rotmat, rect_coords, limit_points = get_minimum_rectangle(features_coord)
        return np.dot(rotmat, features_coord.T).T

    def _compute_relevance(self, x,features_coord):
        """

        Args:
            x: features dataset not transposed
            features_coord: features coordinates retrieved using a features extraction method
        Returns:
            Array that contains features relevance
        """
        return np.linalg.norm(features_coord, axis=1).reshape(-1, 1) + 1




