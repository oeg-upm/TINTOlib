"""IGTD tabular-to-image mapping by aligning feature and pixel distance ranks."""

# Standard library imports
import math
import time

# Third-party library imports
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata, spearmanr, wasserstein_distance
from sklearn.manifold import Isomap
from sklearn.metrics.pairwise import pairwise_distances

# Typing imports
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
import TINTOlib.utils.constants as constants
from TINTOlib.mappingMethod import MappingMethod
from TINTOlib.utils.image_size import (
    UNSET,
    check_capacity,
    check_image_size,
    reject_legacy_conflict,
    request_for,
    resolve_shape,
    warn_legacy,
)
from TINTOlib.utils.geometry import tropical_distance


###########################################################
################    IGTD    ###############################
###########################################################

_DEFAULT_TRANSFORMER = object()
_DEFAULT_PNG_CLIP = object()
_SIZE_ARGUMENTS = "image_size (or the deprecated scale)"  # for the capacity error
_EXACT_FLOAT64_INT_LIMIT = 1 << 53  # Exact consecutive integer bound in IEEE-754 float64

class IGTD(MappingMethod):
    """
    IGTD: Transforms tabular data into compact 2D images for CNNs by assigning features to pixels 
    based on similarity. It minimizes feature-pixel ranking differences, preserving neighborhood 
    structures effectively.

    Parameters:
    ----------
    problem : str, optional
        The type of problem, defining how the images are grouped. 
        Default is 'classification'. Valid values: ['classification', 'unsupervised', 'regression'].
    transformer : CustomTransformer, optional
        Preprocessing transformations like scaling, normalization, etc.
        Default is MinMaxScaler.
        Valid: Scikit Learn transformers or custom implementation using inheritance over CustomTransformer class.
    verbose : bool, optional
        Show execution details in the terminal. 
        Default is False. Valid values: [True, False].
    scale : List[int], optional
        Deprecated: use ``image_size``. ``scale=[a, b]`` gives the same result as
        ``image_size=(a, b)`` and emits a ``FutureWarning``. The attribute ``scale``
        stays readable as ``[rows, columns]``; it is ``None`` until ``fit`` when the
        canvas is chosen by ``image_size='auto'`` or ``'squared'``. Assigning
        ``scale`` before ``fit`` overrides the canvas; do not change it after ``fit``.
    fea_dist_method : str, optional
        Dissimilarity between features, computed on the TRAIN columns.
        Default is 'Pearson'. Valid values: ['Pearson', 'Spearman', 'Euclidean', 'set',
        'Wasserstein', 'Jensen', 'Geodesic', 'Tropical']. 'Pearson' is one minus the
        signed correlation (also 'Spearman', with rank correlation), so negatively
        correlated features are the most distant. Any other value raises ``ValueError``
        in ``fit``.
    image_dist_method : str, optional
        Method to calculate distances between pixels in the image.
        Default is 'Euclidean'. Valid values: ['Euclidean', 'Manhattan'].
    error : str, optional
        Function to evaluate differences between feature and pixel distance rankings.
        Default is 'squared'. Valid values: ['squared', 'abs'].
    max_step : int, optional
        Maximum number of iterations for the algorithm if it does not converge. 
        Default is 1000. Valid values: integer.
    val_step : int, optional
        Number of steps to check gain on the objective function for convergence. 
        Default is 50. Valid values: integer.
    switch_t : int, optional
        Threshold for error change rate to determine if switching features should occur. 
        Default is 0. Valid values: integer.
    min_gain : float, optional
        Minimum improvement in the objective function to continue optimization. 
        Default is 0.00001. Valid values: float.
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Default is 1. Valid values: integer > 0.
    format : str, optional
        Output format: 'png' (default, matplotlib image with cmap), 'npy' (float64 raster),
        or 'both' (paired PNG in ``png/`` and unclipped float64 NPY in ``npy/`` with
        ``image_exports.csv`` manifest).
    cmap : str, optional
        color map to use with matplotlib.
        Default is gray
    random_seed : int, optional
        Seed for reproducibility. 
        Default is 1. Valid values: integer.
    png_clip : None, 'auto' or tuple of (float, float), keyword-only, optional
        Fixed-scale clipping of the PNG output. When omitted on ``IGTD``, a private
        default resolves to ``'auto'`` (fixed ``(0.0, 255.0)`` PNG scale, restoring
        the original IGTD grayscale representation) for ``format='png'`` and
        ``format='both'``, and to ``None`` for ``format='npy'``. Passing
        ``png_clip=None`` explicitly selects per-image matplotlib visual autoscaling
        for PNG output only; it does not re-enable batch intensity scaling during
        inference. A ``(lo, hi)`` tuple sets explicit PNG bounds. The ``float64``
        NPY raster is never clipped, and active clipping is rejected with
        ``format='npy'``.
        ``None`` and ``"auto"`` gave similar accuracy in our tests. Use ``"auto"`` when
        absolute intensity matters or isolated outliers are expected. Consider ``None`` when
        all features may drift together.
    image_size : 'default', 'auto', 'squared' or (height, width), keyword-only, optional
        Canvas in pixels (rows, columns) before ``zoom``; ``height * width`` must be
        at least the number of features F. ``'default'`` means ``'squared'``: the
        square of side ``ceil(sqrt(F))``. ``'auto'`` is the most compact layout: the
        smallest area with ``height <= width <= 2 * height`` that holds F, ties to
        the smallest ``width / height``. The shape is decided in ``fit`` on the
        training data and does not change in ``transform``. It is geometry only; no
        metric is optimised.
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

    Notes
    -----
    Inductive intensity scaling:
        During ``fit``, ``IGTD`` learns a single global scalar intensity range
        ``(lo, hi)`` over the post-``transformer`` training matrix ``X`` (requiring a
        non-empty 2D real numeric finite matrix with strictly positive finite span
        ``hi - lo > 0``). During ``transform``, every sample is mapped with the
        frozen training bounds via ``255 - (x - lo) / (hi - lo) * 255`` without
        re-estimating or updating bounds from the inference batch. Supported numeric
        dtypes are ``float32`` (native ``float32`` eligibility is determined strictly
        by dtype and fitted bounds; finite ``float32`` results are preserved
        elementwise, and only non-finite positions are recomputed in ``float64`` from
        their original values and bounds so one extreme sample never alters another
        sample's precision), ``float64``, and signed/unsigned integers within the
        exact IEEE-754 ``float64`` integer domain ``[-2**53, 2**53]`` (evaluated in
        ``float64`` to prevent integer overflow and unsigned wraparound without
        silent lossy conversion of large 64-bit integers). Unoccupied padding cells
        are explicitly set to ``255.0``; anchors whose scaled value equals ``255.0``
        preserve the original inverted polarity.

    Post-fit inspection properties (read-only):
        - ``intensity_bounds_``: ``(lo, hi)`` tuple of finite ``float`` values learned
          during ``fit``, or ``None`` for fitted legacy states loaded without saved
          training bounds (which require refitting before ``transform``).
        - ``fitted_state_``: fresh defensive ``dict`` snapshot containing common keys
          (``method``, ``transformer_type``, ``feature_names``, ``coordinates``,
          ``spatial_metadata``, ``grid_shape``, ``layout_statistics``,
          ``intensity_bounds``) and IGTD-specific keys (``intensity_bounds_status``,
          ``layout_status``, ``layout_unavailable_reason``, ``selected_permutation``
          as occupied pixel slot -> feature index, ``best_record_index`` as the
          selected row index in the optimization record rather than an iteration
          count, and ``objective_value`` as the finite ``err[min_id]`` captured
          during ``fit``).
    """
    #Default hyperparameters
    _FEA_DIST_METHODS = (
        "Pearson", "Spearman", "Euclidean", "set", "Wasserstein", "Jensen", "Geodesic", "Tropical",
    )
    default_fea_dist_method = "Pearson"         # 'Pearson' uses Pearson correlation coefficient to evaluate similarity between features;
                                                # 'Spearman' uses Spearman correlation coefficient to evaluate similarity between features;
                                                # 'set' uses Jaccard index to evaluate similarity between features that are binary variables;
                                                # 'Euclidean' calculates pairwise euclidean distances between features.
    default_image_dist_method = "Euclidean"     # method used to calculate distance. Can be 'Euclidean' or 'Manhattan'.
    default_error = "squared"                   # a string indicating the function to evaluate the difference between feature distance ranking and pixel distance ranking. 'abs' indicates the absolute function. 'squared' indicates the square function

    default_max_step = 1000                     # the maximum steps that the algorithm should run if never converges.
    default_val_step = 50                       # number of steps for checking gain on the objective function to determine convergence
    default_switch_t = 0                        # the threshold to determine whether switch should happen
    default_min_gain = 0.00001                  # if the objective function is not improved more than 'min_gain' in 'val_step' steps, the algorithm terminates.
    
    default_zoom = 1                            # The default multiplication value to save the image
    default_random_seed = 1                     # default seed for reproducibility
    default_cmap='gray'                         # Default cmap image output
    default_format='png'                        # Default output format

    default_scale = [6,6]  # Canvas of earlier versions; the default is now image_size='squared'.

    def __init__(
        self,
        problem: Optional[str] = None,
        transformer = _DEFAULT_TRANSFORMER,
        verbose: Optional[bool] = None,
        scale: Optional[List[int]] = UNSET,
        fea_dist_method: Optional[str] = default_fea_dist_method,
        image_dist_method: Optional[str] = default_image_dist_method,
        error: Optional[str] = default_error,
        max_step: Optional[int] = default_max_step,
        val_step: Optional[int] = default_val_step,
        switch_t: Optional[int] = default_switch_t,
        min_gain: Optional[float] = default_min_gain,
        zoom: Optional[int] = default_zoom,
        format=default_format,
        cmap=default_cmap,
        random_seed: Optional[int] = default_random_seed,
        *,
        png_clip: Optional[Union[Literal["auto"], Tuple[float, float]]] = _DEFAULT_PNG_CLIP,
        image_size: Union[Tuple[int, int], Literal["default", "auto", "squared"]] = "default",
        png_channels: Optional[int] = None,
        target: Union[int, str] = -1,
    ):
        checked_size = check_image_size(image_size, "IGTD")
        legacy_size = scale is not UNSET
        if legacy_size:
            reject_legacy_conflict("scale", checked_size)

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        if png_clip is _DEFAULT_PNG_CLIP:
            if format in (constants.png_format, constants.both_format):
                png_clip = "auto"
            else:
                png_clip = None

        super().__init__(
            problem=problem,
            verbose=verbose,
            transformer=transformer,
            zoom=zoom,
            format=format,
            cmap=cmap,
            png_clip=png_clip,
            png_channels=png_channels,
            target=target,
        )

        # ``scale`` is the canvas. Under 'auto'/'squared' it is filled in by fit, and
        # ``_policy_scale`` remembers what fit wrote so that a user override wins.
        self._image_size_policy = None
        self._policy_scale = None
        if legacy_size:
            self.scale = scale
        else:
            request = request_for("IGTD", checked_size)
            if isinstance(request, tuple):
                self.scale = list(request)
            else:
                self.scale = None
                self._image_size_policy = request
        self.fea_dist_method = fea_dist_method
        self.image_dist_method = image_dist_method
        self.zoom = zoom
        self.max_step = max_step
        self.val_step = val_step
        self.error = error
        self.switch_t = switch_t
        self.min_gain = min_gain
        self.random_seed = random_seed
        self._intensity_bounds = None
        self._fit_objective_value = None

        # Last step, so that invalid calls fail without a deprecation notice.
        if legacy_size:
            warn_legacy("scale", scale)

    def _fit_scale(self, n_features):
        """Canvas for this fit as ``[rows, columns]``, without modifying the encoder."""
        policy = getattr(self, "_image_size_policy", None)
        if policy is not None and self.scale == getattr(self, "_policy_scale", None):
            return list(resolve_shape(policy, n_features))
        return self.scale

    def _resolve_default_png_nominal_bounds(self, transformer):
        return (0.0, 255.0)

    def __min_max_transform(self, data: np.ndarray):
        '''
        This function does a linear transformation of each feature, so that the minimum and maximum values of a
        feature are 0 and 1, respectively.

        Input
        -----
        data: ndarray
            an input data array with a size of [n_sample, n_feature]

        Return
        ------
        norm_data: ndarray
            the data array after transformation
        '''

        norm_data = np.empty(data.shape)
        norm_data.fill(np.nan)
        for i in range(data.shape[1]):
            v = data[:, i].copy()
            if np.max(v) == np.min(v):
                norm_data[:, i] = 0
            else:
                v = (v - np.min(v)) / (np.max(v) - np.min(v))
                norm_data[:, i] = v
        return norm_data

    def __generate_feature_distance_ranking(self, data:np.ndarray):
        '''
        This function generates ranking of distances/dissimilarities between features for tabular data.

        Input
        -----
        data: np.ndarray
            input data, n_sample by n_feature

        Return
        ------
        ranking: nd.ndarray
            symmetric ranking matrix based on dissimilarity
        corr:
            matrix of distances between features
        '''

        num = data.shape[1]
        if self.fea_dist_method == 'Pearson':
            corr = np.corrcoef(np.transpose(data))
        elif self.fea_dist_method == 'Spearman':
            corr = spearmanr(data).correlation
        elif self.fea_dist_method == 'Euclidean':
            corr = squareform(pdist(np.transpose(data), metric='euclidean'))
            corr = np.max(corr) - corr
            corr = corr / np.max(corr)
        elif self.fea_dist_method == 'set':  # This is the new set operation to calculate similarity. It does not tolerate all-zero features.
            corr1 = np.dot(np.transpose(data), data)
            corr2 = data.shape[0] - np.dot(np.transpose(1 - data), 1 - data)
            corr = corr1 / corr2
        elif self.fea_dist_method == 'Wasserstein':
            corr = squareform(pdist(np.transpose(data), lambda u, v: wasserstein_distance(u, v)))
            corr = np.max(corr) - corr
            corr = corr / np.max(corr)
        elif self.fea_dist_method == 'Jensen':
            corr = squareform(pdist(np.transpose(data), metric='jensenshannon'))
            corr = np.max(corr) - corr
            corr = corr / np.max(corr)
        elif self.fea_dist_method == 'Geodesic':
            isomap = Isomap(n_components = 3)
            embedding = isomap.fit_transform(np.transpose(data))
            corr = pairwise_distances(embedding, metric = 'euclidean')
            corr = np.max(corr) - corr
            corr = corr / np.max(corr)
        elif self.fea_dist_method == 'Tropical':
            corr = squareform(pdist(np.transpose(data), metric= tropical_distance))
            corr = np.max(corr) - corr
            corr = corr / np.max(corr)
        else:
            raise ValueError(
                f"Unknown fea_dist_method {self.fea_dist_method!r}. "
                f"Allowed values are: {', '.join(map(repr, self._FEA_DIST_METHODS))}."
            )

        corr = 1 - corr
        corr = np.around(a=corr, decimals=10)

        tril_id = np.tril_indices(num, k=-1)
        rank = rankdata(corr[tril_id])
        ranking = np.zeros((num, num))
        ranking[tril_id] = rank
        ranking = ranking + np.transpose(ranking)

        return ranking, corr

    def __generate_matrix_distance_ranking(self, num_r: int, num_c: int, num: int):
        '''
        This function calculates the ranking of distances between all pairs of entries in a matrix of size num_r by num_c.

        Input
        -----
        num_r: int
            number of rows in the matrix
        num_c: int
            number of columns in the matrix
        num: int

        Return
        ------
        coordinate: np.ndarray
            num_r * num_c by 2 matrix giving the coordinates of elements in the matrix.
        ranking: np.ndarray
            a num_r * num_c by num_r * num_c matrix giving the ranking of pair-wise distance.
        '''

        # Generate the occupied prefix directly for ordinary integer dimensions.
        if (
            type(num_r) is int
            and type(num_c) is int
            and type(num) is int
            and num_r > 0
            and 0 < num_c <= 2**53
            and 0 <= num <= min(num_r * num_c, 2**53)
        ):
            sites = np.arange(num, dtype=np.int64)
            coordinate = np.column_stack((sites // num_c, sites % num_c)).astype(np.float64)
        else:
            # Preserve the legacy path for other input types or dimensions.
            for r in range(num_r):
                if r == 0:
                    coordinate = np.transpose(np.vstack((np.zeros(num_c), range(num_c))))
                else:
                    coordinate = np.vstack((coordinate, np.transpose(np.vstack((np.ones(num_c) * r, range(num_c))))))
            coordinate = coordinate[:num, :]

        # calculate the closeness of the elements
        cord_dist = np.zeros((num, num))
        if self.image_dist_method == 'Euclidean':
            for i in range(num):
                cord_dist[i, :] = np.sqrt(np.square(coordinate[i, 0] * np.ones(num) - coordinate[:, 0]) +
                                          np.square(coordinate[i, 1] * np.ones(num) - coordinate[:, 1]))
        elif self.image_dist_method == 'Manhattan':
            for i in range(num):
                cord_dist[i, :] = np.abs(coordinate[i, 0] * np.ones(num) - coordinate[:, 0]) + \
                                  np.abs(coordinate[i, 1] * np.ones(num) - coordinate[:, 1])

        # generate the ranking based on distance
        tril_id = np.tril_indices(num, k=-1)
        rank = rankdata(cord_dist[tril_id])
        ranking = np.zeros((num, num))
        ranking[tril_id] = rank
        ranking = ranking + np.transpose(ranking)

        coordinate = np.int64(coordinate)
        return (coordinate[:, 0], coordinate[:, 1]), ranking

    def __IGTD_absolute_error(self, source, target):
        """Return the permutation, absolute error and elapsed-time histories."""
        return self.__switch_optimization(source, target, np.abs, abs)

    def __IGTD_square_error(self, source, target):
        """Return the permutation, squared error and elapsed-time histories."""
        return self.__switch_optimization(source, target, np.square, np.square)

    def __switch_optimization(self, source, target, loss, initial_loss):
        """Search swaps for the selected loss while keeping the legacy trajectory."""
        r = np.random.RandomState(seed=self.random_seed)

        source = source.copy()
        num = source.shape[0]
        tril_id = np.tril_indices(num, k=-1)
        index = np.array(range(num))
        index_record = np.empty((self.max_step + 1, num))
        index_record.fill(np.nan)
        index_record[0, :] = index.copy()

        # calculate the error associated with each row
        err_v = np.empty(num)
        err_v.fill(np.nan)
        for i in range(num):
            err_v[i] = np.sum(loss(source[i, 0:i] - target[i, 0:i])) + \
                       np.sum(loss(source[(i + 1):, i] - target[(i + 1):, i]))

        step_record = -np.ones(num)
        err_record = [np.sum(initial_loss(source[tril_id] - target[tril_id]))]
        pre_err = err_record[0]
        t1 = time.time()
        run_time = [0]

        for s in range(self.max_step):
            delta = np.ones(num) * np.inf

            # randomly pick a row that has not been considered for the longest time
            idr = np.where(step_record == np.min(step_record))[0]
            ii = idr[r.permutation(len(idr))[0]]

            for jj in range(num):
                if jj == ii:
                    continue

                if ii < jj:
                    i = ii
                    j = jj
                else:
                    i = jj
                    j = ii

                err_ori = err_v[i] + err_v[j] - loss(source[j, i] - target[j, i])

                err_i = np.sum(loss(source[j, :i] - target[i, :i])) + \
                        np.sum(loss(source[(i + 1):j, j] - target[(i + 1):j, i])) + \
                        np.sum(loss(source[(j + 1):, j] - target[(j + 1):, i])) + loss(source[i, j] - target[j, i])
                err_j = np.sum(loss(source[i, :i] - target[j, :i])) + \
                        np.sum(loss(source[i, (i + 1):j] - target[j, (i + 1):j])) + \
                        np.sum(loss(source[(j + 1):, i] - target[(j + 1):, j])) + loss(source[i, j] - target[j, i])
                err_test = err_i + err_j - loss(source[i, j] - target[j, i])

                delta[jj] = err_test - err_ori

            delta_norm = delta / pre_err
            id = np.where(delta_norm <= self.switch_t)[0]
            if len(id) > 0:
                jj = np.argmin(delta)

                # Update the error associated with each row
                if ii < jj:
                    i = ii
                    j = jj
                else:
                    i = jj
                    j = ii
                self.__update_incident_errors(source, target, err_v, i, j, loss)

                # switch rows i and j
                ii_v = source[ii, :].copy()
                jj_v = source[jj, :].copy()
                source[ii, :] = jj_v
                source[jj, :] = ii_v
                ii_v = source[:, ii].copy()
                jj_v = source[:, jj].copy()
                source[:, ii] = jj_v
                source[:, jj] = ii_v
                err = delta[jj] + pre_err

                # update rearrange index
                t = index[ii]
                index[ii] = index[jj]
                index[jj] = t

                # update step record
                step_record[ii] = s
                step_record[jj] = s
            else:
                # error is not changed due to no switch
                err = pre_err

                # update step record
                step_record[ii] = s

            err_record.append(err)
            index_record[s + 1, :] = index.copy()
            run_time.append(time.time() - t1)

            if s > self.val_step:
                if np.sum((err_record[-self.val_step - 1] - np.array(err_record[(-self.val_step):])) / err_record[
                    -self.val_step - 1] >= self.min_gain) == 0:
                    break

            pre_err = err
        index_record = index_record[:len(err_record), :].astype(int)
        return index_record, err_record, run_time

    @staticmethod
    def __update_incident_errors(source, target, error_by_row, i, j, loss):
        """Update the five incident row regions using the pre-swap values."""
        if i > 0:
            before = slice(None, i)
            error_by_row[before] = (
                error_by_row[before]
                - loss(source[i, before] - target[i, before])
                - loss(source[j, before] - target[j, before])
                + loss(source[j, before] - target[i, before])
                + loss(source[i, before] - target[j, before])
            )

        between = slice(i + 1, j)
        after = slice(j + 1, None)
        pair_error = loss(source[i, j] - target[j, i])
        error_by_row[i] = (
            np.sum(loss(source[j, :i] - target[i, :i]))
            + np.sum(loss(source[between, j] - target[between, i]))
            + np.sum(loss(source[after, j] - target[after, i]))
            + pair_error
        )

        if i + 1 < j:
            error_by_row[between] = (
                error_by_row[between]
                - loss(source[between, i] - target[between, i])
                - loss(source[j, between] - target[j, between])
                + loss(source[between, j] - target[between, i])
                + loss(source[i, between] - target[j, between])
            )

        error_by_row[j] = (
            np.sum(loss(source[i, :i] - target[j, :i]))
            + np.sum(loss(source[i, between] - target[j, between]))
            + np.sum(loss(source[after, i] - target[after, j]))
            + pair_error
        )

        if j + 1 < len(error_by_row):
            error_by_row[after] = (
                error_by_row[after]
                - loss(source[after, i] - target[after, i])
                - loss(source[after, j] - target[after, j])
                + loss(source[after, j] - target[after, i])
                + loss(source[after, i] - target[after, j])
            )

    def __training(self, source, target):
        '''
        This is just a wrapper function that wraps the two search functions using different error measures.
        '''
        if self.error  == 'abs':
            index_record, err_record, run_time = self.__IGTD_absolute_error(source=source, target=target)
        if self.error == 'squared':
            index_record, err_record, run_time = self.__IGTD_square_error(source=source, target=target)

        return index_record, err_record, run_time

    def _invalidate_private_fit_state(self) -> None:
        """Clear prior private intensity/diagnostic/layout state before any fit attempt."""
        self._intensity_bounds = None
        self._fit_objective_value = None
        self._coord_layout_available = False
        self._fit_transformer_type = None

    def fit(self, data, *, report=True):
        """Fit IGTD feature layout and single global TRAIN intensity bounds.

        ``report``: see :meth:`AbstractImageMethod.fit`; ``False`` removes the printed summary.
        """
        self._check_report(report)
        self._invalidate_private_fit_state()
        return super().fit(data, report=report)

    def fit_transform(self, data, folder, *, report=True):
        """Fit IGTD on TRAIN data and export images using the learned TRAIN intensity bounds.

        ``report``: see :meth:`AbstractImageMethod.fit_transform`; ``False`` removes the printed
        summary.
        """
        self._check_report(report)
        self._invalidate_private_fit_state()
        return super().fit_transform(data, folder, report=report)

    def _split_features_targets(self, dataset: pd.DataFrame):
        if dataset.shape[0] == 0:
            raise ValueError("IGTD input data must contain at least one sample (got 0 rows).")
        if dataset.shape[1] == 0:
            raise ValueError("IGTD input data must contain at least one feature column (got 0 columns).")
        x, y = super()._split_features_targets(dataset)
        if x.shape[0] == 0:
            raise ValueError("IGTD feature matrix must contain at least one sample (got 0 rows).")
        if x.shape[1] == 0:
            raise ValueError(
                f"IGTD feature matrix must contain at least one feature column after splitting "
                f"for problem={self.problem!r} (got 0 feature columns)."
            )
        return x, y

    @staticmethod
    def _validate_numeric_dtype_and_domain(arr: np.ndarray, *, context: str) -> np.ndarray:
        """Validate real numeric dtype, finiteness, and exact integer representability."""
        if (
            arr.dtype.fields is not None
            or arr.dtype.subdtype is not None
            or arr.dtype.kind not in ("f", "i", "u")
        ):
            raise TypeError(
                f"IGTD {context} values must be real numeric (got dtype {arr.dtype!r})."
            )
        kind = arr.dtype.kind
        itemsize = arr.dtype.itemsize
        if kind == "f":
            if itemsize not in (4, 8):
                raise ValueError(
                    f"Unsupported floating dtype {arr.dtype!r} for IGTD {context}; "
                    "supported dtypes are float32, float64, and exact integers within [-2**53, 2**53]."
                )
            if not np.isfinite(arr).all():
                raise ValueError(
                    f"IGTD {context} contains non-finite values (NaN or Inf)."
                )
        elif kind == "i":
            if itemsize > 8:
                raise ValueError(
                    f"Unsupported integer dtype {arr.dtype!r} for IGTD {context}."
                )
            if itemsize == 8 and arr.size > 0:
                min_i = int(np.min(arr))
                max_i = int(np.max(arr))
                if min_i < -_EXACT_FLOAT64_INT_LIMIT or max_i > _EXACT_FLOAT64_INT_LIMIT:
                    raise ValueError(
                        f"IGTD {context} contains int64 values outside the exact IEEE-754 float64 "
                        f"integer domain [-2**53, 2**53] (got min={min_i}, max={max_i})."
                    )
        elif kind == "u":
            if itemsize > 8:
                raise ValueError(
                    f"Unsupported unsigned integer dtype {arr.dtype!r} for IGTD {context}."
                )
            if itemsize == 8 and arr.size > 0:
                max_u = int(np.max(arr))
                if max_u > _EXACT_FLOAT64_INT_LIMIT:
                    raise ValueError(
                        f"IGTD {context} contains uint64 values exceeding the exact IEEE-754 float64 "
                        f"integer domain [0, 2**53] (got max={max_u})."
                    )
        return arr

    @classmethod
    def _validate_dataframe_columns(cls, x: pd.DataFrame, *, context: str) -> None:
        """Validate column dtypes/domains before pandas combines them via x.values."""
        if not isinstance(x, pd.DataFrame):
            return
        if x.shape[0] == 0 or x.shape[1] == 0:
            raise ValueError(
                f"IGTD {context} requires a non-empty 2D feature matrix (got shape {x.shape})."
            )
        for col_idx in range(x.shape[1]):
            col_arr = x.iloc[:, col_idx].to_numpy(copy=False)
            cls._validate_numeric_dtype_and_domain(
                col_arr, context=f"{context} column {col_idx}"
            )

    @classmethod
    def _validate_intensity_matrix(cls, data: Any, *, context: str) -> np.ndarray:
        """Validate a 2D non-empty real numeric matrix for IGTD intensity scaling."""
        arr = np.asarray(data)
        if arr.ndim != 2:
            raise ValueError(
                f"IGTD {context} requires a 2D feature matrix (got {arr.ndim}D with shape {arr.shape})."
            )
        if arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(
                f"IGTD {context} requires a non-empty 2D feature matrix (got shape {arr.shape})."
            )
        return cls._validate_numeric_dtype_and_domain(arr, context=context)

    @staticmethod
    def _validate_bounds_pair(
        bounds: Any,
        *,
        type_error_cls=TypeError,
        value_error_cls=ValueError,
        owner: str = "IGTD intensity bounds",
    ) -> Tuple[float, float]:
        """Validate an immutable 2-tuple (lo, hi) of finite real numbers with 0 < hi - lo < inf."""
        if type(bounds) is not tuple:
            raise type_error_cls(
                f"{owner} must be a 2-tuple of finite real numbers (got {type(bounds).__name__})."
            )
        if len(bounds) != 2:
            raise value_error_cls(
                f"{owner} must contain exactly 2 elements (got length {len(bounds)})."
            )
        raw_lo, raw_hi = bounds
        parsed = []
        for idx, val in enumerate((raw_lo, raw_hi)):
            if isinstance(val, (bool, np.bool_)) or not isinstance(
                val, (int, float, np.integer, np.floating)
            ):
                raise type_error_cls(
                    f"{owner}[{idx}] must be a real number (got {type(val).__name__})."
                )
            if isinstance(val, (int, np.integer)):
                iv = int(val)
                if iv < -_EXACT_FLOAT64_INT_LIMIT or iv > _EXACT_FLOAT64_INT_LIMIT:
                    raise value_error_cls(
                        f"{owner}[{idx}] exceeds exact IEEE-754 float64 integer domain [-2**53, 2**53] (got {iv})."
                    )
            try:
                fv = float(val)
            except (TypeError, ValueError, OverflowError) as exc:
                raise value_error_cls(f"{owner}[{idx}] is not representable as a finite float.") from exc
            if not math.isfinite(fv):
                raise value_error_cls(f"{owner}[{idx}] must be finite (got {val!r}).")
            parsed.append(fv)
        lo, hi = parsed
        if not (lo < hi):
            raise value_error_cls(
                f"{owner} must satisfy lo < hi (got lo={lo!r}, hi={hi!r})."
            )
        span = hi - lo
        if not math.isfinite(span) or not (span > 0.0):
            raise value_error_cls(
                f"{owner} range (hi - lo) must be finite and strictly positive "
                f"(got lo={lo!r}, hi={hi!r}, span={span!r})."
            )
        return (lo, hi)

    @staticmethod
    def _validate_optional_objective_value(
        value: Any,
        *,
        allow_none: bool = True,
        type_error_cls=TypeError,
        value_error_cls=ValueError,
        owner: str = "IGTD objective value",
    ) -> Optional[float]:
        """Validate an optional finite real scalar objective diagnostic."""
        if value is None:
            if allow_none:
                return None
            raise value_error_cls(f"{owner} cannot be None.")
        if isinstance(value, (bool, np.bool_)) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise type_error_cls(
                f"{owner} must be a real scalar or None (got {type(value).__name__})."
            )
        try:
            fv = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise value_error_cls(f"{owner} is not representable as a finite float.") from exc
        if not math.isfinite(fv):
            raise value_error_cls(f"{owner} must be finite (got {value!r}).")
        return fv

    @classmethod
    def _compute_train_intensity_bounds(cls, data: Any) -> Tuple[float, float]:
        """Compute and validate the single global (lo, hi) intensity bounds from TRAIN data."""
        arr = cls._validate_intensity_matrix(data, context="fit")
        raw_min = np.min(arr)
        raw_max = np.max(arr)
        lo = float(raw_min)
        hi = float(raw_max)
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(
                f"IGTD training intensity bounds must be finite (got min={raw_min!r}, max={raw_max!r})."
            )
        if lo == hi:
            raise ValueError(
                f"IGTD cannot learn intensity bounds from a globally constant training matrix "
                f"(min == max == {lo!r})."
            )
        span = hi - lo
        if not math.isfinite(span) or not (span > 0.0):
            raise ValueError(
                f"IGTD training intensity range (max - min) must be finite and strictly positive "
                f"(got min={lo!r}, max={hi!r}, range={span!r})."
            )
        return (lo, hi)

    @classmethod
    def _apply_intensity_bounds(
        cls, data_2: np.ndarray, lo: float, hi: float
    ) -> np.ndarray:
        """Apply frozen TRAIN (lo, hi) scaling via 255 - (x - lo) / (hi - lo) * 255.

        Native ``float32`` eligibility depends strictly on ``data_2.dtype == np.float32``
        and the fitted ``(lo, hi)`` bounds (exact finite ``float32`` endpoints and
        finite positive ``float32`` span), never on values of other elements or
        samples in the batch. When eligible, every finite ``float32`` position is
        preserved elementwise, and ONLY positions whose ``float32`` result is
        non-finite are recomputed in ``float64`` from the original input value and
        bounds. Integer inputs (already validated within ``[-2**53, 2**53]``) are
        evaluated in ``float64`` to eliminate integer overflow and unsigned
        wraparound while matching valid historical TRAIN outputs. Any non-finite
        result after ``float64`` evaluation raises ``ValueError`` before any sample
        is saved.
        """
        span64 = hi - lo
        if not math.isfinite(span64) or not (span64 > 0.0):
            raise ValueError(
                f"IGTD intensity scaling requires a finite positive range (got lo={lo!r}, hi={hi!r})."
            )

        if data_2.dtype == np.float32:
            with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
                lo32 = np.float32(lo)
                hi32 = np.float32(hi)
                if (
                    np.isfinite(lo32)
                    and np.isfinite(hi32)
                    and float(lo32) == lo
                    and float(hi32) == hi
                ):
                    span32 = hi32 - lo32
                    if np.isfinite(span32) and span32 > np.float32(0.0):
                        scaled32 = np.float32(255.0) - (data_2 - lo32) / span32 * np.float32(255.0)
                        finite_mask = np.isfinite(scaled32)
                        if finite_mask.all():
                            return scaled32
                        out = scaled32.astype(np.float64, copy=True)
                        nonfinite_mask = ~finite_mask
                        orig_bad = data_2[nonfinite_mask].astype(np.float64, copy=False)
                        recomputed = 255.0 - (orig_bad - lo) / span64 * 255.0
                        if not np.isfinite(recomputed).all():
                            raise ValueError(
                                "IGTD intensity scaling produced non-finite values (overflow or invalid arithmetic); "
                                "refusing to write partial or corrupted images."
                            )
                        out[nonfinite_mask] = recomputed
                        return out

        arr64 = data_2.astype(np.float64, copy=False)
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            scaled64 = 255.0 - (arr64 - lo) / span64 * 255.0
        if not np.isfinite(scaled64).all():
            raise ValueError(
                "IGTD intensity scaling produced non-finite values (overflow or invalid arithmetic); "
                "refusing to write partial or corrupted images."
            )
        return scaled64

    @staticmethod
    def _validate_layout_components(
        *,
        scale: Any,
        coordinate: Any,
        index: Any,
        min_id: Any,
        features_mapping: Any,
        zoom: Any,
        owner: str = "IGTD",
    ) -> None:
        """Pure read-only validator for IGTD layout/COORD integrity without mutating any instance."""
        from TINTOlib.utils._coord_queries import validate_grid
        from TINTOlib.utils.coordinates import (
            build_mapping_coordinates_and_metadata,
            coerce_exact_int_vector,
            strict_int,
            validate_features_mapping_structure,
            validate_numpy_int_index_vector,
            validate_permutation,
        )

        if not isinstance(scale, (list, tuple)) or len(scale) != 2:
            raise RuntimeError(f"{owner} scale must be a 2-element sequence (got {scale!r}).")
        num_r = strict_int(scale[0], f"{owner}.scale[0]", minimum=1)
        num_c = strict_int(scale[1], f"{owner}.scale[1]", minimum=1)

        fmap = validate_features_mapping_structure(features_mapping, owner=owner)
        d = len(fmap)
        if d > num_r * num_c:
            raise RuntimeError(
                f"{owner} feature count ({d}) exceeds scale capacity ({num_r}x{num_c}={num_r * num_c})."
            )
        validate_grid(num_r, num_c, zoom, d)

        if type(coordinate) is not tuple or len(coordinate) != 2:
            raise RuntimeError(
                f"{owner} fitted state requires exact 2-tuple coordinate for data_i[coord] indexing "
                f"(got {type(coordinate).__name__})."
            )
        coord_r = validate_numpy_int_index_vector(coordinate[0], f"{owner}.coordinate[0]")
        coord_c = validate_numpy_int_index_vector(coordinate[1], f"{owner}.coordinate[1]")
        if coord_r.shape[0] != d or coord_c.shape[0] != d:
            raise RuntimeError(
                f"{owner} coordinate lengths ({coord_r.shape[0]}, {coord_c.shape[0]}) "
                f"do not match feature count ({d})."
            )
        if np.any(coord_r < 0) or np.any(coord_r >= num_r) or np.any(coord_c < 0) or np.any(coord_c >= num_c):
            raise RuntimeError(
                f"{owner} coordinate contains out-of-bounds indices for scale ({num_r}, {num_c})."
            )
        if len(set(zip(coord_r.tolist(), coord_c.tolist()))) != d:
            raise RuntimeError(f"{owner} coordinate contains duplicate pixel positions.")

        if index is None or min_id is None:
            raise RuntimeError(f"{owner} fitted state is missing permutation attributes (index/min_id).")
        if not isinstance(index, np.ndarray):
            raise RuntimeError(
                f"{owner} index must be a 2D NumPy integer ndarray for renderer indexing "
                f"(got {type(index).__name__})."
            )
        if index.ndim != 2 or index.shape[1] != d or index.shape[0] < 1:
            raise RuntimeError(
                f"{owner} index shape {index.shape} is invalid for feature count ({d})."
            )
        if index.dtype.kind not in ("i", "u"):
            raise RuntimeError(
                f"{owner} index must have a genuine NumPy integer dtype for renderer indexing "
                f"(got dtype {index.dtype!r})."
            )
        min_id_int = strict_int(min_id, f"{owner}.min_id", minimum=0)
        if min_id_int >= index.shape[0]:
            raise RuntimeError(
                f"{owner}.min_id ({min_id_int}) is out of bounds for index rows ({index.shape[0]})."
            )

        selected_row = index[min_id_int, :]
        validate_numpy_int_index_vector(selected_row, f"{owner}.index[min_id]")
        perm = validate_permutation(selected_row, d, name=f"{owner}.index[min_id]")
        inv_perm = np.argsort(perm)
        eff_r = coord_r[inv_perm]
        eff_c = coord_c[inv_perm]
        map_r = coerce_exact_int_vector(fmap["row"].to_numpy(copy=True), f"{owner}.map_row")
        map_c = coerce_exact_int_vector(fmap["column"].to_numpy(copy=True), f"{owner}.map_column")
        if not (np.array_equal(eff_r, map_r) and np.array_equal(eff_c, map_c)):
            raise RuntimeError(
                f"{owner} _features_mapping disagrees with effective renderer geometry "
                "(coordinate indexed by inverse permutation of index[min_id])."
            )

        build_mapping_coordinates_and_metadata(
            encoder_name="IGTD",
            features_mapping=fmap,
            logical_height=num_r,
            logical_width=num_c,
            zoom=zoom,
            collision_rule="none",
        )

    def _require_valid_transform_layout(self) -> None:
        """Ensure learned IGTD layout and COORD state are available and coherent before transform."""
        flag_val = getattr(self, "_coord_layout_available", False)
        if type(flag_val) is not bool or not flag_val:
            raise RuntimeError(
                "IGTD cannot transform because the fitted layout is unavailable or incomplete "
                "(_coord_layout_available is not True); refit the encoder before transforming."
            )
        self._validate_layout_components(
            scale=getattr(self, "scale", None),
            coordinate=getattr(self, "coordinate", None),
            index=getattr(self, "index", None),
            min_id=getattr(self, "min_id", None),
            features_mapping=getattr(self, "_features_mapping", None),
            zoom=getattr(self, "zoom", None),
            owner="IGTD",
        )

    def _prepare_export_destination(self, folder):
        """Validate export config/destination; on fitted transform, preflight bounds and layout before transformer/mkdir."""
        prepared = super()._prepare_export_destination(folder)
        raw_fitted = getattr(self, "_fitted", False)
        if isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted):
            self._require_transform_intensity_bounds()
            self._require_valid_transform_layout()
        return prepared

    def _validate_intensity_bounds_state(self, *, allow_unavailable: bool) -> Optional[Tuple[float, float]]:
        """Internal validator for self._intensity_bounds (does not check public _fitted)."""
        bounds = getattr(self, "_intensity_bounds", None)
        if bounds is None:
            if allow_unavailable:
                return None
            raise RuntimeError(
                "IGTD cannot transform because TRAIN intensity bounds are unavailable "
                "(e.g., model loaded from a pre-1.4.2 legacy state without saved bounds). "
                "Refit the model on the original TRAIN data to learn inductive intensity bounds, "
                "or use the historical PyPI release to reproduce historical batch-scaled outputs."
            )
        return self._validate_bounds_pair(
            bounds,
            type_error_cls=RuntimeError,
            value_error_cls=RuntimeError,
            owner="IGTD._intensity_bounds",
        )

    def _require_transform_intensity_bounds(self) -> Tuple[float, float]:
        bounds = self._validate_intensity_bounds_state(allow_unavailable=False)
        assert bounds is not None
        return bounds

    def _require_public_fitted(self) -> None:
        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)

    @property
    def intensity_bounds_(self) -> Optional[Tuple[float, float]]:
        """Read-only global TRAIN intensity bounds ``(lo, hi)``, or ``None`` if unavailable in a legacy fitted state."""
        self._require_public_fitted()
        return self._validate_intensity_bounds_state(allow_unavailable=True)

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of IGTD fitted layout, bounds, and fit-time objective metadata."""
        self._require_public_fitted()
        bounds = self._validate_intensity_bounds_state(allow_unavailable=True)
        raw_obj = getattr(self, "_fit_objective_value", None)
        objective_value = self._validate_optional_objective_value(
            raw_obj,
            allow_none=True,
            type_error_cls=RuntimeError,
            value_error_cls=RuntimeError,
            owner="IGTD._fit_objective_value",
        )
        transformer_type = self._resolve_fitted_transformer_type()
        bounds_status = "available" if bounds is not None else "unavailable"

        bundle = self._snapshot_mapping_layout()
        if bundle["layout_status"] != "available":
            return {
                "method": "IGTD",
                "transformer_type": transformer_type,
                "feature_names": None,
                "coordinates": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_statistics": None,
                "layout_status": bundle["layout_status"],
                "layout_unavailable_reason": bundle["layout_unavailable_reason"],
                "intensity_bounds": bounds,
                "intensity_bounds_status": bounds_status,
                "selected_permutation": None,
                "best_record_index": None,
                "objective_value": objective_value,
            }

        min_id_int = int(self.min_id)
        selected_row = np.asarray(self.index)[min_id_int, :]
        selected_permutation = tuple(int(v) for v in selected_row.tolist())

        return {
            "method": "IGTD",
            "transformer_type": transformer_type,
            "feature_names": bundle["feature_names"],
            "coordinates": bundle["coordinates"],
            "spatial_metadata": bundle["spatial_metadata"],
            "grid_shape": bundle["grid_shape"],
            "layout_statistics": bundle["layout_statistics"],
            "layout_status": "available",
            "layout_unavailable_reason": None,
            "intensity_bounds": bounds,
            "intensity_bounds_status": bounds_status,
            "selected_permutation": selected_permutation,
            "best_record_index": min_id_int,
            "objective_value": objective_value,
        }

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        """Validate and normalize IGTD persisted fields strictly BEFORE setattr mutates self.

        - Fitted states carrying TRAIN ``_intensity_bounds`` require every essential
          persisted field used by ``transform`` and COORD inspection to be explicitly
          present in ``variables`` (distinguishing explicit ``None`` from absent so no
          receiver attribute is ever inherited), require a valid usable layout and
          COORD flag (if present), and validate full layout coherence purely on the
          candidate dictionary before any mutation of ``self``.
        - Legacy fitted states without TRAIN bounds remain loadable for verified COORD
          inspection without requiring new fields, while clearing absent learned/config
          fields so receiver geometry/transformer never leak into the loaded instance.
        - Unfitted states (or pickles omitting ``_fitted``) normalize ``_fitted=False``
          and clear stale learned fields on the receiver.
        """
        import matplotlib.pyplot as plt

        norm = dict(variables)

        policy = norm.get("_image_size_policy")
        if policy not in (None, "auto", "squared"):
            raise ValueError(f"Invalid saved IGTD state: '_image_size_policy' is {policy!r}.")
        norm["_image_size_policy"] = policy
        norm.setdefault("_policy_scale", None)

        if "_fitted" not in norm:
            norm["_fitted"] = False
        else:
            raw_fitted = norm["_fitted"]
            if not isinstance(raw_fitted, (bool, np.bool_)):
                raise TypeError(
                    f"Invalid saved IGTD state: '_fitted' must be a bool (got {type(raw_fitted).__name__})."
                )
            norm["_fitted"] = bool(raw_fitted)

        if "_intensity_bounds" not in norm or norm["_intensity_bounds"] is None:
            norm["_intensity_bounds"] = None
        else:
            norm["_intensity_bounds"] = self._validate_bounds_pair(
                norm["_intensity_bounds"],
                type_error_cls=TypeError,
                value_error_cls=ValueError,
                owner="Saved IGTD '_intensity_bounds'",
            )

        if "_fit_objective_value" not in norm or norm["_fit_objective_value"] is None:
            norm["_fit_objective_value"] = None
        else:
            norm["_fit_objective_value"] = self._validate_optional_objective_value(
                norm["_fit_objective_value"],
                allow_none=False,
                type_error_cls=TypeError,
                value_error_cls=ValueError,
                owner="Saved IGTD '_fit_objective_value'",
            )

        if norm["_fitted"] and norm["_intensity_bounds"] is not None:
            required_keys = (
                "transformer",
                "scale",
                "coordinate",
                "index",
                "min_id",
                "_features_mapping",
                "zoom",
                "problem",
                "format",
                "cmap",
            )
            missing = [k for k in required_keys if k not in variables]
            if missing:
                raise ValueError(
                    "Invalid saved fitted IGTD state with intensity bounds: missing required "
                    f"field(s) {missing!r} (refusing to inherit state from receiver)."
                )

            tr = variables["transformer"]
            if tr is not None and not callable(getattr(tr, "transform", None)):
                raise TypeError(
                    "Invalid saved fitted IGTD state: 'transformer' must be None or provide a "
                    f"callable 'transform' method (got {type(tr).__name__})."
                )

            prob = variables["problem"]
            if not isinstance(prob, str):
                raise TypeError(
                    f"Invalid saved fitted IGTD state: 'problem' must be str (got {type(prob).__name__})."
                )
            if prob not in constants.allowed_values_for_problem:
                raise ValueError(
                    f"Invalid saved fitted IGTD state: unsupported 'problem' {prob!r}."
                )

            self._validate_format(variables["format"])

            cmap = variables["cmap"]
            if cmap is not None:
                if not isinstance(cmap, str):
                    raise TypeError(
                        f"Invalid saved fitted IGTD state: 'cmap' must be None or str (got {type(cmap).__name__})."
                    )
                if cmap not in plt.colormaps():
                    raise ValueError(
                        f"Invalid saved fitted IGTD state: unsupported 'cmap' {cmap!r}."
                    )

            if "verbose" not in variables:
                norm["verbose"] = False
            elif not isinstance(variables["verbose"], bool):
                raise TypeError(
                    f"Invalid saved fitted IGTD state: 'verbose' must be bool (got {type(variables['verbose']).__name__})."
                )

            if "_coord_layout_available" in variables:
                raw_coord_flag = variables["_coord_layout_available"]
                if type(raw_coord_flag) is not bool:
                    raise TypeError(
                        "Invalid saved fitted IGTD state: '_coord_layout_available' must be a Python bool "
                        f"(got {type(raw_coord_flag).__name__})."
                    )
                if raw_coord_flag is False:
                    raise ValueError(
                        "Invalid saved fitted IGTD state with intensity bounds: "
                        "'_coord_layout_available' cannot be False."
                    )

            try:
                self._validate_layout_components(
                    scale=variables["scale"],
                    coordinate=variables["coordinate"],
                    index=variables["index"],
                    min_id=variables["min_id"],
                    features_mapping=variables["_features_mapping"],
                    zoom=variables["zoom"],
                    owner="Saved IGTD",
                )
            except (RuntimeError, ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"Invalid saved fitted IGTD layout state: {exc}") from exc
        elif norm["_fitted"]:
            # Legacy fitted state without TRAIN bounds: never inherit receiver transformer/geometry.
            if "transformer" not in variables:
                norm["transformer"] = None
            layout_keys = ("scale", "coordinate", "index", "min_id", "_features_mapping", "zoom")
            if any(k not in variables or variables[k] is None for k in layout_keys):
                norm["_coord_layout_available"] = False
                for k in ("scale", "coordinate", "index", "min_id", "_features_mapping"):
                    if k not in variables:
                        norm[k] = None
        else:
            # Unfitted state: clear stale learned attributes so receiver fitted state cannot linger.
            norm["_coord_layout_available"] = False
            for k in ("coordinate", "index", "min_id", "_features_mapping"):
                if k not in variables:
                    norm[k] = None

        return norm

    def __generate_image_data(self, data, index, num_row, num_column, coord, labels):
        '''
        This function generates the data in image format according to rearrangement indices. It saves the data
        sample-by-sample in image files using the frozen global TRAIN intensity bounds.

        Input
        -----
        data:
            tabular data, 2D array or data frame, n_samples by n_features.
        index:
            indices of features obtained through optimization, according to which the features can be
            arranged into a num_r by num_c image.
        num_row: int
            number of rows in image.
        num_column: int
            number of columns in image.
        coord:
            coordinates of features in the image/matrix.
        labels: ndarray
            ndarray containing the labels for the tabular data

        Return
        ------
        image_data:
            the generated data, a 3D numpy array. The third dimension is across samples.
            Small values in ``data_i`` indicate high values in the original data.
        samples:
            the names of indices of the samples.
        '''

        if isinstance(data, pd.DataFrame):
            self._validate_dataframe_columns(data, context="transform")
            samples = data.index.map(str)
            data = data.values
        else:
            samples = [str(i) for i in range(data.shape[0])]

        lo, hi = self._require_transform_intensity_bounds()
        arr = self._validate_intensity_matrix(data, context="transform")
        if arr.shape[1] != len(index):
            raise ValueError(
                f"IGTD feature count mismatch during transform: expected {len(index)} features, got {arr.shape[1]}."
            )

        data_2 = arr[:, index]
        scaled = self._apply_intensity_bounds(data_2, lo, hi)

        image_data = np.empty((num_row, num_column, scaled.shape[0]), dtype=np.float64)

        for i in range(scaled.shape[0]):
            data_i = np.full((num_row, num_column), 255.0, dtype=np.float64)
            data_i[coord] = scaled[i, :]

            image_data[:, :, i] = 255.0 - data_i

            target = None if labels is None else labels[i]
            self._save_image(data_i, target, i)

        return image_data, samples

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        self._invalidate_private_fit_state()

        # Check if the dimensions are correct ( Attributes => Scale[n,m].size )
        scale = self._fit_scale(x.shape[1])
        check_capacity((scale[0], scale[1]), x.shape[1], argument=_SIZE_ARGUMENTS)

        self._validate_dataframe_columns(x, context="fit")
        X = x.values
        Y = y.values if y is not None else None

        train_bounds = self._compute_train_intensity_bounds(X)

        ranking_feature, corr = self.__generate_feature_distance_ranking(data=X)
        coordinate, ranking_image = self.__generate_matrix_distance_ranking(num_r=scale[0], num_c=scale[1], num=X.shape[1])
        index, err, run_time = self.__training(source=ranking_feature, target=ranking_image)

        min_id = int(np.argmin(err))
        raw_obj = err[min_id]
        fit_obj = None
        if not isinstance(raw_obj, (bool, np.bool_)) and isinstance(
            raw_obj, (int, float, np.integer, np.floating)
        ):
            try:
                obj_f = float(raw_obj)
            except (TypeError, ValueError, OverflowError):
                obj_f = float("nan")
            if math.isfinite(obj_f):
                fit_obj = obj_f

        cell_of_feature = np.argsort(index[min_id, :].astype(int))

        if getattr(self, "_image_size_policy", None) is not None and scale is not self.scale:
            self._policy_scale = list(scale)
        self.scale = scale
        self.coordinate = coordinate
        self.index = index
        self.min_id = min_id
        self._build_features_mapping(
            x.columns,
            np.column_stack((cell_of_feature // scale[1], cell_of_feature % scale[1])),
        )
        self._intensity_bounds = train_bounds
        self._fit_objective_value = fit_obj

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        # Require frozen TRAIN intensity bounds and coherent layout before any export or indexing work.
        self._require_transform_intensity_bounds()
        self._require_valid_transform_layout()

        # Check if the dimensions are correct ( Attributes => Scale[n,m].size )
        check_capacity((self.scale[0], self.scale[1]), x.shape[1], argument=_SIZE_ARGUMENTS)

        self._validate_dataframe_columns(x, context="transform")
        X = x.values
        Y = y.values if y is not None else None

        self.__generate_image_data(
            data=X,
            index=self.index[self.min_id, :],
            num_row=self.scale[0],
            num_column=self.scale[1],
            coord=self.coordinate,
            labels=Y,
        )
        self._features_mapping_to_csv()

    def _coord_loaded_state_complete(self, variables) -> bool:
        return (
            "scale" in variables
            and "coordinate" in variables
            and variables["coordinate"] is not None
            and "index" in variables
            and variables["index"] is not None
            and "min_id" in variables
            and variables["min_id"] is not None
        )

    def _get_logical_grid_shape(self) -> Tuple[int, int]:
        from TINTOlib.utils.coordinates import strict_int

        if not isinstance(self.scale, (list, tuple)) or len(self.scale) != 2:
            raise RuntimeError(f"IGTD scale must be a 2-element sequence (got {self.scale!r}).")
        num_r = strict_int(self.scale[0], "scale[0]", minimum=1)
        num_c = strict_int(self.scale[1], "scale[1]", minimum=1)
        return (num_r, num_c)

    def _validate_coord_mapping_state(self) -> None:
        from TINTOlib.utils.coordinates import (
            coerce_exact_int_vector,
            strict_int,
            validate_numpy_int_index_vector,
            validate_permutation,
        )

        num_r, num_c = self._get_logical_grid_shape()
        d = len(self._features_mapping)
        if d > num_r * num_c:
            raise RuntimeError(
                f"IGTD feature count ({d}) exceeds scale capacity ({num_r}x{num_c}={num_r * num_c})."
            )

        coord = getattr(self, "coordinate", None)
        if type(coord) is not tuple or len(coord) != 2:
            raise RuntimeError(
                f"IGTD fitted state requires exact 2-tuple self.coordinate for data_i[coord] indexing "
                f"(got {type(coord).__name__})."
            )
        coord_r = validate_numpy_int_index_vector(coord[0], "IGTD.coordinate[0]")
        coord_c = validate_numpy_int_index_vector(coord[1], "IGTD.coordinate[1]")
        if coord_r.shape[0] != d or coord_c.shape[0] != d:
            raise RuntimeError(
                f"IGTD self.coordinate lengths ({coord_r.shape[0]}, {coord_c.shape[0]}) "
                f"do not match feature count ({d})."
            )
        if np.any(coord_r < 0) or np.any(coord_r >= num_r) or np.any(coord_c < 0) or np.any(coord_c >= num_c):
            raise RuntimeError(
                f"IGTD self.coordinate contains out-of-bounds indices for scale ({num_r}, {num_c})."
            )
        if len(set(zip(coord_r.tolist(), coord_c.tolist()))) != d:
            raise RuntimeError("IGTD self.coordinate contains duplicate pixel positions.")

        idx_raw = getattr(self, "index", None)
        min_id_raw = getattr(self, "min_id", None)
        if idx_raw is None or min_id_raw is None:
            raise RuntimeError("IGTD fitted state is missing permutation attributes (index/min_id).")
        idx_arr = np.asarray(idx_raw)
        if idx_arr.ndim != 2 or idx_arr.shape[1] != d or idx_arr.shape[0] < 1:
            raise RuntimeError(
                f"IGTD self.index shape {idx_arr.shape} is invalid for feature count ({d})."
            )
        min_id_int = strict_int(min_id_raw, "IGTD.min_id", minimum=0)
        if min_id_int >= idx_arr.shape[0]:
            raise RuntimeError(
                f"IGTD.min_id ({min_id_int}) is out of bounds for index rows ({idx_arr.shape[0]})."
            )

        perm = validate_permutation(idx_arr[min_id_int, :], d, name="IGTD.index[min_id]")
        inv_perm = np.argsort(perm)
        eff_r = coord_r[inv_perm]
        eff_c = coord_c[inv_perm]
        map_r = coerce_exact_int_vector(self._features_mapping["row"].to_numpy(copy=True), "IGTD.map_row")
        map_c = coerce_exact_int_vector(self._features_mapping["column"].to_numpy(copy=True), "IGTD.map_column")
        if not (np.array_equal(eff_r, map_r) and np.array_equal(eff_c, map_c)):
            raise RuntimeError(
                "IGTD _features_mapping disagrees with effective renderer geometry "
                "(self.coordinate indexed by inverse permutation of index[min_id])."
            )

    def _get_collision_rule(self) -> str:
        return "none"
