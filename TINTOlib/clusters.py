# Local application/library imports
import math
from pathlib import Path
from TINTOlib.abstractImageMethod import (
    AbstractImageMethod,
    _FittedStatePreMutationError,
)
import TINTOlib.utils.constants as constants
from TINTOlib.utils.image_size import (
    check_capacity,
    check_image_size,
    check_loaded_shape,
    request_for,
    resolve_shape,
)
from sklearn.preprocessing import MinMaxScaler, StandardScaler, normalize
from scipy.spatial.distance import cdist
from PIL import Image

import numpy as np
import pandas as pd

import pickle

import warnings

from sklearn.utils.validation import check_is_fitted
from sklearn.exceptions import NotFittedError

# Typing imports
from typing import Any, Dict, Optional, Tuple, Union

###########################################################
################    Clusters    ###########################
###########################################################

class Clusters(AbstractImageMethod):
    
    """
    Clusters: A class for transforming tabular data into synthetic images using unsupervised clustering techniques. 
    In a first phase, the data are transformed into clusters, and subsequently, images are generated based on these 
    clusters.
    
    Parameters:
    ----------
    problem : str, optional
        The type of problem, defining how the images are grouped. 
        
        Default is 'classification'. Valid values: ['classification', 'unsupervised', 'regression'].
    normalize : bool or None, optional
        Deprecated since version 1.3.3 and retained for compatibility.
        This parameter has no effect on preprocessing: CLUSTERS always
        applies StandardScaler, even when normalize=False.
        Passing True or False emits a FutureWarning.

        Default is None. Valid values: [None, True, False].
    verbose : bool, optional
        Show execution details in the terminal. 
        
        Default is False. Valid values: [True, False].
    algorithm : str, optional
        Algorithm / technique to be applied for generating the synthetic image. 
        
        Default is 'kmeans'. Valid values: ["kmeans", "gaussianMix", "aggloKNN", "mixMethod", "kde", "kmedoids", "factor"].
    n_clusters : int / string / list of str, optional
        Number of clusters to be found to represent the data. The canvas that holds them is set by ``image_size``.
        
        If this parameter is 'auto', it tries to obtain the most optimal number of clusters based on SSIM.
        
        If this parameter is a list of integers, the number of clusters used will be the most optimal one from that list based on SSIM.
        
        This parameter does not apply if the selected algorithm is KDE.
        
        Default is 16. Valid values: integer.
    random_seed : int, optional
        Seed for reproducibility.
        
        Default is 1. Valid values: integer.
    n_init : int / string, optional
        Number of initializations for initial selections. 
        
        This parameter only applies when using the “kmeans” and “gaussianMix” algorithms.
        
        Default is 'auto'. Valid values: integer or 'auto'.
    max_iter : int / string, optional
        Maximum number of iterations of the k-means, gaussian mixture and kmedoids algorithms for a single run.
        
        This parameter only applies when using the “kmeans”, “gaussianMix” and "kmedoids" algorithms.
        
        Default is 300. Valid values: integer.
    algorithmMethod : str, optional
        This parameter corresponds to the k-means algorithm parameter and can take the values ["lloyd", "elkan"].
        
        This parameter only applies when using the “k-means” algorithms.
        
        Default is 'lloyd'. Valid values: ["lloyd", "elkan"].
    covariance_type : str, optional
        This parameter corresponds to the gaussian mixture algorithm parameter and can take the values ['full', 'tied', 'diag', 'spherical'].
        
        This parameter only applies when using the “gaussianMix” algorithms.
        
        Default is 'full'. Valid values: ['full', 'tied', 'diag', 'spherical'].
    ensamMethod : list of str , optional
        List of allowed method names ["kmeans", "gaussianMix", "aggloKNN", "kmedoids", "factor"], where methods cannot be repeated. 
        
        The maximum size of the list is 3, and each method will correspond to a color channel of the image. If the list has fewer than 3 methods, the remaining higher channels will be filled with zero-filled matrices.
        
        Default is []. Valid values: ["kmeans", "gaussianMix", "aggloKNN", "kmedoids", "factor"]
    bandwidth : float , optional
        Bandwidth to be applied to each point when performing kernel density estimation.
        
        This parameter only applies when using the “kde” algorithms.
        
        Default is 1.0. Valid values: float.
    kernel : str , optional
        Type of kernel to be applied when performing kernel density estimation.
        
        This parameter only applies when using the “kde” algorithms.
        
        Default is 'gaussian'. Valid values: ['gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'].
    metric : str , optional
        Type of metric to compute distances for the "aggloKNN", "kmedoids" and "kde" algorithms.
        
        Default is 'euclidean'. Valid values: 
            - For 'kmedoids' and 'kde' : ['euclidean', 'manhattan', 'chebyshev'].
            - For 'aggloKNN' : ['euclidean', 'manhattan', 'cosine'].
            - For 'mixMethod' : ['euclidean', 'manhattan']
    RBFMethod: boolean, optional
        If the k-means or k-medoids algorithms is used, we can choose whether the image is formed using the distances from the instances to each of the clusters, or by transforming these distances based on RBF. If this parameter is True, the conversion will be applied; if it is False, it will not be applied.
        
        A zero fitted bandwidth uses the zero-width Gaussian limit: similarity
        is 1 at zero distance and 0 otherwise. These similarities use a fixed
        [0, 1] to [0, 255] intensity scale. Positive bandwidths retain the
        intensity range fitted on the training data.

        Default False.
    format : str, keyword-only, optional
        Output format: 'png' (default, Pillow L or RGB uint8), 'npy' (uint8
        compatible with the PNG raster by default, or float64 when
        ``npy_dtype='float64'``), or 'both' (paired legacy PNG in ``png/`` and
        NPY in ``npy/`` with ``image_exports.csv`` manifest).
        Default is 'png'.
    npy_dtype : {'uint8', 'float64'}, keyword-only, optional
        Storage dtype for NPY exports. Default is 'uint8', exporting the exact
        quantized HW (monochannel) or HWC (RGB mixMethod) pixel matrix.
        Opt-in 'float64' (only with ``format='npy'`` or ``format='both'``)
        exports the pre-quantization float64 matrix on the [0, 255] training
        MinMaxScaler intensity scale immediately before ``_to_uint8_safe``
        rounding/clipping, without modifying historical PNG outputs.
    image_size : 'default', 'auto', 'squared' or (height, width), keyword-only, optional
        Canvas in pixels (rows, columns); ``height * width`` must be at least K, the
        number of clusters (the number of features for 'kde'). All channels of
        'mixMethod' share it. ``'default'`` means ``'squared'``: the square of side
        ``ceil(sqrt(K))``, the only canvas of earlier versions. ``'auto'`` is the
        most compact layout: the smallest area with ``height <= width <= 2 * height``
        that holds K, ties to the smallest ``width / height``. The shape is decided in
        ``fit`` and does not change in ``transform``. It does not change how
        ``n_clusters='auto'`` or a list of candidates picks K. It is geometry only; no
        metric is optimised.
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
    """
    
    ALGORITHMS = {"kmeans", "gaussianMix", "aggloKNN", "mixMethod", "kde", "kmedoids", "factor"}
    ALGORITHMS_3CHANNELS = {"kmeans", "gaussianMix", "aggloKNN", "kmedoids", "factor"}
    ALGOTITHMS_OPTIMAL = {"kmeans", "gaussianMix", "mixMethod", "kmedoids", "factor"}
    default_ensamMethod = []
    COV_TYPES = {'full', 'tied', 'diag', 'spherical'}
    default_random_seed = 1
    default_n_clusters = 16
    default_algorithm = "kmeans"
    default_n_init = 'auto'
    default_max_iter = 300
    default_algorithmMethod = "lloyd"
    default_covariance_type = "full"
    default_bandwidth = 1.0
    default_kernel = "gaussian"
    KERNEL_TYPES={'gaussian', 'tophat', 'epanechnikov', 'exponential', 'linear', 'cosine'}
    METRICS_TYPES = {'euclidean', 'manhattan', 'chebyshev'}
    default_metric='euclidean'
    default_RBFMethod = False
    default_format = constants.png_format
    default_npy_dtype = "uint8"
    NPY_DTYPES = ("uint8", "float64")
    sigma = None
    sigmaArray = [0,0,0]
    
    def __init__(
        self,
        problem = None,
        normalize=None,
        verbose = None,
        algorithm = default_algorithm,
        n_clusters = None,
        random_seed=None,
        n_init = None,
        max_iter = None,
        algorithmMethod = None,
        covariance_type = None,
        ensamMethod = None,
        bandwidth = None,
        kernel = None,
        metric = None,
        RBFMethod = None,
        *,
        format = default_format,
        npy_dtype = default_npy_dtype,
        image_size = "default",
        target: Union[int, str] = -1,
        
    ):
        checked_size = check_image_size(image_size, "Clusters")
        
        # kmeans
        # --------------------------------------------------
        if algorithm == 'kmeans' and (covariance_type or ensamMethod or bandwidth or kernel or metric):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: n_clusters, random_seed, n_init, max_iter, algorithmMethod and RBFMethod."
            )
        else:
            if algorithm == 'kmeans':
                if n_clusters is None:
                    n_clusters = self.default_n_clusters
                if random_seed is None:
                    random_seed = self.default_random_seed
                if n_init is None:
                    n_init = self.default_n_init
                if max_iter is None:
                    max_iter = self.default_max_iter
                if algorithmMethod is None:
                    algorithmMethod = self.default_algorithmMethod
                if RBFMethod is None:
                    RBFMethod = self.default_RBFMethod
        # --------------------------------------------------
        
        # gaussianMix
        # --------------------------------------------------
        if algorithm == 'gaussianMix' and (algorithmMethod or ensamMethod or bandwidth or kernel or metric or RBFMethod):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: n_clusters, random_seed, n_init, max_iter and covariance_type."
            )
        else:
            if algorithm == 'gaussianMix':
                if n_clusters is None:
                    n_clusters = self.default_n_clusters
                if random_seed is None:
                    random_seed = self.default_random_seed
                if n_init is None:
                    n_init = self.default_n_init
                if max_iter is None:
                    max_iter = self.default_max_iter
                if covariance_type is None:
                    covariance_type = self.default_covariance_type
        # --------------------------------------------------
        
        # aggloKNN
        # --------------------------------------------------
        if algorithm == 'aggloKNN' and (covariance_type or ensamMethod or bandwidth or kernel or random_seed or n_init or max_iter or algorithmMethod or RBFMethod):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: n_clusters and metric."
            )
        else:
            if algorithm == 'aggloKNN':
                if n_clusters is None:
                    n_clusters = self.default_n_clusters
                if metric is None:
                    metric = self.default_metric
        # --------------------------------------------------
        
        # kde
        # --------------------------------------------------
        if algorithm == 'kde' and (n_clusters or covariance_type or ensamMethod or random_seed or n_init or max_iter or algorithmMethod or RBFMethod):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: metric, kernel and bandwidth."
            )
        else:
            if algorithm == 'kde':
                if kernel is None:
                    kernel = self.default_kernel
                if bandwidth is None:
                    bandwidth = self.default_bandwidth
                if metric is None:
                    metric = self.default_metric
        # --------------------------------------------------
        
        # kmedoids
        # --------------------------------------------------
        if algorithm == 'kmedoids' and (covariance_type or ensamMethod or n_init or algorithmMethod or kernel or bandwidth):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: metric, n_clusters, max_iter, RBFMethod and random_seed."
            )
        else:
            if algorithm == 'kmedoids':
                if n_clusters is None:
                    n_clusters = self.default_n_clusters
                if max_iter is None:
                    max_iter = self.default_max_iter
                if random_seed is None:
                    random_seed = self.default_random_seed
                if metric is None:
                    metric = self.default_metric
                if RBFMethod is None:
                    RBFMethod = self.default_RBFMethod
        # --------------------------------------------------
        
        # factor
        # --------------------------------------------------
        if algorithm == 'factor' and (metric or max_iter or covariance_type or ensamMethod or n_init or algorithmMethod or RBFMethod or kernel or bandwidth):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: n_clusters and random_seed."
            )
        else:
            if algorithm == 'factor':
                if n_clusters is None:
                    n_clusters = self.default_n_clusters
                if random_seed is None:
                    random_seed = self.default_random_seed                
        # --------------------------------------------------
        
        # mixMethod
        # --------------------------------------------------
        if algorithm == 'mixMethod':
            if ensamMethod is None:
                ensamMethod = self.default_ensamMethod
            hiperAll={'n_clusters','random_seed','n_init','max_iter','algorithmMethod','RBFMethod','covariance_type','metric','ensamMethod','bandwidth','kernel'}
            hiperOK=set()
            if 'kmeans' in ensamMethod:
                hiperOK.update(['n_clusters','random_seed','n_init','max_iter','algorithmMethod','RBFMethod'])
            if 'gaussianMix' in ensamMethod:
                hiperOK.update(['n_clusters','random_seed','n_init','max_iter','covariance_type'])
            if 'aggloKNN' in ensamMethod:
                hiperOK.update(['n_clusters','metric'])
            if 'kmedoids' in ensamMethod:
                hiperOK.update(['n_clusters','metric','random_seed','max_iter','RBFMethod'])
            if 'factor' in ensamMethod:
                hiperOK.update(['n_clusters','random_seed'])
            hiperOK.update(['ensamMethod'])
            hiperKO=hiperAll-hiperOK
        
        vari = locals().copy()
        vari.pop('self', None)
    
        if algorithm == 'mixMethod' and (any(vari[name] is not None for name in hiperKO)):
            raise ValueError(
                f"Incorrect hyperparameters for the algorithm: '{algorithm}'. "
                f"The accepted hyperparameters for this algorithm are: {hiperOK}."
            )
        else:
            if algorithm == 'mixMethod':
                if 'kmeans' in ensamMethod:
                    if n_clusters is None:
                        n_clusters = self.default_n_clusters
                    if random_seed is None:
                        random_seed = self.default_random_seed
                    if n_init is None:
                        n_init = self.default_n_init
                    if max_iter is None:
                        max_iter = self.default_max_iter
                    if algorithmMethod is None:
                        algorithmMethod = self.default_algorithmMethod
                    if RBFMethod is None:
                        RBFMethod = self.default_RBFMethod
                if 'gaussianMix' in ensamMethod:
                    if n_clusters is None:
                        n_clusters = self.default_n_clusters
                    if random_seed is None:
                        random_seed = self.default_random_seed
                    if n_init is None:
                        n_init = self.default_n_init
                    if max_iter is None:
                        max_iter = self.default_max_iter
                    if covariance_type is None:
                        covariance_type = self.default_covariance_type
                if 'aggloKNN' in ensamMethod:
                    if n_clusters is None:
                        n_clusters = self.default_n_clusters
                    if metric is None:
                        metric = self.default_metric
                if 'kmedoids' in ensamMethod:
                    if n_clusters is None:
                        n_clusters = self.default_n_clusters
                    if max_iter is None:
                        max_iter = self.default_max_iter
                    if random_seed is None:
                        random_seed = self.default_random_seed
                    if metric is None:
                        metric = self.default_metric
                    if RBFMethod is None:
                        RBFMethod = self.default_RBFMethod
                if 'factor' in ensamMethod:
                    if n_clusters is None:
                        n_clusters = self.default_n_clusters
                    if random_seed is None:
                        random_seed = self.default_random_seed                    
        # --------------------------------------------------
        
        if algorithm=="aggloKNN":
            self.METRICS_TYPES = {'euclidean', 'manhattan', 'cosine'}
        
        if algorithm=="mixMethod":
            self.METRICS_TYPES = {'euclidean', 'manhattan'}
            
        if algorithm not in self.ALGORITHMS:
            raise ValueError(
                f"Invalid algorithm '{algorithm}'. "
                f"Allowed values are: {self.ALGORITHMS}"
            )
        
        if algorithm == 'gaussianMix' and covariance_type not in self.COV_TYPES:
            raise ValueError(
                f"Invalid covariance_type '{covariance_type}'. "
                f"Allowed values are: {self.COV_TYPES}"
            )
        
        if algorithm == 'mixMethod' and 'gaussianMix' in ensamMethod and covariance_type not in self.COV_TYPES:
            raise ValueError(
                f"Invalid covariance_type '{covariance_type}'. "
                f"Allowed values are: {self.COV_TYPES}"
            )
        
        if algorithm == 'kde' and kernel not in self.KERNEL_TYPES:
            raise ValueError(
                f"Invalid kernel '{kernel}'. "
                f"Allowed values are: {self.KERNEL_TYPES}"
            )
        
        if algorithm in ['kde', 'aggloKNN', 'kmedoids'] and metric not in self.METRICS_TYPES:
            raise ValueError(
                f"Invalid metric '{metric}'. "
                f"Allowed values are: {self.METRICS_TYPES}"
            )
        
        if algorithm == 'mixMethod' and any(method in ensamMethod for method in ['aggloKNN', 'kmedoids']) and metric not in self.METRICS_TYPES:
            raise ValueError(
                f"Invalid metric '{metric}'. "
                f"Allowed values are: {self.METRICS_TYPES}"
            )
        
        if (algorithm=="mixMethod") and (len(ensamMethod)==0 or len(ensamMethod)>3):
            raise ValueError(
                "For this algorithm, the hyperparameter ensamMethod must have a length greater than zero and less than four."
            )
        
        if (algorithm=="mixMethod"):
            for k in range(len(ensamMethod)):
                if (ensamMethod[k] not in self.ALGORITHMS_3CHANNELS):
                    raise ValueError(
                        f"Algorithm type {ensamMethod[k]} not allowed for mixMethod; the allowed algorithms are: {self.ALGORITHMS_3CHANNELS}."
                    )
        
        if (algorithm=="mixMethod") and (len(ensamMethod) != len(set(ensamMethod))):
            raise ValueError(
                "Algorithms cannot be repeated."
            )
            
        if algorithm in ["kde","aggloKNN"] and (n_clusters=="auto" or isinstance(n_clusters, list)):
            raise ValueError(
                "For these algorithms ('kde', 'aggloKNN'), the 'auto' option to automatically select the optimal number of clusters is not enabled."
            )
        
        if not isinstance(npy_dtype, str) or npy_dtype not in self.NPY_DTYPES:
            raise ValueError(
                f"Invalid npy_dtype {npy_dtype!r}. Allowed values are: {self.NPY_DTYPES}"
            )
        super().__init__(problem=problem, verbose=verbose, format=format, target=target)
        if npy_dtype == "float64" and self.format == constants.png_format:
            raise ValueError(
                "npy_dtype='float64' is only valid when format='npy' or format='both'"
            )
        self.npy_dtype = npy_dtype
        self._image_size_request = request_for("Clusters", checked_size)
        self._image_shape = None  # fitted canvas (height, width)
        if normalize is not None:
            warnings.warn(
                "The 'normalize' parameter is deprecated and has no effect. "
                "Clusters always applies StandardScaler preprocessing. "
                "This parameter will be removed in a future version.",
                FutureWarning,
                stacklevel=2
        )
        self.scale = StandardScaler()
        self.algorithm=algorithm
        self.n_clusters=n_clusters
        self.random_seed=random_seed
        self.n_init=n_init
        self.max_iter = max_iter
        self.algorithmMethod = algorithmMethod
        self.covariance_type = covariance_type
        self.ensamMethod = ensamMethod
        self.bandwidth=bandwidth
        self.kernel=kernel
        if metric=="manhattan":
            metric="cityblock"
        self.metric=metric
        self.RBFMethod=RBFMethod
        self._coord_medoid_indices = None
        self._coord_feature_names = None
        self._coord_state_available = False
        self._coord_in_search = False
        self._fit_cluster_mode = None

    _CLUSTER_MODE_KMEDOIDS_METRICS = ("euclidean", "cityblock", "chebyshev", "manhattan")

    def _reset_private_fit_state(self) -> None:
        super()._reset_private_fit_state()
        self._coord_state_available = False
        self._fit_cluster_mode = None

    def _resolve_post_fit_transformer_type(self, base_transformer_type: Optional[str]) -> Optional[str]:
        scale_type = self._format_transformer_type(self.__dict__.get("scale"))
        if base_transformer_type is not None and scale_type is not None:
            return f"{base_transformer_type} -> {scale_type}"
        return scale_type if scale_type is not None else base_transformer_type

    def _resolve_fitted_transformer_type(self) -> Optional[str]:
        if "_fit_transformer_type" in self.__dict__:
            return self._validate_fit_transformer_type_value(
                self.__dict__["_fit_transformer_type"],
                owner="Clusters._fit_transformer_type",
                error_cls=RuntimeError,
            )
        scale = self.__dict__.get("scale")
        scale_type = self._format_transformer_type(scale) if scale is not None else None
        tr = self.__dict__.get("transformer")
        tr_type = self._format_transformer_type(tr) if tr is not None else None
        if tr_type is not None and scale_type is not None:
            return f"{tr_type} -> {scale_type}"
        return scale_type if scale_type is not None else tr_type

    @classmethod
    def _validate_cluster_mode_descriptor(cls, value: Any, *, owner: str, error_cls):
        if value is None:
            return None
        if type(value) is not tuple or len(value) != 4:
            raise error_cls(
                f"Invalid {owner}: '_fit_cluster_mode' must be a 4-tuple or None "
                f"(got {type(value).__name__})."
            )
        alg, ensam_t, rbf_eff, kmed_metric = value
        if type(alg) is not str or alg not in cls.ALGORITHMS:
            raise error_cls(
                f"Invalid {owner}: '_fit_cluster_mode' has invalid algorithm {alg!r}."
            )
        if type(ensam_t) is not tuple:
            raise error_cls(
                f"Invalid {owner}: '_fit_cluster_mode' ensamMethod entry must be a tuple."
            )
        if alg == "mixMethod":
            if (
                len(ensam_t) == 0
                or len(ensam_t) > 3
                or not all(type(m) is str and m in cls.ALGORITHMS_3CHANNELS for m in ensam_t)
                or len(set(ensam_t)) != len(ensam_t)
            ):
                raise error_cls(
                    f"Invalid {owner}: '_fit_cluster_mode' has invalid mixMethod channels {ensam_t!r}."
                )
        elif ensam_t != ():
            raise error_cls(
                f"Invalid {owner}: '_fit_cluster_mode' ensamMethod must be () for mono algorithm {alg!r}."
            )

        uses_rbf = (alg in ("kmeans", "kmedoids")) or (
            alg == "mixMethod" and any(m in ("kmeans", "kmedoids") for m in ensam_t)
        )
        if uses_rbf:
            if type(rbf_eff) is not bool:
                raise error_cls(
                    f"Invalid {owner}: '_fit_cluster_mode' RBF flag must be a Python bool "
                    f"(got {type(rbf_eff).__name__})."
                )
        elif rbf_eff is not None:
            raise error_cls(
                f"Invalid {owner}: '_fit_cluster_mode' RBF flag must be None for non-RBF mode."
            )

        uses_kmed = (alg == "kmedoids") or (alg == "mixMethod" and "kmedoids" in ensam_t)
        if uses_kmed:
            if type(kmed_metric) is not str or kmed_metric not in cls._CLUSTER_MODE_KMEDOIDS_METRICS:
                raise error_cls(
                    f"Invalid {owner}: '_fit_cluster_mode' has invalid kmedoids metric {kmed_metric!r}."
                )
        elif kmed_metric is not None:
            raise error_cls(
                f"Invalid {owner}: '_fit_cluster_mode' kmedoids metric must be None when kmedoids is inactive."
            )

        return (alg, ensam_t, rbf_eff, kmed_metric)

    @classmethod
    def _try_derive_cluster_mode_from_dict(cls, variables: dict):
        alg = variables.get("algorithm")
        if type(alg) is not str or alg not in cls.ALGORITHMS:
            return None
        if alg == "mixMethod":
            raw_ensam = variables.get("ensamMethod")
            if (
                not isinstance(raw_ensam, (list, tuple))
                or len(raw_ensam) == 0
                or len(raw_ensam) > 3
                or not all(type(m) is str and m in cls.ALGORITHMS_3CHANNELS for m in raw_ensam)
                or len(set(raw_ensam)) != len(raw_ensam)
            ):
                return None
            ensam_t = tuple(raw_ensam)
        else:
            ensam_t = ()

        uses_rbf = (alg in ("kmeans", "kmedoids")) or (
            alg == "mixMethod" and any(m in ("kmeans", "kmedoids") for m in ensam_t)
        )
        if uses_rbf:
            if "RBFMethod" not in variables:
                return None
            raw_rbf = variables["RBFMethod"]
            if not isinstance(raw_rbf, (bool, np.bool_)):
                return None
            rbf_eff = bool(raw_rbf)
        else:
            rbf_eff = None

        uses_kmed = (alg == "kmedoids") or (alg == "mixMethod" and "kmedoids" in ensam_t)
        if uses_kmed:
            if "metric" not in variables:
                return None
            raw_metric = variables["metric"]
            if type(raw_metric) is not str or raw_metric not in cls._CLUSTER_MODE_KMEDOIDS_METRICS:
                return None
            kmed_metric = raw_metric
        else:
            kmed_metric = None

        return (alg, ensam_t, rbf_eff, kmed_metric)

    def _validate_fitted_cluster_mode_consistency(self):
        if "_fit_cluster_mode" in self.__dict__:
            mode = self._validate_cluster_mode_descriptor(
                self.__dict__["_fit_cluster_mode"],
                owner="Clusters._fit_cluster_mode",
                error_cls=RuntimeError,
            )
            if mode is None:
                return ("unverified", None)
        else:
            mode = self._try_derive_cluster_mode_from_dict(self.__dict__)
            if mode is None:
                return ("unverified", None)

        mode_alg, mode_ensam, mode_rbf, mode_metric = mode
        if getattr(self, "algorithm", None) != mode_alg:
            raise RuntimeError(
                f"Clusters configuration mismatch: fitted algorithm was {mode_alg!r}, "
                f"but current algorithm is {getattr(self, 'algorithm', None)!r}; refit the encoder."
            )
        if mode_alg == "mixMethod":
            cur_ensam = getattr(self, "ensamMethod", None)
            if not isinstance(cur_ensam, (list, tuple)) or tuple(cur_ensam) != mode_ensam:
                raise RuntimeError(
                    f"Clusters configuration mismatch: fitted ensamMethod was {mode_ensam!r}, "
                    f"but current ensamMethod is {cur_ensam!r}; refit the encoder."
                )
        if mode_rbf is not None:
            cur_rbf = getattr(self, "RBFMethod", None)
            if not isinstance(cur_rbf, (bool, np.bool_)) or bool(cur_rbf) is not mode_rbf:
                raise RuntimeError(
                    f"Clusters configuration mismatch: fitted RBFMethod was {mode_rbf!r}, "
                    f"but current RBFMethod is {cur_rbf!r}; refit the encoder."
                )
        if mode_metric is not None:
            cur_metric = getattr(self, "metric", None)
            if cur_metric != mode_metric:
                raise RuntimeError(
                    f"Clusters configuration mismatch: fitted kmedoids metric was {mode_metric!r}, "
                    f"but current metric is {cur_metric!r}; refit the encoder."
                )
        return ("accredited", mode)
    
    @staticmethod
    def _rbf_transform(distances, sigma):
        """Apply Gaussian RBF, using its zero-width limit when sigma is zero."""
        if sigma == 0:
            return (distances == 0).astype(float)
        return np.exp(-(distances**2)/(2*sigma**2))
    
    
    @staticmethod
    def _to_uint8_safe(values):
        """
        Convert pixel intensities to uint8 safely.
    
        Finite values are rounded and clipped to [0, 255].
        NaN and infinite values are rejected.
        """
        values = np.asarray(values)
    
        if not np.all(np.isfinite(values)):
            raise ValueError(
                "Non-finite pixel intensities detected "
                "(NaN or infinity)."
            )
    
        values = np.clip(np.rint(values), 0, 255)
    
        return values.astype(np.uint8)

    def _fit_distance_scaler(self, values):
        """Use the full similarity range for zero-width RBF models."""
        if self.RBFMethod and self.sigma == 0:
            values = np.vstack((np.zeros(values.shape[1]), np.ones(values.shape[1])))
        return MinMaxScaler(feature_range=(0,255)).fit(values)

    def _supports_npy_export(self) -> bool:
        return True

    def _supports_dual_export(self) -> bool:
        return True

    def _strict_npy_destination_guard(self) -> bool:
        return True

    def _npy_legacy_destination_compat(self) -> bool:
        return True

    def _resolve_npy_dtype(self):
        npy_dtype = getattr(self, "npy_dtype", self.default_npy_dtype)
        if npy_dtype == "uint8":
            return np.uint8
        if npy_dtype == "float64":
            return np.float64
        raise ValueError(
            f"Invalid npy_dtype {npy_dtype!r}. Allowed values are: {self.NPY_DTYPES}"
        )

    def _img_to_files(self, image_matrix, png_file, npy_file):
        from TINTOlib.utils.image_io import _write_clusters_pair

        expected_dtype = self._resolve_npy_dtype()
        arr = np.asarray(image_matrix)
        if expected_dtype == np.uint8:
            u8 = arr if arr.dtype == np.uint8 else self._to_uint8_safe(arr)
            npy_arr = u8
        else:
            npy_arr = np.asarray(arr, dtype=np.float64)
            u8 = self._to_uint8_safe(npy_arr)
        _write_clusters_pair(
            u8, npy_arr, png_file, npy_file, expected_dtype=expected_dtype
        )

    def _img_to_file(self, image_matrix, file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return
        if self.format == constants.npy_format:
            from TINTOlib.utils.image_io import _write_clusters_npy

            expected_dtype = self._resolve_npy_dtype()
            arr = np.asarray(image_matrix)
            if expected_dtype == np.uint8 and arr.dtype != np.uint8:
                arr = self._to_uint8_safe(arr)
            _write_clusters_npy(
                arr, file, expected_dtype=expected_dtype, overwrite=True
            )
            return
        raster = np.uint8(image_matrix)
        # Only a trailing single-channel axis: a height or width of 1 is part of the canvas.
        if raster.ndim == 3 and raster.shape[-1] == 1:
            raster = raster[..., 0]
        img = Image.fromarray(raster)
        img.save(file)
    
    def __initialValues(self):
        
        self.modelList=[]
        self.minmaxList=[]
        self.ordenClusters=[]
        self.model=None
        self.minmax=None
        self.predictMix=[]
        self.kdeDistributions=[]
        self._coord_medoid_indices = None
        self._coord_feature_names = None
        self._coord_state_available = False
    
    def _canvas_for(self, k):
        """Canvas ``(height, width)`` holding ``k`` entities.

        States saved before ``image_size`` have no fitted shape and are square.
        """
        shape = self.__dict__.get("_image_shape")
        if shape is None:
            side = int(np.ceil(np.sqrt(k)))
            return (side, side)
        height, width = shape
        if k > height * width:
            raise RuntimeError(
                f"Clusters fitted canvas ({height}, {width}) cannot hold {k} entities."
            )
        return (height, width)

    def _check_fit_capacity(self, n_features):
        """Reject a too small explicit canvas before fit modifies anything."""
        shape = self.__dict__.get("_image_size_request")
        if not isinstance(shape, tuple):
            return
        items = "clusters"
        if self.algorithm == "kde":
            needed, items = n_features, "features"
        elif isinstance(self.n_clusters, (int, np.integer)):
            needed = self.n_clusters
        else:
            # Automatic search: reject early only if no candidate can fit.
            candidates = self.n_clusters if isinstance(self.n_clusters, list) else [9]
            if not candidates or not all(type(val) is int for val in candidates):
                return
            needed = min(candidates)
        check_capacity(shape, needed, items)

    def _build_image_tensor(self, x, *, quantize: bool, shape=None):
        """Build uint8 (channel-wise quantized) or pre-quantization float64 image tensors.

        When ``quantize=True`` (default PNG and uint8 NPY paths), each channel is
        quantized to ``uint8`` before stacking so ``mixMethod`` never allocates a
        stacked ``(N, dim, dim, 3)`` ``float64`` RGB buffer.
        """
        listArrayIn = []

        if isinstance(x, list):
            pad_dtype = np.uint8 if quantize else np.float64
            height, width = shape or self._canvas_for(x[0].shape[1])
            emptyChanel = np.zeros((x[0].shape[0], height * width), dtype=pad_dtype)
            for i, k in enumerate(x):
                xTrans = self.minmaxList[i].transform(k)
                height, width = shape or self._canvas_for(xTrans.shape[1])
                arrayIn = np.zeros((xTrans.shape[0], height * width), dtype=np.float64)
                arrayIn[:, : xTrans.shape[1]] = xTrans
                if not np.all(np.isfinite(arrayIn)):
                    raise ValueError(
                        "Non-finite pixel intensities detected (NaN or infinity)."
                    )
                channel_arr = arrayIn.reshape(-1, height, width)
                if quantize:
                    channel_arr = self._to_uint8_safe(channel_arr)
                listArrayIn.append(channel_arr)
            for i in range(len(x), 3):
                listArrayIn.append(emptyChanel.reshape(-1, height, width))
            out = np.stack([listArrayIn[0], listArrayIn[1], listArrayIn[2]], axis=-1)
        else:
            x_scaled = self.minmax.transform(x)
            if self.algorithm == "kmeans" or self.algorithm == "kmedoids":
                order = np.array(self.ordenClusters, dtype=int)
                x_scaled = x_scaled[:, order]
            height, width = shape or self._canvas_for(x_scaled.shape[1])
            arrayIn = np.zeros((x_scaled.shape[0], height * width), dtype=np.float64)
            arrayIn[:, : x_scaled.shape[1]] = x_scaled
            if not np.all(np.isfinite(arrayIn)):
                raise ValueError(
                    "Non-finite pixel intensities detected (NaN or infinity)."
                )
            out = arrayIn.reshape(-1, height, width)
            if quantize:
                out = self._to_uint8_safe(out)

        return out

    def __xTransforImage(self,x,shape=None):
        
        """
        - It handles two possible cases depending on the type of data stored in x.
        - x is list:
            - It will construct an image with three color channels.
            - Create an “empty” channel in case channels are missing.
            - For each block/channel k in the list, it normalizes it and converts it into a 2D image.
            - Scaling/normalization: The goal is to map values to an image-friendly range (typically 0–255).
            - Compute square dimension: We want to place the features on a square grid of size dim x dim.
            - Zero-padding to complete the square: It copies the real features at the beginning and leaves the rest as zeros.
            - Quantize each channel to uint8 before stacking into the 3-channel tensor.
            - At the end, listArrayIn is a list of uint8 tensors with shape (n, dim, dim).
            - If there are fewer than 3 channels, pad them until reaching 3 uint8 channels.
            - Stack them into a single uint8 tensor with 3 channels.
        - x not is list:
            - Grayscale image (one channel).
            - Reorder the features if the algorithm is k-means or k-medoids. The goal is to keep “related” features close together when converting 
              them into an image.
            - Convert the feature vector into a 2D uint8 grid.
        """
        
        return self._build_image_tensor(x, quantize=True, shape=shape)

    def __xTransformPreQuant(self, x):
        """Build the float64 image tensor immediately prior to uint8 quantization.

        Values are on the [0, 255] scale produced by the fitted training
        MinMaxScaler (and may fall outside [0, 255] on unseen data before
        clipping). Padding positions and unused mixMethod channels are 0.0.
        """
        return self._build_image_tensor(x, quantize=False)
    
    def __centroidsOrder(self,centroids):
        
        """
        - It computes the pairwise distances between every pair of centroids (Euclidean distance).
        - It builds a sequence by chaining together nearby centroids.
        - The goal is to fill self.ordenClusters with all cluster indices, ordered by proximity.
        - It starts the chain with the closest pair.
        - It filters the pairs to those that involve the current cluster.
        - It looks for the shortest pair among them.
        - Then it selects the “other end” of the pair, making sure it is not already in self.ordenClusters.
            - If the first index of the pair is not yet in the order, it adds it.
            - If it is already present, it adds the second one.
        - Then it removes pairs that involve the old index.
        - Overall, the goal is to build a path-like route that keeps jumping to the cluster closest to the last one added, while avoiding repeated clusters.
        """
        self.ordenClusters=[]
        listDist=[]
        for i in range(len(centroids)):
            for j in range(i+1,len(centroids)):
                distance=np.sqrt(np.sum((centroids[i]-centroids[j])**2))
                listDist.append([i,j,distance])
        listDist=np.array(listDist)
        
        ind=None
        while len(self.ordenClusters)<len(centroids):
            if ind is None:
                idx_min = np.argmin(listDist[:, 2])
                self.ordenClusters.append(listDist[idx_min,0])
                self.ordenClusters.append(listDist[idx_min,1])
                ind=listDist[idx_min,1]
                listDist=listDist[(listDist[:,0]!=listDist[idx_min,0]) & (listDist[:,1]!=listDist[idx_min,0])]
            else:
                listAux=listDist[(listDist[:,0]==ind) | (listDist[:,1]==ind)]
                idx_min = np.argmin(listAux[:, 2])
                if listAux[idx_min,0] not in self.ordenClusters:
                    self.ordenClusters.append(listAux[idx_min,0])
                    newInd=listAux[idx_min,0]
                else:
                    self.ordenClusters.append(listAux[idx_min,1])
                    newInd=listAux[idx_min,1]
                listDist=listDist[(listDist[:,0]!=ind) & (listDist[:,1]!=ind)]
                ind=newInd
    
    # YA NO SE USA: pip install pyclustering
    def __kmedoids_pam(self,X, K, max_iter=100, random_state=0):
        
        """
        This function implements k-medoids using the PAM (Partitioning Around Medoids) algorithm in an iterative way: it selects K medoids 
        (real points from the dataset) and alternates between assigning each point to the nearest medoid and recomputing the best medoid within 
        each cluster, until convergence or the maximum number of iterations is reached.
            - Selects K distinct indices from 0..n−1 without replacement. Those points will be the initial medoids.
            - Each iteration has two phases: assignment and update.
            - Assignment phase:
                - cdist(X, X[medoid_indices]) computes a distance matrix.
                - np.argmin(D, axis=1) assigns each point to the nearest medoid.
                - It copies the current medoids; they will be replaced by better candidates as the algorithm proceeds.
            - Updata phase:
                - For each cluster k, it retrieves the indices of the points assigned to it.
                - If the cluster is empty (no points were assigned), it skips it.
                - intra_D: internal distance matrix of the cluster:
                    Shape (m, m) if the cluster has m points. intra_D[a, b] = distance between point a and point b within the cluster.
                - costs = intra_D.sum(axis=1):
                    For each candidate medoid (each point in the cluster), it computes its cost: cost(candidate j) = sum of distances from j to 
                    all other points in the cluster. This measures how “central” the point is (in the sense of minimizing total distance).
                - best = cluster_points[np.argmin(costs)]:
                    Selects as the new medoid the cluster point with the lowest total cost. By definition, this is the optimal medoid within the 
                    cluster for that distance metric.
                - Finally, it updates the medoid index for cluster k.
                - If, after recomputation, the medoids did not change, the algorithm has converged and stops. If they did change, it replaces them 
                  and proceeds to the next iteration.
            - Return values:
                - medoid_indices: final indices of the K medoids.
                - labels: final assignment of each point to its nearest cluster.
        """
        
        rng = np.random.RandomState(random_state)
        n = X.shape[0]
    
        # Inicialización
        medoid_indices = rng.choice(n, K, replace=False)        
        
        for _ in range(max_iter):
            # Asignación
            D = cdist(X, X[medoid_indices], metric=self.metric)
            labels = np.argmin(D, axis=1)
    
            new_medoids = medoid_indices.copy()
    
            # Actualización
            for k in range(K):
                cluster_points = np.where(labels == k)[0]
                if len(cluster_points) == 0:
                    continue
    
                intra_D = cdist(X[cluster_points], X[cluster_points], metric=self.metric)
                costs = intra_D.sum(axis=1)
                best = cluster_points[np.argmin(costs)]
                new_medoids[k] = best
    
            if np.all(new_medoids == medoid_indices):
                break
    
            medoid_indices = new_medoids
    
        return medoid_indices, labels
        
    def createImage(self, x, y, folder):
        """
        Generate synthetic images from algorithm-transformed features.
    
        Parameters
        ----------
        x : numpy.ndarray or list of numpy.ndarray
            Features already transformed by the selected CLUSTERS
            algorithm, before the final image intensity scaling.
    
        y : array-like or None
            Target values. None is allowed for unsupervised problems.
    
        folder : str or Path
            Destination folder for generated images.
        """
    
        # Validate input features
        if isinstance(x, list):
            if not x:
                raise ValueError("x cannot be an empty list.")
    
            if not all(
                isinstance(channel, np.ndarray)
                and channel.ndim == 2
                for channel in x
            ):
                raise ValueError(
                    "Each channel in x must be a 2D numpy array."
                )
    
            n_samples = x[0].shape[0]
    
            if any(
                channel.shape[0] != n_samples
                for channel in x
            ):
                raise ValueError(
                    "All channels must have the same number of samples."
                )
    
        else:
            if not isinstance(x, np.ndarray) or x.ndim != 2:
                raise ValueError(
                    "x must be a 2D numpy array."
                )
    
            n_samples = x.shape[0]
    
        # Validate target values
        if y is None:
            Y = None
    
        else:
            Y = np.asarray(y)
    
            if Y.ndim == 2 and Y.shape[1] == 1:
                Y = Y[:, 0]
    
            if Y.ndim != 1:
                raise ValueError(
                    "y must be a one-dimensional array "
                    "or a single-column table."
                )
    
            if len(Y) != n_samples:
                raise ValueError(
                    f"y length ({len(Y)}) does not match "
                    f"number of samples ({n_samples})."
                )
    
        # Convert algorithm features into image matrices (single pass)
        if (
            getattr(self, "npy_dtype", self.default_npy_dtype) == "float64"
            and self.format in (constants.npy_format, constants.both_format)
        ):
            x = self.__xTransformPreQuant(x)
        else:
            x = self.__xTransforImage(x)
    
        # Generate images
        for i, sample in enumerate(x):
    
            target = None if Y is None else Y[i]
    
            self._save_image(sample, target, i)

            
    def __kmeans(self,X,clustersIni, seedIni, typeProc=None):
        
        """
        1. It trains a scikit-learn KMeans model on X (storing it in self.model or self.modelList depending on typeProc), and it also prepares a MinMaxScaler to map distances to the centroids into the [0, 255] range (which is later used to turn those distances into “pixels” when creating images).
        2. If typeProc is None, it computes a cluster ordering (self.ordenClusters) based on how close the centroids are to each other, and then uses that ordering to reorder the “features” (centroid-distance features) so the image-like representation has more structure.
        
        - It creates the KMeans object using the parameters stored in self.
        - Training and creation of an “auxiliary dataset”: distances to centroids.
        - One channel case:
            - It trains KMeans on X.
            - It applies transform to X in order to generate the MinMaxScaler.
            - It scales those distances to an image-friendly range.
            - It obtains the centroids.
            - Calls the method that orders the centroids by proximity.            
        - Three channels case:
            - The main difference in how the data is handled compared to the single-channel case is that, when working with a list, we apply the trained model, the transform operation, and the MinMax scaling to each element of the list; additionally, with three channels, the column order is not modified.            
        """
        
        from sklearn.cluster import KMeans
                
        kmeans = KMeans(n_clusters=clustersIni, random_state=seedIni, n_init=self.n_init, max_iter=self.max_iter, algorithm=self.algorithmMethod) 
        
        if typeProc is None:
            self.model=kmeans.fit(X)
            auxX = self.model.transform(X)
            if self.RBFMethod:
                self.sigma = np.mean(auxX)
                auxX = self._rbf_transform(auxX, self.sigma)
            self.minmax=self._fit_distance_scaler(auxX)
        else:
            self.modelList.append(kmeans.fit(X))
            auxX = self.modelList[len(self.modelList)-1].transform(X)
            if self.RBFMethod:
                self.sigma = np.mean(auxX)
                auxX = self._rbf_transform(auxX, self.sigma)
            self.minmaxList.append(self._fit_distance_scaler(auxX))
        
        if typeProc is None:
            centroids = self.model.cluster_centers_            
            self.__centroidsOrder(centroids)
            
            
    def __gaussianMix(self,X,clustersIni, seedIni, typeProc=None):
        
        """
        It trains a scikit-learn Gaussian Mixture Model (GMM) and prepares a MinMaxScaler to map into [0, 255] using some “auxiliary features” that, in this case, are not distances but membership probabilities for each component.
        
        For the grayscale case it uses a single, simple model type; when using more than one channel and mixing multiple algorithms, it uses a list-type structure where each position stores one model per algorithm.
        """

        from sklearn.mixture import GaussianMixture
        
        n_init = 1 if self.n_init == "auto" else self.n_init
        gaussianMixVar = GaussianMixture(n_components=clustersIni, n_init=n_init, random_state=seedIni, max_iter=self.max_iter, covariance_type=self.covariance_type) 
        
        if typeProc is None:
            self.model=gaussianMixVar.fit(X)
            auxX = self.model.predict_proba(X)
            self.minmax=MinMaxScaler(feature_range=(0,255))
            self.minmax=self.minmax.fit(auxX)
        else:
            self.modelList.append(gaussianMixVar.fit(X))
            auxX = self.modelList[len(self.modelList)-1].predict_proba(X)
            self.minmaxList.append(MinMaxScaler(feature_range=(0,255)))
            self.minmaxList[len(self.minmaxList)-1]=self.minmaxList[len(self.minmaxList)-1].fit(auxX)
    
    def __factor(self,X,clustersIni, seedIni, typeProc=None):
        
        """
        It trains scikit-learn FactorAnalysis and scales its continuous latent factor scores
        (returned by transform) to [0, 255]. These are not cluster membership probabilities.
        
        For the grayscale case it uses a single, simple model type; when using more than one channel and mixing multiple algorithms, it uses a list-type structure where each position stores one model per algorithm.
        """

        from sklearn.decomposition import FactorAnalysis
        
        factorVar = FactorAnalysis(n_components=clustersIni, random_state=seedIni) 
        
        if typeProc is None:
            self.model=factorVar.fit(X)
            auxX = self.model.transform(X)
            self.minmax=MinMaxScaler(feature_range=(0,255))
            self.minmax=self.minmax.fit(auxX)
        else:
            self.modelList.append(factorVar.fit(X))
            auxX = self.modelList[len(self.modelList)-1].transform(X)
            self.minmaxList.append(MinMaxScaler(feature_range=(0,255)))
            self.minmaxList[len(self.minmaxList)-1]=self.minmaxList[len(self.minmaxList)-1].fit(auxX)
        
    def __aggloKNN(self,X,clustersIni,typeProc=None):
        
        """
        Is a two-phase hybrid approach:

        Unsupervised clustering using Agglomerative Clustering (hierarchical), with a k-NN connectivity constraint to restrict which points can be merged.

        Using the labels obtained from the clustering, it trains a supervised KNN model in order to compute predict_proba; those probabilities are then used as auxiliary features (later scaled to [0, 255]).
        
        This algorithm can be part of the mix of algorithms used for three color channels. Therefore, in the grayscale case the model is stored as a single (simple) object, whereas when it is represented with three color channels, it is stored in a list.
        """
        
        from sklearn.neighbors import kneighbors_graph
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.neighbors import KNeighborsClassifier
        
        Xnorm = normalize(X, norm="l2")
        
        n_conn = min(10, Xnorm.shape[0] - 1)
        n_conn = max(n_conn, 1)
        
        connectivity = kneighbors_graph(Xnorm, n_neighbors=n_conn, metric=self.metric)
        
        agg = AgglomerativeClustering(n_clusters=clustersIni,linkage="complete",connectivity=connectivity, metric=self.metric)
        
        labels_train = agg.fit_predict(Xnorm)
        
        n_knn = min(clustersIni * 3, Xnorm.shape[0] - 1)
        n_knn = max(n_knn, 1)
        
        knn = KNeighborsClassifier(
            n_neighbors=n_knn,        
            weights="uniform", 
            metric=self.metric,
            algorithm="brute"
        )
        
        if typeProc is None:
            self.model=knn.fit(Xnorm, labels_train)
            auxX = self.model.predict_proba(Xnorm)
            self.minmax=MinMaxScaler(feature_range=(0,255))
            self.minmax=self.minmax.fit(auxX)
        else:
            self.modelList.append(knn.fit(Xnorm, labels_train))
            auxX = self.modelList[len(self.modelList)-1].predict_proba(Xnorm)
            self.minmaxList.append(MinMaxScaler(feature_range=(0,255)))
            self.minmaxList[len(self.minmaxList)-1]=self.minmaxList[len(self.minmaxList)-1].fit(auxX)
    
    def __mixMethod(self,X,clustersIni, seedIni, final = None):
        
        """
        For each position in the ensamMethod hyperparameter list, a model is generated according to the algorithm chain specified at that position.
        """
        if "factor" in self.ensamMethod and clustersIni > len(X[0])-1:
            raise ValueError(
                "The number of clusters cannot be greater than the number of features for the factor algorithm."
            )
            
        for (indexLoop,methodIn) in enumerate(self.ensamMethod):
            if (methodIn=="aggloKNN"):
               self.__aggloKNN(X,clustersIni,"mix")
            elif (methodIn=="kmeans"):
               self.__kmeans(X,clustersIni,seedIni,"mix")
               if (final=="FINAL") and (self.RBFMethod==True):
                   self.sigmaArray[indexLoop]=self.sigma
            elif (methodIn=="gaussianMix"):
               self.__gaussianMix(X,clustersIni,seedIni,"mix")
            elif (methodIn=="kmedoids"):
               self.__kmedoids(X,clustersIni,seedIni,"mix")
               if (final=="FINAL") and (self.RBFMethod==True):
                   self.sigmaArray[indexLoop]=self.sigma
            elif (methodIn=="factor"):
               self.__factor(X,clustersIni,seedIni,"mix")
    
    def __kde(self,X):
        """
        This kde method builds a density-based representation of the data using Kernel Density Estimation (KDE) for each feature (column), and prepares that representation for image conversion (by scaling it to [0, 255]).

        For each feature in X:
            - It learns a one-dimensional density distribution (KDE).
            - It evaluates the density of each observed value under that distribution.
            - It uses those density values as new features.
            - It scales the result to [0, 255] so it can be treated as pixel intensity.

        The final result is a matrix where each value indicates how probable a given feature value is according to its estimated distribution.
        
        This algorithm cannot be used as a component of the three-color-channel representation because the image dimension depends on the data itself and cannot be controlled via clusters.
        """
        from sklearn.neighbors import KernelDensity
            
        kdeData = pd.DataFrame([])
        dfX=pd.DataFrame(X)
        for i,col in enumerate(dfX.columns):
            
            data = dfX[col].dropna().to_numpy().reshape(-1, 1)
            kde = KernelDensity(bandwidth=self.bandwidth, kernel=self.kernel, metric=self.metric)
            kde.fit(data)
            self.kdeDistributions.append(kde)
        
        kde_dict = {}
        
        from joblib import Parallel, delayed
        
        kdes = self.kdeDistributions
        cols = list(dfX.columns)
        
        def compute_col(i, col):
            
            data = dfX[col].to_numpy(dtype=float, copy=False)
            data = data[~np.isnan(data)]
            if data.size == 0:
                return str(i), np.array([])
            scores = np.exp(kdes[i].score_samples(data[:, None]))
            return str(i), scores
        
        results = Parallel(n_jobs=-1, prefer="processes")(
            delayed(compute_col)(i, col) for i, col in enumerate(cols)
        )
        
        kde_dict = dict(results)
        
        
        kdeData = pd.DataFrame(kde_dict)
        
        self.minmax=MinMaxScaler(feature_range=(0,255))
        self.minmax=self.minmax.fit(np.array(kdeData))
        
    def __kmedoids(self,X, clustersIni, seedIni,typeProc=None):
        
        """
        Its main function is to:

        Run k-medoids (PAM) to obtain the medoids and the assignments.

        Build a per-sample representation based on distances to the medoids.

        Prepare a MinMaxScaler [0, 255] to convert those distances into image-like intensities.

        Compute a cluster ordering to improve the spatial structure of the image when using grayscale.
        """
        
        medoid_indices, labels = self.__kmedoids_pam(
            X,
            K=clustersIni,
            max_iter=self.max_iter,
            random_state=seedIni
        )
        
        if typeProc is None:
            self.model=X[medoid_indices]
            if not getattr(self, "_coord_in_search", False):
                self._coord_medoid_indices = np.array(medoid_indices, dtype=np.int64, copy=True)
            auxX = cdist(X, self.model, metric=self.metric)
            if self.RBFMethod:
                self.sigma = np.mean(auxX)
                auxX = self._rbf_transform(auxX, self.sigma)
            self.minmax=self._fit_distance_scaler(auxX)
        else:
            self.modelList.append(X[medoid_indices])
            if not getattr(self, "_coord_in_search", False):
                if not isinstance(self._coord_medoid_indices, dict):
                    self._coord_medoid_indices = {}
                self._coord_medoid_indices[len(self.modelList) - 1] = np.array(
                    medoid_indices, dtype=np.int64, copy=True
                )
            auxX = cdist(X, self.modelList[len(self.modelList)-1], metric=self.metric)
            if self.RBFMethod:
                self.sigma = np.mean(auxX)
                auxX = self._rbf_transform(auxX, self.sigma)
            self.minmaxList.append(self._fit_distance_scaler(auxX))
        
        if typeProc is None:
            centroids = self.model            
            self.__centroidsOrder(centroids)
            
    # pip install scikit-image
    def __stability_score(self, images, sizeRes):
        
        """
        Calculate an average stability measure across a set of images using the Structural Similarity Index (SSIM).
        
        SSIM returns a value between:            
            - 1.0 identical images.
            - 0.0 no structural similarity.
            - < 0 very different images.
        - Window size must be at least 3.
        - SSIM requires the window size to be odd.
        - All unique combinations of image pairs are compared.
        """
        
        from skimage.metrics import structural_similarity as ssim
        
        if sizeRes < 3:
            raise ValueError("k must be >= 3")
        win_size=sizeRes if sizeRes % 2 == 1 else sizeRes - 1
        
        scores = []
        for i in range(len(images)):
            for j in range(i + 1, len(images)):
                img1, img2 = images[i], images[j]
        
                # Si es RGB: shape (H, W, 3)
                if img1.ndim == 3:
                    s = ssim(img1, img2, data_range=255, channel_axis=-1, win_size=int(win_size))
                else: # Grises: shape (H, W)
                    s = ssim(img1, img2, data_range=255, win_size=int(win_size))
                
                scores.append(s)
        
        return float(np.mean(scores)) if scores else 1.0
    
    def __optimalNClusters(self, X, method, Ks=None, n_seeds=4, typeProc=None):
        
        """
        It attempts to choose the “optimal” number of clusters K (from a list of candidate Ks) using a stability criterion: if changing the random seed results in a clustering outcome that remains similar, then that K is considered more stable and therefore better.
        
        For each candidate K, it runs the algorithm multiple times with different seeds 
            - Converts each run’s result into “images”.
            - Measures how similar those images are across seeds (SSIM).
            - Averages the scores.
            - Selects the K with the highest stability.
        """        
        
        if Ks is None:
            Ks = [9, 16, 25, 36, 49, 64, 81]        
        
        if method=="factor":
            Ks = [val for val in Ks if val < len(X[0])-1]
        if method=="mixMethod" and "factor" in self.ensamMethod:
            Ks = [val for val in Ks if val < len(X[0])-1]            
        
        seeds = list(range(n_seeds))
        stability_by_K = []
        xOpt=X[:10000]
        if (method=="mixMethod"):
            xOpt=X[:2000]
        for K in Ks:
            
            # 1) Generar el conjunto completo de imágenes para cada seed
            imgs_by_seed = []
            for seed in seeds:
                
                self.__initialValues()
                
                if method=="kmeans":
                    self.__kmeans(xOpt, K, seed)
                    XEX = self.model.transform(xOpt)
                    if self.RBFMethod:
                        sigma = np.mean(XEX)
                        XEX = self._rbf_transform(XEX, sigma)
                elif method=="gaussianMix":
                    self.__gaussianMix(xOpt, K, seed)
                    XEX = self.model.predict_proba(xOpt)
                elif method=="factor":
                    self.__factor(xOpt, K, seed)
                    XEX = self.model.transform(xOpt)
                elif method=="kmedoids":
                    self.__kmedoids(xOpt, K, seed)
                    XEX = cdist(xOpt, self.model, metric=self.metric)
                    if self.RBFMethod:
                        sigma = np.mean(XEX)
                        XEX = self._rbf_transform(XEX, sigma)
                elif method=="mixMethod":
                    self.__mixMethod(xOpt, K, seed)
                    self.predictMix=[]
                    for i,k in enumerate(self.ensamMethod):
                        if k=="kmeans":
                            XEX=self.modelList[i].transform(xOpt)
                            if self.RBFMethod:
                                sigma = np.mean(XEX)
                                XEX = self._rbf_transform(XEX, sigma)
                            self.predictMix.append(XEX)                            
                        elif k=="gaussianMix":
                            self.predictMix.append(self.modelList[i].predict_proba(xOpt))
                        elif k=="factor":
                            self.predictMix.append(self.modelList[i].transform(xOpt))
                        elif k=="aggloKNN":
                            xNorm = normalize(xOpt, norm="l2")
                            self.predictMix.append(self.modelList[i].predict_proba(xNorm))
                        elif k=="kmedoids":
                            XEX = cdist(xOpt, self.modelList[i], metric=self.metric)
                            if self.RBFMethod:
                                sigma = np.mean(XEX)
                                XEX = self._rbf_transform(XEX, sigma)
                            self.predictMix.append(XEX)
                    XEX = self.predictMix
                
                # K is chosen on square images, so image_size does not change the choice.
                side = int(np.ceil(np.sqrt(K)))
                XEX=self.__xTransforImage(XEX, shape=(side, side))
                
                imgs = XEX
                # imgs debe ser array: (N,H,W) o (N,H,W,3)
                imgs_by_seed.append(imgs)
                
            # 2) Estabilidad por instancia
            N = imgs_by_seed[0].shape[0]
            per_instance_scores = []
            
            for i in range(N):
                images_i = [imgs_by_seed[s][i] for s in range(len(seeds))]
                per_instance_scores.append(self.__stability_score(images_i,int(np.ceil(np.sqrt(K)))))
        
            stability_by_K.append(float(np.mean(per_instance_scores)))
        
        # K óptimo = el de mayor estabilidad
        best_idx = int(np.argmax(stability_by_K))
        best_K = Ks[best_idx]
        
        return best_K, dict(zip(Ks, stability_by_K))
        
    def loadHyperparameters(self, filename="objs.pkl"):
        """
        Load previously saved model state.
    
        Reject fitted legacy Clusters models that do not contain
        a fitted, instance-specific StandardScaler.
    
        Validation is performed before modifying the current object.
        Only load pickle files from trusted sources.
        """
    
        with open(filename, "rb") as f:
            variables = pickle.load(f)
    
        if not isinstance(variables, dict):
            raise TypeError(
                "Invalid Clusters hyperparameters file: "
                "expected a dictionary."
            )
    
        fitted = variables.get("_fitted", False)
    
        if not isinstance(fitted, (bool, np.bool_)):
            raise ValueError(
                "Invalid Clusters hyperparameters file: "
                "'_fitted' must be a boolean."
            )
    
        if fitted:
    
            scale = variables.get("scale")
    
            if not isinstance(scale, StandardScaler):
                raise RuntimeError(
                    "Incompatible Clusters model: the saved state "
                    "does not contain an individual StandardScaler. "
                    "This can occur with models saved using "
                    "TINTOlib 1.3.1. The original fitted scaler "
                    "cannot be recovered from this file. "
                    "Retrain the model using the corrected version."
                )
    
            try:
                check_is_fitted(scale)
    
                if not hasattr(scale, "n_features_in_"):
                    raise NotFittedError(
                        "Missing n_features_in_."
                    )
    
            except NotFittedError as exc:
                raise RuntimeError(
                    "Incompatible Clusters model: the saved "
                    "StandardScaler is not fitted. "
                    "Retrain the model using the corrected version."
                ) from exc
    
        # As the base class: a state without 'format' gets the default, never the receiver's.
        if "format" in variables:
            loaded_format = variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = constants.png_format

        # All compatibility checks passed.
        # Validate npy_dtype before mutating the object; legacy states without
        # npy_dtype resolve to default_npy_dtype ('uint8') regardless of the
        # receiver instance's prior configuration.
        if "npy_dtype" in variables:
            loaded_npy_dtype = variables["npy_dtype"]
            if (
                not isinstance(loaded_npy_dtype, str)
                or loaded_npy_dtype not in self.NPY_DTYPES
            ):
                raise ValueError(
                    f"Invalid npy_dtype {loaded_npy_dtype!r} in saved state. "
                    f"Allowed values are: {self.NPY_DTYPES}"
                )
        else:
            loaded_npy_dtype = self.default_npy_dtype

        norm_s = self._normalize_loaded_s_metadata(
            variables, raw_variables=variables, derive_transformer_from_scale=True
        )
        if "_fit_cluster_mode" in variables:
            loaded_fit_cluster_mode = self._validate_cluster_mode_descriptor(
                variables["_fit_cluster_mode"],
                owner="saved Clusters state",
                error_cls=_FittedStatePreMutationError,
            )
            if loaded_fit_cluster_mode is not None:
                m_alg, m_ensam, m_rbf, m_metric = loaded_fit_cluster_mode
                if "algorithm" in variables and variables["algorithm"] != m_alg:
                    raise _FittedStatePreMutationError(
                        f"Invalid saved Clusters state: '_fit_cluster_mode' algorithm {m_alg!r} "
                        f"conflicts with algorithm={variables['algorithm']!r}."
                    )
                if m_alg == "mixMethod" and "ensamMethod" in variables:
                    raw_em = variables["ensamMethod"]
                    if not isinstance(raw_em, (list, tuple)) or tuple(raw_em) != m_ensam:
                        raise _FittedStatePreMutationError(
                            f"Invalid saved Clusters state: '_fit_cluster_mode' ensamMethod {m_ensam!r} "
                            f"conflicts with ensamMethod={raw_em!r}."
                        )
                if m_rbf is not None and "RBFMethod" in variables:
                    raw_rb = variables["RBFMethod"]
                    if not isinstance(raw_rb, (bool, np.bool_)) or bool(raw_rb) is not m_rbf:
                        raise _FittedStatePreMutationError(
                            f"Invalid saved Clusters state: '_fit_cluster_mode' RBFMethod {m_rbf!r} "
                            f"conflicts with RBFMethod={raw_rb!r}."
                        )
                if m_metric is not None and "metric" in variables and variables["metric"] != m_metric:
                    raise _FittedStatePreMutationError(
                        f"Invalid saved Clusters state: '_fit_cluster_mode' metric {m_metric!r} "
                        f"conflicts with metric={variables['metric']!r}."
                    )
        elif bool(fitted):
            loaded_fit_cluster_mode = self._try_derive_cluster_mode_from_dict(variables)
        else:
            loaded_fit_cluster_mode = None

        from TINTOlib.utils.coordinates import (
            check_persisted_coord_flag,
            safe_copy_coord_payload,
        )

        persisted_coord_flag = check_persisted_coord_flag(variables, "_coord_state_available")
        loaded_alg = variables.get("algorithm")
        loaded_coord_complete = False
        if (
            persisted_coord_flag is not False
            and bool(fitted)
            and isinstance(loaded_alg, str)
            and loaded_alg in self.ALGORITHMS
        ):
            if loaded_alg == "kde":
                loaded_coord_complete = (
                    "kdeDistributions" in variables
                    and variables["kdeDistributions"] is not None
                    and "minmax" in variables
                    and variables["minmax"] is not None
                )
            elif loaded_alg == "mixMethod":
                ensam_v = variables.get("ensamMethod")
                loaded_coord_complete = (
                    isinstance(ensam_v, (list, tuple))
                    and len(ensam_v) > 0
                    and "modelList" in variables
                    and "minmaxList" in variables
                    and variables["modelList"] is not None
                    and variables["minmaxList"] is not None
                )
                if loaded_coord_complete and any(m in ensam_v for m in ("kmeans", "kmedoids")):
                    loaded_coord_complete = "RBFMethod" in variables
                if loaded_coord_complete and "kmedoids" in ensam_v:
                    loaded_coord_complete = "metric" in variables
            else:
                loaded_coord_complete = (
                    "model" in variables
                    and variables["model"] is not None
                    and "minmax" in variables
                    and variables["minmax"] is not None
                )
                if loaded_alg in ("kmeans", "kmedoids"):
                    loaded_coord_complete = (
                        loaded_coord_complete
                        and "ordenClusters" in variables
                        and variables["ordenClusters"] is not None
                        and "RBFMethod" in variables
                    )
                if loaded_alg == "kmedoids":
                    loaded_coord_complete = loaded_coord_complete and ("metric" in variables)

        loaded_image_shape = check_loaded_shape(variables.get("_image_shape"), "Clusters")

        # Restore state only after successful validation.
        for key, value in variables.items():
            setattr(self, key, value)
        self.format = loaded_format
        self._fitted = bool(fitted)
        self._fit_transformer_type = norm_s["_fit_transformer_type"] if bool(fitted) else None
        self._fit_feature_labels = norm_s["_fit_feature_labels"] if bool(fitted) else None
        for key in ("target", "_fit_target", "_fit_target_label"):
            setattr(self, key, norm_s[key])
        self._fit_cluster_mode = loaded_fit_cluster_mode if bool(fitted) else None
        self.npy_dtype = loaded_npy_dtype
        # States saved before image_size are square and must stay so, also on refit.
        if "_image_size_request" not in variables:
            self._image_size_request = "squared"
        self._image_shape = loaded_image_shape
        self._coord_in_search = False
        for key in ("sigma", "sigmaArray"):
            if key not in variables:
                self.__dict__.pop(key, None)
        for key in ("model", "minmax"):
            if key not in variables:
                setattr(self, key, None)
        for key in ("modelList", "minmaxList", "ordenClusters", "kdeDistributions", "predictMix"):
            if key not in variables:
                setattr(self, key, [])
        if "algorithm" not in variables:
            self.algorithm = None
        if not bool(fitted):
            self._coord_medoid_indices = None
            self._coord_feature_names = None
            self._coord_state_available = False
        else:
            # Preserve raw COORD metadata without silent int64 coercion or failing historical load.
            self._coord_medoid_indices = (
                safe_copy_coord_payload(variables["_coord_medoid_indices"])
                if "_coord_medoid_indices" in variables
                else None
            )
            self._coord_feature_names = (
                safe_copy_coord_payload(variables["_coord_feature_names"])
                if "_coord_feature_names" in variables
                else None
            )
            if persisted_coord_flag is False:
                self._coord_state_available = False
            else:
                self._coord_state_available = bool(bool(fitted) and loaded_coord_complete)
    
        if self.verbose:
            print(
                f"Hyperparameters successfully loaded "
                f"from {filename}."
            )


    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        
        self._check_fit_capacity(x.shape[1])
        requested_clusters = self.n_clusters
        self.__dict__.pop("sigma", None)
        self.sigmaArray = [0,0,0]
        self._fit_cluster_mode = None
        fit_feature_names = tuple(x.columns)
        X = x.values
        x=self.scale.fit_transform(X)
        
        if self.n_clusters=="auto" or isinstance(self.n_clusters,list):
            
            self.__initialValues()
            
            Ks=None
            if isinstance(self.n_clusters,list):
                if (all(type(val) is int for val in self.n_clusters)):
                    Ks=self.n_clusters
                else:
                    raise ValueError(
                        "The list of cluster numbers to be tested as optimal must consist of integer values."
                    )        
            
            if (self.algorithm in self.ALGOTITHMS_OPTIMAL):
                self._coord_in_search = True
                try:
                    self.n_clusters,*_ = self.__optimalNClusters(x, self.algorithm, Ks, n_seeds=6)
                finally:
                    self._coord_in_search = False
            else:
                print(f"An admission clustering algorithm must be selected: {self.ALGOTITHMS_OPTIMAL}")
            
        shape = None
        n_entities = x.shape[1] if self.algorithm == "kde" else self.n_clusters
        if isinstance(n_entities, (int, np.integer)):
            request = self.__dict__.get("_image_size_request", "squared")
            shape = resolve_shape(request, n_entities)
            try:
                check_capacity(shape, n_entities, "features" if self.algorithm == "kde" else "clusters")
            except ValueError:
                self.n_clusters = requested_clusters
                raise
        self.__dict__.pop("sigma", None)
        self.__initialValues()
        
        if (self.algorithm=="kmeans"):
            self.__kmeans(x,self.n_clusters,self.random_seed)
        elif (self.algorithm=="gaussianMix"):
            self.__gaussianMix(x,self.n_clusters,self.random_seed)
        elif (self.algorithm=="aggloKNN"):
            self.__aggloKNN(x,self.n_clusters)
        elif (self.algorithm=="kde"):
            self.__kde(x)
        elif (self.algorithm=="kmedoids"):
            self.__kmedoids(x,self.n_clusters,self.random_seed)
        elif (self.algorithm=="mixMethod"):
            self.__mixMethod(x,self.n_clusters,self.random_seed,"FINAL")
        elif (self.algorithm=="factor"):
            if self.n_clusters > len(x[0])-1:
                raise ValueError(
                    "The number of clusters cannot be greater than the number of features - 1."
                )
            self.__factor(x,self.n_clusters,self.random_seed)
            # FactorAnalysis returns at most one component per TRAIN sample: size the canvas for those.
            components = self.model.components_.shape[0]
            if components != self.n_clusters:
                shape = resolve_shape(self.__dict__.get("_image_size_request", "squared"), components)
        else:
            print(f"An admission clustering algorithm must be selected: {self.ALGORITHMS}")
        self._image_shape = shape
        if self.algorithm in self.ALGORITHMS:
            self._coord_feature_names = fit_feature_names if self.algorithm == "kde" else None
            self._coord_state_available = True
            self._fit_cluster_mode = self._try_derive_cluster_mode_from_dict(self.__dict__)

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        
        scale = self.__dict__.get("scale")
        if scale is None or not hasattr(scale, "n_features_in_"):
            raise RuntimeError(
                "Modelo Clusters incompatible o sin ajustar: no contiene un "
                "StandardScaler individual entrenado. Si fue guardado con "
                "TINTOlib v1.3.1, vuelva a entrenarlo desde los datos originales "
                "utilizando una instancia nueva de la versión corregida."
            )

        x = scale.transform(x.to_numpy())
        if (self.algorithm=="kmeans"):
            x = self.model.transform(x)
            if self.RBFMethod:
                x = self._rbf_transform(x, self.sigma)
        elif (self.algorithm=="gaussianMix"):
            x = self.model.predict_proba(x)
        elif (self.algorithm=="factor"):
            x = self.model.transform(x)
        elif (self.algorithm=="aggloKNN"):
            xNorm = normalize(x, norm="l2")
            x = self.model.predict_proba(xNorm)
        elif (self.algorithm=="kde"):
            kdeData = []
            dfX=pd.DataFrame(x)
            kde_dict = {}
            
            from joblib import Parallel, delayed
            kdes = self.kdeDistributions
            cols = list(dfX.columns)
            
            def compute_col(i, col):
                
                data = dfX[col].to_numpy(dtype=float, copy=False)
                data = data[~np.isnan(data)]
                if data.size == 0:
                    return str(i), np.array([])
                scores = np.exp(kdes[i].score_samples(data[:, None]))
                return str(i), scores
            
            results = Parallel(n_jobs=-1, prefer="processes")(
                delayed(compute_col)(i, col) for i, col in enumerate(cols)
            )
            
            kde_dict = dict(results)
            
            kdeData = pd.DataFrame(kde_dict)
            
            x=kdeData.to_numpy()
        elif (self.algorithm=="kmedoids"):
            x = cdist(x, self.model, metric=self.metric)
            if self.RBFMethod:
                x = self._rbf_transform(x, self.sigma)
        elif (self.algorithm=="mixMethod"):
            self.predictMix=[]
            for i,k in enumerate(self.ensamMethod):
                if k=="kmeans":
                    xIn=self.modelList[i].transform(x)
                    if self.RBFMethod:
                        xIn = self._rbf_transform(xIn, self.sigmaArray[i])
                    self.predictMix.append(xIn)
                elif k=="gaussianMix":
                    self.predictMix.append(self.modelList[i].predict_proba(x))
                elif k=="factor":
                    self.predictMix.append(self.modelList[i].transform(x))
                elif k=="aggloKNN":
                    xNorm = normalize(x, norm="l2")
                    self.predictMix.append(self.modelList[i].predict_proba(xNorm))
                elif k=="kmedoids":
                    xIn=cdist(x, self.modelList[i], metric=self.metric)
                    if self.RBFMethod:
                        xIn = self._rbf_transform(xIn, self.sigmaArray[i])
                    self.predictMix.append(xIn)
            x = self.predictMix
        if y is None:
            n_samples = x[0].shape[0] if isinstance(x, list) else x.shape[0]
            y = np.zeros(n_samples)
        self.createImage(x, y, self.folder)

    def _coord_score_semantics(self, alg: str) -> str:
        if alg == "kmeans":
            return (
                "pre_scale_rbf_similarity_from_euclidean"
                if self.RBFMethod
                else "pre_scale_euclidean_distance"
            )
        if alg == "kmedoids":
            metric_name = str(self.metric)
            return (
                f"pre_scale_rbf_similarity_from_{metric_name}"
                if self.RBFMethod
                else f"pre_scale_distance_{metric_name}"
            )
        if alg == "gaussianMix":
            return "pre_scale_gmm_posterior_probability"
        if alg == "aggloKNN":
            return "pre_scale_knn_cluster_probability"
        if alg == "factor":
            return "pre_scale_latent_factor_score"
        if alg == "kde":
            return "pre_scale_marginal_feature_kde_density"
        raise RuntimeError(f"Unsupported Clusters algorithm for entity coordinates: {alg!r}")

    @staticmethod
    def _validate_real_1d_bounds_vector(
        raw_val: Any,
        expected_len: int,
        *,
        label: str,
    ) -> np.ndarray:
        if raw_val is None or isinstance(raw_val, (bool, np.bool_, str, bytes, dict)):
            raise RuntimeError(
                f"{label} must be a 1D real numeric vector of length {expected_len} "
                f"(got {type(raw_val).__name__})."
            )
        if isinstance(raw_val, np.ndarray):
            if (
                raw_val.ndim != 1
                or raw_val.shape[0] != expected_len
                or raw_val.dtype.kind not in ("i", "u", "f")
            ):
                raise RuntimeError(
                    f"{label} must be a 1D real numeric ndarray of length {expected_len} "
                    f"(got shape={raw_val.shape}, dtype={raw_val.dtype!r})."
                )
            out = np.array(raw_val, dtype=np.float64, copy=True)
        elif isinstance(raw_val, (list, tuple)):
            if len(raw_val) != expected_len:
                raise RuntimeError(
                    f"{label} length ({len(raw_val)}) does not match expected width ({expected_len})."
                )
            vals = []
            for idx, elem in enumerate(raw_val):
                if isinstance(elem, (bool, np.bool_)) or not isinstance(
                    elem, (int, float, np.integer, np.floating)
                ):
                    raise RuntimeError(
                        f"{label}[{idx}] must be a real numeric scalar "
                        f"(got {type(elem).__name__})."
                    )
                try:
                    fval = float(elem)
                except OverflowError as exc:
                    raise RuntimeError(
                        f"{label}[{idx}] integer value is too large to represent as finite float64."
                    ) from exc
                vals.append(fval)
            out = np.array(vals, dtype=np.float64, copy=True)
        else:
            raise RuntimeError(
                f"{label} must be a 1D real numeric ndarray/list/tuple "
                f"(got {type(raw_val).__name__})."
            )
        if not np.isfinite(out).all():
            raise RuntimeError(f"{label} contains non-finite values.")
        return out

    @staticmethod
    def _validate_strict_sigma_scalar(raw_sigma: Any, *, label: str) -> float:
        if isinstance(raw_sigma, (bool, np.bool_)) or not isinstance(
            raw_sigma, (int, float, np.integer, np.floating)
        ):
            raise RuntimeError(
                f"{label} must be a finite real scalar >= 0 (got {type(raw_sigma).__name__})."
            )
        try:
            sigma_f = float(raw_sigma)
        except OverflowError as exc:
            raise RuntimeError(
                f"{label} integer value is too large to represent as finite float64."
            ) from exc
        if not math.isfinite(sigma_f) or sigma_f < 0.0:
            raise RuntimeError(
                f"{label} must be finite and >= 0 (got {raw_sigma!r})."
            )
        return sigma_f

    def _validate_channel_model_and_scaler(
        self,
        *,
        ch_idx: int,
        alg: str,
        model,
        minmax,
        use_orden: bool,
        medoid_idx_arr=None,
        strict_n_features_in: bool = False,
    ):
        from TINTOlib.utils.coordinates import (
            coerce_exact_int_vector,
            strict_int,
            validate_permutation,
        )

        if minmax is None or not hasattr(minmax, "n_features_in_"):
            raise RuntimeError(
                f"Clusters channel {ch_idx} ({alg}) is missing a fitted score MinMaxScaler."
            )
        if strict_n_features_in:
            k_scaler = strict_int(
                minmax.n_features_in_,
                f"Clusters channel {ch_idx} ({alg}) score scaler n_features_in_",
                minimum=1,
            )
        else:
            k_scaler = int(minmax.n_features_in_)
            if k_scaler < 1:
                raise RuntimeError(f"Clusters channel {ch_idx} ({alg}) has invalid score width {k_scaler}.")

        entity_ids = None
        if alg == "kmeans":
            if model is None or not hasattr(model, "cluster_centers_"):
                raise RuntimeError("Clusters kmeans model is missing cluster_centers_.")
            k_model = int(np.asarray(model.cluster_centers_).shape[0])
            entity_type = "centroid"
            instance_relation = "synthetic_centroid"
        elif alg == "kmedoids":
            if model is None:
                raise RuntimeError("Clusters kmedoids model is missing medoid prototypes.")
            med_arr = np.asarray(model)
            if med_arr.ndim != 2:
                raise RuntimeError(f"Clusters kmedoids model must be 2D (got shape {med_arr.shape}).")
            k_model = int(med_arr.shape[0])
            entity_type = "medoid"
            instance_relation = (
                "medoid_train_prototype"
                if medoid_idx_arr is not None
                else "medoid_prototype_index_unavailable_legacy"
            )
        elif alg == "gaussianMix":
            if model is None or not hasattr(model, "means_"):
                raise RuntimeError("Clusters gaussianMix model is missing means_.")
            k_model = int(np.asarray(model.means_).shape[0])
            entity_type = "gmm_component"
            instance_relation = "parametric_gmm_component"
        elif alg == "aggloKNN":
            if model is None or not hasattr(model, "classes_"):
                raise RuntimeError("Clusters aggloKNN model is missing public classes_ attribute.")
            classes = coerce_exact_int_vector(model.classes_, "Clusters.aggloKNN.classes_")
            k_model = int(classes.shape[0])
            entity_ids = classes.tolist()
            entity_type = "agglomerative_knn_cluster"
            instance_relation = "agglomerative_knn_cluster"
        elif alg == "factor":
            if model is None or not hasattr(model, "components_"):
                raise RuntimeError("Clusters factor model is missing components_.")
            k_model = int(np.asarray(model.components_).shape[0])
            entity_type = "latent_factor"
            instance_relation = "latent_factor"
        elif alg == "kde":
            kdes = getattr(self, "kdeDistributions", None)
            if not isinstance(kdes, list) or len(kdes) == 0:
                raise RuntimeError("Clusters kde model is missing kdeDistributions.")
            k_model = len(kdes)
            entity_type = "marginal_feature_kde"
            instance_relation = "marginal_feature_density"
        else:
            raise RuntimeError(f"Unsupported Clusters algorithm: {alg!r}")

        if k_model != k_scaler:
            raise RuntimeError(
                f"Clusters channel {ch_idx} ({alg}) model width ({k_model}) disagrees with "
                f"score scaler width ({k_scaler})."
            )

        if use_orden:
            orden = getattr(self, "ordenClusters", None)
            perm = validate_permutation(orden, k_scaler, name="Clusters.ordenClusters")
            slot_entity_ids = perm.tolist()
            ordering_mode = "ordenClusters"
        elif entity_ids is not None:
            slot_entity_ids = entity_ids
            ordering_mode = "natural_classes_"
        else:
            slot_entity_ids = list(range(k_scaler))
            ordering_mode = "natural"

        return k_scaler, entity_type, instance_relation, slot_entity_ids, ordering_mode

    def _inspect_channel_bounds(
        self,
        *,
        ch_idx: int,
        ch_name: str,
        alg: str,
        minmax,
        k_scaler: int,
        slot_entity_ids: list,
        ordering_mode: str,
        is_mix: bool,
        n_active_channels: int = 1,
    ):
        score_sem = self._coord_score_semantics(alg)
        entity_ids_tuple = tuple(int(e) for e in slot_entity_ids)

        fr = getattr(minmax, "feature_range", None)
        if (
            not isinstance(fr, (tuple, list))
            or len(fr) != 2
            or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) for v in fr)
        ):
            raise RuntimeError(
                f"Clusters channel {ch_idx} ({alg}) score scaler feature_range must be (0, 255) "
                f"(got {fr!r})."
            )
        try:
            fr_lo = float(fr[0])
            fr_hi = float(fr[1])
        except OverflowError as exc:
            raise RuntimeError(
                f"Clusters channel {ch_idx} ({alg}) score scaler feature_range contains "
                "integer value too large for float64."
            ) from exc
        if fr_lo != 0.0 or fr_hi != 255.0:
            raise RuntimeError(
                f"Clusters channel {ch_idx} ({alg}) score scaler feature_range must be (0, 255) "
                f"(got {fr!r})."
            )

        has_dmin = hasattr(minmax, "data_min_")
        has_dmax = hasattr(minmax, "data_max_")
        if has_dmin != has_dmax:
            raise RuntimeError(
                f"Clusters channel {ch_idx} ({alg}) score scaler has incomplete data_min_/data_max_."
            )
        if has_dmin and has_dmax:
            dmin = self._validate_real_1d_bounds_vector(
                getattr(minmax, "data_min_"),
                k_scaler,
                label=f"Clusters channel {ch_idx} ({alg}) score scaler data_min_",
            )
            dmax = self._validate_real_1d_bounds_vector(
                getattr(minmax, "data_max_"),
                k_scaler,
                label=f"Clusters channel {ch_idx} ({alg}) score scaler data_max_",
            )
            if np.any(dmin > dmax):
                raise RuntimeError(
                    f"Clusters channel {ch_idx} ({alg}) score scaler has inverted bounds (data_min_ > data_max_)."
                )
            scaler_bounds_present = True
        else:
            dmin = None
            dmax = None
            scaler_bounds_present = False

        def _make_entry(status, reason, bounds_val):
            return {
                "channel_index": int(ch_idx),
                "channel_name": ch_name,
                "algorithm": alg,
                "score_semantics": score_sem,
                "ordering": ordering_mode,
                "bounds_status": status,
                "bounds_unavailable_reason": reason,
                "entity_ids": entity_ids_tuple,
                "bounds": bounds_val,
            }

        rbf_active = alg in ("kmeans", "kmedoids") and bool(getattr(self, "RBFMethod", False))
        rbf_bw = None
        if rbf_active:
            if not is_mix:
                if "sigma" not in self.__dict__:
                    return _make_entry("unavailable", "legacy_rbf_sigma_unverified", None), None
                raw_sigma = self.__dict__["sigma"]
            else:
                if "sigmaArray" not in self.__dict__:
                    return _make_entry("unavailable", "legacy_rbf_sigma_unverified", None), None
                raw_arr = self.__dict__["sigmaArray"]
                if isinstance(raw_arr, np.ndarray):
                    if (
                        raw_arr.ndim != 1
                        or raw_arr.dtype.kind not in ("i", "u", "f")
                        or raw_arr.shape[0] < n_active_channels
                    ):
                        raise RuntimeError(
                            f"Clusters mixMethod channel {ch_idx} ({alg}) has invalid 1D numeric sigmaArray "
                            f"(shape={raw_arr.shape}, dtype={raw_arr.dtype!r}, active_channels={n_active_channels})."
                        )
                    raw_sigma = raw_arr[ch_idx]
                elif isinstance(raw_arr, (list, tuple)):
                    if len(raw_arr) < n_active_channels:
                        raise RuntimeError(
                            f"Clusters mixMethod channel {ch_idx} ({alg}) has truncated sigmaArray "
                            f"(len={len(raw_arr)}, active_channels={n_active_channels})."
                        )
                    raw_sigma = raw_arr[ch_idx]
                else:
                    raise RuntimeError(
                        f"Clusters mixMethod channel {ch_idx} ({alg}) has invalid sigmaArray "
                        f"(got {type(raw_arr).__name__})."
                    )

            sigma_f = self._validate_strict_sigma_scalar(
                raw_sigma, label=f"Clusters channel {ch_idx} ({alg}) RBF sigma"
            )
            rbf_bw = sigma_f
            if sigma_f == 0.0:
                return _make_entry("not_applicable", "prescribed_zero_width_rbf", None), 0.0

        if not scaler_bounds_present:
            return _make_entry("unavailable", "scaler_bounds_unavailable", None), rbf_bw

        if ordering_mode == "ordenClusters":
            pairs = tuple((float(dmin[int(e)]), float(dmax[int(e)])) for e in slot_entity_ids)
        else:
            pairs = tuple((float(dmin[s]), float(dmax[s])) for s in range(k_scaler))
        return _make_entry("available", None, pairs), rbf_bw

    @staticmethod
    def _aggregate_clusters_bounds(channel_entries: list):
        statuses = [entry["bounds_status"] for entry in channel_entries]
        if all(s == "available" for s in statuses):
            return (
                {
                    "domain": "pre_scale_entity_score",
                    "target_scale": (0.0, 255.0),
                    "channels": tuple(channel_entries),
                },
                "available",
            )
        if any(s == "available" for s in statuses):
            return (
                {
                    "domain": "pre_scale_entity_score",
                    "target_scale": (0.0, 255.0),
                    "channels": tuple(channel_entries),
                },
                "partial",
            )
        if all(s == "not_applicable" for s in statuses):
            return None, "not_applicable"
        return None, "unavailable"

    def _coord_inspect_active_channel(
        self,
        *,
        ch_idx: int,
        ch_name: str,
        alg: str,
        model,
        minmax,
        use_orden: bool,
        medoid_idx_arr,
        feature_names,
        include_bounds: bool = False,
        is_mix: bool = False,
        n_active_channels: int = 1,
    ):
        from TINTOlib.utils.coordinates import (
            validate_feature_names,
            validate_medoid_indices,
        )

        (
            k_scaler,
            entity_type,
            instance_relation,
            slot_entity_ids,
            ordering_mode,
        ) = self._validate_channel_model_and_scaler(
            ch_idx=ch_idx,
            alg=alg,
            model=model,
            minmax=minmax,
            use_orden=use_orden,
            medoid_idx_arr=medoid_idx_arr,
            strict_n_features_in=include_bounds,
        )

        validated_medoid_pos = None
        if alg == "kmedoids" and medoid_idx_arr is not None:
            scale_obj = self.__dict__.get("scale")
            n_seen = getattr(scale_obj, "n_samples_seen_", None)
            validated_medoid_pos = validate_medoid_indices(
                medoid_idx_arr,
                k_scaler,
                n_samples_seen=n_seen,
                name="Clusters._coord_medoid_indices",
            )

        kde_names = None
        if alg == "kde" and feature_names is not None:
            kde_names = validate_feature_names(
                feature_names, owner="Clusters(kde)", expected_len=k_scaler
            )

        height, width = self._canvas_for(k_scaler)
        # Channels must also agree on the square side of K, as before image_size.
        grid_key = (height, width, int(np.ceil(np.sqrt(k_scaler))))
        grid_dim = height if height == width else (height, width)
        score_sem = self._coord_score_semantics(alg)
        records = []
        for slot in range(k_scaler):
            r = slot // width
            c = slot % width
            ent_id = int(slot_entity_ids[slot])
            if alg == "kmedoids" and validated_medoid_pos is not None:
                train_pos = int(validated_medoid_pos[ent_id])
            else:
                train_pos = pd.NA
            if alg == "kde":
                f_idx = slot
                f_name = kde_names[slot] if kde_names is not None else None
            else:
                f_idx = pd.NA
                f_name = None
            records.append(
                {
                    "channel": ch_idx,
                    "channel_name": ch_name,
                    "channel_algorithm": alg,
                    "cell_status": "entity",
                    "slot_index": slot,
                    "row": r,
                    "column": c,
                    "row_start": r,
                    "row_end": r + 1,
                    "col_start": c,
                    "col_end": c + 1,
                    "entity_id": ent_id,
                    "entity_type": entity_type,
                    "score_semantics": score_sem,
                    "instance_relation": instance_relation,
                    "train_row_position": train_pos,
                    "feature_index": f_idx,
                    "feature": f_name,
                }
            )

        ch_meta = {
            "channel": ch_idx,
            "channel_name": ch_name,
            "status": "active",
            "algorithm": alg,
            "n_entities": k_scaler,
            "n_padding_pixels": (height * width) - k_scaler,
            "grid_dim": grid_dim,
            "ordering": ordering_mode,
            "score_semantics": score_sem,
        }
        if include_bounds:
            bounds_entry, rbf_bw = self._inspect_channel_bounds(
                ch_idx=ch_idx,
                ch_name=ch_name,
                alg=alg,
                minmax=minmax,
                k_scaler=k_scaler,
                slot_entity_ids=slot_entity_ids,
                ordering_mode=ordering_mode,
                is_mix=is_mix,
                n_active_channels=n_active_channels,
            )
            mono_orden = tuple(int(e) for e in slot_entity_ids) if use_orden else None
            return grid_key, k_scaler, records, ch_meta, bounds_entry, rbf_bw, mono_orden
        return grid_key, k_scaler, records, ch_meta

    def _build_entity_coordinates_payload(
        self,
        *,
        include_padding: bool = False,
        include_empty_channels: bool = False,
        include_bounds: bool = False,
    ):
        from TINTOlib.utils.coordinates import (
            build_clusters_entity_coordinates_df,
            build_clusters_spatial_metadata,
            is_flag_strict_true,
            strict_bool,
            strict_int,
        )

        strict_bool(include_padding, "include_padding")
        strict_bool(include_empty_channels, "include_empty_channels")

        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)
        if not is_flag_strict_true(self, "_coord_state_available", default_if_absent=True):
            raise RuntimeError(
                "Clusters spatial entity metadata is incomplete, invalidated, or unavailable "
                "(e.g., incomplete/vetoed loaded state); refit the encoder before querying entity_coordinates_."
            )
        scale = self.__dict__.get("scale")
        if scale is None or not hasattr(scale, "n_features_in_"):
            raise RuntimeError(
                "Clusters model lacks a fitted StandardScaler; cannot inspect entity_coordinates_."
            )
        if include_bounds:
            strict_int(scale.n_features_in_, "Clusters.scale.n_features_in_", minimum=1)
        alg = getattr(self, "algorithm", None)
        if alg not in self.ALGORITHMS:
            raise RuntimeError(f"Unsupported or invalid Clusters algorithm: {alg!r}")

        npy_dtype = getattr(self, "npy_dtype", self.default_npy_dtype)
        all_records = []
        channel_metas = []
        channel_bounds = []
        channel_rbf_bws = []
        mono_orden_out = None

        if alg == "mixMethod":
            ensam = getattr(self, "ensamMethod", None)
            models = getattr(self, "modelList", None)
            minmaxs = getattr(self, "minmaxList", None)
            if (
                not isinstance(ensam, (list, tuple))
                or len(ensam) == 0
                or len(ensam) > 3
                or not isinstance(models, list)
                or not isinstance(minmaxs, list)
                or len(models) != len(ensam)
                or len(minmaxs) != len(ensam)
            ):
                raise RuntimeError(
                    "Clusters mixMethod state is inconsistent across ensamMethod/modelList/minmaxList."
                )
            rgb_names = ("R", "G", "B")
            med_dict = getattr(self, "_coord_medoid_indices", None)
            if med_dict is not None:
                if not isinstance(med_dict, dict):
                    raise RuntimeError(
                        "Clusters mixMethod _coord_medoid_indices must be a channel-indexed dict or None."
                    )
                for mk in med_dict.keys():
                    if (
                        isinstance(mk, (bool, np.bool_))
                        or not isinstance(mk, (int, np.integer))
                        or int(mk) < 0
                        or int(mk) >= len(ensam)
                        or ensam[int(mk)] != "kmedoids"
                    ):
                        raise RuntimeError(
                            f"Clusters mixMethod _coord_medoid_indices has invalid channel key {mk!r} "
                            f"for ensamMethod={list(ensam)!r}."
                        )
            shared_key = None
            for ch_idx, sub_alg in enumerate(ensam):
                if sub_alg not in self.ALGORITHMS_3CHANNELS:
                    raise RuntimeError(f"Invalid mixMethod sub-algorithm at channel {ch_idx}: {sub_alg!r}")
                ch_med = med_dict.get(ch_idx) if (isinstance(med_dict, dict) and sub_alg == "kmedoids") else None
                inspected = self._coord_inspect_active_channel(
                    ch_idx=ch_idx,
                    ch_name=rgb_names[ch_idx],
                    alg=sub_alg,
                    model=models[ch_idx],
                    minmax=minmaxs[ch_idx],
                    use_orden=False,
                    medoid_idx_arr=ch_med,
                    feature_names=None,
                    include_bounds=include_bounds,
                    is_mix=True,
                    n_active_channels=len(ensam),
                )
                if include_bounds:
                    key_c, k_c, ch_recs, ch_meta, b_entry, rbf_bw, _ = inspected
                    channel_bounds.append(b_entry)
                    channel_rbf_bws.append(rbf_bw)
                else:
                    key_c, k_c, ch_recs, ch_meta = inspected
                if shared_key is None:
                    shared_key = key_c
                elif key_c != shared_key:
                    raise RuntimeError(
                        f"Clusters mixMethod channel {ch_idx} ({sub_alg}) grid_dim ({key_c[2]}) "
                        f"differs from channel 0 grid_dim ({shared_key[2]}); incompatible RGB stack."
                    )
                all_records.extend(ch_recs)
                height, width = key_c[:2]
                if include_padding:
                    for slot in range(k_c, height * width):
                        r = slot // width
                        c = slot % width
                        all_records.append(
                            {
                                "channel": ch_idx,
                                "channel_name": rgb_names[ch_idx],
                                "channel_algorithm": sub_alg,
                                "cell_status": "padding",
                                "slot_index": slot,
                                "row": r,
                                "column": c,
                                "row_start": r,
                                "row_end": r + 1,
                                "col_start": c,
                                "col_end": c + 1,
                                "entity_id": pd.NA,
                                "entity_type": None,
                                "score_semantics": None,
                                "instance_relation": None,
                                "train_row_position": pd.NA,
                                "feature_index": pd.NA,
                                "feature": None,
                            }
                        )
                channel_metas.append(ch_meta)

            height, width = shared_key[:2]
            for empty_ch in range(len(ensam), 3):
                channel_metas.append(
                    {
                        "channel": empty_ch,
                        "channel_name": rgb_names[empty_ch],
                        "status": "empty_channel",
                        "algorithm": None,
                        "n_entities": 0,
                        "n_padding_pixels": height * width,
                        "grid_dim": height if height == width else (height, width),
                        "ordering": "none",
                        "score_semantics": None,
                    }
                )
                if include_empty_channels:
                    for slot in range(height * width):
                        r = slot // width
                        c = slot % width
                        all_records.append(
                            {
                                "channel": empty_ch,
                                "channel_name": rgb_names[empty_ch],
                                "channel_algorithm": None,
                                "cell_status": "empty_channel",
                                "slot_index": slot,
                                "row": r,
                                "column": c,
                                "row_start": r,
                                "row_end": r + 1,
                                "col_start": c,
                                "col_end": c + 1,
                                "entity_id": pd.NA,
                                "entity_type": None,
                                "score_semantics": None,
                                "instance_relation": None,
                                "train_row_position": pd.NA,
                                "feature_index": pd.NA,
                                "feature": None,
                            }
                        )

            logical_shape = (height, width, 3)
            layout = "HWC"
        else:
            use_orden = alg in ("kmeans", "kmedoids")
            raw_med = getattr(self, "_coord_medoid_indices", None)
            if alg == "kmedoids" and isinstance(raw_med, dict):
                raise RuntimeError("Mono Clusters kmedoids cannot have dict _coord_medoid_indices.")
            med_arr = raw_med if alg == "kmedoids" else None
            feat_names = getattr(self, "_coord_feature_names", None) if alg == "kde" else None
            inspected = self._coord_inspect_active_channel(
                ch_idx=0,
                ch_name="L",
                alg=alg,
                model=getattr(self, "model", None),
                minmax=getattr(self, "minmax", None),
                use_orden=use_orden,
                medoid_idx_arr=med_arr,
                feature_names=feat_names,
                include_bounds=include_bounds,
                is_mix=False,
            )
            if include_bounds:
                key_c, k_c, ch_recs, ch_meta, b_entry, rbf_bw, mono_orden_out = inspected
                channel_bounds.append(b_entry)
                channel_rbf_bws.append(rbf_bw)
            else:
                key_c, k_c, ch_recs, ch_meta = inspected
            height, width = key_c[:2]
            all_records.extend(ch_recs)
            if include_padding:
                for slot in range(k_c, height * width):
                    r = slot // width
                    c = slot % width
                    all_records.append(
                        {
                            "channel": 0,
                            "channel_name": "L",
                            "channel_algorithm": alg,
                            "cell_status": "padding",
                            "slot_index": slot,
                            "row": r,
                            "column": c,
                            "row_start": r,
                            "row_end": r + 1,
                            "col_start": c,
                            "col_end": c + 1,
                            "entity_id": pd.NA,
                            "entity_type": None,
                            "score_semantics": None,
                            "instance_relation": None,
                            "train_row_position": pd.NA,
                            "feature_index": pd.NA,
                            "feature": None,
                        }
                    )
            channel_metas.append(ch_meta)
            logical_shape = (height, width)
            layout = "HW"

        df = build_clusters_entity_coordinates_df(all_records)
        meta = build_clusters_spatial_metadata(
            algorithm=alg,
            logical_shape=logical_shape,
            layout=layout,
            npy_dtype=npy_dtype,
            channels=channel_metas,
        )
        if include_bounds:
            return df, meta, channel_bounds, channel_rbf_bws, mono_orden_out
        return df, meta

    @property
    def intensity_bounds_(self) -> Optional[Dict[str, Any]]:
        """Read-only per-active-channel TRAIN pre-scale score bounds, or None when absent/prescribed."""
        from TINTOlib.utils.coordinates import strict_int

        self._require_public_fitted()
        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", True)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid Clusters._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        mode_status, mode_tuple = self._validate_fitted_cluster_mode_consistency()
        if (has_flag and flag_val is False) or mode_status != "accredited":
            return None

        scale = self.__dict__.get("scale")
        if scale is None or not hasattr(scale, "n_features_in_"):
            raise RuntimeError(
                "Clusters model lacks a fitted StandardScaler; cannot inspect intensity_bounds_."
            )
        strict_int(scale.n_features_in_, "Clusters.scale.n_features_in_", minimum=1)

        alg = mode_tuple[0]
        channel_bounds = []
        if alg == "mixMethod":
            ensam = getattr(self, "ensamMethod", None)
            models = getattr(self, "modelList", None)
            minmaxs = getattr(self, "minmaxList", None)
            if (
                not isinstance(ensam, (list, tuple))
                or len(ensam) == 0
                or len(ensam) > 3
                or not isinstance(models, list)
                or not isinstance(minmaxs, list)
                or len(models) != len(ensam)
                or len(minmaxs) != len(ensam)
            ):
                raise RuntimeError(
                    "Clusters mixMethod state is inconsistent across ensamMethod/modelList/minmaxList."
                )
            rgb_names = ("R", "G", "B")
            shared_dim = None
            for ch_idx, sub_alg in enumerate(ensam):
                if sub_alg not in self.ALGORITHMS_3CHANNELS:
                    raise RuntimeError(f"Invalid mixMethod sub-algorithm at channel {ch_idx}: {sub_alg!r}")
                k_c, _, _, slot_entity_ids, ordering_mode = self._validate_channel_model_and_scaler(
                    ch_idx=ch_idx,
                    alg=sub_alg,
                    model=models[ch_idx],
                    minmax=minmaxs[ch_idx],
                    use_orden=False,
                    strict_n_features_in=True,
                )
                dim_c = int(np.ceil(np.sqrt(k_c)))
                if shared_dim is None:
                    shared_dim = dim_c
                elif dim_c != shared_dim:
                    raise RuntimeError(
                        f"Clusters mixMethod channel {ch_idx} ({sub_alg}) grid_dim ({dim_c}) "
                        f"differs from channel 0 grid_dim ({shared_dim}); incompatible RGB stack."
                    )
                b_entry, _ = self._inspect_channel_bounds(
                    ch_idx=ch_idx,
                    ch_name=rgb_names[ch_idx],
                    alg=sub_alg,
                    minmax=minmaxs[ch_idx],
                    k_scaler=k_c,
                    slot_entity_ids=slot_entity_ids,
                    ordering_mode=ordering_mode,
                    is_mix=True,
                    n_active_channels=len(ensam),
                )
                channel_bounds.append(b_entry)
        else:
            use_orden = alg in ("kmeans", "kmedoids")
            k_c, _, _, slot_entity_ids, ordering_mode = self._validate_channel_model_and_scaler(
                ch_idx=0,
                alg=alg,
                model=getattr(self, "model", None),
                minmax=getattr(self, "minmax", None),
                use_orden=use_orden,
                strict_n_features_in=True,
            )
            b_entry, _ = self._inspect_channel_bounds(
                ch_idx=0,
                ch_name="L",
                alg=alg,
                minmax=getattr(self, "minmax", None),
                k_scaler=k_c,
                slot_entity_ids=slot_entity_ids,
                ordering_mode=ordering_mode,
                is_mix=False,
                n_active_channels=1,
            )
            channel_bounds.append(b_entry)

        bounds_payload, _ = self._aggregate_clusters_bounds(channel_bounds)
        return bounds_payload

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of Clusters entity grid, bounds, and compact mode metadata."""
        from TINTOlib.utils.coordinates import copy_label

        self._require_public_fitted()
        transformer_type = self._resolve_fitted_transformer_type()
        has_flag = hasattr(self, "_coord_state_available")
        flag_val = getattr(self, "_coord_state_available", True)
        if has_flag and type(flag_val) is not bool:
            raise RuntimeError(
                f"Invalid Clusters._coord_state_available flag (expected bool, got {type(flag_val).__name__})."
            )
        mode_status, mode_tuple = self._validate_fitted_cluster_mode_consistency()
        if (has_flag and flag_val is False) or mode_status != "accredited":
            alg_val = mode_tuple[0] if mode_tuple is not None else None
            return {
                "method": "Clusters",
                "transformer_type": transformer_type,
                "feature_names": None,
                "entity_coordinates": None,
                "spatial_metadata": None,
                "grid_shape": None,
                "layout_status": "unavailable",
                "layout_unavailable_reason": "coord_state_unavailable",
                "intensity_bounds": None,
                "intensity_bounds_status": "unavailable",
                "algorithm": alg_val,
                "n_entities_by_channel": None,
                "cluster_order": None,
                "rbf_bandwidths": None,
            }

        df, meta, ch_bounds, ch_rbf_bws, mono_orden = self._build_entity_coordinates_payload(
            include_padding=False,
            include_empty_channels=False,
            include_bounds=True,
        )
        bounds_payload, bounds_status = self._aggregate_clusters_bounds(ch_bounds)
        alg = mode_tuple[0]
        n_entities_by_channel = tuple(
            int(ch["n_entities"]) for ch in meta["channels"] if ch["status"] == "active"
        )
        grid_shape = tuple(int(v) for v in meta["logical_shape"])
        if alg == "kde" and getattr(self, "_coord_feature_names", None) is not None:
            feature_names = tuple(copy_label(v) for v in df["feature"])
        else:
            feature_names = None
        rbf_bandwidths = tuple(ch_rbf_bws) if mode_tuple[2] is True else None
        return {
            "method": "Clusters",
            "transformer_type": transformer_type,
            "feature_names": feature_names,
            "entity_coordinates": df,
            "spatial_metadata": meta,
            "grid_shape": grid_shape,
            "layout_status": "available",
            "layout_unavailable_reason": None,
            "intensity_bounds": bounds_payload,
            "intensity_bounds_status": bounds_status,
            "algorithm": alg,
            "n_entities_by_channel": n_entities_by_channel,
            "cluster_order": mono_orden,
            "rbf_bandwidths": rbf_bandwidths,
        }

    def get_entity_coordinates(
        self,
        *,
        include_padding: bool = False,
        include_empty_channels: bool = False,
    ) -> pd.DataFrame:
        """Return defensive DataFrame of learned entity coordinates (optional padding/empty expansion)."""
        df, _ = self._build_entity_coordinates_payload(
            include_padding=include_padding,
            include_empty_channels=include_empty_channels,
        )
        return df

    @property
    def entity_coordinates_(self) -> pd.DataFrame:
        """Read-only defensive DataFrame of active learned entity coordinates per channel."""
        df, _ = self._build_entity_coordinates_payload(
            include_padding=False,
            include_empty_channels=False,
        )
        return df

    @property
    def spatial_metadata_(self) -> dict:
        """Read-only defensive dict describing Clusters grid shape, channels, padding, and semantics."""
        _, meta = self._build_entity_coordinates_payload(
            include_padding=False,
            include_empty_channels=False,
        )
        return meta
