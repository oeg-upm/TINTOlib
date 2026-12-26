# Standard library imports
import gc
import math
import os
import warnings

# Third-party library import
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Typing imports
from typing import Any, Dict, Literal, Optional, Tuple, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.mappingMethod import MappingMethod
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
from TINTOlib.utils.relocate import (
    _OMITTED_RELOCATE,
    _canonical_feature_order,
    _public_relocate_property,
    _strict_int_scalar,
    _warn_canvas_too_small,
    normalize_tinto_relocate,
    solve_tinto_e2_relocation,
    validate_tinto_active_pipeline_fields,
    validate_tinto_active_relocate_config,
    validate_tinto_active_relocated_state,
    validate_unique_feature_labels,
)
from TINTOlib.utils.relocate_metric import (
    normalize_relocate_metric,
    require_active_relocate_for_metric,
)


###########################################################
################    TINTO    ##############################
###########################################################

_DEFAULT_TRANSFORMER = object()

class TINTO(MappingMethod):
    """
    TINTO: A class for transforming tabular data into synthetic images by projecting it into a two-dimensional space 
    and applying visualization techniques.
    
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
        ``image_size=(n, n)`` and emits a ``FutureWarning``. The attribute ``pixels``
        is the side of a square canvas and is ``None`` on a non-square one (read
        ``spatial_metadata_['logical_shape']`` there). Do not change it after ``fit``:
        queries and ``transform`` expect the fitted canvas. Assigning it before
        ``fit`` sets a square canvas, also over a non-square ``image_size``.
    algorithm : str, optional
        Select the dimensionality reduction algorithm. 
        Default is 'PCA'. Valid values: ['PCA', 't-SNE'].
    blur : bool, optional
        Activate or deactivate the blurring option. 
        Default is False. Valid values: [True, False].
    submatrix : bool, optional
        Specifies whether to use a submatrix for blurring. 
        Default is True. Valid values: [True, False].
    amplification : float, optional
        Only used when `blur=True`. Specifies the blurring amplification. 
        Default is `np.pi`. Valid values: float.
    distance : int or float, optional
        Only used when `blur=True`. Its unit depends on `submatrix`: a number of pixels
        with `submatrix=True`; a fraction of the shorter canvas side,
        ``min(height, width)``, with `submatrix=False`. Default is 2, which with
        `submatrix=False` is twice the shorter side and therefore covers the whole canvas.
    steps : int, optional
        Only used when `blur=True`. Specifies the number of blurring steps. 
        Default is 4. Valid values: integer.
    option : str, optional
        Only used when `blur=True`. Technique for handling overlapping pixels. 
        Default is 'mean'. Valid values: ['mean', 'maximum'].
    times : int, optional
        Only used when `algorithm='t-SNE'`. Specifies the replication times in t-SNE. 
        Default is 4. Valid values: integer.
    train_m : bool, optional
        Deprecated: omit it. Only used with `submatrix=False`. Default is False: each image
        is drawn on an empty canvas and depends only on its own sample. ``True`` (the
        default up to 1.4.2) starts every image from the blur left by the whole batch
        passed to ``transform``, so an image depends on the other samples. Passing either
        value emits a ``FutureWarning``. Saved models keep their value. With `blur=False`
        both values give the same images. ``spatial_metadata_['blur_support_semantics']``
        is ``'legacy_full_sequential_batch_dependent'`` with ``True`` and
        ``'legacy_full_sequential_per_sample'`` with ``False`` (`submatrix=False`, blur on).
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Values greater than 1 increase the image size proportionally. 
        Default is 1. Valid values: integer.
    format : str, optional
        Output format: 'png' (default, matplotlib image with cmap), 'npy' (float64 raster),
        or 'both' (paired legacy PNG in ``png/`` and float64 NPY in ``npy/`` with
        ``image_exports.csv`` manifest).
    cmap : str, optional
        color map to use with matplotlib. ``None`` uses Matplotlib's default colormap, which
        is in color. For PNG files with a single channel use ``png_channels=1``.
        Default is binary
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
    relocate : {'lsa', 'greedy'} or None, keyword-only, optional
        By default, TINTO, DeepInsight and Fotomics now relocate features so that no two of them
        share a pixel, using an exact assignment solver (``relocate='lsa'``), whenever the
        configuration and the data allow it. Relocation improved development-set performance in
        most of our comparisons (97 of 132), but not in every dataset or architecture. The
        comparisons used 20x20 and no blur, with PCA in TINTO and DeepInsight; Fotomics was
        evaluated with MinMax scaling and ``outliers_treatment='max/min'``, not with its defaults
        (LogScaler and ``'zero'``). Use ``relocate=None`` to reproduce the original method. In
        TINTO the assignment is global, so features that did not share a pixel can also move; in
        DeepInsight and Fotomics only features that share a pixel move.
        ``None`` keeps the original TINTO method. ``'lsa'`` activates global quadratic
        Euclidean linear sum assignment (E2 operator, PCA with ``submatrix=True``).
        ``'greedy'`` dispatches the same global assignment problem to the optional
        ``TINTOlib[greedy]`` backend without fallback; errors of an explicit ``'lsa'`` or
        ``'greedy'`` are raised as before.
        When the argument is omitted, ``'lsa'`` is applied only if it is admissible; otherwise
        TINTO behaves as with ``None``, without error. That is the case with ``algorithm`` other
        than ``'PCA'``, ``submatrix=False``, a canvas side below 2, any other setting an active
        ``relocate`` rejects, more features than pixels, duplicated feature names, non-finite
        TRAIN values, or fewer than 2 features or samples. Each ``fit`` emits a ``UserWarning``
        only when having more features than pixels is the single cause. ``relocate_metric``
        without ``relocate`` asks for ``'lsa'`` and raises if that is impossible.
        The choice is made at every ``fit`` from TRAIN; ``transform`` does not change it.
        The attribute ``relocate`` is ``None`` before ``fit`` when the argument is omitted
        (``'lsa'`` if ``relocate_metric`` is given); after ``fit`` it holds what was
        applied. Assigning the attribute before ``fit`` makes the value explicit. Saved
        models keep their value.
        There is no automatic size limit: the TINTO cost table takes about
        8 bytes x features x pixels (about 800 MB for 224x224 and 2000 features);
        ``relocate=None`` avoids it.
    relocate_metric : None, str or ('minkowski', p), keyword-only, optional
        Geometric cost of the displacement of a feature from its continuous PCA
        position to a pixel in the global relocation (``relocate`` active). ``None``
        (default) keeps the native cost: squared Euclidean, unweighted. Valid values:
        ``"manhattan"``, ``"euclidean"``, ``"sqeuclidean"`` (the native cost, squared and
        not a strict metric), ``"chebyshev"`` or ``("minkowski", p)`` with a real
        ``1 <= p <= 64`` (``p=1`` and ``p=2`` become ``"manhattan"`` and ``"euclidean"``;
        the bound 64 is an API policy and is not exactly Chebyshev). Only this cost
        changes: the PCA projection, the grid, the global assignment of every feature and
        the solver do not. A metric other than ``None`` with ``relocate=None`` raises
        ``ValueError``. It is a fit setting, not a record of the layout: ``transform``
        does not use it, and changing it after ``fit`` changes nothing until the next
        ``fit``. Explicit metrics may produce a different layout than the default, which
        changes the generated images; costs of different metrics are not comparable.
    image_size : 'default' or (height, width), keyword-only, optional
        Canvas in pixels (rows, columns) before ``zoom``. ``'default'`` means
        ``(20, 20)``. Each axis of the projection is scaled to its own side. With
        ``relocate`` active both sides must be at least 2 and ``height * width`` at
        least the number of features. With ``blur=True`` and ``submatrix=False``
        the blur radius is taken from the shorter side, ``min(height, width)``.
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
    ###### default values ###############
    default_pixels = DEFAULT_IMAGE_SIZE["TINTO"][0]  # Image's Pixels (one side)

    default_algorithm = constants.pca_algorithm  # Dimensionality reduction algorithm (PCA or t-SNE)
    default_blur = False  # Activate blurring option

    default_submatrix = True  # Use or not use submatrix
    default_amplification = np.pi  # Amplification factor in blurring
    default_distance = 2  # Distance in blurring (number of pixels)
    default_steps = 4  # Steps in blurring
    default_option = 'mean'  # Option in blurring ('mean' or 'maximum')

    default_times = 4  # Replication times in t-SNE
    default_train_m = False  # Deprecated: True draws every image over the batch's blur

    default_random_seed = 1  # Seed for reproducibility
    default_zoom = 1  # Zoom level
    default_cmap='binary' #Default cmap image output
    default_format=constants.png_format   # Default output format

    relocate = _public_relocate_property("relocate")

    def __init__(
        self,
        problem=None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose=None,
        pixels=UNSET,
        algorithm=default_algorithm,
        blur=default_blur,
        submatrix=default_submatrix,
        amplification=default_amplification,
        distance=default_distance,
        steps=default_steps,
        option=default_option,
        times=default_times,
        train_m=UNSET,
        zoom=default_zoom,
        format=default_format,
        cmap=default_cmap,
        random_seed=default_random_seed,
        *,
        png_clip: Optional[Union[Literal["auto"], Tuple[float, float]]] = None,
        relocate: Optional[Literal["lsa", "greedy"]] = _OMITTED_RELOCATE,
        relocate_metric=None,
        image_size: Union[Tuple[int, int], Literal["default"]] = "default",
        png_channels: Optional[int] = None,
        target: Union[int, str] = -1,
    ):
        checked_size = check_image_size(image_size, "TINTO")
        legacy_size = pixels is not UNSET
        if legacy_size:
            reject_legacy_conflict("pixels", checked_size)
            image_shape = None
        else:
            pixels, image_shape = split_shape(request_for("TINTO", checked_size))

        train_m_given = train_m is not UNSET
        if not train_m_given:
            train_m = self.default_train_m

        # Omitted: decided at fit. A metric is a request for 'lsa'.
        omitted = relocate is _OMITTED_RELOCATE
        context = "TINTO"
        if omitted:
            relocate = None
            if relocate_metric is not None:
                relocate = constants.linear_sum_assigner
                context = "TINTO (relocate_metric without relocate asks for 'lsa')"

        canonical_relocate = validate_tinto_active_relocate_config(
            relocate=relocate,
            algorithm=algorithm,
            submatrix=submatrix,
            blur=blur,
            pixels=pixels,
            distance=distance,
            steps=steps,
            amplification=amplification,
            option=option,
            train_m=train_m,
            context=context,
            image_shape=image_shape,
        )

        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()
            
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

        # Checked after every pre-existing configuration error and before any new state is stored.
        canonical_metric = normalize_relocate_metric(relocate_metric, context="TINTO.relocate_metric")
        require_active_relocate_for_metric(canonical_relocate, canonical_metric, context="TINTO")

        self.pixels = pixels
        self._image_shape = image_shape  # (height, width), only for a non-square canvas

        self.algorithm = algorithm
        self.blur = blur
        
        self.submatrix = submatrix
        self.amplification = amplification
        self.distance = distance
        self.steps = steps
        self.option = option

        self.times = times
        self.train_m = train_m

        self.zoom = zoom
        self.random_seed = random_seed
        self.relocate = canonical_relocate
        self._relocate_omitted = omitted  # after 'relocate', whose assignment clears it
        self.relocate_metric = canonical_metric
        self._relocate_fit_mode = None

        self.error_pos = False  # Indicates the overlap of characteristic pixels.

        if legacy_size:
            warn_legacy("pixels", (pixels, pixels))
        if train_m_given:
            message = "`train_m` is deprecated and will be removed in a future version; omit it."
            if train_m:
                message += " `train_m=True` makes each image depend on the other samples of the batch."
            warnings.warn(message, FutureWarning, stacklevel=2)

    def _canvas(self):
        """Canvas ``(height, width)``; ``pixels`` is the side of a square one."""
        if self.pixels is None:
            shape = self.__dict__.get("_image_shape")
            if shape is not None:
                return shape
        return (self.pixels, self.pixels)

    def __square(self, coord):
        """
        This function has the purpose of being able to create the square delimitation of the resulting image.
        The steps it performs in the order of the code are as follows:
            - Calculate the average of the points $(x,y)$.
            - Centres the data at the point $(0,0)$.
            - Calculate the distance from the centre to the points.
            - The larger distance of \texttt{dista}, transforms it to integer.
            - Calculate the vertices of the square.
            - Move the points to quadrant $4$.
            - Transfers the vertices as well.
            - Returns the values, coordinates, and vertices.
        """
        m = np.mean(coord, axis=0).reshape((1, 2))
        coord_new = coord - m
        dista = (coord_new[:, 0] ** 2 + coord_new[:, 1] ** 2) ** 0.5
        maxi = math.ceil(max(dista))
        vertices = np.array([[-maxi, maxi], [-maxi, -maxi], [maxi, -maxi], [maxi, maxi]])
        coord_new = coord_new - vertices[0]
        vertices = vertices - vertices[0]
        return coord_new, vertices

    def __m_imagen(self, coord, vertices):
        """
        This function obtain the coordinates of the matrix. This function has
        the following specifications:
            - Create a matrix of coordinates and vertices.
            - Transform the coordinates into indices for the matrix.
            - Fill in the positions of the features.
            - Finally, a conditional is created if the features were grouped
              in the same position.
        """
        height, width = self._canvas()
        size = (height, width)
        matrix = np.zeros(size)

        # The submatrix renderer reads coord_m as (row, column); the other one as
        # (column, row). Each column is scaled with the side of the axis it ends on.
        square = height == width
        if square:
            span = height - 1
        else:
            span = np.array((height, width) if self.submatrix else (width, height)) - 1
        coord_m = (coord / vertices[2, 0]) * span
        coord_m = np.round(abs(coord_m))

        # On a square canvas `matrix` keeps its historical transposed marking.
        marks = coord_m if (self.submatrix and not square) else coord_m[:, ::-1]
        for i, j in marks:
            matrix[int(i), int(j)] = 1

        if np.count_nonzero(matrix != 0) != coord.shape[0]:
            return coord_m, matrix, True
        else:
            return coord_m, matrix, False

    def __createFilter(self):
        """
        In this function a filter is created since a matrix of size "2*distance*total_steps+1"
        is being created to act as a "filter", which covers the whole circular space of the minutiae
        determined by the distance and by the total number of steps.
        This "filter", which is a matrix, would be multiplied with a scalar, which is the intensity value.
        Finally, this resulting matrix is placed as a submatrix within the final matrix where the centre
        of the submatrix would be the position of the characteristic pixel.
        """
        distance = self.distance
        steps = self.steps
        amplification = self.amplification
        size_filter = int(2 * distance * steps + 1)
        center_x = distance * steps
        center_y = distance * steps
        filter = np.zeros([size_filter, size_filter])

        for step in reversed(range(steps)):
            r_actual = int(distance * (step + 1))  # current radius from largest to smallest

            # Function of intensity
            intensity = min(amplification * 1 / (np.pi * r_actual ** 2), 1)

            # Delimitation of the area
            lim_inf_i = max(center_x - r_actual - 1, 0)
            lim_sup_i = min(center_x + r_actual + 1, size_filter)
            lim_inf_j = max(center_y - r_actual - 1, 0)
            lim_sup_j = min(center_y + r_actual + 1, size_filter)

            # Allocation of values
            for i in range(lim_inf_i, lim_sup_i):
                for j in range(lim_inf_j, lim_sup_j):
                    if (center_x - i) ** 2 + (center_y - j) ** 2 <= r_actual ** 2:
                        filter[i, j] = intensity
        filter[center_x, center_y] = 1
        return filter

    def __blurringFilterSubmatrix(self, matrix, filter, values, coordinates):
        """
       This function is to be able to add more ordered contextual information to the image through the
       classical painting technique called blurring. This function develops the following main steps:
       - Take the coordinate matrix of the characteristic pixels.
       - Create the blurring according to the number of steps taken in a loop with the
         following specifications:
            - Delimit the blurring area according to $(x,y)$ on an upper and lower boundary.
            - Set the new intensity values in the matrix, taking into account that if there is
              pixel overlap, the maximum or average will be taken as specified.
        """
        option = self.option

        iter_values = iter(values)
        height, width = matrix.shape
        size_filter = filter.shape[0]
        matrix_extended = np.zeros([size_filter + height, size_filter + width])
        matrix_add = np.zeros([size_filter + height, size_filter + width])
        center_filter = int((size_filter - 1) / 2)
        for i, j in coordinates:
            i = int(i)
            j = int(j)
            value = next(iter_values)
            submatrix = filter * value

            # Delimitación del área
            lim_inf_i = i
            lim_sup_i = i + 2 * center_filter + 1
            lim_inf_j = j
            lim_sup_j = j + 2 * center_filter + 1

            if option == 'mean':
                matrix_extended[lim_inf_i:lim_sup_i, lim_inf_j:lim_sup_j] += submatrix
                matrix_add[lim_inf_i:lim_sup_i, lim_inf_j:lim_sup_j] += (submatrix > 0) * 1
            elif option == 'maximum':
                matrix_extended[lim_inf_i:lim_sup_i, lim_inf_j:lim_sup_j] = np.maximum(
                    matrix_extended[lim_inf_i:lim_sup_i, lim_inf_j:lim_sup_j], submatrix)

        if option == 'mean':
            matrix_add[matrix_add == 0] = 1
            matrix_extended = matrix_extended / matrix_add

        matrix_final = matrix_extended[center_filter:-center_filter - 1, center_filter:-center_filter - 1]

        return matrix_final

    def __blurringFilter(self, matrix, coordinates):
        """
       This function is to be able to add more ordered contextual information to the image through the
       classical painting technique called blurring. This function develops the following main steps:
       - Take the coordinate matrix of the characteristic pixels.
       - Create the blurring according to the number of steps taken in a loop with the
         following specifications:
            - Delimit the blurring area according to $(x,y)$ on an upper and lower boundary.
            - Set the new intensity values in the matrix, taking into account that if there is
              pixel overlap, the maximum or average will be taken as specified.
        """

        x = int(coordinates[1])
        y = int(coordinates[0])
        valor_central = matrix[x, y]

        for p in range(self.steps):
            r_actual = int(min(matrix.shape) * self.distance * (p + 1))  # radio actual  de mayor a menor

            # Funcion de intensidad
            intensidad = min(self.amplification * valor_central / (np.pi * r_actual ** 2), valor_central)

            # Delimitación del área
            lim_inf_i = max(x - r_actual - 1, 0)
            lim_sup_i = min(x + r_actual + 1, matrix.shape[0])
            lim_inf_j = max(y - r_actual - 1, 0)
            lim_sup_j = min(y + r_actual + 1, matrix.shape[1])

            # Colocación de valores
            for i in range(lim_inf_i, lim_sup_i):
                for j in range(lim_inf_j, lim_sup_j):
                    if ((x - i) ** 2 + (y - j) ** 2 <= r_actual ** 2):
                        if (matrix[i, j] == 0):
                            matrix[i, j] = intensidad
                        elif (x != i and y != j):  # Sobreposición
                            if (self.option == 'mean'):
                                matrix[i, j] = (matrix[i, j] + intensidad) / 2
                            elif (self.option == 'maximum'):
                                matrix[i, j] = max(matrix[i, j], intensidad)
        return matrix




    def __imageSampleFilterSubmatrix(self, X, Y, coord, matrix):
        """
        This function creates the samples, i.e., the images. This function has the following specifications:
        - The first conditional performs the pre-processing of the images by creating the matrices.
        - Then the for loop generates the images for each sample.
        """
        # Hyperparams
        amplification = self.amplification
        distance = self.distance
        steps = self.steps
        option = self.option
        # Generate the filter
        if distance * steps * amplification != 0:  # The function is only called if there are no zeros (blurring).
            filter = self.__createFilter()

        total = X.shape[0]

        # In this part, images are generated for each sample.
        for i in range(total):
            matrix_a = np.zeros(matrix.shape)
            if distance * steps * amplification != 0:  # The function is only called if there are no zeros (blurring).
                matrix_a = self.__blurringFilterSubmatrix(matrix_a, filter, X[i], coord)
            else:  # (no blurring)
                iter_values_X = iter(X[i])
                for eje_x, eje_y in coord:
                    matrix_a[int(eje_x), int(eje_y)] = next(iter_values_X)

            self._save_image(matrix_a,Y[i], i)

        return matrix

    def __imageSampleFilter(self, X, Y, coord, matrix):
        """
        This function creates the samples, i.e., the images. This function has the following specifications:
        - The first conditional performs the pre-processing of the images by creating the matrices.
        - Then the for loop generates the images for each sample.
        """
        total = X.shape[0]
        # Aquí es donde se realiza el preprocesamiento siendo 'matriz' = 'm'
        if self.train_m:

            matrix_a = np.zeros(matrix.shape)

            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    matrix_a[int(coord[j, 1]), int(coord[j, 0])] = X[i, j]
                    matrix_a = self.__blurringFilter(matrix_a, coord[j] )

            matriz = np.copy(matrix_a)
        else:
            matriz = np.zeros(matrix.shape)  # each image starts from an empty canvas
        if self.verbose:
            self.bar.write("Generating images......")
        # En esta parte se generan las imágenes por cada muestra
        for i in range(total):
            matrix_a = np.copy(matriz)

            for j in range(X.shape[1]):
                matrix_a[int(coord[j, 1]), int(coord[j, 0])] = X[i, j]
                matrix_a = self.__blurringFilter(matrix_a, coord[j])

            for j in range(X.shape[1]):
                matrix_a[int(coord[j, 1]), int(coord[j, 0])] = X[i, j]

            self._save_image(matrix_a, Y[i], i)

            # Verbose
            if self.verbose:
                self.bar.write(f"Created {i + 1}/{total}")


        return matrix

    def __obtainCoord(self, X):
        """
        This function uses the dimensionality reduction algorithm in order to represent the characteristic
        pixels in the image. The specifications of this function are:
        - Perform a normalisation of (0,1) to be able to represent the pixels inside the square.
        - Transpose the matrix.
        - Set the dimensionality reduction algorithm, PCA or t-SNE.
        """

        labels = np.arange(X.shape[1])
        
        X_trans = X.T

        if self.verbose:
            self.bar.write("Selected algorithm: " + self.algorithm)

        if self.algorithm == constants.pca_algorithm:
            X_embedded = PCA(n_components=2, random_state=self.random_seed).fit(X_trans).transform(X_trans)
        elif self.algorithm == constants.tsne_algorithm:
            for i in range(self.times):
                X_trans = np.append(X_trans, X_trans, axis=0)
                labels = np.append(labels, labels, axis=0)
            X_embedded = TSNE(n_components=2, random_state=self.random_seed, perplexity=50).fit_transform(X_trans)
        else:
            self.bar.write("Error: Incorrect algorithm")
            X_embedded = np.random.rand(X.shape[1], 2)

        data_coord = {'x': X_embedded[:, 0], 'y': X_embedded[:, 1], 'Label': labels}
        dc = pd.DataFrame(data=data_coord)
        self.obtain_coord = dc.groupby('Label').mean().values
        del X_trans
        gc.collect()

    def __areaDelimitation(self):
        """
        This function performs the delimitation of the area
        """
        self.initial_coordinates, self.vertices = self.__square(self.obtain_coord)

    def __matrixPositions(self):
        """
        This function gets the positions in the matrix
        """
        self.pos_pixel_caract, self.m, self.error_pos = self.__m_imagen(self.initial_coordinates, self.vertices)

    def __createImage(self, X, Y, folder='prueba/'):
        """
        This function creates the images.
        """
        X = X.values
        Y = np.array(Y)
        if self._active_capture() is None:  # transform_to_arrays() creates no folder
            try:
                os.makedirs(folder)
                if self.verbose:
                    self.bar.write("The folder was created " + folder + "...")
            except:
                if self.verbose:
                    self.bar.write("The folder " + folder + " is already created...")

        if self.submatrix:
            self.m = self.__imageSampleFilterSubmatrix(X, Y, self.pos_pixel_caract, self.m)
        else:
            self.m = self.__imageSampleFilter(X, Y, self.pos_pixel_caract, self.m)

    def _is_model_fitted(self) -> bool:
        raw_fitted = getattr(self, "_fitted", False)
        return isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)

    def _clear_unfitted_relocate_state(self) -> None:
        """Clear active relocate fit marker and learned layout attributes when unfitted."""
        self._relocate_fit_mode = None
        self._coord_layout_available = False
        self.pos_pixel_caract = None
        self.m = None
        self._features_mapping = None
        self.obtain_coord = None
        self.initial_coordinates = None
        self.vertices = None
        self.error_pos = False

    def _prepare_export_destination(self, folder):
        if not self._is_model_fitted() and (
            getattr(self, "relocate", None) is not None
            or getattr(self, "_relocate_fit_mode", None) is not None
        ):
            self._clear_unfitted_relocate_state()
        return super()._prepare_export_destination(folder)

    def _load_data(self, data):
        if not self._is_model_fitted() and (
            getattr(self, "relocate", None) is not None
            or getattr(self, "_relocate_fit_mode", None) is not None
        ):
            self._clear_unfitted_relocate_state()
        return super()._load_data(data)

    def saveHyperparameters(self, filename='objs.pkl'):
        if not self._is_model_fitted() and (
            getattr(self, "relocate", None) is not None
            or getattr(self, "_relocate_fit_mode", None) is not None
        ):
            self._clear_unfitted_relocate_state()
        return super().saveHyperparameters(filename)

    def _split_features_targets(self, dataset: pd.DataFrame):
        """Split features/target and enforce raw active-relocate schema guard before transformer.

        Contract: under active ``relocate`` (``'lsa'`` or ``'greedy'``), any configured
        ``transformer`` is expected to preserve 1-to-1 column alignment and order
        (``AbstractImageMethod`` re-attaches ``x.columns`` after ``transformer``).
        This narrow extension point validates fit-mode binding, active learned state,
        and raw column count/order/uniqueness BEFORE invoking ``self.transformer``
        without modifying ``AbstractImageMethod`` or reading the dataset twice.
        Historical ``relocate=None`` (with ``_relocate_fit_mode=None``) passes through
        unchanged.
        """
        x, y = super()._split_features_targets(dataset)
        relocate_val = getattr(self, "relocate", None)
        fit_mode = getattr(self, "_relocate_fit_mode", None)
        is_fitted = self._is_model_fitted()

        if is_fitted:
            if relocate_val is None and fit_mode is None:
                return x, y
            if relocate_val is None and fit_mode is not None:
                raise RuntimeError(
                    f"TINTO model was fitted with relocate={fit_mode!r} but current "
                    "relocate is None; refit the encoder before transforming."
                )
            _, _, expected_features = validate_tinto_active_relocated_state(
                relocate=relocate_val,
                relocate_fit_mode=fit_mode,
                algorithm=getattr(self, "algorithm", None),
                submatrix=getattr(self, "submatrix", None),
                blur=getattr(self, "blur", None),
                pixels=getattr(self, "pixels", None),
                distance=getattr(self, "distance", None),
                steps=getattr(self, "steps", None),
                amplification=getattr(self, "amplification", None),
                option=getattr(self, "option", None),
                train_m=getattr(self, "train_m", None),
                pos_pixel_caract=getattr(self, "pos_pixel_caract", None),
                m_matrix=getattr(self, "m", None),
                features_mapping=getattr(self, "_features_mapping", None),
                context="TINTO",
                image_shape=self.__dict__.get("_image_shape"),
            )
            validate_unique_feature_labels(x.columns, context="TINTO")
            if x.shape[1] != len(expected_features):
                raise ValueError(
                    f"TINTO transform received {x.shape[1]} features, expected {len(expected_features)}."
                )
            if list(x.columns) != expected_features:
                raise ValueError(
                    "TINTO transform feature columns or order do not match fitted active-relocate schema."
                )
            return x, y

        if relocate_val is not None or fit_mode is not None:
            self._clear_unfitted_relocate_state()
        # When omitted, the value in place belongs to an earlier fit: _fitAlg decides again.
        if relocate_val is not None and not self.__dict__.get("_relocate_omitted", False):
            validate_tinto_active_relocate_config(
                relocate=relocate_val,
                algorithm=self.algorithm,
                submatrix=self.submatrix,
                blur=self.blur,
                pixels=self.pixels,
                distance=self.distance,
                steps=self.steps,
                amplification=self.amplification,
                option=self.option,
                train_m=self.train_m,
                context="TINTO",
                image_shape=self.__dict__.get("_image_shape"),
            )
            validate_unique_feature_labels(x.columns, context="TINTO")
        return x, y

    def _relocate_canvas(self, x):
        """Canvas ``(height, width)`` if omitted relocation only needs enough pixels, else None."""
        try:
            validate_tinto_active_relocate_config(
                relocate=constants.linear_sum_assigner,
                algorithm=self.algorithm,
                submatrix=self.submatrix,
                blur=self.blur,
                pixels=self.pixels,
                distance=self.distance,
                steps=self.steps,
                amplification=self.amplification,
                option=self.option,
                train_m=self.train_m,
                context="TINTO",
                image_shape=self.__dict__.get("_image_shape"),
            )
            # Loading a relocated state requires an integer zoom.
            _strict_int_scalar(self.zoom, "TINTO.zoom", minimum=1)
            validate_unique_feature_labels(x.columns, context="TINTO")
            height, width = (int(side) for side in self._canvas())
            if min(x.shape) < 2 or not np.isfinite(np.asarray(x.values, dtype=np.float64)).all():
                return None
            return height, width
        except (TypeError, ValueError):
            return None

    def _relocate_admitted(self, x) -> bool:
        """Whether omitted relocation can be applied to this configuration and TRAIN set."""
        canvas = self._relocate_canvas(x)
        return canvas is not None and x.shape[1] <= canvas[0] * canvas[1]

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        requested = getattr(self, "relocate", None)
        small_canvas = None  # set when omitted relocation is not applied only for lack of pixels
        if self.__dict__.get("_relocate_omitted", False):
            if getattr(self, "relocate_metric", None) is not None or self._relocate_admitted(x):
                requested = constants.linear_sum_assigner
            else:
                requested = None
                small_canvas = self._relocate_canvas(x)
        try:
            relocate_mode = validate_tinto_active_relocate_config(
                relocate=requested,
                algorithm=self.algorithm,
                submatrix=self.submatrix,
                blur=self.blur,
                pixels=self.pixels,
                distance=self.distance,
                steps=self.steps,
                amplification=self.amplification,
                option=self.option,
                train_m=self.train_m,
                context="TINTO",
                image_shape=self.__dict__.get("_image_shape"),
            )
        except BaseException:
            # A rejected relocate configuration still invalidates the fit-mode marker.
            self._relocate_fit_mode = None
            raise
        # The metric is checked before any assignment here: an invalid selector leaves the state untouched.
        relocate_metric = normalize_relocate_metric(
            getattr(self, "relocate_metric", None), context="TINTO.relocate_metric"
        )
        require_active_relocate_for_metric(relocate_mode, relocate_metric, context="TINTO")
        if small_canvas is not None:
            _warn_canvas_too_small(type(self).__name__, x.shape[1], *small_canvas)
        self._relocate_fit_mode = None
        self.__dict__["relocate"] = relocate_mode  # keeps the record of an omitted argument
        self.relocate_metric = relocate_metric

        if not self.blur:
            self.amplification = 0
            self.distance = 2
            self.steps = 0

        X = x.values
        Y = y.values if y is not None else None

        if relocate_mode is not None:
            validate_unique_feature_labels(x.columns, context="TINTO")
            feature_order = _canonical_feature_order(x)
            (
                coords,
                m_matrix,
                shifted_coords,
                vertices,
                pca_coords,
            ) = solve_tinto_e2_relocation(
                X,
                pixels=self.pixels,
                random_seed=self.random_seed,
                solver=relocate_mode,
                metric=relocate_metric,
                _feature_order=feature_order,
                _image_shape=self.__dict__.get("_image_shape"),
            )
            self.obtain_coord = pca_coords
            self.initial_coordinates = shifted_coords
            self.vertices = vertices
            self.pos_pixel_caract = coords
            self.m = m_matrix
            self.error_pos = False
            self._build_features_mapping(x.columns, self.pos_pixel_caract)
            self._relocate_fit_mode = relocate_mode
            return

        self.__obtainCoord(X)
        self.__areaDelimitation()
        self.__matrixPositions()
        positions = self.pos_pixel_caract if self.submatrix else self.pos_pixel_caract[:, ::-1]
        self._build_features_mapping(x.columns,positions)
        self._relocate_fit_mode = None

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        relocate_mode = validate_tinto_active_relocate_config(
            relocate=getattr(self, "relocate", None),
            algorithm=self.algorithm,
            submatrix=self.submatrix,
            blur=self.blur,
            pixels=self.pixels,
            distance=self.distance,
            steps=self.steps,
            amplification=self.amplification,
            option=self.option,
            train_m=self.train_m,
            context="TINTO",
            image_shape=self.__dict__.get("_image_shape"),
        )
        self.__dict__["relocate"] = relocate_mode
        fit_mode = getattr(self, "_relocate_fit_mode", None)

        if relocate_mode is None and fit_mode is not None:
            raise RuntimeError(
                f"TINTO model was fitted with relocate={fit_mode!r} but current "
                "relocate is None; refit the encoder before transforming."
            )

        if relocate_mode is not None:
            _, _, expected_features = validate_tinto_active_relocated_state(
                relocate=relocate_mode,
                relocate_fit_mode=fit_mode,
                algorithm=self.algorithm,
                submatrix=self.submatrix,
                blur=self.blur,
                pixels=self.pixels,
                distance=self.distance,
                steps=self.steps,
                amplification=self.amplification,
                option=self.option,
                train_m=self.train_m,
                pos_pixel_caract=getattr(self, "pos_pixel_caract", None),
                m_matrix=getattr(self, "m", None),
                features_mapping=getattr(self, "_features_mapping", None),
                context="TINTO",
                image_shape=self.__dict__.get("_image_shape"),
            )
            if x.shape[1] != len(expected_features):
                raise ValueError(
                    f"TINTO transform received {x.shape[1]} features, expected {len(expected_features)}."
                )
            if list(x.columns) != expected_features:
                raise ValueError(
                    "TINTO transform feature columns or order do not match fitted active-relocate schema."
                )
            x_arr = np.asarray(x.values, dtype=np.float64)
            if x_arr.ndim != 2 or not np.isfinite(x_arr).all():
                raise ValueError(
                    "TINTO transform received non-finite values under active relocate."
                )

        if not self.blur:
            self.amplification = 0
            self.distance = 2
            self.steps = 0

        if (y is None):
            y = np.zeros(x.shape[0])
        try:
            self.__createImage(x, y, self.folder)
            self._features_mapping_to_csv()
        except BaseException:
            if not self._is_model_fitted() and (
                relocate_mode is not None or getattr(self, "_relocate_fit_mode", None) is not None
            ):
                self._clear_unfitted_relocate_state()
            raise

    @staticmethod
    def _with_loaded_relocate_metric(out: dict, mode) -> dict:
        """Set the canonical ``relocate_metric`` of a loaded state (on the copy, before any setattr).

        A missing key is an explicit ``None``: the receiver's metric is never inherited. A
        metric other than ``None`` requires an active ``relocate`` recorded in the same state.
        """
        metric = normalize_relocate_metric(
            out["relocate_metric"] if "relocate_metric" in out else None,
            context="TINTO.relocate_metric",
        )
        require_active_relocate_for_metric(mode, metric, context="TINTO")
        out["relocate_metric"] = metric
        return out

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        out = self._normalize_loaded_relocate_state(variables)
        # States saved before 1.4.3 carry no flag: their value stays explicit on refit and the
        # receiver's is never inherited. Stored last, after 'relocate', whose assignment clears it.
        out["_relocate_omitted"] = bool(out.pop("_relocate_omitted", False))
        return out

    def _normalize_loaded_relocate_state(self, variables: dict) -> dict:
        out = dict(variables)
        # States saved before image_size are square: never inherit the receiver's rectangle.
        out["_image_shape"] = check_loaded_shape(out.get("_image_shape"), "TINTO")
        if "relocate" not in out:
            if "_relocate_fit_mode" in out and out["_relocate_fit_mode"] is not None:
                raise ValueError(
                    "Loaded TINTO state is missing 'relocate' but carries non-None "
                    f"_relocate_fit_mode={out['_relocate_fit_mode']!r}; refusing to silently "
                    "downgrade an inconsistent active-relocate state to legacy None."
                )
            out["relocate"] = None
            out["_relocate_fit_mode"] = None
            return self._with_loaded_relocate_metric(out, None)

        mode = normalize_tinto_relocate(out["relocate"], context="TINTO.relocate")
        out["relocate"] = mode
        if mode is None:
            if "_relocate_fit_mode" in out and out["_relocate_fit_mode"] is not None:
                raise ValueError(
                    "Loaded TINTO state with relocate=None has conflicting "
                    f"_relocate_fit_mode={out['_relocate_fit_mode']!r}."
                )
            out["_relocate_fit_mode"] = None
            return self._with_loaded_relocate_metric(out, None)

        pipeline_view = out
        if "png_clip" in out and type(out["png_clip"]) is not bool:
            # The key list in utils/relocate.py predates the single-parameter state, which
            # has no 'png_range'. Present it as unset to that presence check only.
            pipeline_view = dict(out, png_range=None)
        validate_tinto_active_pipeline_fields(pipeline_view, context="TINTO")
        raw_fitted = out["_fitted"]

        validate_tinto_active_relocate_config(
            relocate=mode,
            algorithm=out["algorithm"],
            submatrix=out["submatrix"],
            blur=out["blur"],
            pixels=out["pixels"],
            distance=out["distance"],
            steps=out["steps"],
            amplification=out["amplification"],
            option=out["option"],
            train_m=out["train_m"],
            context="TINTO",
            image_shape=out["_image_shape"],
        )

        if raw_fitted is False:
            if "_relocate_fit_mode" in out and out["_relocate_fit_mode"] is not None:
                raise ValueError(
                    f"Loaded unfitted TINTO state with relocate={mode!r} cannot declare "
                    f"_relocate_fit_mode={out['_relocate_fit_mode']!r}."
                )
            out["_relocate_fit_mode"] = None
            out["_coord_layout_available"] = False
            out["pos_pixel_caract"] = None
            out["m"] = None
            out["_features_mapping"] = None
            out["obtain_coord"] = None
            out["initial_coordinates"] = None
            out["vertices"] = None
            out["error_pos"] = False
            return self._with_loaded_relocate_metric(out, mode)

        required_fitted = (
            "_relocate_fit_mode",
            "pos_pixel_caract",
            "m",
            "_features_mapping",
        )
        for key in required_fitted:
            if key not in out:
                raise ValueError(
                    f"Loaded fitted TINTO state with relocate={mode!r} is missing required field {key!r}."
                )

        validate_tinto_active_relocated_state(
            relocate=mode,
            relocate_fit_mode=out["_relocate_fit_mode"],
            algorithm=out["algorithm"],
            submatrix=out["submatrix"],
            blur=out["blur"],
            pixels=out["pixels"],
            distance=out["distance"],
            steps=out["steps"],
            amplification=out["amplification"],
            option=out["option"],
            train_m=out["train_m"],
            pos_pixel_caract=out["pos_pixel_caract"],
            m_matrix=out["m"],
            features_mapping=out["_features_mapping"],
            context="TINTO",
            image_shape=out["_image_shape"],
        )
        return self._with_loaded_relocate_metric(out, mode)

    def _coord_loaded_state_complete(self, variables) -> bool:
        required_keys = (
            "pixels",
            "pos_pixel_caract",
            "m",
            "submatrix",
            "blur",
            "distance",
            "steps",
            "amplification",
            "option",
            "train_m",
        )
        return (
            all(k in variables for k in required_keys)
            and variables["pos_pixel_caract"] is not None
            and variables["m"] is not None
        )

    def _get_logical_grid_shape(self) -> Tuple[int, int]:
        from TINTOlib.utils.coordinates import strict_int

        shape = self.__dict__.get("_image_shape")
        if self.pixels is None and shape is not None:
            height = strict_int(shape[0], "_image_shape[0]", minimum=1)
            return (height, strict_int(shape[1], "_image_shape[1]", minimum=1))
        p = strict_int(self.pixels, "pixels", minimum=1)
        return (p, p)

    def _validate_coord_mapping_state(self) -> None:
        from TINTOlib.utils.coordinates import coerce_exact_int_vector, strict_int

        relocate_val = getattr(self, "relocate", None)
        fit_mode = getattr(self, "_relocate_fit_mode", None)
        if relocate_val is None and fit_mode is not None:
            raise RuntimeError(
                f"TINTO spatial state mode mismatch: model was fitted with relocate={fit_mode!r} "
                "but current relocate is None; refit the encoder before querying coordinates_."
            )
        if relocate_val is not None:
            try:
                validate_tinto_active_relocated_state(
                    relocate=relocate_val,
                    relocate_fit_mode=fit_mode,
                    algorithm=getattr(self, "algorithm", None),
                    submatrix=getattr(self, "submatrix", None),
                    blur=getattr(self, "blur", None),
                    pixels=getattr(self, "pixels", None),
                    distance=getattr(self, "distance", None),
                    steps=getattr(self, "steps", None),
                    amplification=getattr(self, "amplification", None),
                    option=getattr(self, "option", None),
                    train_m=getattr(self, "train_m", None),
                    pos_pixel_caract=getattr(self, "pos_pixel_caract", None),
                    m_matrix=getattr(self, "m", None),
                    features_mapping=getattr(self, "_features_mapping", None),
                    context="TINTO",
                    image_shape=self.__dict__.get("_image_shape"),
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                raise RuntimeError(f"Invalid TINTO active relocate spatial state: {exc}") from exc
            return

        height, width = self._get_logical_grid_shape()
        if not isinstance(self.submatrix, (bool, np.bool_)):
            raise RuntimeError(f"TINTO.submatrix must be a bool (got {type(self.submatrix).__name__}).")
        if not isinstance(self.blur, (bool, np.bool_)):
            raise RuntimeError(f"TINTO.blur must be a bool (got {type(self.blur).__name__}).")
        if not isinstance(self.train_m, (bool, np.bool_)):
            raise RuntimeError(f"TINTO.train_m must be a bool (got {type(self.train_m).__name__}).")

        m_mat = getattr(self, "m", None)
        if m_mat is None:
            raise RuntimeError("TINTO fitted state is missing effective raster template m.")
        m_arr = np.asarray(m_mat)
        if m_arr.ndim != 2 or m_arr.shape != (height, width):
            raise RuntimeError(
                f"TINTO effective matrix m shape {m_arr.shape} disagrees with pixels ({height}, {width})."
            )

        pos = getattr(self, "pos_pixel_caract", None)
        if pos is None:
            raise RuntimeError("TINTO fitted state is missing pos_pixel_caract.")
        pos_arr = np.asarray(pos)
        if pos_arr.ndim != 2 or pos_arr.shape[1] != 2 or pos_arr.shape[0] != len(self._features_mapping):
            raise RuntimeError(
                f"TINTO pos_pixel_caract shape {pos_arr.shape} is inconsistent with "
                f"_features_mapping length {len(self._features_mapping)}."
            )
        expected = pos_arr if bool(self.submatrix) else pos_arr[:, ::-1]
        exp_r = coerce_exact_int_vector(expected[:, 0], "TINTO.expected_row")
        exp_c = coerce_exact_int_vector(expected[:, 1], "TINTO.expected_column")
        map_r = coerce_exact_int_vector(self._features_mapping["row"].to_numpy(copy=True), "TINTO.map_row")
        map_c = coerce_exact_int_vector(self._features_mapping["column"].to_numpy(copy=True), "TINTO.map_column")
        if not (np.array_equal(exp_r, map_r) and np.array_equal(exp_c, map_c)):
            raise RuntimeError(
                "TINTO _features_mapping orientation does not match current submatrix/pos_pixel_caract "
                "(e.g., submatrix was mutated after fit or state is inconsistent)."
            )

    def _get_blur_metadata(self) -> dict:
        height, width = self._get_logical_grid_shape()
        blur_requested = bool(self.blur)
        dist = self.distance
        steps = self.steps
        amp = self.amplification
        opt = self.option
        subm = bool(self.submatrix)
        train_m = bool(self.train_m)

        params = {
            "distance": dist,
            "steps": steps,
            "amplification": amp,
            "option": opt,
            "submatrix": subm,
            "train_m": train_m,
        }

        if not blur_requested:
            return {
                "blur_requested": False,
                "blur_active": False,
                "blur_mode": "none",
                "blur_radius_logical": None,
                "blur_parameters": params,
                "blur_support_semantics": "none",
            }

        if subm:
            prod_nonzero = False
            try:
                prod_nonzero = bool(dist * steps * amp != 0)
            except Exception:
                prod_nonzero = False
            if (
                not prod_nonzero
                or isinstance(dist, (bool, np.bool_))
                or isinstance(steps, (bool, np.bool_))
                or not isinstance(dist, (int, np.integer))
                or not isinstance(steps, (int, np.integer))
                or int(dist) <= 0
                or int(steps) <= 0
                or opt not in ("mean", "maximum")
            ):
                return {
                    "blur_requested": True,
                    "blur_active": False,
                    "blur_mode": "submatrix",
                    "blur_radius_logical": None,
                    "blur_parameters": params,
                    "blur_support_semantics": "degenerate_blur_params_fallback_anchor",
                }
            radius = int(dist) * int(steps)
            support = (
                "nominal_disk_clamped_submatrix_mean_positive_denominator"
                if opt == "mean"
                else "nominal_disk_clamped_submatrix_maximum_zero_init"
            )
            return {
                "blur_requested": True,
                "blur_active": True,
                "blur_mode": "submatrix",
                "blur_radius_logical": radius,
                "blur_parameters": params,
                "blur_support_semantics": support,
            }

        # Non-submatrix legacy branch (__imageSampleFilter / __blurringFilter)
        if (
            not isinstance(steps, (int, np.integer))
            or isinstance(steps, (bool, np.bool_))
            or int(steps) <= 0
            or isinstance(dist, (bool, np.bool_))
            or not isinstance(dist, (int, float, np.integer, np.floating))
            or float(dist) <= 0
        ):
            return {
                "blur_requested": True,
                "blur_active": False,
                "blur_mode": "legacy_full",
                "blur_radius_logical": None,
                "blur_parameters": params,
                "blur_support_semantics": "degenerate_blur_params_fallback_anchor",
            }
        max_r = int(min(height, width) * float(dist) * int(steps))  # the renderer uses the shorter side
        return {
            "blur_requested": True,
            "blur_active": True,
            "blur_mode": "legacy_full",
            "blur_radius_logical": max_r,
            "blur_parameters": params,
            # Only train_m=True seeds each canvas with the blur of the whole batch.
            "blur_support_semantics": (
                "legacy_full_sequential_batch_dependent"
                if train_m
                else "legacy_full_sequential_per_sample"
            ),
        }

    def _clear_absent_loaded_layout_state(self, raw_variables: dict) -> None:
        super()._clear_absent_loaded_layout_state(raw_variables)
        for key in (
            "pos_pixel_caract",
            "m",
            "obtain_coord",
            "initial_coordinates",
            "vertices",
        ):
            if key not in raw_variables:
                setattr(self, key, None)

    @property
    def fitted_state_(self) -> Dict[str, Any]:
        """Read-only defensive snapshot of fitted TINTO layout and relocation mode."""
        self._require_public_fitted()
        raw_mode = getattr(self, "_relocate_fit_mode", None)
        if raw_mode is not None and (
            type(raw_mode) is not str or raw_mode not in ("lsa", "greedy")
        ):
            raise RuntimeError(
                "Invalid TINTO._relocate_fit_mode: expected None, 'lsa', or 'greedy' "
                f"(got {raw_mode!r})."
            )
        snap = super().fitted_state_
        snap["relocate_fit_mode"] = raw_mode
        return snap

    def _get_collision_rule(self) -> str:
        blur_meta = self._get_blur_metadata()
        if blur_meta["blur_active"]:
            if blur_meta["blur_mode"] == "submatrix":
                return "blur_mean" if self.option == "mean" else "blur_maximum"
            return "legacy_blur_sequential"
        if getattr(self, "relocate", None) is not None:
            return "none"
        return "last_write_wins"
