"""
IGTD module.

Implements the IGTD (Image Generator for Tabular Data) mapping method: a
tabular-to-image transformation that assigns features to pixels of a compact
2D image according to their similarity, preserving neighborhood structures
for DL models.
"""

# Standard library imports
from typing import Callable, Optional, Union

# Third-party library imports
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import rankdata, wasserstein_distance
from sklearn.manifold import Isomap
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.mappingMethod import MappingMethod
from TINTOlib.utils.geometry import tropical_distance

_DEFAULT_TRANSFORMER: object = object()


class IGTD(MappingMethod):
    """
    IGTD: Transforms tabular data into compact 2D images by assigning
    features to pixels based on similarity. It minimizes feature-pixel ranking
    differences, preserving neighborhood structures effectively.

    Args:
        problem (str, optional): The type of problem, defining how the images
            are grouped. Defaults to ``'classification'``. Valid values:
            ``['classification', 'unsupervised', 'regression']``.
        transformer (CustomTransformer, optional): Preprocessing transformations
            like scaling, normalization, etc. Defaults to ``MinMaxScaler``.
            Valid: scikit-learn transformers or custom implementations using
            inheritance over the ``CustomTransformer`` class.
        verbose (bool, optional): Show execution details in the terminal.
            Defaults to ``False``. Valid values: ``[True, False]``.
        scale (list[int], optional): The number of pixel rows and columns in the
            image. The product (rows x columns) must be greater than or equal to
            the number of features. Defaults to ``[6, 6]``. Valid values: list of
            two positive integers.
        fea_dist_method (str, optional): Method to calculate pairwise distances
            between features. Defaults to ``'Pearson'``. Valid values:
            ``['Pearson', 'Spearman', 'set', 'Euclidean']``.
        image_dist_method (str, optional): Method to calculate distances between
            pixels in the image. Defaults to ``'Euclidean'``. Valid values:
            ``['Euclidean', 'Manhattan']``.
        error (str, optional): Function to evaluate differences between feature
            and pixel distance rankings. Defaults to ``'squared'``. Valid values:
            ``['squared', 'abs']``.
        max_step (int, optional): Maximum number of iterations for the algorithm
            if it does not converge. Defaults to ``1000``.
        val_step (int, optional): Number of steps to check gain on the objective
            function for convergence. Defaults to ``50``.
        switch_t (int, optional): Threshold for error change rate to determine if
            switching features should occur. Defaults to ``0``.
        min_gain (float, optional): Minimum improvement in the objective function
            to continue optimization. Defaults to ``0.00001``.
        zoom (int, optional): Multiplication factor determining the size of the
            saved image relative to the original size. Defaults to ``1``. Valid
            values: integer > 0.
        format (str, optional): Output format using images with matplotlib with
            [0, 255] range for pixel or using npy format. Defaults to images
            with format ``'png'``.
        cmap (str, optional): Color map to use with matplotlib. Defaults to
            ``'gray'``.
        random_seed (int, optional): Seed for reproducibility. Defaults to ``1``.

    Attributes:
        coordinate (tuple[np.ndarray, np.ndarray]): Row and column coordinate
            arrays of the features in the image, computed during fitting.
        index (np.ndarray): Permutation history from the switch optimization.
            The best feature order is taken at ``index[self.min_id]``.
        min_id (int): Step index with the lowest objective error.
    """

    # Default hyperparameters

    # Output Matriz Size for sample.
    DEFAULT_SCALE = (6, 6)
    # Function Features Distance/Dissimilarity Ranked Matrix
    DEFAULT_FEA_DIST_METHOD = "Pearson"
    # Function for Distance Ranked Matrix
    DEFAULT_IMAGE_DIST_METHOD = "Euclidean"
    # Function to evaluate Features and Grid Ranked Distance Matrix Differences
    DEFAULT_ERROR_FUNCTION = "squared"
    # The maximum steps that the algorithm should run if it never converges.
    DEFAULT_MAX_STEPS = 1000
    # Number of steps for checking gain on the objective function to determine convergence.
    DEFAULT_VAL_STEPS = 50
    # The threshold to determine whether switch should happen.
    DEFAULT_SWITCH_THRESHOLD = 0
    # Minimum gain to continue optimizing after 'val steps'.
    DEFAULT_MIN_GAIN = 0.00001
    # The default multiplication value to save the image.
    DEFAULT_ZOOM = 1
    # Default seed for reproducibility.
    DEFAULT_RANDOM_SEED = 1
    # Default cmap image output.
    DEFAULT_CMAP = "gray"
    # Default output format.
    DEFAULT_FORMAT = "png"

    def __init__(
        self,
        problem: Optional[str] = None,
        transformer=_DEFAULT_TRANSFORMER,
        verbose: Optional[bool] = None,
        scale: Optional[tuple[int]] = DEFAULT_SCALE,
        fea_dist_method: Optional[str] = DEFAULT_FEA_DIST_METHOD,
        image_dist_method: Optional[str] = DEFAULT_IMAGE_DIST_METHOD,
        error: Optional[str] = DEFAULT_ERROR_FUNCTION,
        max_step: Optional[int] = DEFAULT_MAX_STEPS,
        val_step: Optional[int] = DEFAULT_VAL_STEPS,
        switch_t: Optional[int] = DEFAULT_SWITCH_THRESHOLD,
        min_gain: Optional[float] = DEFAULT_MIN_GAIN,
        zoom: Optional[int] = DEFAULT_ZOOM,
        format: str = DEFAULT_FORMAT,
        cmap: str = DEFAULT_CMAP,
        random_seed: Optional[int] = DEFAULT_RANDOM_SEED,
    ):
        """
        Initialize the IGTD mapping method.

        All parameters are documented in the class docstring.
        """
        if transformer is _DEFAULT_TRANSFORMER:
            transformer = MinMaxScaler()

        super().__init__(
            problem=problem,
            verbose=verbose,
            transformer=transformer,
            zoom=zoom,
            format=format,
            cmap=cmap,
        )

        self.scale = scale
        self.fea_dist_method = fea_dist_method
        self.image_dist_method = image_dist_method
        self.zoom = zoom
        self.max_step = max_step
        self.val_step = val_step
        self.error = error
        self.switch_threshold = switch_t
        self.min_gain = min_gain
        self.random_seed = random_seed

    def __generate_feature_distance_ranking(self, data: np.ndarray) -> np.ndarray:
        """
        Generate the ranking of distances/dissimilarities between features.

        Args:
            data (np.ndarray): Input data, shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Symmetric ranking matrix based on dissimilarity, shape
            ``(n_features, n_features)``.

        Raises:
            ValueError: If ``fea_dist_method`` is not one of the valid methods.
        """

        valid_methods = [
            "Pearson",
            "Spearman",
            "set",
            "Euclidean",
            "Wasserstein",
            "Jensen",
            "Geodesic",
            "Tropical",
        ]
        if self.fea_dist_method not in valid_methods:
            raise ValueError(
                f"Invalid fea_dist_method '{self.fea_dist_method}'. "
                f"Valid values: {valid_methods}."
            )

        num = data.shape[1]

        if num < 2:
            return np.zeros((num, num))

        is_similarity_method = self.fea_dist_method in ("Pearson", "Spearman", "set")

        corr = self.__compute_feature_dissimilarity(data)

        corr = np.nan_to_num(corr, nan=0.0, posinf=0.0, neginf=0.0)

        if is_similarity_method:
            corr = 1 - corr

        corr = np.around(a=corr, decimals=10)
        corr = np.clip(corr, 0.0, 1.0)
        np.fill_diagonal(corr, 0.0)

        tril_id = np.tril_indices(num, k=-1)
        rank = rankdata(corr[tril_id])
        ranking = np.zeros((num, num))
        ranking[tril_id] = rank
        ranking = ranking + np.transpose(ranking)

        return ranking

    def __compute_feature_dissimilarity(self, data: np.ndarray) -> np.ndarray:
        """
        Compute the pairwise dissimilarity matrix between features.

        Args:
            data (np.ndarray): Input data, shape ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Dissimilarity matrix with values in [0, 1], shape
            ``(n_features, n_features)``.

        Raises:
            ValueError: If ``fea_dist_method`` is 'set' and the data is not
                binary.
        """

        if self.fea_dist_method == "Pearson":
            corr = np.abs(np.corrcoef(np.transpose(data)))
        elif self.fea_dist_method == "Spearman":
            ranked = rankdata(data, axis=0)
            corr = np.abs(np.corrcoef(np.transpose(ranked)))
        elif self.fea_dist_method == "Euclidean":
            dist = squareform(pdist(np.transpose(data), metric="euclidean"))
            corr = self.__distance_to_dissimilarity(dist)
        elif self.fea_dist_method == "set":
            corr = self.__jaccard_similarity(data)
        elif self.fea_dist_method == "Wasserstein":
            dist = squareform(
                pdist(np.transpose(data), lambda u, v: wasserstein_distance(u, v))
            )
            corr = self.__distance_to_dissimilarity(dist)
        elif self.fea_dist_method == "Jensen":
            dist = squareform(pdist(np.transpose(data), metric="jensenshannon"))
            corr = self.__distance_to_dissimilarity(dist)
        elif self.fea_dist_method == "Geodesic":
            isomap = Isomap(n_components=3)
            embedding = isomap.fit_transform(np.transpose(data))
            dist = pairwise_distances(embedding, metric="euclidean")
            corr = self.__distance_to_dissimilarity(dist)
        elif self.fea_dist_method == "Tropical":
            dist = squareform(pdist(np.transpose(data), metric=tropical_distance))
            corr = self.__distance_to_dissimilarity(dist)
        else:
            raise ValueError(f"Invalid fea_dist_method '{self.fea_dist_method}'.")

        return corr

    def __distance_to_dissimilarity(self, dist: np.ndarray) -> np.ndarray:
        """
        Normalize a pairwise distance matrix into a dissimilarity in [0, 1].
        When every distance is zero (e.g. identical features) all pairs
        are maximally similar, i.e. dissimilarity 0, avoiding a division by
        zero.

        Args:
            dist (np.ndarray): Pairwise distance matrix.

        Returns:
            np.ndarray: Normalized dissimilarity matrix with values in [0, 1].
        """

        max_dist = np.max(dist)
        if max_dist == 0:
            return np.zeros_like(dist, dtype=float)
        return dist / max_dist

    def __jaccard_similarity(self, data: np.ndarray) -> np.ndarray:
        """
        Compute the Jaccard similarity between binary features:
        ``|A ∩ B| / |A ∪ B|``.

        Pairs whose union is empty (both features are all-zero) are defined as
        maximally similar (similarity 1) to avoid a 0 / 0 division. Jaccard
        similarity is already non-negative, so no absolute value is required.

        Args:
            data (np.ndarray): Binary input data, shape
            ``(n_samples, n_features)``.

        Returns:
            np.ndarray: Jaccard similarity matrix, shape
            ``(n_features, n_features)``.

        Raises:
            ValueError: If the data contains non-binary values.
        """

        if not np.all((data == 0) | (data == 1)):
            raise ValueError(
                "fea_dist_method 'set' requires binary data, but non-binary "
                "values were found."
            )
        n_samples = data.shape[0]
        intersection = np.dot(np.transpose(data), data)
        union = n_samples - np.dot(np.transpose(1 - data), 1 - data)
        corr = np.ones_like(intersection, dtype=float)
        np.divide(intersection, union, out=corr, where=union != 0)
        return corr

    def __generate_matrix_distance_ranking(
        self, num_rows: int, num_columns: int, num_features: int
    ) -> tuple:
        """
        Calculate the ranking of distances between all pairs of entries in a
        matrix of size ``num_r`` by ``num_c``.

        Args:
            num_rows (int): Number of rows in the matrix.
            num_columns (int): Number of columns in the matrix.
            num_features (int): Number of features to place in the matrix.

        Returns:
            tuple[tuple[np.ndarray, np.ndarray], np.ndarray]: A pair
            ``(coordinate, ranking)`` where ``coordinate`` contains the row and
            column coordinate arrays of length ``num_features`` and ``ranking`` is a
            ``num_features`` by ``num_features`` matrix giving the ranking of pairwise pixel
            distances.

        Raises:
            ValueError: If ``image_dist_method`` is not ``'Euclidean'`` or
            ``'Manhattan'``.
        """

        rr, cc = np.indices((num_rows, num_columns))
        coordinate = np.column_stack([rr.ravel(), cc.ravel()])[:num_features]
        coordinate = np.int64(coordinate)

        # Pairwise pixel distances (fully vectorized via cdist).
        if self.image_dist_method == "Euclidean":
            cord_dist = cdist(coordinate, coordinate, metric="euclidean")
        elif self.image_dist_method == "Manhattan":
            cord_dist = cdist(coordinate, coordinate, metric="cityblock")
        else:
            raise ValueError(
                f"Invalid image_dist_method '{self.image_dist_method}'. "
                f"Valid values: ['Euclidean', 'Manhattan']."
            )

        # Generate the ranking based on distance.
        tril_id = np.tril_indices(num_features, k=-1)
        rank = rankdata(cord_dist[tril_id])
        ranking = np.zeros((num_features, num_features))
        ranking[tril_id] = rank
        ranking = ranking + np.transpose(ranking)

        return (coordinate[:, 0], coordinate[:, 1]), ranking

    def _switch_optimization(
        self, source: np.ndarray, target: np.ndarray, diff: Callable
    ) -> tuple:
        """
        Switch-based optimization that rearranges rows/columns of ``source`` to
        minimize the differences with ``target``.

        In each step, the algorithm picks the row that has not been switched
        for the longest time, evaluates all candidate swaps, and applies the
        one that most reduces the lower-triangular discrepancy between source
        and target.

        Args:
            source (np.ndarray): Symmetric ranking matrix with zero diagonal.
            target (np.ndarray): Symmetric ranking matrix with zero diagonal,
            diff (Callable): Element-wise error function applied to differences
                (``np.abs`` or ``np.square``).

        Returns:
            tuple[np.ndarray, list[float]]: A pair
            ``(index_record, error_record)`` where ``index_record[s]`` is the
            feature order after step ``s`` and ``error_record`` holds the
            objective value after each step.
        """

        random_state = np.random.RandomState(seed=self.random_seed)
        source = source.copy()
        source_num_rows = source.shape[0]

        (
            index,
            index_record,
            error_by_row,
            dim_indexes,
            features_step_record,
            error_record,
            previous_error,
        ) = self.__init_switch_optimization_state(source, target, diff)

        for step in range(self.max_step):
            delta = np.full(source_num_rows, np.inf)

            feature_selected_idx = self.__select_row_to_switch(
                features_step_record, random_state
            )

            delta = self.__compute_swap_deltas(
                source, target, error_by_row, feature_selected_idx, diff
            )

            # Accept switches whose normalised improvement is below the
            # threshold.
            delta_norm = delta / previous_error
            better_combinations = np.where(delta_norm <= self.switch_threshold)[0]

            if better_combinations.size > 0:
                feature_candidate_idx = int(np.argmin(delta))
                step_error = self.__apply_switch(
                    source,
                    target,
                    error_by_row,
                    index,
                    features_step_record,
                    delta,
                    feature_selected_idx,
                    feature_candidate_idx,
                    step,
                    dim_indexes,
                    diff,
                    previous_error,
                )
            else:
                step_error = previous_error
                features_step_record[feature_selected_idx] = step

            error_record.append(step_error)
            index_record[step + 1, :] = index.copy()

            if self.__check_optimization_convergence(error_record, step):
                break

            previous_error = step_error

        index_record = index_record[: len(error_record), :].astype(int)
        return index_record, error_record

    def __init_switch_optimization_state(
        self, source: np.ndarray, target: np.ndarray, diff: Callable
    ) -> tuple:
        """
        Initialize the mutable state of the switch optimization.

        Args:
            source (np.ndarray): Symmetric ranking matrix with zero diagonal.
            target (np.ndarray): Symmetric ranking matrix with zero diagonal,
            diff (Callable): Element-wise error function applied to differences.

        Returns:
            tuple: ``(index, index_record, error_by_row, dim_indexes,
            features_step_record, error_record, previous_error)``.
        """

        source_num_rows = source.shape[0]
        tril_id = np.tril_indices(source_num_rows, k=-1)
        index = np.arange(source_num_rows)
        index_record = np.empty((self.max_step + 1, source_num_rows))
        index_record.fill(np.nan)
        index_record[0, :] = index.copy()
        error_by_row = np.empty(source_num_rows)
        dim_indexes = np.arange(source_num_rows)

        for i in range(source_num_rows):
            error_by_row[i] = np.sum(diff(source[i, :i] - target[i, :i])) + np.sum(
                diff(source[(i + 1) :, i] - target[(i + 1) :, i])
            )

        features_step_record = -np.ones(source_num_rows, dtype=int)
        error_record = [np.sum(diff(source[tril_id] - target[tril_id]))]
        previous_error = error_record[0]

        return (
            index,
            index_record,
            error_by_row,
            dim_indexes,
            features_step_record,
            error_record,
            previous_error,
        )

    def __select_row_to_switch(
        self, features_step_record: np.ndarray, random_state: np.random.RandomState
    ) -> int:
        """
        Select the row that has not been switched for the longest time.

        Ties are broken randomly using ``random_state``.

        Args:
            features_step_record (np.ndarray): Last step at which each row was
                switched (negative values mean never switched).
            random_state (np.random.RandomState): Random number generator used
                for tie-breaking.

        Returns:
            int: Index of the selected row.
        """

        min_step = np.min(features_step_record)
        features_candidates_idxs = np.where(features_step_record == min_step)[0]
        chosen = random_state.permutation(len(features_candidates_idxs))[0]
        return int(features_candidates_idxs[chosen])

    def __compute_swap_deltas(
        self,
        source: np.ndarray,
        target: np.ndarray,
        error_by_row: np.ndarray,
        feature_selected_idx: int,
        diff: Callable,
    ) -> np.ndarray:
        """
        Evaluate the error change of swapping the selected row with every
        other row.

        Args:
            source (np.ndarray): Current symmetric ranking matrix.
            target (np.ndarray): Target symmetric ranking matrix.
            error_by_row (np.ndarray): Current per-row objective
                contributions.
            feature_selected_idx (int): Row index selected for switching.
            diff (Callable): Element-wise error function applied to
                differences.

        Returns:
            np.ndarray: Delta array where entry ``k`` is the objective change
            of swapping ``feature_selected_idx`` with row ``k`` (``inf`` for
            the selected row itself).
        """

        source_num_rows = source.shape[0]
        delta = np.full(source_num_rows, np.inf)

        for feature_neighbour_idx in range(source_num_rows):
            if feature_neighbour_idx == feature_selected_idx:
                continue

            if feature_selected_idx < feature_neighbour_idx:
                i, j = feature_selected_idx, feature_neighbour_idx
            else:
                i, j = feature_neighbour_idx, feature_selected_idx

            # Current error involving rows i and j (diagonal pair counted
            # twice, subtract once).
            prev_features_row_error = (
                error_by_row[i] + error_by_row[j] - diff(source[j, i] - target[j, i])
            )

            # Error of row i after swapping rows/cols i and j.
            err_i = (
                np.sum(diff(source[j, :i] - target[i, :i]))
                + np.sum(diff(source[(i + 1) : j, j] - target[(i + 1) : j, i]))
                + np.sum(diff(source[(j + 1) :, j] - target[(j + 1) :, i]))
                + diff(source[i, j] - target[j, i])
            )

            # Error of row j after swapping rows/cols i and j.
            err_j = (
                np.sum(diff(source[i, :i] - target[j, :i]))
                + np.sum(diff(source[i, (i + 1) : j] - target[j, (i + 1) : j]))
                + np.sum(diff(source[(j + 1) :, i] - target[(j + 1) :, j]))
                + diff(source[i, j] - target[j, i])
            )

            test_error = err_i + err_j - diff(source[i, j] - target[j, i])
            delta[feature_neighbour_idx] = test_error - prev_features_row_error

        return delta

    def __apply_switch(
        self,
        source: np.ndarray,
        target: np.ndarray,
        error_by_row: np.ndarray,
        index: np.ndarray,
        features_step_record: np.ndarray,
        delta: np.ndarray,
        feature_selected_idx: int,
        feature_candidate_idx: int,
        step: int,
        dim_indexes: np.ndarray,
        diff: Callable,
        previous_error: float,
    ) -> float:
        """
        Apply the best switch found and update the per-row error.

        The per-row error update uses the pre-swap values of ``source``. Rows
        and columns ``i`` and ``j`` are then swapped, preserving symmetry.

        Args:
            source (np.ndarray): Current symmetric ranking matrix, mutated in
                place.
            target (np.ndarray): Target symmetric ranking matrix.
            error_by_row (np.ndarray): Per-row objective contributions,
                mutated in place.
            index (np.ndarray): Current feature permutation, mutated in place.
            features_step_record (np.ndarray): Last switch step per row,
                mutated in place.
            delta (np.ndarray): Objective-change array returned by
                :meth:`__compute_swap_deltas`.
            feature_selected_idx (int): Row selected for switching.
            feature_candidate_idx (int): Row with the best (most negative)
                delta.
            step (int): Current optimization step.
            dim_indexes (np.ndarray): Array ``[0, ..., n-1]`` used for masking.
            diff (Callable): Element-wise error function applied to
                differences.
            previous_error (float): Objective value before this step.

        Returns:
            float: Objective value after applying the switch.
        """

        if feature_selected_idx < feature_candidate_idx:
            i, j = feature_selected_idx, feature_candidate_idx
        else:
            i, j = feature_candidate_idx, feature_selected_idx

        # Vectorized per-row error update (using pre-swap source values).
        mask_ki = dim_indexes < i
        mask_i = dim_indexes == i
        mask_kij = (dim_indexes > i) & (dim_indexes < j)
        mask_j = dim_indexes == j
        mask_kj = dim_indexes > j

        if np.any(mask_ki):
            error_by_row[mask_ki] = (
                error_by_row[mask_ki]
                - diff(source[i, mask_ki] - target[i, mask_ki])
                - diff(source[j, mask_ki] - target[j, mask_ki])
                + diff(source[j, mask_ki] - target[i, mask_ki])
                + diff(source[i, mask_ki] - target[j, mask_ki])
            )

        if np.any(mask_i):
            error_by_row[mask_i] = (
                np.sum(diff(source[j, :i] - target[i, :i]))
                + np.sum(diff(source[(i + 1) : j, j] - target[(i + 1) : j, i]))
                + np.sum(diff(source[(j + 1) :, j] - target[(j + 1) :, i]))
                + diff(source[i, j] - target[j, i])
            )

        if np.any(mask_kij):
            error_by_row[mask_kij] = (
                error_by_row[mask_kij]
                - diff(source[mask_kij, i] - target[mask_kij, i])
                - diff(source[j, mask_kij] - target[j, mask_kij])
                + diff(source[mask_kij, j] - target[mask_kij, i])
                + diff(source[i, mask_kij] - target[j, mask_kij])
            )

        if np.any(mask_j):
            error_by_row[mask_j] = (
                np.sum(diff(source[i, :i] - target[j, :i]))
                + np.sum(diff(source[i, (i + 1) : j] - target[j, (i + 1) : j]))
                + np.sum(diff(source[(j + 1) :, i] - target[(j + 1) :, j]))
                + diff(source[i, j] - target[j, i])
            )

        if np.any(mask_kj):
            error_by_row[mask_kj] = (
                error_by_row[mask_kj]
                - diff(source[mask_kj, i] - target[mask_kj, i])
                - diff(source[mask_kj, j] - target[mask_kj, j])
                + diff(source[mask_kj, j] - target[mask_kj, i])
                + diff(source[mask_kj, i] - target[mask_kj, j])
            )

        # Swap rows i and j, then columns i and j (preserves symmetry).
        source[[i, j], :] = source[[j, i], :]
        source[:, [i, j]] = source[:, [j, i]]

        step_error = delta[feature_candidate_idx] + previous_error

        # Update permutation index and step record.
        index[i], index[j] = index[j], index[i]
        features_step_record[i] = step
        features_step_record[j] = step

        return step_error

    def __check_optimization_convergence(self, error_record: list, step: int) -> bool:
        """
        Check whether the optimization has converged.

        Convergence occurs when no relative gain of at least ``min_gain`` is
        observed over the last ``val_step`` steps.

        Args:
            error_record (list[float]): Objective values after each step.
            step (int): Current optimization step.

        Returns:
            bool: ``True`` if the algorithm should stop, ``False`` otherwise.
        """

        if step <= self.val_step:
            return False

        baseline = error_record[-self.val_step - 1]
        recent = np.asarray(error_record[-self.val_step :])
        return bool(np.sum((baseline - recent) / baseline >= self.min_gain) == 0)

    def __training(self, source: np.ndarray, target: np.ndarray) -> tuple:
        """
        Select the error measure and launch the switch optimization.

        Args:
            source (np.ndarray): Feature distance ranking matrix.
            target (np.ndarray): Pixel distance ranking matrix.

        Returns:
            tuple[np.ndarray, list[float]]: Result of
            :meth:`_switch_optimization`.

        Raises:
            ValueError: If ``error`` is not ``'abs'`` or ``'squared'``.
        """

        if self.error == "abs":
            diff = np.abs
        elif self.error == "squared":
            diff = np.square
        else:
            raise ValueError(
                f"Invalid error '{self.error}'. Valid values: ['abs', 'squared']."
            )

        return self._switch_optimization(source=source, target=target, diff=diff)

    def __generate_image_data(
        self, data, index, num_row, num_column, coord, labels
    ) -> tuple:
        """
        Generate the data in image format according to the rearrangement
        indices. It saves the data sample-by-sample in both txt files and
        image files.

        Args:
            data: Original tabular data, 2D array or data frame, n_samples by
                n_features.
            index: Indices of features obtained through optimization, according
                to which the features are arranged into a num_row by
                num_column image.
            num_row (int): Number of rows in the image.
            num_column (int): Number of columns in the image.
            coord: Coordinates of features in the image/matrix.
            labels (ndarray | None): Array containing the labels for the
                tabular data.

        Returns:
            tuple[np.ndarray, list[str]]: A pair ``(image_data, samples)``
            where ``image_data`` is a 3D numpy array (the third dimension is
            across samples) and ``samples`` are the names of the sample
            indices.
        """

        if isinstance(data, pd.DataFrame):
            samples = data.index.map(str)
            data = data.values
        else:
            samples = [str(i) for i in range(data.shape[0])]

        data_arranged = data.copy()
        data_arranged = data_arranged[:, index]

        image_data = np.zeros((num_row, num_column, data_arranged.shape[0]))

        for num_sample in range(data_arranged.shape[0]):
            sample = np.zeros((num_row, num_column))
            sample[coord] = data_arranged[num_sample, :]
            image_data[:, :, num_sample] = sample

            target = None if labels is None else labels[num_sample]
            self._save_image(sample, target, num_sample)

        return image_data, samples

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]) -> None:
        """
        Fit IGTD to the tabular data by learning the feature-to-pixel
        arrangement.

        Validates that the image grid can hold all features, computes the
        feature and image distance rankings, runs the switch optimization, and
        builds the feature-to-pixel mapping.

        Args:
            x (pd.DataFrame): Training tabular data, n_samples by
                n_features.
            y (pd.DataFrame | None): Targets. Unused by IGTD, kept for
                interface compatibility.

        Raises:
            ValueError: If the number of attributes exceeds the scale grid
                size.
        """

        num_pixels = self.scale[0] * self.scale[1]
        num_attributes = x.shape[1]
        if num_attributes > num_pixels:
            raise ValueError(
                f"Error: Attributes can't be wrapped in {self.scale}, "
                f"scale. Please use a higher scale."
            )

        x_data = x.values
        ranking_feature = self.__generate_feature_distance_ranking(data=x_data)
        self.coordinate, ranking_image = self.__generate_matrix_distance_ranking(
            num_rows=self.scale[0], num_columns=self.scale[1], num_features=x_data.shape[1]
        )
        self.index, err = self.__training(source=ranking_feature, target=ranking_image)

        self.min_id = int(np.argmin(err))
        cell_of_feature = np.argsort(self.index[self.min_id, :].astype(int))
        self._build_features_mapping(
            x.columns,
            np.column_stack(
                (cell_of_feature // self.scale[1], cell_of_feature % self.scale[1])
            ),
        )

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]) -> None:
        """
        Transform tabular data into images using the learned mapping.

        Validates that the image grid can hold all features, arranges each
        sample according to the optimized feature order, saves the images, and
        exports the feature positions to CSV.

        Args:
            x (pd.DataFrame): Tabular data to transform, n_samples by
                n_features.
            y (pd.DataFrame | None): Targets used as image labels. May be
                ``None``.

        Raises:
            ValueError: If the number of attributes exceeds the scale grid
                size.
        """

        num_pixels = self.scale[0] * self.scale[1]
        num_attributes = x.shape[1]
        if num_attributes > num_pixels:
            raise ValueError(
                f"Error: Attributes can't be wrapped in {self.scale}, "
                f"scale. Please use a higher scale."
            )

        x_data = x.values
        y_data = y.values if y is not None else None

        self.__generate_image_data(
            data=x_data,
            index=self.index[self.min_id, :],
            num_row=self.scale[0],
            num_column=self.scale[1],
            coord=self.coordinate,
            labels=y_data,
        )
        self._features_mapping_to_csv()
