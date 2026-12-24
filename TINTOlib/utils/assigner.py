import numpy as np
from abc import ABC, abstractmethod
from sklearn.preprocessing import quantile_transform
from sklearn.cluster import BisectingKMeans
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment
import pandas as pd
import TINTOlib.utils.constants as constants
from TINTOlib.utils._greedy_assignment import (
    _PARAM_CENTROIDS, _PARAM_RELEVANCE, _greedy_minimize,
)
from TINTOlib.utils.relocate import _validate_canonical_feature_order
from TINTOlib.utils.relocate_metric import normalize_relocate_metric, relocation_cost_matrix

class AssignerFactory():
    @staticmethod
    def get_assigner(name,algorithm=None,random_state=23,*,relocate_metric=None):
        """

        Args:
            name: Name of assigner to retrieve
            algorithm: Using in assigners that mapping each pixel with a unique feature. Allow use optimal algorithm or greedy algorithm
            random_state: seed to replicate process
            relocate_metric: Displacement cost of the relevance assigner only (None keeps its native weighted Manhattan cost).
                Any other assigner rejects a non-None value; the initial-assignment cost is never affected.

        Returns:
            Assigner to mapping pixel and features
        """
        if relocate_metric is not None and name != constants.relevance_assigner:
            raise ValueError(
                f"relocate_metric only applies to the relevance assigner, not to {name!r}."
            )
        if name == constants.bin_assigner:
            return BinAssigner(name)
        elif name == constants.bin_digitize_assigner:
            return BinDigitizeAssigner(name)
        elif name == constants.quantile_assigner:
            return QuantileAssigner(name)
        elif name == constants.pixel_centroids_assigner:
            return PixelsCentroidsAssigner(name, algorithm, random_state)
        elif name == constants.relevance_assigner:
            return RelevanceAssigner(name, algorithm, metric=relocate_metric)

def _sides(dim):
    """``(height, width)`` of ``dim``: an int (square canvas) or a ``(height, width)`` tuple."""
    return (dim[0], dim[1]) if isinstance(dim, tuple) else (dim, dim)


class Assigner(ABC):
    def __init__(self,name):
        self.__name = name

    def get_name(self):
        return self.__name

    def _scaled_features(self, features_coord,dim):
        """
        Scale features coordinates to range [0,dim], per axis when dim is (height, width)
        Args:
            features_coord: 2D Array features coordinates
            dim: int or (height, width)

        Returns:
        2D Array features coordinates scaled
        """
        min = features_coord.min(axis=0)
        max = features_coord.max(axis=0)
        scaled = (features_coord - min) / (max - min)
        return np.multiply(scaled, dim)

    @abstractmethod
    def assign(self,features_data,dim):
        raise NotImplementedError("Subclasses must implement _assing.")

class DirectAssigner(Assigner):
    def __init__(self,name):
        super().__init__(name)

    def assign(self,features_data,dim):
        return self._discretize(features_data,dim)

    @abstractmethod
    def _discretize(self,data):
        raise NotImplementedError("Subclasses must implement _discretize.")


class BinDigitizeAssigner(DirectAssigner):

    def __init__(self,name):
        super().__init__(name)

    def _discretize(self,features_data,dim):
        """
            Discretize features coordinates into bins using image dimension
        Args:
            features_data:features coordinates
            dim:image dim

        Returns:
            Array with image features positions
        """
        height, width = _sides(dim)
        x_column = features_data[:, 0]
        y_column = features_data[:, 1]
        features_positions = np.stack(
            (
                np.digitize(x_column, np.linspace(np.min(x_column), np.max(x_column), height)),
                np.digitize(y_column, np.linspace(np.min(y_column), np.max(y_column), width)),
            ),
            axis=1
        ) - 1
        return features_positions

class BinAssigner(DirectAssigner):

    def __init__(self,name):
        super().__init__(name)

    def _discretize(self,features_data,dim):
        """
            Scale features coordinates and discretize into bins using image dimension
        Args:
            features_data:features coordinates
            dim:image dim

        Returns:
            Array with image features positions
        """
        height, width = _sides(dim)
        features_coord=self._scaled_features(features_data,dim)
        features_positions=np.floor(features_coord).astype(int)
        features_positions[:, 0][features_positions[:, 0] == height] = height - 1
        features_positions[:, 1][features_positions[:, 1] == width] = width - 1
        return features_positions


class QuantileAssigner(DirectAssigner):
    def __init__(self,name):
        super().__init__(name)

    def _discretize(self,features_data,dim):
        """
              Transform features coordinates in uniform distribution, Scale and discretize into bins using image dimension
          Args:
              features_data:features coordinates
              dim:image dim

          Returns:
              Array with image features positions
          """
        height, width = _sides(dim)
        features_data[:, 0] = quantile_transform(features_data[:, 0,None],n_quantiles=height,output_distribution='uniform').flatten()
        features_data[:, 1]= quantile_transform(features_data[:, 1,None],n_quantiles=width,output_distribution='uniform').flatten()
        features_coord=self._scaled_features(features_data,dim)
        features_positions = np.floor(features_coord).astype(int)
        features_positions[:, 0][features_positions[:, 0] == height] = height - 1
        features_positions[:, 1][features_positions[:, 1] == width] = width - 1
        if isinstance(dim, tuple):
            # A one-pixel side has a single destination, whatever the quantiles say.
            for axis, side in enumerate(dim):
                if side == 1:
                    features_positions[:, axis] = 0
        return features_positions



class OptimizeAssigner(Assigner):

    def __init__(self, name,scale=False,algorithm='lsa'):
        super().__init__(name)
        self.__name = name
        self.__algorithm = algorithm
        self.__scale=scale

    def assign(self,features_data,dim):
        """
            Optional Scale features coordinates, compute cost table for each mapping combinations between pixels and features and use an algorithm (optimal/suboptimal) to
            optimize a function mapping pixel and features
        Args:
            features_data: Features coordinates/positions and/or relevance by feature
            dim:image dim

        Returns:
        Array with image features positions
        """
        if(self.__scale):
            features_data = self._scaled_features(features_data,dim)
        empty_pixels=self._get_empty_pixels(features_data,dim)
        cost_table=self._compute_cost_table(features_data,empty_pixels)
        row_idxs,pixels_idxs=self.__optimize(cost_table)
        return self._get_features_positions(features_data,empty_pixels,row_idxs,pixels_idxs)

    @abstractmethod
    def _get_empty_pixels(self,features_data,dim):
        raise NotImplementedError("Subclasses must implement _compute_cost_table.")

    @abstractmethod
    def _compute_cost_table(self, features_data,empty_pixels):
        raise NotImplementedError("Subclasses must implement get_features_positions.")

    @abstractmethod
    def _get_features_positions(self,features_data,empty_pixels,row_idxs,pixels_idxs):
        raise NotImplementedError("Subclasses must implement get_features_positions.")

    def _bind_greedy_seed(self, seed, *, allow_legacy_seed=False):
        # The assigners created during fit are ephemeral and are not serialized.
        self.__greedy_seed = seed, allow_legacy_seed

    def __optimize(self, cost_table):
        """
        Get a cost table for optimize using lsa or greedy algorithm
        Args:
            cost_table: Table with the cost of assign each pixel to each feature

        Returns:
            Pixel-feature combinations optimized
        """
        if self.__algorithm == 'lsa':
            return linear_sum_assignment(cost_table)
        elif self.__algorithm == 'greedy':
            seed, allow_legacy_seed = getattr(self, "_OptimizeAssigner__greedy_seed", (1, False))
            role = _PARAM_RELEVANCE if isinstance(self, RelevanceAssigner) else _PARAM_CENTROIDS
            return _greedy_minimize(
                cost_table, random_seed=seed, role=role, allow_legacy_seed=allow_legacy_seed
            )




class PixelsCentroidsAssigner(OptimizeAssigner):
    def __init__(self,name,algorithm,random_state=23):
        super().__init__(name,True,algorithm)
        self.__clusters_labels = None
        self.__random_state = random_state

    def _compute_cost_table(self,features_coord,empty_pixels):
        """
        Create cost table for assigning each pixel to each feature. Using distance between features coord and pixel centroids. If the number of pixels available is
        lower than the number of features to mapping use a cluster algorithm to group features
        Args:
            features_coord:features coordinates
            empty_pixels:Array with empty pixels positions and centroids

        Returns:
            Cost table for assigning each pixel to each feature
        """
        if(features_coord.shape[0]>empty_pixels.shape[0]):
            self.__clusters_labels,clusters_centers=self.__cluster_features(features_coord,empty_pixels.shape[0])
            cost_table=cdist(clusters_centers,empty_pixels[:,2:],metric='euclidean')
        else:
            cost_table=cdist(features_coord,empty_pixels[:,2:],metric='euclidean')
        cost_table=cost_table**2
        return cost_table

    def __cluster_features(self,features_coord,num_pixels):
        """
        Cluster features based on number of pixels
        Args:
            features_coord:features coordinates
            num_pixels:Number of pixels to cluster coordinates

        Returns:
        Cluster by feature and clusters centers
        """
        kmeans=BisectingKMeans(n_clusters=num_pixels,random_state=self.__random_state).fit(features_coord)
        return kmeans.labels_,kmeans.cluster_centers_

    def _get_empty_pixels(self, features_data,dim):
        """
        Create structure with empty pixels according to dimension and centroids
        Args:
            features_data: features information
            dim:image dim

        Returns:
        Array with empty pixels positions and centroids
        """
        image_matrix = np.zeros(_sides(dim))
        empty_pixels_idxs = np.argwhere(image_matrix == 0)
        pixels_centroids = empty_pixels_idxs + 0.5
        empty_pixels = np.hstack((empty_pixels_idxs, pixels_centroids))
        return empty_pixels

    def _get_features_positions(self,features_data,empty_pixels,row_idxs,pixels_idxs):
        """
        Get features positions array according to features coordinates, empty pixels array and mapping between pixel and features optimized
        Args:
            features_data: features coordinates
            empty_pixels: Array with empty pixels positions and centroids
            row_idxs: Index of features/clusters
            pixels_idxs: Index of pixels

        Returns:
        Array with image features positions
        """
        features_positions=np.zeros((features_data.shape[0],2))
        empty_pixels=empty_pixels[:,:2]
        if(self.__clusters_labels is not None):
            for i in range(features_data.shape[0]):
                features_positions[i]=empty_pixels[pixels_idxs[row_idxs[self.__clusters_labels[i]]]]
        else:
            features_positions[row_idxs]=empty_pixels[pixels_idxs]
        return features_positions

class RelevanceAssigner(OptimizeAssigner):
    def __init__(self,name,algorithm,*,metric=None):
        """
        Args:
            name: assigner name
            algorithm: 'lsa' or 'greedy'
            metric: displacement-cost selector (see TINTOlib.utils.relocate_metric). None keeps the native
                weighted Manhattan cost, computed exactly as before.
        """
        super().__init__(name,False,algorithm)
        self.__metric = normalize_relocate_metric(metric, context="RelevanceAssigner.metric")
        self.__feature_order = None

    def _bind_feature_order(self, order):
        """Bind an ephemeral canonical feature order (bijection on ``0..F-1``) for one fit."""
        if order is None:
            self.__feature_order = None
            return
        if isinstance(order, (bool, np.bool_, str, bytes)):
            raise ValueError("RelevanceAssigner._feature_order must be a 1D integer permutation.")
        try:
            arr = np.asarray(order)
        except (TypeError, ValueError) as exc:
            raise ValueError("RelevanceAssigner._feature_order must be a 1D integer permutation.") from exc
        if arr.ndim != 1:
            raise ValueError(
                f"RelevanceAssigner._feature_order must be a 1D integer permutation (got ndim={arr.ndim})."
            )
        self.__feature_order = _validate_canonical_feature_order(
            arr, int(arr.shape[0]), context="RelevanceAssigner._feature_order"
        )

    def assign(self,features_data,dim):
        """
        Relocate the features that share a pixel to empty pixels.
        Args:
            features_data: Numeric array (n_features, 3) with row, column and relevance of each feature
            dim:image dim

        Returns:
        Array with image features positions

        Raises:
            ValueError: invalid input, or more features than pixels (CAPACITY_EXCEEDED)
            RuntimeError: the optimization algorithm returned an incomplete or invalid assignment,
                or chose a pixel that the dtype of features_data cannot hold
        """
        self.__validate_input(features_data,dim)
        positions = features_data[:, :2]
        if len(np.unique(positions.astype(np.int64), axis=0)) == positions.shape[0]:
            return positions
        self.__dim = (int(dim[0]), int(dim[1])) if isinstance(dim, tuple) else int(dim)
        return super().assign(features_data,self.__dim)

    def __validate_input(self,features_data,dim):
        sides = dim if isinstance(dim, tuple) and len(dim) == 2 else (dim,)
        if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) or s < 1 for s in sides):
            raise ValueError(f"RelevanceAssigner requires a positive integer dim, got {dim!r}.")
        if (not isinstance(features_data, np.ndarray) or features_data.ndim != 2
                or features_data.shape[1] != 3 or features_data.dtype.kind not in 'iuf'):
            raise ValueError("RelevanceAssigner requires a numeric array of shape (n_features, 3).")
        if not np.isfinite(features_data).all():
            raise ValueError("RelevanceAssigner requires finite positions and relevance values.")
        if not self.__are_pixels(features_data[:, :2], dim):
            raise ValueError(f"RelevanceAssigner requires integer pixel positions in [0, {dim}).")
        height, width = _sides(dim)
        n_features, n_pixels = features_data.shape[0], int(height) * int(width)
        if n_features > n_pixels:
            raise ValueError(
                f"CAPACITY_EXCEEDED: F={n_features} features exceed P={n_pixels} pixels (dim={dim})."
            )
        bound_order = getattr(self, "_RelevanceAssigner__feature_order", None)
        if bound_order is not None:
            _validate_canonical_feature_order(
                bound_order, n_features, context="RelevanceAssigner._feature_order"
            )

    def __are_pixels(self,positions,dim):
        return bool(((positions == np.floor(positions)) & (positions >= 0) & (positions < dim)).all())

    def _compute_cost_table(self,features_data,empty_pixels):
        """
        Create cost table for assigning each pixel to each feature that need to be relocate. Using the features relevance and the number of pixels
         between feature origin pixel assigned and each pixel available.
        Args:
            features_data:features original positions
            empty_pixels:Array with empty pixels positions

        Returns:
            Cost table for assigning each pixel to each feature
        """
        self.__features_overlapping = self.__get_features_overlapping(features_data)
        if self.__metric is not None:
            # Explicit metric: the relevance is applied once, as the row weight inside the helper,
            # which also guarantees a finite float64 C-contiguous result.
            overlapping = self.__features_overlapping
            return relocation_cost_matrix(
                overlapping[:, :2], empty_pixels, self.__metric, weights=overlapping[:, 2]
            )
        cost_table = np.zeros((self.__features_overlapping.shape[0], empty_pixels.shape[0]))
        i = 0
        # Distances use Python integers and the cost is a float64 product, so that integer
        # input cannot wrap around in its own dtype.
        pixels = empty_pixels.tolist()
        for row_o, col_o, rev, _ in self.__features_overlapping:
            row_o, col_o, rev = int(row_o), int(col_o), float(rev)
            for row_d, col_d in pixels:
                cost_table[int(i / (empty_pixels.shape[0])), i % (empty_pixels.shape[0])] = (abs(row_d - row_o) + abs(col_d - col_o)) * rev
                i = i + 1
        if not np.isfinite(cost_table).all():
            raise ValueError("RelevanceAssigner produced a non-finite cost table.")
        return cost_table

    def __get_features_overlapping(self,features_data):
        """
        Compute the features that need to be relocated using the features original positions and the relevance of each feature. If a pixel is shared by several features,
         the mapping is maintained with the most relevant feature and the others must be relocated.
        When an ephemeral canonical feature order is bound (active encoder path), exact relevance
        ties keep the feature with smallest canonical rank and displaced rows are emitted in
        canonical rank order while preserving original feature indices. Direct unbound calls
        retain the legacy input-index ordering.
        Args:
            features_data: Array with features original positions

        Returns:
        Array with the index of features that need to be relocated and its relevance
        """
        bound_order = getattr(self, "_RelevanceAssigner__feature_order", None)
        if bound_order is None:
            df_rev = pd.DataFrame(features_data, columns=['row', 'col', 'rev'])
            df_rev['count'] = df_rev.groupby(['row', 'col'], as_index=False).transform('count')
            df_rev = df_rev[df_rev['count'] > 1]
            maxidxs = df_rev.groupby(['row', 'col'])['rev'].idxmax()
            df_rev.drop(maxidxs, inplace=True)
            df_rev.drop(columns=['count'], inplace=True)
            df_rev['index'] = df_rev.index
            features_overlapping = df_rev.to_numpy()
            return features_overlapping

        order = _validate_canonical_feature_order(
            bound_order, features_data.shape[0], context="RelevanceAssigner._feature_order"
        )
        ordered_indices = order.tolist()
        groups = {}
        for orig_idx in ordered_indices:
            pixel = (int(features_data[orig_idx, 0]), int(features_data[orig_idx, 1]))
            groups.setdefault(pixel, []).append(orig_idx)

        keepers = set()
        for members in groups.values():
            if len(members) > 1:
                best_idx = members[0]
                best_rev = features_data[best_idx, 2]
                for idx in members[1:]:
                    rev = features_data[idx, 2]
                    if rev > best_rev:
                        best_idx = idx
                        best_rev = rev
                keepers.add(best_idx)

        losers = [
            orig_idx
            for orig_idx in ordered_indices
            if len(groups[(int(features_data[orig_idx, 0]), int(features_data[orig_idx, 1]))]) > 1
            and orig_idx not in keepers
        ]
        loser_idx = np.asarray(losers, dtype=np.int64)
        loser_rows = features_data[loser_idx]
        return np.column_stack((loser_rows, loser_idx))

    def _get_empty_pixels(self, features_data,dim):
        """
        Create structure with empty pixels according to dimension
        Args:
            features_data: features information
            dim:image dim

        Returns:
        Array with empty pixels positions
        """
        image_matrix = np.zeros(_sides(dim))
        for i, j in zip(features_data[:, 0], features_data[:, 1]):
            image_matrix[int(i), int(j)] += 1
        empty_pixels = np.argwhere(image_matrix == 0)
        return empty_pixels

    def _get_features_positions(self,features_data,empty_pixels,row_idxs,pixels_idxs):
        """
        Get features positions array according to features coordinates, empty pixels array and mapping between pixel and features optimized
        Args:
            features_data: features original positions
            empty_pixels: Array with empty pixels positions
            row_idxs: Index of features
            pixels_idxs: Index of pixels

        Returns:
        Array with image features positions
        """
        n_relocate = self.__features_overlapping.shape[0]
        row_idxs = self.__check_solver_indices(row_idxs, n_relocate, n_relocate, "feature")
        pixels_idxs = self.__check_solver_indices(pixels_idxs, n_relocate, empty_pixels.shape[0], "pixel")
        idxs=self.__features_overlapping[row_idxs,3].astype(int)
        features_data=features_data[:,:2]
        # A narrow dtype could wrap or round a destination: compare the stored values exactly.
        requested = empty_pixels[pixels_idxs]
        with np.errstate(over="ignore", invalid="ignore"):
            stored = requested.astype(features_data.dtype)
        if stored.tolist() != requested.tolist():
            raise RuntimeError(
                f"The relocation destinations cannot be represented exactly in dtype {features_data.dtype}."
            )
        # Verify the complete layout before writing, so a failure leaves the input untouched.
        proposal = features_data.copy()
        proposal[idxs] = stored
        if (not self.__are_pixels(proposal, self.__dim)
                or len(np.unique(proposal.astype(np.int64), axis=0)) != proposal.shape[0]):
            raise RuntimeError("Relocation did not give every feature its own pixel.")
        features_data[idxs] = proposal[idxs]
        return features_data

    def __check_solver_indices(self,values,size,bound,kind):
        message = (
            f"The assignment algorithm returned invalid {kind} indices: expected {size} "
            f"distinct integers in [0, {bound})."
        )
        try:  # only the conversion: errors raised by the backend itself are not caught here
            values = np.asarray(values)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(message) from exc
        if (values.ndim != 1 or values.dtype.kind not in 'iu' or values.size != size
                or values.min() < 0 or values.max() >= bound or np.unique(values).size != size):
            raise RuntimeError(message)
        return values
