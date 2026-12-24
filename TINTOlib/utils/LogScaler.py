"""

"""
import numpy as np

from TINTOlib.utils.CustomTransformer import CustomTransformer


class LogScaler(CustomTransformer):
    """
    Logarithmic scaler with the scikit-learn ``fit``/``transform`` interface.

    ``fit`` learns from TRAIN the minimum of each feature and one maximum of the whole
    transformed matrix. ``transform`` computes, element by element::

        z = x + abs(min_of_its_feature) + 1
        result = clip(log(max(z, 1)) / global_max, 0, 1)

    where ``global_max`` is the largest ``log(x + abs(min_of_its_feature) + 1)`` over all
    TRAIN values of all features. The offset is per feature, but the division is by a
    single global maximum, not one per feature: features keep their relative log scale
    and only the largest one is guaranteed to reach 1 on TRAIN.
    """
    def __init__(self):
        self.__min_by_feature=None
        self.__max_by_feature_normalized=None
        self.__fitted=False

    def fit(self, X,y=None):
        """
        Calculate the minimum value by feature and de maximum value of the log transformed matrix
        Args:
            X: Independent variables
            y: Class variable

        Returns:

        """

        self.__min_by_feature = X.min(axis=0)
        x_normalized = np.log(X+np.abs(self.__min_by_feature)+1)
        self.__max_by_feature_normalized = np.max(x_normalized)

        self.__fitted = True
        return self

    def transform(self, X,y=None):
        """
        Normalize independent variables data using the fitted log-scale parameters.

        For finite inputs where ``z = X + abs(min_by_feature) + 1 <= 1`` (including
        out-of-range holdout values with ``z <= 0``), the logarithm argument is
        saturated at ``1`` before ``np.log`` so the lower bound maps cleanly to ``0``
        without ``NaN`` or runtime warnings while remaining mathematically identical
        for all finite ``z > 0``. Non-finite ``NaN`` and ``-inf`` entries are not
        masked by lower saturation and continue to yield ``NaN``.
        Args:
            X: Independent variables
            y: Class variable

        Returns:

        """
        if(self.__fitted == False):
            raise ValueError(f"Fit process is mandatory before transform")


        if(X.shape[1] != self.__min_by_feature.shape[0]):
            raise ValueError(f"The number of features not match with fitting set")

        z = X + np.abs(self.__min_by_feature) + 1
        neg_inf = (z == -np.inf)
        z_safe = z.clip(1, None)
        if hasattr(neg_inf, "fillna"):
            neg_inf = neg_inf.fillna(False)
        if np.any(np.asarray(neg_inf)):
            if hasattr(z_safe, "mask"):
                z_safe = z_safe.mask(neg_inf, np.nan)
            else:
                z_safe = np.where(neg_inf, np.array(np.nan, dtype=z_safe.dtype), z_safe)

        x_norm_clipped = np.log(z_safe)
        return (x_norm_clipped / self.__max_by_feature_normalized).clip(0,1)
