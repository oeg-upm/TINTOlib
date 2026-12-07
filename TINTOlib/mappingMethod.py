import os
from pathlib import Path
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

       Attributes:
       ----------
       error_pos : bool
           Indicates overlap of characteristic pixels during image creation.
       """
    def __init__(self, problem, verbose=False, transformer=None,format=default_format,zoom=default_zoom,cmap=None):
        super().__init__(problem=problem, verbose=verbose, transformer=transformer,format=format)
        self._features_mapping = None
        self.cmap=cmap
        self.zoom=zoom
        if(self.cmap!=None and self.cmap not in plt.colormaps()):
            raise Exception('cmap must be in matplotlib colormaps')

    def _supports_npy_export(self) -> bool:
        return type(self)._img_to_file is MappingMethod._img_to_file

    def _supports_dual_export(self) -> bool:
        return type(self)._img_to_file is MappingMethod._img_to_file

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

    def _features_mapping_to_csv(self):
        """
        This method creates a csv file with the names of each column and its position on the image
        Returns:

        """
        if self.format == constants.both_format:
            from TINTOlib.utils.image_io import _atomic_group

            filepath = self._validate_dual_relpath(
                "features_positions.csv", require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _atomic_group(
                [(filepath, lambda p: self._features_mapping.to_csv(p, index=False))],
                overwrite=False,
            )
            self._register_dual_artifact(filepath)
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

        image_matrix = _validate_native_dual(image_matrix, self.zoom)
        if self.zoom != 1:
            image_matrix = np.repeat(
                np.repeat(image_matrix, self.zoom, axis=0), self.zoom, axis=1
            )
        _write_native_pair(image_matrix, png_file, npy_file, cmap=self.cmap)

    def _img_to_file(self,image_matrix,file):
        if self.format == constants.both_format:
            npy_file = str(Path(file).with_suffix("." + constants.npy_format))
            self._img_to_files(image_matrix, file, npy_file)
            return

        if(self.zoom!=1):
            image_matrix = np.repeat(np.repeat(image_matrix, self.zoom, axis=0), self.zoom, axis=1)


        if(self.format=='npy'):
            np.save(file, image_matrix.astype(np.float64))
        else:
            plt.imsave(file, image_matrix, cmap=self.cmap, format=self.format)