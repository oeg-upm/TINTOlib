# Standard library imports
import inspect
import math
import os
import pickle
import platform
import subprocess
import sys

# Third-party library imports
import numpy as np
import pandas as pd
from sklearn.manifold import MDS
from sklearn.metrics.pairwise import euclidean_distances

# Typing imports
from typing import Literal, Optional, Tuple, Union

from sklearn.preprocessing import MinMaxScaler

# Local application/library imports
from TINTOlib.mappingMethod import MappingMethod
from TINTOlib.utils import Toolbox
import TINTOlib.utils.constants as constants

###########################################################
################    REFINED    ##############################
###########################################################

_DEFAULT_TRANSFORMER = object()

class REFINED(MappingMethod):
    """
    REFINED: A method to transform high-dimensional feature vectors into 2D images 
    optimized for CNNs. It uses Bayesian Metric Multidimensional Scaling (BMDS) 
    and hill climbing to arrange features spatially, preserving neighborhood dependencies.
    
    Parameters:
    ----------
    problem : str, optional
        The type of problem, defining how the images are grouped. 
        Default is 'classification'. Valid values: ['classification', 'unsupervised', 'regression'].
    transformer : CustomTransformer, optional
        Preprocessing transformations like scaling, normalization,etc.
        Default is MinMaxScaler.
        Valid: Scikit Learn transformers or custom implementation using inheritance over CustomTransformer class.xº
    verbose : bool, optional
        Show execution details in the terminal. 
        Default is False. Valid values: [True, False].
    hcIterations : int, optional
        Number of iterations for the hill climbing algorithm. 
        Default is 5. Valid values: integer >= 1.
    n_processors : int, optional    
        The number of processors to use for the algorithm. 
        Default is 8. Valid values: integer >= 2.
    zoom : int, optional
        Multiplication factor determining the size of the saved image relative to the original size. 
        Default is 1. Valid values: integer > 0.
    format : str, optional
        Output format: 'png' (default, matplotlib image with cmap), 'npy' (float64 raster),
        or 'both' (paired legacy PNG in ``png/`` and float64 NPY in ``npy/`` with
        ``image_exports.csv`` manifest).
    cmap : str, optional
        color map to use with matplotlib.
        Default is viridis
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
    """
    ###### default values ###############
    default_hc_iterations = 5  # Number of iterations for the hill climbing algorithm
    default_n_processors = 8  # Default number of processors

    default_zoom = 1  # Default zoom level for saving images
    default_random_seed = 1  # Default seed for reproducibility
    default_cmap='viridis' #Default cmap image output
    default_format=constants.png_format   # Default output format

    def __init__(
        self,
        problem: Optional[str] = None,
        transformer = _DEFAULT_TRANSFORMER,
        verbose: Optional[bool] = None,
        hcIterations: Optional[int] = default_hc_iterations,
        n_processors: Optional[int] = default_n_processors,
        zoom: Optional[int] = default_zoom,
        format=default_format,
        cmap=default_cmap,
        random_seed: Optional[int] = default_random_seed,
        *,
        png_clip: Optional[Union[Literal["auto"], Tuple[float, float]]] = None,
    ):   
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
        )
        if n_processors < 2:
            raise ValueError(f"n_processors must be greater than 1 (got {n_processors})")
        
        self.hcIterations = hcIterations
        self.n_processors = n_processors

        self.zoom = zoom
        self.random_seed = random_seed

    def __saveImages(self,gene_names,coords,map_in_int, X, Y, nn):

        gene_names_MDS, coords_MDS, map_in_int_MDS=(gene_names,coords,map_in_int)
        X_REFINED_MDS = Toolbox.REFINED_Im_Gen(X, nn, map_in_int_MDS, gene_names_MDS, coords_MDS)

        self._write_message("SAVING")

        for i in range(len(X_REFINED_MDS)):
            shape = int(math.sqrt(X_REFINED_MDS[i].shape[0]))
            data = X_REFINED_MDS[i].reshape(shape, shape)
            target = None if Y is None else Y[i]
            self._save_image(data,target,i)

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        Desc = x.columns.tolist()
        X = x.values
        Y = y.values if y is not None else None

        original_input = pd.DataFrame(data=X)  # The MDS input should be in a dataframe format with rows as samples and columns as features
        feature_names_list = original_input.columns.tolist()  # Extracting feature_names_list (gene_names or descriptor_names)
        self._write_message(">>>> Data  is loaded")

        nn = math.ceil(np.sqrt(len(feature_names_list)))  # Image dimension
        Nn = original_input.shape[1]  # Number of features

        transposed_input = original_input.T  # The MDS input data must be transposed , because we want summarize each feature by two values (as compard to regular dimensionality reduction each sample will be described by two values)
        Euc_Dist = euclidean_distances(transposed_input)  # Euclidean distance
        Euc_Dist = np.maximum(Euc_Dist, Euc_Dist.transpose())  # Making the Euclidean distance matrix symmetric

        # Keep the historical random MDS initialization across scikit-learn versions.
        # The explicit init keyword is available only since scikit-learn 1.8.
        mds_kwargs = {"n_components": 2, "random_state": self.random_seed}
        if "init" in inspect.signature(MDS).parameters:
            mds_kwargs["init"] = "random"
        embedding = MDS(**mds_kwargs)  # Reduce the dimensionality by MDS into 2 components
        mds_xy = embedding.fit_transform(transposed_input)  # Apply MDS
        self._write_message(">>>> MDS dimensionality reduction is done")

        eq_xy = Toolbox.two_d_eq(mds_xy, Nn)
        Img = Toolbox.Assign_features_to_pixels(eq_xy, nn,verbose=self.verbose)  # Img is the none-overlapping coordinates generated by MDS
        Desc = original_input.columns.tolist()                              # Drug descriptors name
        Dist = pd.DataFrame(data = Euc_Dist, columns = Desc, index = Desc)	# Generating a distance matrix which includes the Euclidean distance between each and every descriptor
        data = (Desc, Dist, Img	)  											# Preparing the hill climbing inputs

        init_pickle_file = "Init_MDS_Euc.pickle"
        with open(init_pickle_file, 'wb') as f:					# The hill climbing input is a pickle, therefore everything is saved as a pickle to be loaded by the hill climbing
            pickle.dump(data, f)

        mapping_pickle_file = "Mapping_REFINED_subprocess.pickle"
        evolution_csv_file = "REFINED_Evolve_subprocess.csv"
        script_path = os.path.join(
            os.path.dirname(os.path.realpath(__file__)),
            "utils","mpiHill_UF.py"
        )
        
        if 'Windows' == platform.system():
            command = ['mpiexec', '-np', str(self.n_processors)]
        else:
            command = [
                'mpirun', '--allow-run-as-root', '--use-hwthread-cpus',
                '-np', str(self.n_processors)
            ]
        command.extend([
            sys.executable,
            script_path,
            '--init', init_pickle_file,
            '--mapping', mapping_pickle_file,
            '--evolution', evolution_csv_file,
            '--num', str(self.hcIterations),
        ])
        result = subprocess.run(command, text=True, capture_output=True)

        if result.returncode != 0:
            raise Exception(result.stderr)

        with open(mapping_pickle_file,'rb') as file:
            self.gene_names_MDS, self.coords_MDS, self.map_in_int_MDS = pickle.load(file)

        self._build_features_mapping(x.columns,self.coords_MDS)
        os.remove(init_pickle_file)
        os.remove(mapping_pickle_file)
        os.remove(evolution_csv_file)

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        original_input = pd.DataFrame(data=X)  # The MDS input should be in a dataframe format with rows as samples and columns as features
        feature_names_list = original_input.columns.tolist()  # Extracting feature_names_list (gene_names or descriptor_names)
        nn = math.ceil(np.sqrt(len(feature_names_list)))  # Image dimension
        self.__saveImages(self.gene_names_MDS, self.coords_MDS, self.map_in_int_MDS, X, Y, nn)
        self._features_mapping_to_csv()

    def _clear_absent_loaded_layout_state(self, raw_variables: dict) -> None:
        super()._clear_absent_loaded_layout_state(raw_variables)
        for key in ("coords_MDS", "map_in_int_MDS", "gene_names_MDS"):
            if key not in raw_variables:
                setattr(self, key, None)

    def _coord_loaded_state_complete(self, variables) -> bool:
        return (
            "coords_MDS" in variables
            and variables["coords_MDS"] is not None
            and "map_in_int_MDS" in variables
            and variables["map_in_int_MDS"] is not None
            and "gene_names_MDS" in variables
            and variables["gene_names_MDS"] is not None
        )

    def _get_logical_grid_shape(self) -> Tuple[int, int]:
        from TINTOlib.utils.coordinates import strict_int

        grid = getattr(self, "map_in_int_MDS", None)
        if grid is None:
            raise RuntimeError("REFINED fitted state is missing map_in_int_MDS.")
        arr = np.asarray(grid)
        if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
            raise RuntimeError(f"REFINED map_in_int_MDS must be a square 2D array (got shape {arr.shape}).")
        nn = strict_int(arr.shape[0], "map_in_int_MDS.shape[0]", minimum=1)
        return (nn, nn)

    def _validate_coord_mapping_state(self) -> None:
        from TINTOlib.utils.coordinates import coerce_exact_int_vector

        nn, _ = self._get_logical_grid_shape()
        d = len(self._features_mapping)
        expected_nn = math.ceil(math.sqrt(d))
        if nn != expected_nn:
            raise RuntimeError(
                f"REFINED map_in_int_MDS dimension ({nn}) does not match ceil(sqrt({d}))={expected_nn}."
            )
        gene_names = getattr(self, "gene_names_MDS", None)
        if gene_names is None or len(gene_names) != d or len(set(gene_names)) != d:
            raise RuntimeError(
                "REFINED gene_names_MDS is missing, wrong length, or contains duplicate positional keys."
            )
        coords = getattr(self, "coords_MDS", None)
        if coords is None:
            raise RuntimeError("REFINED fitted state is missing coords_MDS.")
        coords_arr = np.asarray(coords)
        if coords_arr.ndim != 2 or coords_arr.shape != (d, 2):
            raise RuntimeError(f"REFINED coords_MDS shape {coords_arr.shape} does not match ({d}, 2).")
        exp_r = coerce_exact_int_vector(coords_arr[:, 0], "REFINED.coords_MDS_row", allow_exact_float=False)
        exp_c = coerce_exact_int_vector(coords_arr[:, 1], "REFINED.coords_MDS_col", allow_exact_float=False)
        if np.any(exp_r < 0) or np.any(exp_r >= nn) or np.any(exp_c < 0) or np.any(exp_c >= nn):
            raise RuntimeError(f"REFINED coords_MDS contains out-of-bounds coordinates for ({nn}, {nn}).")
        if len(set(zip(exp_r.tolist(), exp_c.tolist()))) != d:
            raise RuntimeError("REFINED coords_MDS contains duplicate pixel coordinates.")
        map_r = coerce_exact_int_vector(self._features_mapping["row"].to_numpy(copy=True), "REFINED.map_row")
        map_c = coerce_exact_int_vector(self._features_mapping["column"].to_numpy(copy=True), "REFINED.map_column")
        if not (np.array_equal(exp_r, map_r) and np.array_equal(exp_c, map_c)):
            raise RuntimeError("REFINED _features_mapping does not match coords_MDS.")

    def _get_collision_rule(self) -> str:
        return "none"
