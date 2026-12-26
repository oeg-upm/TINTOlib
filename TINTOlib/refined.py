# Standard library imports
import inspect
import math
import os
import pickle
import platform
import shutil
import subprocess
import sys
import tempfile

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
from TINTOlib.utils.image_size import (
    check_capacity,
    check_image_size,
    check_loaded_shape,
    request_for,
    resolve_shape,
)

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
        ``None`` and ``"auto"`` gave similar accuracy in our tests. Use ``"auto"`` when
        absolute intensity matters or isolated outliers are expected. Consider ``None`` when
        all features may drift together.
    image_size : 'default', 'auto', 'squared' or (height, width), keyword-only, optional
        Canvas in pixels (rows, columns) before ``zoom``; ``height * width`` must be
        at least the number of features F. ``'default'`` means ``'squared'``: the
        square of side ``ceil(sqrt(F))``, the only canvas of earlier versions.
        ``'auto'`` is the most compact layout: the smallest area with
        ``height <= width <= 2 * height`` that holds F, ties to the smallest
        ``width / height``. The shape is decided in ``fit`` on the training data and
        does not change in ``transform``. It is geometry only; no metric is optimised.
    png_channels : None or 1, keyword-only, optional
        Channels of the PNG files. ``None`` (default) writes the usual RGBA PNG. ``1``
        writes an 8-bit single-channel PNG (mode ``L``) whose pixels are the R channel
        of the usual one with the same settings. It needs a gray ``cmap`` such as
        ``'gray'``; other colormaps, including the default ``'viridis'``, and
        ``cmap=None`` raise ``ValueError``. It also applies to the PNG of
        ``format='both'``; the NPY does not change. With ``format='npy'`` it raises
        ``ValueError``.
    target : int or str, keyword-only, optional
        Column to predict: its position (Python indexing, so ``0`` is the first
        column and ``-1`` the last) or its exact name. Default is ``-1``, the last
        column. An integer is always a position, also when the column names are
        integers. The column is removed from the features before preprocessing.
        Not used with ``problem='unsupervised'``, where every column is a feature.
        Changing it after ``fit`` requires fitting again.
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
        image_size: Union[Tuple[int, int], Literal["default", "auto", "squared"]] = "default",
        png_channels: Optional[int] = None,
        target: Union[int, str] = -1,
    ):   
        checked_size = check_image_size(image_size, "REFINED")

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
        if n_processors < 2:
            raise ValueError(f"n_processors must be greater than 1 (got {n_processors})")
        
        self.hcIterations = hcIterations
        self.n_processors = n_processors

        self.zoom = zoom
        self.random_seed = random_seed
        self._image_size_request = request_for("REFINED", checked_size)
        # Fitted canvas; the learned grid ``map_in_int_MDS`` has this shape.
        self._image_shape = None

    def __saveImages(self,gene_names,coords,map_in_int, X, Y, nn):

        gene_names_MDS, coords_MDS, map_in_int_MDS=(gene_names,coords,map_in_int)
        X_REFINED_MDS = Toolbox.REFINED_Im_Gen(X, nn, map_in_int_MDS, gene_names_MDS, coords_MDS)

        self._write_message("SAVING")

        for i in range(len(X_REFINED_MDS)):
            data = X_REFINED_MDS[i].reshape(np.asarray(map_in_int_MDS).shape)
            target = None if Y is None else Y[i]
            self._save_image(data,target,i)

    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        Desc = x.columns.tolist()
        X = x.values
        Y = y.values if y is not None else None

        original_input = pd.DataFrame(data=X)  # The MDS input should be in a dataframe format with rows as samples and columns as features
        feature_names_list = original_input.columns.tolist()  # Extracting feature_names_list (gene_names or descriptor_names)
        self._write_message(">>>> Data  is loaded")

        Nn = original_input.shape[1]  # Number of features
        shape = resolve_shape(self._image_size_request, Nn)  # Image dimensions (rows, columns)
        check_capacity(shape, Nn)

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
        Img = Toolbox.Assign_features_to_pixels(eq_xy, shape,verbose=self.verbose)  # Img is the none-overlapping coordinates generated by MDS
        Desc = original_input.columns.tolist()                              # Drug descriptors name
        Dist = pd.DataFrame(data = Euc_Dist, columns = Desc, index = Desc)	# Generating a distance matrix which includes the Euclidean distance between each and every descriptor
        data = (Desc, Dist, Img	)  											# Preparing the hill climbing inputs

        # The hill climbing exchanges files with this process. Each fit gets its own
        # directory, so concurrent fits never share files and the working directory
        # is left untouched.
        work_dir = os.path.abspath(tempfile.mkdtemp(prefix="tintolib-refined-"))
        try:
            gene_names, coords, map_in_int = self._run_hill_climbing(data, work_dir)
        finally:
            # A cleanup problem must not replace the error that is propagating.
            shutil.rmtree(work_dir, ignore_errors=True)

        self._check_hill_climbing_result(gene_names, coords, map_in_int, Desc, shape)
        self.gene_names_MDS, self.coords_MDS, self.map_in_int_MDS = gene_names, coords, map_in_int
        self._image_shape = shape
        self._build_features_mapping(x.columns,self.coords_MDS)

    def _run_hill_climbing(self, data, work_dir):
        """Run the MPI hill climbing inside ``work_dir`` and return its mapping."""
        init_pickle_file = os.path.join(work_dir, "Init_MDS_Euc.pickle")
        with open(init_pickle_file, 'wb') as f:					# The hill climbing input is a pickle, therefore everything is saved as a pickle to be loaded by the hill climbing
            pickle.dump(data, f)

        mapping_pickle_file = os.path.join(work_dir, "Mapping_REFINED_subprocess.pickle")
        evolution_csv_file = os.path.join(work_dir, "REFINED_Evolve_subprocess.csv")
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
            gene_names, coords, map_in_int = pickle.load(file)
        return gene_names, coords, map_in_int

    @staticmethod
    def _check_hill_climbing_result(gene_names, coords, map_in_int, expected_names, shape):
        """Reject a loaded mapping that does not describe the variables just fitted.

        ``expected_names`` are the identifiers sent to the hill climbing (the
        positional index of each fitted column), in fitted order.
        """
        d = len(expected_names)
        if list(gene_names) != list(expected_names):
            raise RuntimeError(
                f"REFINED hill climbing returned variables that do not match the {d} fitted "
                "variables (names, order or number differ)."
            )
        coords = np.asarray(coords)
        grid = np.asarray(map_in_int)
        height, width = shape
        if coords.shape != (d, 2) or grid.shape != (height, width) or coords.dtype.kind not in "iu":
            raise RuntimeError(
                f"REFINED hill climbing returned a mapping of the wrong size for {d} variables."
            )
        if np.any(coords < 0) or np.any(coords >= (height, width)) or not np.array_equal(
            grid[coords[:, 0], coords[:, 1]], np.arange(d)
        ):
            raise RuntimeError("REFINED hill climbing returned an inconsistent mapping.")

    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        X = x.values
        Y = y.values if y is not None else None

        nn = np.asarray(self.map_in_int_MDS).shape  # Image dimensions (rows, columns)
        self.__saveImages(self.gene_names_MDS, self.coords_MDS, self.map_in_int_MDS, X, Y, nn)
        self._features_mapping_to_csv()

    def _normalize_loaded_hyperparameters(self, variables: dict) -> dict:
        out = dict(variables)
        # States saved before image_size are square and must stay so, also on refit.
        out.setdefault("_image_size_request", "squared")
        out["_image_shape"] = check_loaded_shape(out.get("_image_shape"), "REFINED")
        return out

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
        if arr.ndim != 2:
            raise RuntimeError(f"REFINED map_in_int_MDS must be a 2D array (got shape {arr.shape}).")
        height = strict_int(arr.shape[0], "map_in_int_MDS.shape[0]", minimum=1)
        width = strict_int(arr.shape[1], "map_in_int_MDS.shape[1]", minimum=1)
        return (height, width)

    def _validate_coord_mapping_state(self) -> None:
        from TINTOlib.utils.coordinates import coerce_exact_int_vector

        height, width = self._get_logical_grid_shape()
        d = len(self._features_mapping)
        fitted_shape = getattr(self, "_image_shape", None)
        if fitted_shape is None:
            side = math.ceil(math.sqrt(d))
            if (height, width) != (side, side):
                raise RuntimeError(
                    f"REFINED map_in_int_MDS shape ({height}, {width}) does not match "
                    f"ceil(sqrt({d}))={side}."
                )
        elif (height, width) != tuple(fitted_shape) or d > height * width:
            raise RuntimeError(
                f"REFINED map_in_int_MDS shape ({height}, {width}) does not match the fitted "
                f"canvas {tuple(fitted_shape)} for {d} features."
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
        if np.any(exp_r < 0) or np.any(exp_r >= height) or np.any(exp_c < 0) or np.any(exp_c >= width):
            raise RuntimeError(f"REFINED coords_MDS contains out-of-bounds coordinates for ({height}, {width}).")
        if len(set(zip(exp_r.tolist(), exp_c.tolist()))) != d:
            raise RuntimeError("REFINED coords_MDS contains duplicate pixel coordinates.")
        map_r = coerce_exact_int_vector(self._features_mapping["row"].to_numpy(copy=True), "REFINED.map_row")
        map_c = coerce_exact_int_vector(self._features_mapping["column"].to_numpy(copy=True), "REFINED.map_column")
        if not (np.array_equal(exp_r, map_r) and np.array_equal(exp_c, map_c)):
            raise RuntimeError("REFINED _features_mapping does not match coords_MDS.")

    def _get_collision_rule(self) -> str:
        return "none"
