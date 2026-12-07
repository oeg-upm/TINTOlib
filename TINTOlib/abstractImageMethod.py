# Standard library imports
import os
from pathlib import Path
import pickle
from abc import ABC, abstractmethod
import warnings
from contextlib import nullcontext

# Third-party library imports
import pandas as pd
from tqdm import tqdm
# Typing imports
from typing import Optional, Union
import TINTOlib.utils.constants as constants


# Default configuration values
default_problem = constants.classification  # Define the type of task [classification, unsupervised, regression]
default_verbose = False         # Verbose: if True, shows the compilation text
default_hyperparameters_filename = 'objs.pkl'
default_format=constants.png_format

class AbstractImageMethod(ABC):
    """
    Abstract class that other classes must inherit from and implement abstract methods.
    Provides utility methods for saving/loading hyperparameters and data transformations.
    """
    def __init__(
        self,
        problem: Optional[str],
        verbose: Optional[bool],
        transformer=None,
        format=default_format
    ):
        # Validate `problem`
        if problem is None:
            problem = default_problem
        elif (not isinstance(problem, str)):
            raise TypeError(f"problem must be of type str (got {type(problem)})")
        elif(problem not in constants.allowed_values_for_problem):
            raise ValueError(f"Allowed values for problem are {constants.allowed_values_for_problem}. Instead got {problem}")

        if(problem == constants.supervised):
            warnings.warn("Problem type supervised will be deprecated. Instead use classification.",FutureWarning)
        # Validate `verbose`
        if verbose is None:
            verbose = default_verbose
        if not isinstance(verbose, bool):
            raise TypeError(f"verbose must be of type bool (got {type(verbose)})")

        self._validate_format(format)

        self.transformer=transformer
        self.problem = problem
        self.verbose = verbose
        self._fitted = False # Tracks if fit has been called
        self.format=format

    def _supports_npy_export(self) -> bool:
        """Whether this encoder supports native ``format='npy'`` export."""
        return False

    def _supports_dual_export(self) -> bool:
        """Whether this encoder supports native ``format='both'`` export."""
        return False

    def _strict_npy_destination_guard(self) -> bool:
        """Whether standalone ``format='npy'`` enforces ancestor/confinement guards."""
        return False

    def _validate_format(self, fmt):
        if not isinstance(fmt, str):
            raise TypeError(f"format must be of type str (got {type(fmt)})")
        if fmt == constants.both_format:
            if not self._supports_dual_export():
                raise ValueError(
                    f"format='both' is not supported by {type(self).__name__}. "
                    "Native dual export is supported by all twelve built-in TINTOlib encoders "
                    "(TINTO, IGTD, REFINED, DeepInsight, Fotomics, BIE, Clusters, "
                    "BarGraph, DistanceMatrix, Combination, FeatureWrap, and SuperTML)."
                )
        elif fmt == constants.npy_format:
            if not self._supports_npy_export():
                raise ValueError(
                    f"format='npy' is not supported natively by {type(self).__name__}. "
                    "Native NPY export is supported by all twelve built-in TINTOlib encoders; "
                    "convert PNG outputs explicitly with TINTOlib.utils.image_io.png_to_npy."
                )
        elif fmt not in constants.format_values_allowed:
            raise ValueError(
                f"Allowed values for format are {constants.dual_format_values_allowed} "
                f"(subject to method capabilities); got {fmt!r}"
            )

    def _prepare_export_destination(self, folder):
        self._validate_format(self.format)
        if self.format == constants.both_format:
            from TINTOlib.utils.image_io import _validate_non_symlink_ancestors

            folder = os.fspath(folder)
            if not isinstance(folder, str) or not folder:
                raise TypeError("folder must be a non-empty text path")
            abs_lex = _validate_non_symlink_ancestors(
                Path(folder), target_kind="dir", allow_system_root_links=True
            )
            if os.path.lexists(folder):
                if os.path.islink(folder) or not os.path.isdir(folder):
                    raise ValueError("Dual export requires a regular output directory")
                if os.listdir(folder):
                    raise FileExistsError(
                        f"Dual export (format='both') requires a new or empty output directory: {folder}"
                    )
                self.__dual_folder_existed = True
            else:
                self.__dual_folder_existed = False
            self.__dual_folder_raw = abs_lex
            self.__dual_root = abs_lex.resolve(strict=False)
            return folder

        if self.format == constants.npy_format and self._strict_npy_destination_guard():
            from TINTOlib.utils.image_io import _validate_non_symlink_ancestors

            folder = os.fspath(folder)
            if not isinstance(folder, str) or not folder:
                raise TypeError("folder must be a non-empty text path")
            abs_lex = _validate_non_symlink_ancestors(
                Path(folder), target_kind="dir", allow_system_root_links=True
            )
            self.__npy_folder_raw = abs_lex
            self.__npy_root = abs_lex.resolve(strict=False)
            return folder

        return folder

    def _validate_dual_relpath(self, relpath, *, require_regular_file=False):
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_dest_relpath,
            _validate_non_symlink_ancestors,
        )

        raw = getattr(self, "_AbstractImageMethod__dual_folder_raw", None)
        root = getattr(self, "_AbstractImageMethod__dual_root", None)
        if raw is None or root is None:
            raw = _validate_non_symlink_ancestors(
                Path(self.folder), target_kind="dir", allow_system_root_links=True
            )
            root = raw.resolve(strict=False)
            self.__dual_folder_raw = raw
            self.__dual_root = root
        else:
            _validate_non_symlink_ancestors(
                raw, target_kind="dir", allow_system_root_links=True
            )
            if raw.resolve(strict=False) != root:
                raise _DestinationSecurityError(
                    f"Dual export destination root changed unexpectedly: {raw}"
                )
        dst_path = _validate_dest_relpath(
            root,
            Path(relpath),
            metadata=False,
            require_regular_file=require_regular_file,
        )
        return str(dst_path)

    def _validate_npy_relpath(self, relpath, *, require_regular_file=False):
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_dest_relpath,
            _validate_non_symlink_ancestors,
        )

        raw = getattr(self, "_AbstractImageMethod__npy_folder_raw", None)
        root = getattr(self, "_AbstractImageMethod__npy_root", None)
        if raw is None or root is None:
            raw = _validate_non_symlink_ancestors(
                Path(self.folder), target_kind="dir", allow_system_root_links=True
            )
            root = raw.resolve(strict=False)
            self.__npy_folder_raw = raw
            self.__npy_root = root
        else:
            _validate_non_symlink_ancestors(
                raw, target_kind="dir", allow_system_root_links=True
            )
            if raw.resolve(strict=False) != root:
                raise _DestinationSecurityError(
                    f"NPY export destination root changed unexpectedly: {raw}"
                )
        dst_path = _validate_dest_relpath(
            root,
            Path(relpath),
            metadata=False,
            require_regular_file=require_regular_file,
        )
        return str(dst_path)

    def _register_dual_artifact(self, path):
        if hasattr(self, "_AbstractImageMethod__dual_created_files"):
            self.__dual_created_files.append(path)

    def __rollback_dual_export(self, primary_exc=None):
        created = getattr(self, "_AbstractImageMethod__dual_created_files", [])
        dual_root = getattr(self, "_AbstractImageMethod__dual_root", None)
        rollback_failures = []
        for path in reversed(created):
            p_obj = Path(path)
            try:
                if not os.path.lexists(p_obj):
                    continue
                if p_obj.is_symlink() or not p_obj.is_file():
                    rollback_failures.append(
                        f"{path}: refused to unlink symlink or non-regular file"
                    )
                    continue
                if dual_root is not None:
                    resolved_parent = p_obj.parent.resolve(strict=False)
                    if resolved_parent != dual_root and not resolved_parent.is_relative_to(dual_root):
                        rollback_failures.append(
                            f"{path}: outside canonical dual export root"
                        )
                        continue
                os.unlink(p_obj)
            except FileNotFoundError:
                pass
            except OSError as exc:
                rollback_failures.append(f"{path}: {type(exc).__name__}: {exc}")

        folder = getattr(self, "folder", None)
        if folder and os.path.lexists(folder) and not os.path.islink(folder) and os.path.isdir(folder):
            folder_resolved = Path(folder).resolve(strict=False)
            if dual_root is None or folder_resolved == dual_root:
                for root_sub in ("png", "npy"):
                    sub_path = os.path.join(folder, root_sub)
                    if (
                        os.path.lexists(sub_path)
                        and not os.path.islink(sub_path)
                        and os.path.isdir(sub_path)
                    ):
                        for cur_root, _dirs, _files in os.walk(
                            sub_path, topdown=False, followlinks=False
                        ):
                            if os.path.islink(cur_root):
                                continue
                            try:
                                if not os.listdir(cur_root):
                                    os.rmdir(cur_root)
                            except FileNotFoundError:
                                pass
                            except OSError as exc:
                                rollback_failures.append(
                                    f"{cur_root}: {type(exc).__name__}: {exc}"
                                )
                existed = getattr(self, "_AbstractImageMethod__dual_folder_existed", True)
                if not existed:
                    try:
                        if not os.path.islink(folder) and not os.listdir(folder):
                            os.rmdir(folder)
                    except FileNotFoundError:
                        pass
                    except OSError as exc:
                        rollback_failures.append(f"{folder}: {type(exc).__name__}: {exc}")

        if rollback_failures:
            detail = "; ".join(rollback_failures)
            if primary_exc is not None:
                raise RuntimeError(
                    f"Dual export failed ({type(primary_exc).__name__}: {primary_exc}) "
                    f"and rollback failed for: {detail}"
                ) from primary_exc
            raise RuntimeError(f"Dual export rollback failed for: {detail}")

    def saveHyperparameters(self, filename=default_hyperparameters_filename):
        """
        This function allows SAVING the transformation options to images in a Pickle object.
        This point is basically to be able to reproduce the experiments or reuse the transformation
        on unlabelled data.
        """
        to_save = dict(self.__dict__)

        runtime_keys = [
            "bar",
            "_AbstractImageMethod__imgs_routes",
            "_AbstractImageMethod__dual_export_routes",
            "_AbstractImageMethod__dual_created_files",
            "_AbstractImageMethod__dual_folder_existed",
            "_AbstractImageMethod__dual_folder_raw",
            "_AbstractImageMethod__dual_root",
            "_AbstractImageMethod__npy_folder_raw",
            "_AbstractImageMethod__npy_root",
            "bar_transform_step",
            "_AbstractImageMethod__progress",
            "folder",
        ]

        for k in runtime_keys:
            to_save.pop(k, None)

        with open(filename, "wb") as f:
            pickle.dump(to_save, f)

        if self.verbose:
            print(f"Hyperparameters successfully saved in {filename}.")


    def loadHyperparameters(self, filename=default_hyperparameters_filename):
        """
        This function allows LOADING the transformation options to images from a Pickle object.
        This point is basically to be able to reproduce the experiments or reuse the transformation
        on unlabelled data. Only load pickle files from trusted sources.
        """
        with open(filename, 'rb') as f:
            variables = pickle.load(f)

        if not isinstance(variables, dict):
            raise TypeError(
                f"Invalid hyperparameters file for {type(self).__name__}: expected a dictionary."
            )

        if "format" in variables:
            loaded_format = variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = default_format

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")
        
    def fit(self, data):
        """
        Fits the model to the tabular data.

        Parameters:
        - data: Path to CSV file or a pandas DataFrame containing data and targets.
        """
        # A failed refit must never leave an earlier learned mapping usable.
        self._fitted = False
        with (tqdm(total=100) if self.verbose == True else nullcontext()) as self.bar:
            self.__progress=0
            dataset = self._load_data(data)
            x, y = self._split_features_targets(dataset)
            # Transform features if required
            if self.transformer!=None:
                x = pd.DataFrame(self.transformer.fit_transform(x), columns=x.columns)

            self.__update_progress_bar(progress=20, text='Fitting process')
            # Call the training function
            self._fitAlg(x, y)
            self._fitted = True  # Mark as fitted
            self.__update_progress_bar(progress=80, text='Fit process completed')
            if self.verbose:
                self._write_message("Fit process completed.")

    def transform(self, data, folder):
        """
        Generate and saves the synthetic images in the specified folder.
        
        Parameters:
        - data: Path to CSV file or a pandas DataFrame containing data and targets.
        - folder: Path to folder where the images will be saved.
        """
        if not self._fitted:
            raise RuntimeError(constants.untrained_model_message)
        folder = self._prepare_export_destination(folder)
        with (tqdm(total=100) if self.verbose==True else nullcontext()) as self.bar :
            self.__imgs_routes=[]
            self.__dual_export_routes=[]
            self.__dual_created_files=[]
            self.__progress=0

            dataset = self._load_data(data)
            x, y = self._split_features_targets(dataset)
            x_original = x
            self.bar_transform_step = (90 / x.shape[0])

            # Transform features if required
            if self.transformer != None:
                x = pd.DataFrame(self.transformer.transform(x), columns=x.columns)

            self.__update_progress_bar(progress=10, text=constants.generating_images_message)
            self.folder = folder
            try:
                self._transformAlg(x, y)
                self.__create_csv(x_original)
            except BaseException as primary_exc:
                if self.format == constants.both_format:
                    self.__rollback_dual_export(primary_exc)
                raise
            self.__update_progress_bar(progress=(100-self.__progress), text=constants.images_generated_message)
            self._write_message("Transform process completed.")

    def fit_transform(self, data, folder):
        """
        Fits the model to the tabular data and then generate and saves the synthetic images in the specified folder.
        
        Parameters:
        - data: Path to CSV file or a pandas DataFrame containing data and targets.
        - folder: Path to folder where the images will be saved.
        """


        # Invalidate previous fitted state before any new fit-transform attempt.
        self._fitted = False
        folder = self._prepare_export_destination(folder)
        with (tqdm(total=100,dynamic_ncols=True) if self.verbose==True else nullcontext()) as bar:
            self.__imgs_routes=[]
            self.__dual_export_routes=[]
            self.__dual_created_files=[]
            self.bar=bar
            self.__progress = 0

            dataset = self._load_data(data)
            x, y = self._split_features_targets(dataset)
            x_original = x
            self.bar_transform_step=(70/x.shape[0])

            # Transform features if required
            if self.transformer!=None:
                x = pd.DataFrame(self.transformer.fit_transform(x), columns=x.columns)

            self.__update_progress_bar(progress=10, text=constants.generating_images_message)
            self.folder = folder
            self._fitAlg(x, y)
            self.__update_progress_bar(progress=20, text=constants.generating_images_message)
            try:
                self._transformAlg(x, y)
                self.__create_csv(x_original)
            except BaseException as primary_exc:
                if self.format == constants.both_format:
                    self.__rollback_dual_export(primary_exc)
                raise
            self._fitted = True  # Mark as fitted after both operations
            self.__update_progress_bar(progress=(100-self.__progress), text=constants.images_generated_message)
            self._write_message("Fit-Transform process completed.")

    def _load_data(self, data: Union[str, pd.DataFrame]) -> pd.DataFrame:
        """
        Loads data from a file or returns the DataFrame directly.
        """
        self.__update_progress_bar(progress=0,text='Preparing Data')
        if isinstance(data, str):
            dataset = pd.read_csv(data)
        elif isinstance(data, pd.DataFrame):
            dataset = data
        else:
            raise TypeError(constants.invalid_input_data_message)

        if(dataset.select_dtypes(exclude=["number"]).shape[1]!=0):
            raise TypeError("There are non-numeric features in data")
        if(dataset.isna().any().any()):
            raise TypeError("There are missing values in data")

        if self.verbose:
            self._write_message("Data successfully loaded.")

        return dataset

    def _split_features_targets(self, dataset: pd.DataFrame):
        """
        Splits dataset into features and targets based on the problem type.
        """
        if self.problem in [constants.classification,constants.supervised, constants.regression]:
            x = dataset.drop(columns=dataset.columns[-1])
            y = dataset[dataset.columns[-1]]
        else:
            x = dataset
            y = None
        return x, y

    def __get_image_routes(self, y, num_image):
        """
        Build image routes depending on problem type.
        Args:
            y: Class variable
            num_image: number of image that we'll build its routes

        Returns:
            (absolute route,relative route)
        """
        image_file = str(num_image).zfill(6)+"."+self.format
        if (self.problem in [constants.classification,constants.supervised]):
            subfolder = str(int(y)).zfill(2)
        else:
            subfolder = constants.images_subfolder_name

        folder_route = os.path.join(self.folder, subfolder)
        abs_route = os.path.join(self.folder, subfolder, image_file)
        rlt_route = os.path.join(subfolder, image_file)

        if self.format == constants.npy_format and self._strict_npy_destination_guard():
            abs_route = self._validate_npy_relpath(rlt_route, require_regular_file=True)
            os.makedirs(os.path.dirname(abs_route), exist_ok=True)
            return abs_route, rlt_route

        if not os.path.isdir(folder_route):
            try:
                os.makedirs(folder_route)
            except:
                self._write_message("Error: Could not create subfolder")

        return abs_route, rlt_route

    def __get_dual_image_routes(self, y, num_image):
        """Build separated ``png/`` and ``npy/`` routes for ``format='both'``."""
        stem = str(num_image).zfill(6)
        if self.problem in [constants.classification, constants.supervised]:
            subfolder = str(int(y)).zfill(2)
        else:
            subfolder = constants.images_subfolder_name

        png_file = stem + "." + constants.png_format
        npy_file = stem + "." + constants.npy_format
        png_rlt = os.path.join(constants.png_format, subfolder, png_file)
        npy_rlt = os.path.join(constants.npy_format, subfolder, npy_file)
        png_abs = self._validate_dual_relpath(png_rlt, require_regular_file=True)
        npy_abs = self._validate_dual_relpath(npy_rlt, require_regular_file=True)
        os.makedirs(os.path.dirname(png_abs), exist_ok=True)
        os.makedirs(os.path.dirname(npy_abs), exist_ok=True)
        return png_abs, npy_abs, png_rlt, npy_rlt

    def _save_image(self, img_matrix, y,num_image):
        """
        Save image data in file
        Args:
            img_matrix: image matrix
            y: target value
            num_image: image number

        """
        if self.format == constants.both_format:
            png_abs, npy_abs, png_rlt, npy_rlt = self.__get_dual_image_routes(y, num_image)
            self._img_to_files(img_matrix, png_abs, npy_abs)
            self._register_dual_artifact(png_abs)
            self._register_dual_artifact(npy_abs)
            self.__imgs_routes.append({constants.images_subfolder_name: png_rlt, constants.target_column_name: y})
            self.__dual_export_routes.append({
                "sample_index": int(num_image),
                constants.png_format: png_rlt,
                constants.npy_format: npy_rlt,
            })
            self.__update_progress_bar(progress=self.bar_transform_step)
        else:
            abs_route,rtv_route=self.__get_image_routes(y,num_image)
            self._img_to_file(img_matrix,abs_route)
            self.__imgs_routes.append({constants.images_subfolder_name:rtv_route,constants.target_column_name:y})
            self.__update_progress_bar(progress=self.bar_transform_step)

    def __create_csv(self,X):
        """
        Create csv file to save the images routes
        """
        X=X.reset_index(drop=True)
        df_routes=pd.DataFrame(data=self.__imgs_routes).reset_index(drop=True)
        filepath = os.path.join(self.folder, self.problem + ".csv")
        df = pd.concat([df_routes,X], axis=1)
        if self.format == constants.both_format:
            from TINTOlib.utils.image_io import _atomic_group

            if len(df_routes) != len(X) or len(self.__dual_export_routes) != len(X):
                raise RuntimeError("Dual export route count differs from sample count")
            exports = pd.DataFrame(
                self.__dual_export_routes,
                columns=["sample_index", constants.png_format, constants.npy_format],
            )
            if exports[constants.png_format].duplicated().any() or exports[constants.npy_format].duplicated().any():
                raise RuntimeError("Duplicate sample routes detected during dual export")
            if exports[constants.png_format].tolist() != df_routes[constants.images_subfolder_name].tolist():
                raise RuntimeError("Dual export manifest PNG routes disagree with problem CSV")
            for png_rel, npy_rel in zip(exports[constants.png_format], exports[constants.npy_format]):
                png_parts = os.path.normpath(png_rel).split(os.sep)
                npy_parts = os.path.normpath(npy_rel).split(os.sep)
                if (
                    len(png_parts) < 2
                    or len(npy_parts) < 2
                    or png_parts[0] != constants.png_format
                    or npy_parts[0] != constants.npy_format
                    or png_parts[1:-1] != npy_parts[1:-1]
                    or os.path.splitext(png_parts[-1])[0] != os.path.splitext(npy_parts[-1])[0]
                ):
                    raise RuntimeError(
                        f"Mismatched dual export routes: {png_rel!r} vs {npy_rel!r}"
                    )
            filepath = self._validate_dual_relpath(
                self.problem + ".csv", require_regular_file=True
            )
            manifest_path = self._validate_dual_relpath(
                constants.dual_exports_manifest_filename, require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _atomic_group(
                [
                    (filepath, lambda p: df.to_csv(p, index=False)),
                    (manifest_path, lambda p: exports.to_csv(p, index=False)),
                ],
                overwrite=False,
            )
            self._register_dual_artifact(filepath)
            self._register_dual_artifact(manifest_path)
        elif self.format == constants.npy_format and self._strict_npy_destination_guard():
            from TINTOlib.utils.image_io import _atomic_group

            filepath = self._validate_npy_relpath(
                self.problem + ".csv", require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _atomic_group(
                [(filepath, lambda p: df.to_csv(p, index=False))],
                overwrite=True,
            )
        else:
            df.to_csv(filepath, index=False)


    def __update_progress_bar(self,progress=None,text=None):
        """
        Update progress bar and/or message
        Args:
            progress: quantity to add to the progress bar
            text: message to display
        """
        if(self.verbose):
            if(progress != None):
                self.__progress = self.__progress + progress
                self.bar.update(progress)

            if(text != None):
                self.bar.set_description(text,refresh=True)

    def _write_message(self,message):
        """
        Print message to stdout
        Args:
            message: message value
        """
        if(self.verbose):
            self.bar.write(message)

    @abstractmethod
    def _fitAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """
        Abstract method for fitting the algorithm. Must be implemented by subclasses.
        This method is not to be called from the outside.
        """
        raise NotImplementedError("Subclasses must implement _fit_alg.")

    @abstractmethod
    def _transformAlg(self, x: pd.DataFrame, y: Union[pd.DataFrame, None]):
        """
        Abstract method for transforming the data. Must be implemented by subclasses.
        This method is not to be called from the outside.
        """
        raise NotImplementedError("Subclasses must implement _transform_alg.")

    @abstractmethod
    def _img_to_file(self, image_matrix, file):
        raise NotImplementedError("Subclasses must implement _img_to_file method.")

    def _img_to_files(self, image_matrix, png_file, npy_file):
        raise NotImplementedError(
            f"{type(self).__name__} does not implement dual-format export (_img_to_files)."
        )
