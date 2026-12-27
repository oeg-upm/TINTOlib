# Standard library imports
import contextvars
import copy
import os
from pathlib import Path
import pickle
import stat
from abc import ABC, abstractmethod
import warnings
from contextlib import contextmanager, nullcontext

# Third-party library imports
import numpy as np
import pandas as pd
from tqdm import tqdm
# Typing imports
from typing import Any, Dict, Optional, Union
import TINTOlib.utils.constants as constants


class _FittedStatePreMutationError(ValueError):
    """Private ValueError raised exclusively by pre-mutation S metadata and _fitted checks."""


# Default configuration values
default_problem = constants.classification  # Define the type of task [classification, unsupervised, regression]
default_verbose = False         # Verbose: if True, shows the compilation text
default_hyperparameters_filename = 'objs.pkl'
default_format=constants.png_format
default_target = -1  # Column to predict: the last one

# Whether the fits being made must not print their summary (see _silent_fits).
_SUMMARY_SILENCED = contextvars.ContextVar("tintolib_summary_silenced", default=False)


@contextmanager
def _silent_fits():
    """Fits made inside print no summary: for the encoders that TINTOlib fits on its own.

    A context and not ``report=False``: an encoder can override ``fit(self, data)``.
    """
    token = _SUMMARY_SILENCED.set(True)
    try:
        yield
    finally:
        _SUMMARY_SILENCED.reset(token)


def _listed(names) -> str:
    """Up to ten names for an error message."""
    text = ", ".join(repr(name) for name in names[:10])
    return text + (f" and {len(names) - 10} more" if len(names) > 10 else "")


class AbstractImageMethod(ABC):
    """
    Abstract class that other classes must inherit from and implement abstract methods.
    Provides utility methods for saving/loading hyperparameters and data transformations.

    ``target`` (keyword-only, default ``-1``) is the column to predict: its position
    (Python indexing) or its exact name. It is not used with ``problem='unsupervised'``.
    """
    def __init__(
        self,
        problem: Optional[str],
        verbose: Optional[bool],
        transformer=None,
        format=default_format,
        *,
        target: Union[int, str] = default_target,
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
        target = self._validate_target(target)

        self.transformer=transformer
        self.problem = problem
        self.verbose = verbose
        self._fitted = False # Tracks if fit has been called
        self._fit_transformer_type = None
        self._fit_feature_labels = None  # TRAIN feature names, in order
        self._fit_target = None  # ``target`` used by fit; None when it does not apply
        self._fit_target_label = None  # name of that column, only for error messages
        self.format=format
        self.target = target

    @staticmethod
    def _validate_target(value: Any) -> Union[int, str]:
        """Return ``target`` as a Python ``int`` (a position) or ``str`` (an exact name)."""
        if isinstance(value, str):
            return str.__str__(value)
        if isinstance(value, (int, np.integer)) and not isinstance(
            value, (bool, np.bool_, np.timedelta64)
        ):
            return int(value)
        raise TypeError(
            "target must be an integer position or a column name of type str "
            f"(got {type(value).__name__})."
        )

    def _uses_target(self) -> bool:
        """Whether the problem type has a target column."""
        return self.problem in (constants.classification, constants.supervised, constants.regression)

    def _check_target_unchanged(self) -> None:
        """Reject a ``target`` changed after ``fit``; unknown fitted values are not checked."""
        fitted = getattr(self, "_fit_target", None)
        if fitted is None or not self._uses_target():
            return
        current = self._validate_target(getattr(self, "target", default_target))
        if current != fitted:
            label = getattr(self, "_fit_target_label", None)
            column = "" if label is None else f" (column {label!r})"
            raise RuntimeError(
                f"{type(self).__name__} was fitted with target={fitted!r}{column}, but target is now "
                f"{current!r}. Fit again before transforming."
            )

    def _resolve_target_label(self, columns: pd.Index):
        """Name of the target column, or ``ValueError`` if ``target`` does not select exactly one."""
        target = self._validate_target(getattr(self, "target", default_target))
        count = len(columns)
        if isinstance(target, int):
            if not -count <= target < count:
                raise ValueError(f"target={target} is out of range: the data has {count} columns.")
            label = columns[target]
            # get_loc gives an integer only for a unique name; ``drop`` removes every match.
            repeated = not isinstance(columns.get_loc(label), (int, np.integer))
        else:
            matches = sum(1 for name in columns if isinstance(name, str) and name == target)
            if matches == 0:
                raise ValueError(f"target={target!r} is not a column of the data.")
            label = target
            repeated = matches > 1
        if repeated:
            raise ValueError(
                f"The name of the target column, {label!r}, is repeated in the data; "
                "give the target column a unique name."
            )
        if count < 2:
            raise ValueError(
                f"The data must have at least one feature column besides the target {label!r}."
            )
        return label

    @staticmethod
    def _format_transformer_type(transformer: Any) -> Optional[str]:
        if transformer is None:
            return None
        tr_cls = type(transformer)
        return f"{tr_cls.__module__}.{tr_cls.__qualname__}"

    @staticmethod
    def _validate_fit_transformer_type_value(value: Any, *, owner: str, error_cls) -> Optional[str]:
        if value is None:
            return None
        if type(value) is not str or not value.strip():
            raise error_cls(
                f"Invalid {owner}: '_fit_transformer_type' must be a non-empty str or None "
                f"(got {type(value).__name__})."
            )
        return value

    def _reset_private_fit_state(self) -> None:
        self._fit_transformer_type = None
        self._fit_feature_labels = None
        self._fit_target = None
        self._fit_target_label = None

    def _legacy_fit_feature_labels(self):
        """Feature names, in fit order, that a state saved before 1.4.3 already holds; or None."""
        for key in ("_coord_feature_names", "_vf_feature_names"):
            names = getattr(self, key, None)
            if isinstance(names, (tuple, list)) and len(names) > 0:
                return tuple(names)
        return None

    def _train_feature_labels(self):
        """Names ``transform`` must receive; None when unknown or checked by the encoder itself."""
        labels = getattr(self, "_fit_feature_labels", None)
        return labels if labels is not None else self._legacy_fit_feature_labels()

    def _accepts_feature_order(self, expected, received) -> bool:
        """Whether columns in another order are still mapped correctly (by name)."""
        return False

    def _check_transform_features(self, x: pd.DataFrame) -> None:
        """Reject columns that differ from those of ``fit`` in number, name or order."""
        expected = self._train_feature_labels()
        if expected is None:
            return
        expected = list(expected)
        received = list(x.columns)
        if pd.Index(expected).equals(pd.Index(received)):
            return
        if self._accepts_feature_order(expected, received):
            return

        expected_set, received_set = set(expected), set(received)
        missing = [name for name in expected if name not in received_set]
        unexpected = [name for name in received if name not in expected_set]
        differences = []
        if missing:
            differences.append(f"missing {_listed(missing)}")
        if unexpected:
            differences.append(f"unexpected {_listed(unexpected)}")
        if not differences:
            if len(received) != len(expected):
                differences.append("columns are repeated a different number of times")
            else:
                position = next(
                    (i for i, (a, b) in enumerate(zip(expected, received)) if a != b), 0
                )
                differences.append(
                    "same names in a different order (first at position "
                    f"{position}: expected {expected[position]!r}, got {received[position]!r})"
                )
        target_label = getattr(self, "_fit_target_label", None)
        hint = ""
        if target_label is not None and target_label in unexpected:
            hint = f" {target_label!r} was the target column of fit: check target and the column order."
        raise ValueError(
            f"{type(self).__name__} transform: the feature columns differ from those of fit "
            f"({len(expected)} in fit, {len(received)} now): {'; '.join(differences)}. "
            f"Pass the TRAIN feature columns, with the same names and in the same order.{hint}"
        )

    def _resolve_post_fit_transformer_type(self, base_transformer_type: Optional[str]) -> Optional[str]:
        return base_transformer_type

    def _normalize_loaded_s_metadata(
        self,
        variables: dict,
        *,
        raw_variables: Optional[dict] = None,
        derive_transformer_from_scale: bool = False,
    ) -> dict:
        raw = variables if raw_variables is None else raw_variables
        out = dict(variables)
        if "_fitted" not in out:
            out["_fitted"] = False
        else:
            raw_fitted = out["_fitted"]
            if not isinstance(raw_fitted, (bool, np.bool_)):
                raise _FittedStatePreMutationError(
                    f"Invalid saved {type(self).__name__} state: '_fitted' must be a bool "
                    f"(got {type(raw_fitted).__name__})."
                )
            out["_fitted"] = bool(raw_fitted)

        if "_fit_transformer_type" in raw:
            out["_fit_transformer_type"] = self._validate_fit_transformer_type_value(
                raw["_fit_transformer_type"],
                owner=f"saved {type(self).__name__} state",
                error_cls=_FittedStatePreMutationError,
            )
        elif derive_transformer_from_scale:
            if out["_fitted"] and "scale" in raw and raw["scale"] is not None:
                scale_type = self._format_transformer_type(raw["scale"])
                if "transformer" in raw and raw["transformer"] is not None:
                    tr_type = self._format_transformer_type(raw["transformer"])
                    out["_fit_transformer_type"] = f"{tr_type} -> {scale_type}"
                else:
                    out["_fit_transformer_type"] = scale_type
            else:
                out["_fit_transformer_type"] = None
        elif "transformer" in raw:
            out["_fit_transformer_type"] = self._format_transformer_type(raw["transformer"])
        else:
            out["_fit_transformer_type"] = None

        # Always set, so a fitted receiver never keeps its own names for a loaded state.
        labels = raw.get("_fit_feature_labels")
        out["_fit_feature_labels"] = tuple(labels) if isinstance(labels, (tuple, list)) else None

        out.update(self._normalize_loaded_target(raw, fitted=out["_fitted"]))
        return out

    def _normalize_loaded_target(self, raw: dict, *, fitted: bool) -> dict:
        """``target`` fields of a loaded state, never those of the receiver."""
        def checked(key):
            try:
                return self._validate_target(raw[key])
            except TypeError as exc:
                raise _FittedStatePreMutationError(
                    f"Invalid saved {type(self).__name__} state: {key!r}: {exc}"
                ) from exc

        target = checked("target") if "target" in raw else default_target
        fit_target = checked("_fit_target") if raw.get("_fit_target") is not None else None
        if not fitted:
            fit_target = None
        elif "target" not in raw and "_fit_target" not in raw:
            # Saved before target existed: the target was the last column, of unknown name.
            problem = raw["problem"] if "problem" in raw else getattr(self, "problem", None)
            if problem in (constants.classification, constants.supervised, constants.regression):
                fit_target = default_target
        label = raw.get("_fit_target_label") if fit_target is not None else None
        return {"target": target, "_fit_target": fit_target, "_fit_target_label": label}

    def _require_public_fitted(self) -> None:
        raw_fitted = getattr(self, "_fitted", False)
        if not (isinstance(raw_fitted, (bool, np.bool_)) and bool(raw_fitted)):
            raise RuntimeError(constants.untrained_model_message)

    def _resolve_fitted_transformer_type(self) -> Optional[str]:
        if "_fit_transformer_type" in self.__dict__:
            return self._validate_fit_transformer_type_value(
                self.__dict__["_fit_transformer_type"],
                owner=f"{type(self).__name__}._fit_transformer_type",
                error_cls=RuntimeError,
            )
        if "transformer" in self.__dict__:
            return self._format_transformer_type(self.__dict__["transformer"])
        return None

    @property
    def intensity_bounds_(self):
        """Read-only TRAIN-learned intensity bounds, or None when not applicable."""
        self._require_public_fitted()
        return None

    def _supports_npy_export(self) -> bool:
        """Whether this encoder supports native ``format='npy'`` export."""
        return False

    def _supports_dual_export(self) -> bool:
        """Whether this encoder supports native ``format='both'`` export."""
        return False

    def _strict_npy_destination_guard(self) -> bool:
        """Whether standalone ``format='npy'`` enforces ancestor/confinement guards."""
        return False

    def _npy_legacy_destination_compat(self) -> bool:
        """Whether guarded ``format='npy'`` keeps ``..`` folders and default file modes.

        True for the encoders that wrote standalone NPY without the guard before.
        """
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

    def _active_capture(self):
        """The in-memory batch of the running ``transform_to_arrays``, or None when writing files.

        Only the private copy made by that method has the attribute.
        """
        return self.__dict__.get("_AbstractImageMethod__capture")

    def _prepare_export_destination(self, folder):
        self._validate_format(self.format)
        if self._active_capture() is not None:
            return folder  # nothing is written: only the checks of the configuration apply
        if self.format == constants.both_format:
            from TINTOlib.utils.image_io import _validate_non_symlink_ancestors

            folder = os.fspath(folder)
            if not isinstance(folder, str) or not folder:
                raise TypeError("folder must be a non-empty text path")
            abs_lex = _validate_non_symlink_ancestors(
                Path(folder), target_kind="dir", allow_system_root_links=True
            )
            self.__dual_created_files = []
            self.__dual_created_identities = {}
            self.__dual_created_dirs = []
            self.__dual_created_dir_identities = {}
            self.__dual_created_parents = []
            self.__dual_root_created_by_op = False
            self.__dual_root_identity = None
            self.__dual_folder_raw = abs_lex
            self.__dual_root = abs_lex.resolve(strict=False)
            if os.path.lexists(folder):
                if os.path.islink(folder) or not os.path.isdir(folder):
                    raise ValueError("Dual export requires a regular output directory")
                if os.listdir(folder):
                    raise FileExistsError(
                        f"Dual export (format='both') requires a new or empty output directory: {folder}"
                    )
                root_st = os.lstat(self.__dual_root)
                if not stat.S_ISDIR(root_st.st_mode):
                    raise ValueError("Dual export requires a regular output directory")
                self.__dual_folder_existed = True
                self.__dual_root_identity = (root_st.st_dev, root_st.st_ino)
            else:
                self.__dual_folder_existed = False
            return folder

        if self.format == constants.npy_format and self._strict_npy_destination_guard():
            from TINTOlib.utils.image_io import _validate_non_symlink_ancestors

            folder = os.fspath(folder)
            if folder == "" and self._npy_legacy_destination_compat():
                folder = os.curdir
            if not isinstance(folder, str) or not folder:
                raise TypeError("folder must be a non-empty text path")
            if self._npy_legacy_destination_compat():
                from TINTOlib.utils.image_io import _collapse_parent_references

                folder = _collapse_parent_references(folder)
            abs_lex = _validate_non_symlink_ancestors(
                Path(folder), target_kind="dir", allow_system_root_links=True
            )
            self.__npy_folder_raw = abs_lex
            self.__npy_root = abs_lex.resolve(strict=False)
            return folder

        return folder

    def _authenticate_dual_root(
        self,
        *,
        allow_missing: bool = True,
        require_identity_if_exists: bool = True,
    ):
        """Authenticate captured lexical and canonical dual export roots and positive root identity."""
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_non_symlink_ancestors,
        )

        raw = getattr(self, "_AbstractImageMethod__dual_folder_raw", None)
        root = getattr(self, "_AbstractImageMethod__dual_root", None)
        if raw is None or root is None:
            raise _DestinationSecurityError(
                "Dual export root state is missing; refusing unsafe path operation"
            )
        _validate_non_symlink_ancestors(
            raw, target_kind="dir", allow_system_root_links=True
        )
        if raw.resolve(strict=False) != root:
            raise _DestinationSecurityError(
                f"Dual export destination root changed unexpectedly: {raw}"
            )
        _validate_non_symlink_ancestors(
            root, target_kind="dir", allow_system_root_links=False
        )
        if os.path.lexists(root):
            root_st = os.lstat(root)
            if not stat.S_ISDIR(root_st.st_mode):
                raise _DestinationSecurityError(
                    f"Dual export destination root is not a regular directory: {root}"
                )
            if require_identity_if_exists:
                root_id = getattr(self, "_AbstractImageMethod__dual_root_identity", None)
                if root_id is None:
                    raise _DestinationSecurityError(
                        f"Dual export destination root exists without accredited identity: {root}"
                    )
                if (root_st.st_dev, root_st.st_ino) != root_id:
                    raise _DestinationSecurityError(
                        f"Dual export destination root identity changed unexpectedly: {root}"
                    )
        elif not allow_missing:
            raise _DestinationSecurityError(
                f"Dual export destination root is missing: {root}"
            )
        return raw, root

    def _ensure_dual_root_ready(self):
        """Ensure dual export root is either pre-existing accredited or atomically created by this op."""
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_non_symlink_ancestors,
        )

        _raw, root = self._authenticate_dual_root(
            allow_missing=True, require_identity_if_exists=False
        )
        existed = getattr(self, "_AbstractImageMethod__dual_folder_existed", False)
        created_by_op = getattr(
            self, "_AbstractImageMethod__dual_root_created_by_op", False
        )
        if existed or created_by_op:
            self._authenticate_dual_root(
                allow_missing=False, require_identity_if_exists=True
            )
            return root

        if os.path.lexists(root):
            raise _DestinationSecurityError(
                f"Dual export destination root appeared unexpectedly before creation: {root}"
            )

        self.__create_dual_parents(root.parent)
        try:
            os.mkdir(root)
        except FileExistsError as exc:
            raise _DestinationSecurityError(
                f"Dual export destination root appeared unexpectedly before creation: {root}"
            ) from exc
        root_st = os.lstat(root)
        if not stat.S_ISDIR(root_st.st_mode):
            raise _DestinationSecurityError(
                f"Created dual export destination root is not a regular directory: {root}"
            )
        self.__dual_root_created_by_op = True
        self.__dual_root_identity = (root_st.st_dev, root_st.st_ino)
        return root

    def __create_dual_parents(self, parent):
        """Create the missing ancestors of the export root one at a time, recording each one."""
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_non_symlink_ancestors,
        )

        if os.path.lexists(parent):
            return
        _validate_non_symlink_ancestors(
            parent, target_kind="dir", allow_system_root_links=False
        )
        missing = []
        current = parent
        while current != current.parent and not os.path.lexists(current):
            missing.append(current)
            current = current.parent
        for directory in reversed(missing):
            try:
                os.mkdir(directory)
            except FileExistsError as exc:
                if os.path.islink(directory) or not os.path.isdir(directory):
                    raise _DestinationSecurityError(
                        f"Export parent is not a regular directory: {directory}"
                    ) from exc
                continue  # made by someone else: not ours to remove
            st = os.lstat(directory)
            self.__dual_created_parents.append((str(directory), (st.st_dev, st.st_ino)))

    def __remove_dual_parents(self, rollback_failures):
        """Remove, deepest first, the parents this export created that are still empty."""
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_non_symlink_ancestors,
        )

        created = getattr(self, "_AbstractImageMethod__dual_created_parents", [])
        for dir_str, identity in reversed(created):
            try:
                directory = Path(dir_str)
                _validate_non_symlink_ancestors(
                    directory, target_kind="dir", allow_system_root_links=False
                )
                if not os.path.lexists(directory):
                    continue
                st = os.lstat(directory)
                if (
                    stat.S_ISDIR(st.st_mode)
                    and (st.st_dev, st.st_ino) == identity
                    and not os.listdir(directory)
                ):
                    os.rmdir(directory)
            except FileNotFoundError:
                pass
            except (_DestinationSecurityError, OSError) as exc:
                rollback_failures.append(f"{dir_str}: {type(exc).__name__}: {exc}")

    def _validate_dual_relpath(self, relpath, *, require_regular_file=False):
        from TINTOlib.utils.image_io import _validate_dest_relpath

        _raw, root = self._authenticate_dual_root(
            allow_missing=True, require_identity_if_exists=True
        )
        dst_path = _validate_dest_relpath(
            root,
            Path(relpath),
            metadata=False,
            require_regular_file=require_regular_file,
        )
        return str(dst_path)

    def _ensure_dual_dir(self, dir_path):
        """Safely create and positively accredit transaction-owned directories under dual root."""
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_dest_relpath,
            _validate_non_symlink_ancestors,
        )

        _raw, root = self._authenticate_dual_root(
            allow_missing=False, require_identity_if_exists=True
        )
        d_obj = Path(os.fspath(dir_path))
        if not d_obj.is_absolute() or ".." in d_obj.parts:
            raise _DestinationSecurityError(
                f"Unsafe dual export directory path: {dir_path}"
            )
        try:
            rel = d_obj.relative_to(root)
        except ValueError as exc:
            raise _DestinationSecurityError(
                f"Dual export directory escapes canonical root: {dir_path}"
            ) from exc

        if rel.parts:
            _validate_non_symlink_ancestors(
                d_obj, target_kind="dir", allow_system_root_links=False
            )
            _validate_dest_relpath(
                root, rel, metadata=False, require_regular_file=False
            )
            cur = root
            created_dirs = getattr(self, "_AbstractImageMethod__dual_created_dirs", None)
            created_dir_ids = getattr(
                self, "_AbstractImageMethod__dual_created_dir_identities", None
            )
            if created_dirs is None or created_dir_ids is None:
                raise _DestinationSecurityError(
                    "Dual export directory tracking state is missing; refusing unsafe creation"
                )
            for part in rel.parts:
                cur = cur / part
                cur_str = str(cur)
                if not os.path.lexists(cur):
                    os.mkdir(cur)
                    created_dirs.append(cur_str)
                    st = os.lstat(cur)
                    if not stat.S_ISDIR(st.st_mode):
                        raise _DestinationSecurityError(
                            f"Created dual export subdirectory is not a regular directory: {cur}"
                        )
                    created_dir_ids[cur_str] = (st.st_dev, st.st_ino)
                else:
                    st = os.lstat(cur)
                    if not stat.S_ISDIR(st.st_mode):
                        raise _DestinationSecurityError(
                            f"Refusing symlink or non-directory in dual export path: {cur}"
                        )
                    if cur_str not in created_dir_ids:
                        raise _DestinationSecurityError(
                            f"Unowned directory appeared unexpectedly in dual export path: {cur}"
                        )
                    if (st.st_dev, st.st_ino) != created_dir_ids[cur_str]:
                        raise _DestinationSecurityError(
                            f"Dual export subdirectory identity changed unexpectedly: {cur}"
                        )
        return str(d_obj)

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
        """Record a dual export artifact and positively accredit its regular-file identity."""
        from TINTOlib.utils.image_io import _DestinationSecurityError

        created = getattr(self, "_AbstractImageMethod__dual_created_files", None)
        if created is not None:
            created.append(path)
        created_ids = getattr(
            self, "_AbstractImageMethod__dual_created_identities", None
        )
        created_dirs = getattr(self, "_AbstractImageMethod__dual_created_dirs", [])
        created_dir_ids = getattr(
            self, "_AbstractImageMethod__dual_created_dir_identities", {}
        )
        if created is None or created_ids is None:
            raise _DestinationSecurityError(
                "Dual export artifact tracking state is missing; refusing registration"
            )
        _raw, root = self._authenticate_dual_root(
            allow_missing=False, require_identity_if_exists=True
        )
        p_obj, _rel = self._validate_rollback_path(
            root,
            path,
            target_kind="file",
            created_dirs=created_dirs,
            created_dir_ids=created_dir_ids,
        )
        st = os.lstat(p_obj)
        if not stat.S_ISREG(st.st_mode):
            raise _DestinationSecurityError(
                f"Dual export artifact is not a regular file: {path}"
            )
        created_ids[path] = (st.st_dev, st.st_ino)

    def _register_dual_artifacts(self, paths):
        """Register every file in a published group without losing sibling traceability on error."""
        first_exc = None
        for path in paths:
            try:
                self._register_dual_artifact(path)
            except BaseException as exc:
                if first_exc is None:
                    first_exc = exc
        if first_exc is not None:
            raise first_exc

    def _validate_rollback_path(
        self,
        dual_root: Path,
        path_str: str,
        *,
        target_kind: str,
        created_dirs: list,
        created_dir_ids: dict,
    ):
        """Validate full lexical ancestor chain, confinement, and positively accredited ancestors."""
        from TINTOlib.utils.image_io import (
            _DestinationSecurityError,
            _validate_dest_relpath,
            _validate_non_symlink_ancestors,
        )

        p_obj = Path(os.fspath(path_str))
        if not p_obj.is_absolute() or ".." in p_obj.parts:
            raise _DestinationSecurityError(
                f"refused unsafe non-canonical rollback path: {path_str}"
            )
        try:
            rel = p_obj.relative_to(dual_root)
        except ValueError as exc:
            raise _DestinationSecurityError(
                f"outside canonical dual export root: {path_str}"
            ) from exc
        if not rel.parts:
            raise _DestinationSecurityError(
                f"refused rollback target pointing to export root: {path_str}"
            )

        # Validate every prefix BEFORE any lexists(p_obj) check so broken or
        # substituted intermediate symlinks and non-directory ancestors are never skipped.
        _validate_non_symlink_ancestors(
            p_obj, target_kind=target_kind, allow_system_root_links=False
        )
        _validate_dest_relpath(
            dual_root,
            rel,
            metadata=False,
            require_regular_file=(target_kind == "file"),
        )

        if len(rel.parts) > 1:
            created_dirs_set = set(created_dirs) if created_dirs else set()
            anc = dual_root
            for part in rel.parts[:-1]:
                anc = anc / part
                anc_str = str(anc)
                if os.path.lexists(anc):
                    anc_st = os.lstat(anc)
                    if not stat.S_ISDIR(anc_st.st_mode):
                        raise _DestinationSecurityError(
                            f"rollback ancestor is not a regular directory: {anc}"
                        )
                    if anc_str in created_dirs_set or anc_str in created_dir_ids:
                        expected_anc_id = created_dir_ids.get(anc_str)
                        if expected_anc_id is None:
                            raise _DestinationSecurityError(
                                f"rollback ancestor directory lacks accredited creation identity: {anc}"
                            )
                        if (anc_st.st_dev, anc_st.st_ino) != expected_anc_id:
                            raise _DestinationSecurityError(
                                f"rollback ancestor directory identity changed since creation: {anc}"
                            )
        return p_obj, rel

    def __rollback_dual_export(self, primary_exc=None):
        from TINTOlib.utils.image_io import _DestinationSecurityError

        created = getattr(self, "_AbstractImageMethod__dual_created_files", [])
        created_ids = getattr(
            self, "_AbstractImageMethod__dual_created_identities", {}
        )
        created_dirs = getattr(self, "_AbstractImageMethod__dual_created_dirs", [])
        created_dir_ids = getattr(
            self, "_AbstractImageMethod__dual_created_dir_identities", {}
        )
        existed = getattr(self, "_AbstractImageMethod__dual_folder_existed", True)
        created_by_op = getattr(
            self, "_AbstractImageMethod__dual_root_created_by_op", False
        )
        root_id = getattr(self, "_AbstractImageMethod__dual_root_identity", None)
        rollback_failures = []

        try:
            _dual_raw, dual_root = self._authenticate_dual_root(
                allow_missing=True, require_identity_if_exists=True
            )
        except (_DestinationSecurityError, OSError) as exc:
            rollback_failures.append(f"dual_root: {type(exc).__name__}: {exc}")
            dual_root = None

        if dual_root is not None:
            for path in reversed(created):
                try:
                    p_obj, _rel = self._validate_rollback_path(
                        dual_root,
                        path,
                        target_kind="file",
                        created_dirs=created_dirs,
                        created_dir_ids=created_dir_ids,
                    )
                    if not os.path.lexists(p_obj):
                        continue
                    st = os.lstat(p_obj)
                    if not stat.S_ISREG(st.st_mode):
                        rollback_failures.append(
                            f"{path}: refused to unlink symlink or non-regular file"
                        )
                        continue
                    expected_id = created_ids.get(path)
                    if expected_id is None:
                        rollback_failures.append(
                            f"{path}: refused to unlink file without accredited creation identity"
                        )
                        continue
                    if (st.st_dev, st.st_ino) != expected_id:
                        rollback_failures.append(
                            f"{path}: refused to unlink file whose identity changed since creation"
                        )
                        continue
                    os.unlink(p_obj)
                except FileNotFoundError:
                    pass
                except (_DestinationSecurityError, OSError) as exc:
                    rollback_failures.append(f"{path}: {type(exc).__name__}: {exc}")

            ordered_dirs = sorted(
                enumerate(created_dirs),
                key=lambda item: (-len(Path(item[1]).parts), -item[0]),
            )
            for _idx, dir_str in ordered_dirs:
                try:
                    d_obj, _rel = self._validate_rollback_path(
                        dual_root,
                        dir_str,
                        target_kind="dir",
                        created_dirs=created_dirs,
                        created_dir_ids=created_dir_ids,
                    )
                    if not os.path.lexists(d_obj):
                        continue
                    d_st = os.lstat(d_obj)
                    if not stat.S_ISDIR(d_st.st_mode):
                        rollback_failures.append(
                            f"{dir_str}: refused to remove symlink or non-directory"
                        )
                        continue
                    expected_dir_id = created_dir_ids.get(dir_str)
                    if expected_dir_id is None:
                        rollback_failures.append(
                            f"{dir_str}: refused to remove directory without accredited creation identity"
                        )
                        continue
                    if (d_st.st_dev, d_st.st_ino) != expected_dir_id:
                        rollback_failures.append(
                            f"{dir_str}: refused to remove directory whose identity changed since creation"
                        )
                        continue
                    if not os.listdir(d_obj):
                        os.rmdir(d_obj)
                except FileNotFoundError:
                    pass
                except (_DestinationSecurityError, OSError) as exc:
                    rollback_failures.append(f"{dir_str}: {type(exc).__name__}: {exc}")

            if created_by_op and not existed and not rollback_failures:
                try:
                    _dual_raw, dual_root = self._authenticate_dual_root(
                        allow_missing=True, require_identity_if_exists=True
                    )
                    if os.path.lexists(dual_root):
                        root_st = os.lstat(dual_root)
                        if not stat.S_ISDIR(root_st.st_mode):
                            rollback_failures.append(
                                f"{dual_root}: refused to remove non-directory export root"
                            )
                        elif root_id is None or (root_st.st_dev, root_st.st_ino) != root_id:
                            rollback_failures.append(
                                f"{dual_root}: refused to remove export root without matching accredited identity"
                            )
                        elif not os.listdir(dual_root):
                            os.rmdir(dual_root)
                except FileNotFoundError:
                    pass
                except (_DestinationSecurityError, OSError) as exc:
                    rollback_failures.append(
                        f"{dual_root}: {type(exc).__name__}: {exc}"
                    )

        self.__remove_dual_parents(rollback_failures)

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
            "_AbstractImageMethod__dual_created_identities",
            "_AbstractImageMethod__dual_created_dirs",
            "_AbstractImageMethod__dual_created_dir_identities",
            "_AbstractImageMethod__dual_created_parents",
            "_AbstractImageMethod__dual_folder_existed",
            "_AbstractImageMethod__dual_folder_raw",
            "_AbstractImageMethod__dual_root",
            "_AbstractImageMethod__dual_root_created_by_op",
            "_AbstractImageMethod__dual_root_identity",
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
        from TINTOlib.utils.image_io import _load_hyperparameters_dict

        raw_variables = _load_hyperparameters_dict(filename, type(self).__name__)

        if "format" in raw_variables:
            loaded_format = raw_variables["format"]
            self._validate_format(loaded_format)
        else:
            loaded_format = default_format

        variables = self._normalize_loaded_s_metadata(
            raw_variables, raw_variables=raw_variables
        )

        for key, val in variables.items():
            setattr(self, key, val)
        self.format = loaded_format

        if self.verbose:
            print(f"Hyperparameters successfully loaded from {filename}.")
        
    @staticmethod
    def _check_report(report):
        if not isinstance(report, bool):
            raise TypeError(f"report must be True or False (got {type(report).__name__})")

    def _summary_rows(self, report, x):
        """What the summary of this fit needs of ``x``, or None when none is printed."""
        if (not report or os.environ.get("TINTOLIB_REPORT") == "0" or _SUMMARY_SILENCED.get()
                or not self._supports_dual_export()):
            return None
        try:
            from TINTOlib.morphology._summary import TrainingRows

            # With a transformer the copy is made now; without one, when it is read.
            return TrainingRows(x, copy_now=self.transformer is not None)
        except Exception:  # a summary never interrupts a fit
            return None

    def _print_summary(self, rows):
        """Print the summary of the fit that has just ended. ``rows``: of ``_summary_rows``."""
        if rows is None:
            return
        try:
            from TINTOlib.morphology._summary import print_summary

            print_summary(self, rows)
        except Exception:
            pass

    def fit(self, data, *, report=True):
        """
        Fits the model to the tabular data.

        Parameters:
        - data: Path to CSV file or a pandas DataFrame containing data and targets.
        - report: bool, default True. When the fit ends, a summary of the morphology report
          of the TRAIN features is printed: what your synthetic images hold, what to look at
          before you train and the code of the complete report. It has a limit of about 30
          seconds; a step that has already started is not cut short, so it can take somewhat
          longer. It changes neither the encoder nor any file. ``report=False``, or the
          environment variable ``TINTOLIB_REPORT=0``, removes it.
        """
        self._check_report(report)
        # A failed refit must never leave an earlier learned mapping usable.
        self._fitted = False
        self._reset_private_fit_state()
        with (tqdm(total=100) if self.verbose == True else nullcontext()) as self.bar:
            self.__progress=0
            dataset = self._load_data(data)
            x, y = self._split_features_targets(dataset)
            feature_labels = tuple(x.columns)
            fit_target, fit_target_label = self._target_record(y)
            rows = self._summary_rows(report, x)  # before the transformer can change them
            # Transform features if required
            fit_tr_type = None
            if self.transformer!=None:
                x = pd.DataFrame(self.transformer.fit_transform(x), columns=x.columns)
                fit_tr_type = self._format_transformer_type(self.transformer)

            self.__update_progress_bar(progress=20, text='Fitting process')
            # Call the training function
            self._fitAlg(x, y)
            self._fit_transformer_type = self._resolve_post_fit_transformer_type(fit_tr_type)
            self._fit_feature_labels = feature_labels
            self._fit_target, self._fit_target_label = fit_target, fit_target_label
            self._fitted = True  # Mark as fitted
            self.__update_progress_bar(progress=80, text='Fit process completed')
            if self.verbose:
                self._write_message("Fit process completed.")
        self._print_summary(rows)

    def transform(self, data, folder):
        """
        Generate and saves the synthetic images in the specified folder.
        
        Parameters:
        - data: Path to CSV file or a pandas DataFrame containing data and targets.
          Its feature columns must be those of ``fit``, with the same names and order;
          otherwise ``ValueError`` is raised before anything is written. The target column
          may have another name or position if ``target`` still selects it. Changing
          ``target`` after ``fit`` raises ``RuntimeError``.
        - folder: Path to folder where the images will be saved.
        """
        if not self._fitted:
            raise RuntimeError(constants.untrained_model_message)
        self._check_target_unchanged()
        folder = self._prepare_export_destination(folder)
        with (tqdm(total=100) if self.verbose==True else nullcontext()) as self.bar :
            self.__imgs_routes=[]
            self.__dual_export_routes=[]
            self.__dual_created_files=[]
            self.__dual_created_identities={}
            self.__dual_created_dirs=[]
            self.__dual_created_dir_identities={}
            self.__progress=0

            dataset = self._load_data(data)
            x, y = self._split_features_targets(dataset)
            self._check_transform_features(x)  # before the transformer and any output folder
            x_original = x
            self.bar_transform_step = (90 / x.shape[0])

            # Transform features if required
            if self.transformer != None:
                x = pd.DataFrame(self.transformer.transform(x), columns=x.columns)

            self.__update_progress_bar(progress=10, text=constants.generating_images_message)
            self.folder = folder
            try:
                if self.format == constants.both_format:
                    self._ensure_dual_root_ready()
                self._transformAlg(x, y)
                self.__create_csv(x_original)
            except BaseException as primary_exc:
                if self.format == constants.both_format:
                    self.__rollback_dual_export(primary_exc)
                raise
            self.__update_progress_bar(progress=(100-self.__progress), text=constants.images_generated_message)
            self._write_message("Transform process completed.")

    def fit_transform(self, data, folder, *, report=True):
        """
        Fits the model to the tabular data and then generate and saves the synthetic images in the specified folder.
        
        Parameters:
        - data: Path to CSV file or a pandas DataFrame containing data and targets.
        - folder: Path to folder where the images will be saved.
        - report: bool, default True. When the images are written, a summary of the
          morphology report of the TRAIN features is printed: what your synthetic images
          hold, what to look at before you train and the code of the complete report. It has
          a limit of about 30 seconds; a step that has already started is not cut short, so
          it can take somewhat longer. It changes neither the encoder nor any file.
          ``report=False``, or the environment variable ``TINTOLIB_REPORT=0``, removes it.
        """
        self._check_report(report)

        # Invalidate previous fitted state before any new fit-transform attempt.
        self._fitted = False
        self._reset_private_fit_state()
        folder = self._prepare_export_destination(folder)
        with (tqdm(total=100,dynamic_ncols=True) if self.verbose==True else nullcontext()) as bar:
            self.__imgs_routes=[]
            self.__dual_export_routes=[]
            self.__dual_created_files=[]
            self.__dual_created_identities={}
            self.__dual_created_dirs=[]
            self.__dual_created_dir_identities={}
            self.bar=bar
            self.__progress = 0

            dataset = self._load_data(data)
            x, y = self._split_features_targets(dataset)
            x_original = x
            feature_labels = tuple(x.columns)
            fit_target, fit_target_label = self._target_record(y)
            self.bar_transform_step=(70/x.shape[0])
            rows = self._summary_rows(report, x)  # before the transformer can change them

            # Transform features if required
            fit_tr_type = None
            if self.transformer!=None:
                x = pd.DataFrame(self.transformer.fit_transform(x), columns=x.columns)
                fit_tr_type = self._format_transformer_type(self.transformer)

            self.__update_progress_bar(progress=10, text=constants.generating_images_message)
            self.folder = folder
            self._fitAlg(x, y)
            self.__update_progress_bar(progress=20, text=constants.generating_images_message)
            try:
                if self.format == constants.both_format:
                    self._ensure_dual_root_ready()
                self._transformAlg(x, y)
                self.__create_csv(x_original)
            except BaseException as primary_exc:
                if self.format == constants.both_format:
                    self.__rollback_dual_export(primary_exc)
                raise
            self._fit_transformer_type = self._resolve_post_fit_transformer_type(fit_tr_type)
            self._fit_feature_labels = feature_labels
            self._fit_target, self._fit_target_label = fit_target, fit_target_label
            self._fitted = True  # Mark as fitted after both operations
            self.__update_progress_bar(progress=(100-self.__progress), text=constants.images_generated_message)
            self._write_message("Fit-Transform process completed.")
        self._print_summary(rows)

    def transform_to_arrays(self, X, *, representation="native", max_batch_bytes=2 * 1024 ** 3):
        """
        Generate the synthetic images in memory and return them in one array.

        Nothing is written to disk, the target is not needed and the encoder does not change,
        apart from a transformer that changes itself (see Notes). Image ``i`` is the one of
        row ``i`` of ``X``.

        Parameters:
        - X: pandas DataFrame with only the feature columns of ``fit``, in the same order.
          Remove the target column first. File paths are not accepted. If a saved model does
          not keep the feature names, the columns cannot be checked.
          To get only some images, pass those rows: ``X.iloc[100:200]`` gives the images of
          rows 100 to 199, and only those are drawn.
        - representation: ``"native"`` (default) gives each image with the values, dtype and
          shape of the NPY file that the same configuration writes with ``format="npy"``.
          ``"exported"`` gives what ``load_image`` reads from the PNG file that this encoder
          writes, so it follows ``cmap``, ``png_clip``, ``png_channels`` and ``zoom``. It
          costs one PNG encoding and decoding per image, without drawing the image again, and
          raises ``ValueError`` with ``format="npy"``, which produces no PNG.
        - max_batch_bytes: limit in bytes of the returned array (default 2 GiB; ``None``
          disables it), checked after drawing the first image and before reserving the batch.
          It does not cover what some methods reserve before the first image: ``IGTD`` and
          ``REFINED``, another copy of the batch in float64 without ``zoom``; ``Clusters``, the
          whole batch in float64 even if the result is uint8; ``DeepInsight`` and ``Fotomics``,
          the values of the occupied pixels.

        Returns:
        - numpy array of shape ``(n, H, W)`` or ``(n, H, W, C)``. With ``"exported"``, ``C`` is
          4 in the seven methods that draw with Matplotlib (``TINTO``, ``IGTD``, ``REFINED``,
          ``DeepInsight``, ``Fotomics``, ``BIE`` and ``FeatureWrap``), or 3 for RGB PNG images;
          there is no channel axis with ``png_channels=1`` or other single-channel PNG images.

        Differences with the files of ``transform``:
        - Infinite values in ``X`` always raise ``ValueError``. On disk, ``BIE`` without a
          transformer encodes them.
        - An image with NaN or infinite values raises ``ValueError``, as with
          ``format="both"``. On disk, the NPY of the five mapping methods and some PNG files
          are still written.

        Notes:
        - ``TINTO`` with ``blur=True, submatrix=False, train_m=True`` draws each image over the
          blur of the whole batch: the result depends on the rows passed together, and the
          data cannot be split into blocks.
        - ``Clusters``: the native dtype follows ``npy_dtype``. An encoder created with
          ``format="png"`` only accepts ``"uint8"``, so its native images are uint8.
        - The transformer is used as in ``transform``: it is not copied. One that is configured
          to work on its own input (``copy=False``) can modify ``X``, and one that changes its
          own state when it transforms (those of scikit-learn do not) changes here too and is
          not safe with several threads.
        - A class without ``format="both"`` support raises ``NotImplementedError``.
        """
        from TINTOlib.utils.image_io import _ImageCapture, _int

        if not isinstance(representation, str):
            raise TypeError(
                f"representation must be of type str (got {type(representation).__name__})"
            )
        if representation not in ("native", "exported"):
            raise ValueError(
                f"representation must be 'native' or 'exported' (got {representation!r})"
            )
        if max_batch_bytes is not None:
            max_batch_bytes = _int(max_batch_bytes, "max_batch_bytes", 1)
        if not self._fitted:
            raise RuntimeError(constants.untrained_model_message)
        owner = type(self).__name__
        if not self._supports_dual_export():
            raise NotImplementedError(
                f"{owner} does not support transform_to_arrays(): the class must declare "
                "_supports_dual_export() and implement _img_to_files()."
            )
        if representation == "exported" and self.format == constants.npy_format:
            raise ValueError(
                f"representation='exported' needs PNG images, but this {owner} was created with "
                "format='npy', which produces none; use representation='native' or create the "
                "encoder with format='png' or format='both'."
            )

        # Everything below works on a shallow copy, so the encoder never changes, also on error,
        # apart from a transformer that changes itself.
        is_frame = isinstance(X, pd.DataFrame)
        capture = _ImageCapture(X.shape[0] if is_frame else 0, representation, max_batch_bytes)
        clone = copy.copy(self)
        clone.__capture = capture
        clone.verbose, clone.bar, clone.folder = False, None, None
        clone._prepare_export_destination(None)  # with the format of the encoder
        if not is_frame:
            raise TypeError(
                f"X must be a pandas DataFrame with the feature columns (got {type(X).__name__})"
            )
        if X.shape[0] == 0:
            raise ValueError("X must have at least one row (got 0 rows)")
        clone._check_only_features(X)

        clone.problem, clone.format = constants.unsupervised, constants.both_format
        dataset = clone._load_data(X)
        clone._check_no_infinite_values(dataset)
        x, _ = clone._split_features_targets(dataset)
        if clone.transformer != None:
            x = pd.DataFrame(clone.transformer.transform(x), columns=x.columns)
        # Called from here, not from a helper: SuperTML-VF warns with a fixed stacklevel.
        clone._transformAlg(x, None)
        return capture.result(owner)

    def _check_only_features(self, X: pd.DataFrame) -> None:
        """Column check of ``transform_to_arrays``: it says how to remove the target column."""
        expected = self._train_feature_labels()
        if expected is not None and not pd.Index(list(expected)).equals(pd.Index(list(X.columns))):
            known = set(expected)
            extra = list(dict.fromkeys(name for name in X.columns if name not in known))
            if extra:
                target_label = getattr(self, "_fit_target_label", None)
                target = ""
                if target_label is not None and target_label in extra:
                    target = f" {target_label!r} was the target column of fit."
                names = f"[{_listed(extra)}]" if len(extra) <= 10 else "..."
                raise ValueError(
                    f"{type(self).__name__} transform_to_arrays: X has columns that are not features "
                    f"of fit: {_listed(extra)}.{target} Pass only the feature columns, without the "
                    f"target; for example, X.drop(columns={names})."
                )
        self._check_transform_features(X)

    @staticmethod
    def _check_no_infinite_values(dataset: pd.DataFrame) -> None:
        """Reject infinite values, naming their columns."""
        found = []
        for position, name in enumerate(dataset.columns):
            column = dataset.iloc[:, position]
            if isinstance(column.dtype, np.dtype):
                values = column.to_numpy()
            else:  # pandas extension types
                values = column.to_numpy(dtype=np.float64)
            if values.dtype.kind in "fc" and np.isinf(values).any():
                found.append(name)
        if found:
            raise ValueError(f"X has infinite values in these columns: {_listed(found)}")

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
        Splits dataset into features and targets based on the problem type and ``target``.
        """
        if self._uses_target():
            label = self._resolve_target_label(dataset.columns)
            x = dataset.drop(columns=label)
            y = dataset[label]
        else:
            x = dataset
            y = None
        return x, y

    def _target_record(self, y):
        """``(target, name of its column)`` to store after a fit; ``(None, None)`` if not used."""
        if not self._uses_target():
            return None, None
        target = self._validate_target(getattr(self, "target", default_target))
        return target, getattr(y, "name", None)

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
        self._ensure_dual_dir(os.path.dirname(png_abs))
        self._ensure_dual_dir(os.path.dirname(npy_abs))
        return png_abs, npy_abs, png_rlt, npy_rlt

    def _save_image(self, img_matrix, y,num_image):
        """
        Save image data in file
        Args:
            img_matrix: image matrix
            y: target value
            num_image: image number

        """
        capture = self._active_capture()
        if capture is not None:
            png_file, npy_file = capture.new_files()
            self._img_to_files(img_matrix, png_file, npy_file)
            capture.store(num_image, png_file, npy_file, type(self).__name__)
            return
        if self.format == constants.both_format:
            png_abs, npy_abs, png_rlt, npy_rlt = self.__get_dual_image_routes(y, num_image)
            self._img_to_files(img_matrix, png_abs, npy_abs)
            self._register_dual_artifacts((png_abs, npy_abs))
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
            from TINTOlib.utils.image_io import _atomic_new_group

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
            self._ensure_dual_dir(os.path.dirname(filepath))
            _atomic_new_group(
                [
                    (filepath, lambda p: df.to_csv(p, index=False)),
                    (manifest_path, lambda p: exports.to_csv(p, index=False)),
                ]
            )
            self._register_dual_artifacts((filepath, manifest_path))
        elif self.format == constants.npy_format and self._strict_npy_destination_guard():
            from TINTOlib.utils.image_io import _write_standalone

            filepath = self._validate_npy_relpath(
                self.problem + ".csv", require_regular_file=True
            )
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            _write_standalone(filepath, lambda p: df.to_csv(p, index=False), overwrite=True)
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
