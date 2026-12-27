"""Explicit numeric image I/O, bidirectional PNG/NPY conversion, and scaling utilities.

This module provides:
- Single-image and controlled batch directory conversion between PNG and NPY
  (``png_to_npy``, ``npy_to_png``, ``convert_images``).
- Explicit raster serialization and loading (``save_raster``, ``load_image``,
  ``load_images``).
- Optional fixed-bounds scalar normalization, clipping, and quantization
  (``RasterScale``), trained strictly on caller-supplied TRAIN rasters or
  explicit bounds without refitting on transform.

Design contracts:
- Preserves native channels, alpha, and values by default; any channel
  replication, alpha removal, layout transposition, clipping, or scaling must
  be requested explicitly.
- Supports 8-bit single-frame PNG in modes ``L``, ``RGB``, and ``RGBA``, and
  numeric NPY v1.0/v2.0 arrays with dtypes ``uint8``, ``float32``, or
  ``float64`` (never ``allow_pickle=True``).
- Distinguishes exact discrete pixel round-trips (``PNG uint8 <-> NPY uint8``)
  from approximate floating-point quantization/reconstruction
  (``NPY float32/64 -> PNG uint8 -> NPY``).
- Never attempts to recover scalar values from colormapped PNGs (e.g. viridis)
  and never performs tabular feature inversion (IMG2TAB-01 is out of scope).
"""

from __future__ import annotations

import errno
import io
import json
import math
import os
import pickle
import shutil
import stat
import struct
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

__all__ = [
    "RasterScale",
    "png_to_npy",
    "npy_to_png",
    "convert_images",
    "save_raster",
    "load_image",
    "load_images",
]

# Preventive bounds for individual disk reads/outputs (including expansion/padding).
# In-memory TRAIN batches passed to RasterScale.fit are caller-managed.
_MAX_ELEMENTS = 16_777_216
_MAX_FILE_BYTES = 256 * 1024 * 1024
_SCHEMA = 1


def _flag(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a boolean (got {type(value).__name__})")
    return bool(value)


def _strict_bool(value, name):
    """Validate that ``value`` is strictly a Python ``bool`` (rejects int, np.bool_, None, str)."""
    if type(value) is not bool:
        raise TypeError(f"{name} must be a Python bool (got {type(value).__name__})")
    return value


def _load_hyperparameters_dict(filename, owner_name):
    """Read a trusted hyperparameters pickle file once and verify it is a dictionary."""
    with open(filename, "rb") as f:
        variables = pickle.load(f)
    if not isinstance(variables, dict):
        raise TypeError(
            f"Invalid hyperparameters file for {owner_name}: expected a dictionary."
        )
    return variables


def _clip_bar_fractions(sample):
    """Validate finiteness and return a non-mutating copy clipped to [0, 1].

    Preserves the input array's numeric dtype (including ``float32``) so in-range
    finite fractions keep exact legacy multiplication/floor arithmetic at
    ``k / max_bar_height`` thresholds.
    """
    arr = np.array(sample, copy=True)
    if (
        arr.dtype.fields is not None
        or arr.dtype.subdtype is not None
        or arr.dtype.kind not in ("u", "i", "f")
    ):
        raise TypeError(
            f"Bar fractions must be real numeric values (got dtype {arr.dtype!r})"
        )
    if arr.dtype.kind == "f":
        if not np.isfinite(arr).all():
            raise ValueError(
                "Non-finite values (NaN or Inf) detected in bar fractions before clipping"
            )
        lo = arr.dtype.type(0.0)
        hi = arr.dtype.type(1.0)
    else:
        lo = arr.dtype.type(0)
        hi = arr.dtype.type(1)
    return np.clip(arr, lo, hi)


def _compute_clipped_bar_heights(sample, max_bar_height):
    """Validate finiteness and compute safe ``int64`` bar heights in ``[0, H]`` (``0`` if ``H <= 0``).

    Used exclusively by the opt-in ``clip_bars=True`` branch of ``BarGraph`` and
    ``Combination``. Always validates real numeric dtype and finiteness via
    ``_clip_bar_fractions`` (even when ``max_bar_height <= 0``) without mutating
    ``sample``.

    Precision and bound guarantees:
    - ``max_bar_height <= 0`` -> all-zero ``int64`` array.
    - Integer dtypes (including narrow ``int8``/``uint8``): clipped fractions are
      strictly in ``{0, 1}`` and multiplied in ``int64`` to avoid narrow-integer
      overflow when ``H`` exceeds the input dtype maximum.
    - Floating dtypes: preserves input dtype arithmetic ``bar_input * H`` when
      ``H <= finfo(dtype).max`` so in-range thresholds such as
      ``float32(0.7) * 10 == float32(7.0) -> 7`` remain identical to legacy;
      falls back to ``float64`` multiplication only when ``H > finfo(dtype).max``
      (where ``dtype(H)`` itself overflows). Final heights are clamped to safe
      ``int64`` bounds ``[0, H]`` with exact endpoints ``x <= 0 -> 0`` and
      ``x >= 1 -> H`` (preventing reduced-precision rounding such as
      ``float16(2051) == 2052`` from overflowing padding or ``float16(2049) == 2048``
      from falling short of ``H``).
    """
    if isinstance(max_bar_height, (bool, np.bool_)) or not isinstance(
        max_bar_height, (int, np.integer)
    ):
        raise TypeError(
            f"max_bar_height must be an integer (got {type(max_bar_height).__name__})"
        )
    h_int = int(max_bar_height)
    bar_input = _clip_bar_fractions(sample)
    if h_int <= 0:
        return np.zeros(bar_input.shape, dtype=np.int64)
    if bar_input.dtype.kind in ("u", "i"):
        return bar_input.astype(np.int64) * np.int64(h_int)

    lo = bar_input.dtype.type(0.0)
    hi = bar_input.dtype.type(1.0)
    fmax = float(np.finfo(bar_input.dtype).max)
    if h_int <= fmax:
        with np.errstate(over="ignore", invalid="ignore"):
            scaled = bar_input * h_int
        if np.isfinite(scaled).all():
            heights = np.floor(scaled).astype(np.int64)
        else:
            heights = np.floor(bar_input.astype(np.float64) * float(h_int)).astype(
                np.int64
            )
    else:
        heights = np.floor(bar_input.astype(np.float64) * float(h_int)).astype(
            np.int64
        )
    heights = np.clip(heights, np.int64(0), np.int64(h_int))
    heights = np.where(bar_input <= lo, np.int64(0), heights)
    heights = np.where(bar_input >= hi, np.int64(h_int), heights)
    return heights.astype(np.int64, copy=False)


def _int(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer (got {type(value).__name__})")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum} (got {value})")
    return int(value)


def _real(value, name):
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number (got {type(value).__name__})")
    try:
        value = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} is not finite") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} is not finite (got {value})")
    return value


def _dtype(dtype):
    dtype = np.dtype(dtype)
    if dtype.fields is not None or dtype.subdtype is not None or not (
        (dtype.kind == "u" and dtype.itemsize == 1)
        or (dtype.kind == "f" and dtype.itemsize in (4, 8))
    ):
        raise ValueError(
            f"Unsupported dtype {dtype!r}; supported dtypes are uint8, float32, and float64"
        )
    return dtype


def _float_dtype(dtype, default=np.float32):
    resolved = _dtype(default if dtype is None else dtype)
    if resolved.kind != "f":
        raise ValueError(
            f"Expected a floating-point dtype (float32 or float64), got {resolved}"
        )
    return resolved


def _size(shape):
    if not shape or any(
        isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer)) or d <= 0
        for d in shape
    ):
        raise ValueError(f"Empty or invalid raster shape: {shape}")
    if math.prod(int(d) for d in shape) > _MAX_ELEMENTS:
        raise ValueError(
            f"Raster shape {tuple(int(d) for d in shape)} exceeds the individual element limit ({_MAX_ELEMENTS})"
        )


def _array(a, *, disk_limit=True):
    a = np.asarray(a)
    _dtype(a.dtype)
    if a.size == 0:
        raise ValueError("Empty raster is not supported")
    if disk_limit:
        _size(a.shape)
    if not np.isfinite(a).all():
        raise ValueError("Non-finite values (NaN or Inf) detected in raster")
    return a


def _layout(shape, layout):
    # Only 2D HW can be inferred unambiguously. 3D arrays may be HWC, CHW, or NHW.
    if layout is None and len(shape) == 2:
        layout = "HW"
    if layout == "HW" and len(shape) == 2:
        return layout
    if layout == "HWC" and len(shape) == 3 and shape[-1] in (1, 3, 4):
        return layout
    if layout == "CHW" and len(shape) == 3 and shape[0] in (1, 3, 4):
        return layout
    raise ValueError(
        f"Specify an unambiguous single-image layout ('HW', 'HWC', or 'CHW') "
        f"compatible with shape {tuple(shape)} (got layout={layout!r})"
    )


def _scalar(a, layout):
    a = _array(a, disk_limit=False)
    if (layout == "HW" and a.ndim == 2) or (layout == "NHW" and a.ndim == 3):
        return a
    raise ValueError(
        f"Scalar raster operations require explicit layout 'HW' (2D) or 'NHW' (3D); "
        f"got layout={layout!r} with shape {a.shape}"
    )


def _finite_cast(a, dtype):
    dtype = _dtype(dtype)
    if dtype.kind == "u" and a.dtype != np.uint8:
        raise ValueError(
            "Converting floating-point values to uint8 requires explicit quantization"
        )
    with np.errstate(over="ignore", invalid="ignore"):
        result = a.astype(dtype, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite values produced after casting to {dtype}")
    return result


def _path(path, extension=None):
    raw = os.fspath(path)
    if not isinstance(raw, str) or not raw:
        raise TypeError("Path must be a non-empty string or os.PathLike[str]")
    p = Path(raw)
    if extension is not None and p.suffix.lower() != extension:
        raise ValueError(f"Expected a {extension} path, got {p}")
    return p


def _read_size(f):
    st = os.fstat(f.fileno())
    if not stat.S_ISREG(st.st_mode) or st.st_size > _MAX_FILE_BYTES:
        raise ValueError(
            f"Input must be a regular file within the size limit ({_MAX_FILE_BYTES} bytes)"
        )
    return st.st_size


def _decode_png(f, name):
    """Decode the PNG of an open binary file placed at its start; ``name`` is only for messages."""
    header = f.read(33)
    if (
        len(header) != 33
        or header[:8] != b"\x89PNG\r\n\x1a\n"
        or header[8:16] != b"\x00\x00\x00\x0dIHDR"
    ):
        raise ValueError(f"Invalid PNG signature or IHDR chunk: {name}")
    w, h, depth, color, compression, filtering, interlace = struct.unpack(
        ">IIBBBBB", header[16:29]
    )
    modes = {0: ("L", 1), 2: ("RGB", 3), 6: ("RGBA", 4)}
    if (
        depth != 8
        or color not in modes
        or compression != 0
        or filtering != 0
        or interlace not in (0, 1)
    ):
        raise ValueError(
            "Only 8-bit L, RGB, and RGBA PNG images are supported; "
            "palette (P), LA, sub-byte, and 16-bit PNGs are rejected"
        )
    mode, c = modes[color]
    _size((h, w, c))
    f.seek(0)
    with Image.open(f) as im:
        if (
            im.format != "PNG"
            or im.mode != mode
            or im.size != (w, h)
            or getattr(im, "n_frames", 1) != 1
        ):
            raise ValueError(
                f"Unexpected PNG mode/size or multi-frame PNG: {name}"
            )
        if "transparency" in im.info:
            raise ValueError(
                "PNG tRNS transparency chunk is unsupported; supply an explicit RGBA PNG"
            )
        a = np.array(im)
    expected = (h, w) if mode == "L" else (h, w, c)
    if a.dtype != np.uint8 or a.shape != expected:
        raise ValueError("Decoded PNG array differs from declared IHDR metadata")
    return a, "HW" if c == 1 else "HWC"


def _read_png(path):
    path = _path(path, ".png")
    if not path.is_file():
        raise ValueError(f"Input must be an existing regular PNG file: {path}")
    with path.open("rb") as f:
        _read_size(f)
        return _decode_png(f, path)


def _read_npy(path, layout=None):
    path = _path(path, ".npy")
    if not path.is_file():
        raise ValueError(f"Input must be an existing regular NPY file: {path}")
    with path.open("rb") as f:
        length = _read_size(f)
        version = np.lib.format.read_magic(f)
        if version == (1, 0):
            shape, _, dtype = np.lib.format.read_array_header_1_0(
                f, max_header_size=10000
            )
        elif version == (2, 0):
            shape, _, dtype = np.lib.format.read_array_header_2_0(
                f, max_header_size=10000
            )
        else:
            raise ValueError(
                f"Only NPY header versions 1.0 and 2.0 are supported (got {version})"
            )
        dtype = _dtype(dtype)
        layout = _layout(shape, layout)
        _size(shape)
        expected_bytes = f.tell() + math.prod(shape) * dtype.itemsize
        if length != expected_bytes:
            raise ValueError(
                f"NPY file size ({length} bytes) does not match declared payload ({expected_bytes} bytes)"
            )
        f.seek(0)
        a = np.load(f, allow_pickle=False, max_header_size=10000)
        if a.shape != shape or a.dtype != dtype:
            raise ValueError("Loaded NPY payload differs from declared header")
    return _array(a), layout


# os.link errors that mean "this filesystem has no hard links" (e.g. exFAT).
_NO_HARDLINK_ERRNOS = frozenset(
    getattr(errno, name)
    for name in ("ENOTSUP", "EOPNOTSUPP", "ENOSYS", "EPERM")
    if hasattr(errno, name)
)


def _identity(path):
    st = os.lstat(path)
    return (st.st_dev, st.st_ino)


def _publish_new(tmp, p, published, fsync=True):
    """Publish staged ``tmp`` as the new file ``p``, never replacing an existing one.

    ``published`` receives ``(p, tmp, None)`` for a hard link, or ``(p, None, identities)``
    when the filesystem has no hard links. ``p`` is then created exclusively and ``tmp``
    is copied into that same file: nothing is renamed over ``p``, but ``p`` is visible
    while it is being written and can be left incomplete if the process dies.
    """
    try:
        os.link(tmp, p)
    except OSError as exc:
        if exc.errno not in _NO_HARDLINK_ERRNOS:
            raise
    else:
        published.append((p, tmp, None))
        return

    # Create the name exclusively (fails if anything is there) and write through that
    # one descriptor, so no other file can ever be replaced.
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    fd = os.open(p, flags, 0o600)
    owned = set()
    published.append((p, None, owned))
    with os.fdopen(fd, "wb") as out:
        try:
            with open(tmp, "rb") as source:
                shutil.copyfileobj(source, out)
            out.flush()
            if fsync:
                os.fsync(out.fileno())
            if hasattr(os, "fchmod"):
                try:
                    os.fchmod(out.fileno(), stat.S_IMODE(os.stat(tmp).st_mode))
                except OSError:
                    pass  # e.g. exFAT has no POSIX permissions
        finally:
            # Taken after writing: a filesystem may renumber an empty file. After a
            # failed copy, buffered bytes are written out first for the same reason.
            try:
                out.flush()
            except OSError:
                pass
            st = os.fstat(out.fileno())
            owned.add((st.st_dev, st.st_ino))
        try:
            current = _identity(p)
        except FileNotFoundError:
            current = None
        if current not in owned:
            raise OSError(f"Destination changed by another process during publication: {p}")


def _atomic_group(pairs, *, overwrite=False, fsync=True):
    """Stage all outputs in their target directories, fsync, then publish cleanly.

    ``fsync=False`` skips the flush to disk (standalone NPY exports); staging,
    atomic replacement, backups and every path check are unchanged.

    When ``overwrite=False`` (default), publication never replaces an existing file:
    it uses ``os.link``, or, where hard links are not supported, creates each name
    exclusively and copies the staged file into it. Without hard links the file is
    written directly under its final name, so another process can see it half
    written, and it can be left incomplete if the process dies.
    On any Python exception, staged temporary files and files published by the same
    group are removed. That cleanup checks each file's identity before deleting it,
    but does not protect against another process modifying the folder at the same time.
    When ``overwrite=True``, targets must be non-existent or regular non-symlink
    files; existing targets are backed up in their parent directories before
    publication and restored (or newly created targets removed) on ordinary
    exceptions during the group's publication loop. Note: this handles ordinary
    single-process exceptions on regular local filesystems and does not provide
    crash/power-loss transaction guarantees or protection against concurrent
    external writers.
    """
    overwrite = _flag(overwrite, "overwrite")
    pairs = [(Path(p), writer) for p, writer in pairs]
    if not pairs:
        raise ValueError("Empty output file group")
    resolved_targets = [p.resolve() for p, _ in pairs]
    if len(set(resolved_targets)) != len(pairs):
        raise ValueError("Colliding output paths in atomic write group")
    # Also guard case-insensitive collisions on macOS/Windows filesystems.
    lowered_targets = [str(p).lower() for p in resolved_targets]
    if len(set(lowered_targets)) != len(pairs):
        raise ValueError("Case-insensitive colliding output paths in atomic write group")

    staged = []
    published = []
    backups = []
    backup_map = {}
    preserved_backups = set()
    overwritten = []
    try:
        for p, writer in pairs:
            if not p.parent.is_dir():
                raise FileNotFoundError(f"Output parent directory does not exist: {p.parent}")
            if os.path.lexists(p):
                if not overwrite:
                    raise FileExistsError(f"Output already exists (overwrite=False): {p}")
                if p.is_symlink() or not p.is_file():
                    raise ValueError(
                        f"Refusing to overwrite symlink or non-regular file: {p}"
                    )
            fd, tmp_name = tempfile.mkstemp(prefix=".tintolib-", suffix=".tmp", dir=p.parent)
            os.close(fd)
            tmp = Path(tmp_name)
            staged.append((p, tmp))
            writer(tmp)
            if fsync:
                with tmp.open("rb+") as f:
                    os.fsync(f.fileno())

        if overwrite:
            for p, _ in staged:
                if os.path.lexists(p):
                    if p.is_symlink() or not p.is_file():
                        raise ValueError(
                            f"Refusing to overwrite symlink or non-regular file: {p}"
                        )
                    st = os.stat(p)
                    fd_bak, bak_name = tempfile.mkstemp(
                        prefix=".tintolib-bak-", suffix=".tmp", dir=p.parent
                    )
                    os.close(fd_bak)
                    bak_path = Path(bak_name)
                    backups.append(bak_path)
                    shutil.copyfile(p, bak_path)
                    if fsync:
                        with bak_path.open("rb+") as bf:
                            os.fsync(bf.fileno())
                    os.chmod(bak_path, stat.S_IMODE(st.st_mode))
                    backup_map[p] = bak_path
                else:
                    backup_map[p] = None

        for p, tmp in staged:
            if overwrite:
                existed_now = os.path.lexists(p)
                if existed_now and (p.is_symlink() or not p.is_file()):
                    raise ValueError(
                        f"Refusing to overwrite symlink or non-regular file: {p}"
                    )
                if existed_now and backup_map.get(p) is None:
                    raise FileExistsError(
                        f"Destination file appeared concurrently before overwrite: {p}"
                    )
                os.replace(tmp, p)
                overwritten.append((p, backup_map.get(p)))
            else:
                _publish_new(tmp, p, published, fsync=fsync)
    except BaseException as primary_exc:
        if overwrite:
            rollback_failures = []
            for p, bak_path in reversed(overwritten):
                try:
                    if bak_path is None:
                        try:
                            p.unlink()
                        except FileNotFoundError:
                            pass
                    else:
                        os.replace(bak_path, p)
                except BaseException as rb_exc:
                    if bak_path is not None and os.path.lexists(bak_path):
                        preserved_backups.add(bak_path)
                    rollback_failures.append(
                        f"{p} (backup={bak_path}): {type(rb_exc).__name__}: {rb_exc}"
                    )
            if rollback_failures:
                raise RuntimeError(
                    f"Atomic overwrite group failed ({type(primary_exc).__name__}: "
                    f"{primary_exc}) and rollback failed for: {'; '.join(rollback_failures)}"
                ) from primary_exc
        else:
            for p, tmp, owned in reversed(published):
                try:
                    if p.samefile(tmp) if owned is None else _identity(p) in owned:
                        p.unlink()
                except FileNotFoundError:
                    pass
        raise
    finally:
        for _, tmp in staged:
            try:
                tmp.unlink()
            except FileNotFoundError:
                pass
        for bak_path in backups:
            if bak_path in preserved_backups:
                continue
            try:
                bak_path.unlink()
            except FileNotFoundError:
                pass


def _collapse_parent_references(raw_path):
    """Remove ``..`` from a path only where doing so matches the filesystem.

    A component followed by ``..`` must not be a symlink or a regular file;
    otherwise the path is refused. Paths without ``..`` are returned unchanged.
    """
    path = Path(os.fspath(raw_path))
    if ".." not in path.parts:
        return os.fspath(raw_path)
    if not path.is_absolute():
        path = Path.cwd() / path
    current = Path(path.anchor)
    for part in path.parts[1:]:
        if part != "..":
            current = current / part
            continue
        if current.is_symlink() or (os.path.lexists(current) and not current.is_dir()):
            raise _DestinationSecurityError(
                f"Refusing '..' after a symlink or non-directory in destination path: {raw_path}"
            )
        current = current.parent
    return str(current)


def _plain_file_mode_writer(dst, write):
    """Wrap an ``_atomic_group`` writer so ``dst`` gets the mode a direct write would give.

    Atomic staging files are created owner-only. This keeps the permissions of an
    existing destination, and the process umask default for a new one.
    """
    dst = Path(dst)

    def wrapped(tmp):
        try:
            mode = stat.S_IMODE(os.stat(dst).st_mode)
        except FileNotFoundError:
            mode = None
        tmp.unlink()
        with open(tmp, "xb"):
            pass
        if mode is not None:
            os.chmod(tmp, mode)
        write(tmp)

    return wrapped


def _write_mapping_npy(npy_array, npy_path):
    """Atomically write a mapping-method NPY raster without following symlinks."""
    dst = Path(_collapse_parent_references(npy_path))
    _validate_non_symlink_ancestors(dst, target_kind="file", allow_system_root_links=True)
    _write_standalone(dst, _npy_writer(npy_array), overwrite=True)


def _write_standalone(dst, write, *, overwrite):
    """Publish one standalone NPY file (or its CSV): usual permissions, no flush to disk."""
    _atomic_group(
        [(dst, _plain_file_mode_writer(dst, write))], overwrite=overwrite, fsync=False
    )


def _atomic_new_group(pairs):
    """Publish a new ``format='both'`` group with the user's usual file permissions."""
    _atomic_group(
        [(p, _plain_file_mode_writer(p, write)) for p, write in pairs], overwrite=False
    )


def _different_paths(src, dst):
    if src.resolve() == dst.resolve() or (dst.exists() and src.samefile(dst)):
        raise ValueError("Source and destination must be different files")


def _npy_writer(a):
    def write(p):
        with p.open("wb") as f:
            np.save(f, a, allow_pickle=False)

    return write


def _png_pixels(a, layout):
    if a.dtype != np.uint8:
        raise ValueError(
            f"Direct PNG pixel writer requires uint8 array (got {a.dtype}); "
            "for floating-point rasters use mode='linear' with explicit bounds or mode='legacy' with cmap"
        )
    if layout == "CHW":
        a = np.moveaxis(a, 0, -1)
    if a.ndim == 3 and a.shape[-1] == 1:
        a = a[..., 0]
    return np.ascontiguousarray(a)


def _png_mode(a):
    if a.ndim == 2:
        return "L"
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        return {3: "RGB", 4: "RGBA"}[a.shape[-1]]
    raise ValueError(f"Unsupported PNG channel layout with shape {a.shape}")


def _png_writer(a):
    def write(p):
        with Image.fromarray(a) as im:
            im.save(p, format="PNG")

    return write


def _json_writer(record):
    def write(p):
        p.write_text(
            json.dumps(record, sort_keys=True, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    return write


def _metadata(a, layout, representation, **extra):
    return {
        "schema_version": _SCHEMA,
        "representation": representation,
        "shape": list(a.shape),
        "layout": layout,
        "dtype": a.dtype.str,
        "producer": "TINTOlib.utils.image_io",
        "metadata_scope": "raster; not tabular inverse (IMG2TAB-01) or source PNG metadata",
        **extra,
    }


def _emit(path, writer, *, metadata=False, record=None, overwrite=False):
    metadata = _flag(metadata, "metadata")
    pairs = [(path, writer)]
    if metadata:
        pairs.append((Path(str(path) + ".json"), _json_writer(record)))
    _atomic_group(pairs, overwrite=overwrite)
    return path


def _validate_native_dual(image_matrix, zoom):
    zoom = _int(zoom, "zoom", 1)
    a = _array(image_matrix)
    _layout(a.shape, "HW")
    _size((a.shape[0] * zoom, a.shape[1] * zoom))
    return a


def _validate_clipped_png_raster(image_matrix, png_bounds):
    """Validate a 2D HW finite scalar raster and return (float64_raw, clipped_copy, lo, hi)."""
    lo, hi = RasterScale.from_bounds(png_bounds).bounds
    a = _array(image_matrix)
    _layout(a.shape, "HW")
    a_f64 = _finite_cast(a, np.float64)
    clipped = np.clip(a_f64, lo, hi)
    return a_f64, clipped, lo, hi


def _check_png_channels(value, format_val):
    """Validate ``png_channels`` and return its canonical value: ``None`` or ``1``."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"png_channels must be None or 1 (got {type(value).__name__})")
    if value != 1:
        raise ValueError(f"png_channels must be None or 1 (got {int(value)})")
    if format_val == "npy":
        raise ValueError(
            "png_channels=1 cannot be combined with format='npy' "
            "(no PNG output is produced in 'npy' mode)."
        )
    return 1


def _require_gray_cmap(cmap):
    """Raise unless every entry of the colormap table is an opaque gray."""
    import matplotlib.pyplot as plt

    if cmap is None:
        raise ValueError(
            "png_channels=1 needs a gray colormap, but cmap=None uses the default colormap of "
            "Matplotlib, which depends on its configuration; use cmap='gray'."
        )
    colormap = plt.get_cmap(cmap)
    table = colormap(np.arange(colormap.N), bytes=True)
    if not (np.all(table[:, :3] == table[:, :1]) and np.all(table[:, 3] == 255)):
        raise ValueError(
            f"png_channels=1 needs a gray colormap, but cmap={colormap.name!r} is not gray; "
            "use cmap='gray'."
        )


def _png_saver(save, png_channels):
    """Return ``save`` as given or, with ``png_channels=1``, its single-channel version.

    ``save(file)`` writes the usual RGBA PNG with Matplotlib. The single-channel version
    lets it write to memory and stores the R channel as a mode ``L`` PNG, so the pixels are
    those of the usual PNG by construction. Nothing is written if the image is not gray.
    """
    if png_channels is None:
        return save

    def save_single_channel(path):
        buffer = io.BytesIO()
        save(buffer)
        buffer.seek(0)
        with Image.open(buffer) as im:
            rgba = np.array(im.convert("RGBA"))
        if not np.all(rgba[..., 3] == 255):
            raise ValueError(
                "png_channels=1 cannot store transparent pixels; Matplotlib draws non-finite "
                "values (NaN or Inf) that way. Check the data and the transformer."
            )
        if not np.all(rgba[..., :3] == rgba[..., :1]):
            raise ValueError("png_channels=1 needs a gray image; use cmap='gray'.")
        _png_writer(np.ascontiguousarray(rgba[..., 0]))(path)

    return save_single_channel


class _MemoryFile(io.BytesIO):
    """In-memory destination given to ``_img_to_files`` instead of an output path.

    It has neither ``__fspath__`` nor ``name``, so that Pillow does not take it for a path.
    """

    def __init__(self, capture):
        super().__init__()
        self.capture = capture


def _capture_of(destination):
    """The ``_ImageCapture`` behind an in-memory destination, or None for a path."""
    return destination.capture if isinstance(destination, _MemoryFile) else None


class _ImageCapture:
    """Batch of images of one ``transform_to_arrays`` call, filled in place.

    It never keeps the files of ``new_files``: they refer to it, and such a cycle would keep
    the batch alive until the garbage collector runs.
    """

    def __init__(self, count, representation, max_batch_bytes):
        self._count = count
        self._exported = representation == "exported"
        self._max_batch_bytes = max_batch_bytes
        self._pending = None  # image received from a writer and not stored yet
        self._stored = 0
        self._batch = None

    def new_files(self):
        """Discard any pending image and return the ``(png, npy)`` destinations of the next one."""
        self._pending = None
        return _MemoryFile(self), _MemoryFile(self)

    def receive(self, npy, png_writer):
        """Take one image from a TINTOlib writer; the PNG is drawn only if it was requested."""
        if self._exported:
            buffer = io.BytesIO()
            png_writer(buffer)
            buffer.seek(0)
            npy, _ = _decode_png(buffer, "in-memory PNG")
        self._pending = npy

    def _read(self, num_image, png_file, npy_file, owner):
        """Read what an encoder with its own writers left in the requested destination."""
        source = png_file if self._exported else npy_file
        if source.seek(0, io.SEEK_END) == 0:
            raise RuntimeError(
                f"{owner} wrote no {'PNG' if self._exported else 'NPY'} data for image {num_image}: "
                "_img_to_files() must write to the two files it receives."
            )
        source.seek(0)
        if self._exported:
            return _decode_png(source, "in-memory PNG")[0]
        return np.load(source, allow_pickle=False)

    def store(self, num_image, png_file, npy_file, owner):
        """Copy the image just drawn into the batch, which is reserved with the first one."""
        if self._stored >= self._count or num_image != self._stored:
            raise RuntimeError(
                f"{owner} must save one image per row, in row order: got image {num_image} after "
                f"{self._stored} of {self._count} images."
            )
        image, self._pending = self._pending, None
        if image is None:
            image = self._read(num_image, png_file, npy_file, owner)
        if self._batch is None:
            total = self._count * image.nbytes
            if self._max_batch_bytes is not None and total > self._max_batch_bytes:
                fit = self._max_batch_bytes // image.nbytes
                fewer = f" or pass fewer rows, for example X.iloc[0:{fit}]" if fit else ""
                raise ValueError(
                    f"Batch of {self._count} images of shape {image.shape} and dtype {image.dtype} "
                    f"needs {total} bytes, above max_batch_bytes={self._max_batch_bytes}: at most "
                    f"{fit} of these images fit. Raise max_batch_bytes (None disables the limit)"
                    f"{fewer}."
                )
            self._batch = np.empty((self._count, *image.shape), dtype=image.dtype)
        elif image.shape != self._batch.shape[1:] or image.dtype != self._batch.dtype:
            raise ValueError(
                "Batch images must share identical shape and dtype; "
                f"got {image.shape}/{image.dtype} vs {self._batch.shape[1:]}/{self._batch.dtype}"
            )
        self._batch[num_image] = image  # always a copy: ``image`` may be memory of the encoder
        self._stored += 1

    def result(self, owner):
        """The complete batch."""
        if self._stored != self._count:
            raise RuntimeError(
                f"{owner} saved {self._stored} images for {self._count} rows; _transformAlg() must "
                "call _save_image() once per row."
            )
        return self._batch


def _write_native_png(image_matrix, png_path, *, cmap, png_bounds=None, png_channels=None):
    """Write a MappingMethod native PNG with optional fixed-bounds clipping.

    When ``png_bounds is None``, delegates directly to matplotlib's legacy
    ``plt.imsave`` without adding validations or casts. When ``png_bounds`` is
    provided, validates 2D HW layout, dtype, element limits, and finiteness
    before clipping a non-mutating float64 copy to ``(lo, hi)`` and saving with
    fixed ``vmin=lo, vmax=hi``. ``png_channels=1`` stores the same pixels in mode ``L``.
    """
    import matplotlib.pyplot as plt

    png_path = _path(png_path, ".png")
    if png_bounds is None:
        save = lambda p: plt.imsave(p, image_matrix, cmap=cmap, format="png")
    else:
        _a_f64, clipped, lo, hi = _validate_clipped_png_raster(image_matrix, png_bounds)
        save = lambda p: plt.imsave(p, clipped, cmap=cmap, format="png", vmin=lo, vmax=hi)
    _png_saver(save, png_channels)(png_path)


def _write_native_pair(
    image_matrix, png_path, npy_path=None, *, cmap, png_bounds=None, png_channels=None
):
    """Write a paired native PNG and float64 NPY from one MappingMethod raster.

    MappingMethod applies its own zoom exactly once before calling this helper.
    When ``png_bounds is None`` (default), PNG preserves matplotlib's legacy
    cmap and per-image autoscale; when ``png_bounds`` is given, PNG is rendered
    from a non-mutating copy clipped to ``(lo, hi)`` with fixed ``vmin=lo, vmax=hi``.
    In both modes, NPY always preserves the exact unclipped float64 scalar raster.
    ``png_channels=1`` only changes the PNG, stored with the same pixels in mode ``L``.
    With in-memory destinations nothing is written: their capture receives the image.
    """
    import matplotlib.pyplot as plt

    capture = _capture_of(png_path)
    if capture is None:
        png_path = _path(png_path, ".png")
        npy_path = png_path.with_suffix(".npy") if npy_path is None else _path(npy_path, ".npy")
    if png_bounds is None:
        a = _array(image_matrix)
        _layout(a.shape, "HW")
        npy = np.ascontiguousarray(_finite_cast(a, np.float64))
        png_writer = lambda p: plt.imsave(p, a, cmap=cmap, format="png")
    else:
        a_f64, clipped, lo, hi = _validate_clipped_png_raster(image_matrix, png_bounds)
        npy = np.ascontiguousarray(a_f64)
        png_writer = lambda p: plt.imsave(
            p, clipped, cmap=cmap, format="png", vmin=lo, vmax=hi
        )
    png_writer = _png_saver(png_writer, png_channels)
    if capture is not None:
        capture.receive(npy, png_writer)
        return
    _atomic_new_group(
        [
            (png_path, png_writer),
            (npy_path, _npy_writer(npy)),
        ]
    )


def _validate_bie_matrix(image_matrix):
    arr = np.asarray(image_matrix)
    if arr.ndim != 2 or arr.size == 0:
        raise ValueError(f"BIE raster must be a non-empty 2D HW array (got shape {arr.shape})")
    _size(arr.shape)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values detected in BIE raster")
    if not np.all((arr == 0) | (arr == 255)):
        raise ValueError("BIE binary raster must contain only levels 0 and 255")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _write_bie_npy(image_matrix, npy_path, *, overwrite=True):
    """Write a BIE/cBIE binary raster as uint8 NPY preserving exact {0, 255} levels."""
    npy = _validate_bie_matrix(image_matrix)
    npy_path = Path(_collapse_parent_references(_path(npy_path, ".npy")))
    _validate_non_symlink_ancestors(npy_path, target_kind="file", allow_system_root_links=True)
    _write_standalone(npy_path, _npy_writer(npy), overwrite=overwrite)


def _write_bie_pair(image_matrix, png_path, npy_path=None, *, zoom, png_channels=None):
    """Write paired legacy BIE PNG and uint8 NPY from one BIE/cBIE raster."""
    import matplotlib.image

    zoom = _int(zoom, "zoom", 1)
    npy = _validate_bie_matrix(image_matrix)
    png_writer = _png_saver(
        lambda p: matplotlib.image.imsave(
            p, image_matrix, cmap="gray", format="png", dpi=zoom, vmin=0, vmax=1
        ),
        png_channels,
    )
    capture = _capture_of(png_path)
    if capture is not None:
        capture.receive(npy, png_writer)
        return
    png_path = _path(png_path, ".png")
    npy_path = png_path.with_suffix(".npy") if npy_path is None else _path(npy_path, ".npy")
    _atomic_new_group(
        [
            (png_path, png_writer),
            (npy_path, _npy_writer(npy)),
        ]
    )


def _validate_clusters_npy(npy_matrix, expected_dtype):
    arr = np.asarray(npy_matrix)
    if arr.ndim not in (2, 3) or arr.size == 0:
        raise ValueError(
            f"Clusters raster must be 2D (HW) or 3D (HWC with 3 channels); got shape {arr.shape}"
        )
    if arr.ndim == 3 and arr.shape[-1] != 3:
        raise ValueError(f"Clusters RGB raster must have 3 channels; got shape {arr.shape}")
    _size(arr.shape)
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite values detected in Clusters raster")
    target = _dtype(expected_dtype)
    if target == np.dtype(np.uint8):
        if arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 Clusters raster, got {arr.dtype}")
        return np.ascontiguousarray(arr, dtype=np.uint8)
    return np.ascontiguousarray(_finite_cast(arr, target))


def _write_clusters_npy(npy_matrix, npy_path, *, expected_dtype=np.uint8, overwrite=True):
    """Write a Clusters raster (uint8 HW/HWC or opt-in pre-quantization float64) as NPY."""
    npy = _validate_clusters_npy(npy_matrix, expected_dtype)
    npy_path = Path(_collapse_parent_references(_path(npy_path, ".npy")))
    _validate_non_symlink_ancestors(npy_path, target_kind="file", allow_system_root_links=True)
    _write_standalone(npy_path, _npy_writer(npy), overwrite=overwrite)


def _write_clusters_pair(uint8_matrix, npy_matrix, png_path, npy_path=None, *, expected_dtype=np.uint8):
    """Write paired legacy Clusters PNG (Pillow) and NPY from one rasterization pass."""
    u8 = _validate_clusters_npy(uint8_matrix, np.uint8)
    npy = _validate_clusters_npy(npy_matrix, expected_dtype)

    def _write_pil_png(p):
        raster = np.uint8(u8)
        # Only a trailing single-channel axis: a height or width of 1 is part of the canvas.
        if raster.ndim == 3 and raster.shape[-1] == 1:
            raster = raster[..., 0]
        img = Image.fromarray(raster)
        img.save(p, format="PNG")

    capture = _capture_of(png_path)
    if capture is not None:
        capture.receive(npy, _write_pil_png)
        return
    png_path = _path(png_path, ".png")
    npy_path = png_path.with_suffix(".npy") if npy_path is None else _path(npy_path, ".npy")
    _atomic_new_group(
        [
            (png_path, _write_pil_png),
            (npy_path, _npy_writer(npy)),
        ]
    )


def _validate_encoder_raster(
    raster,
    *,
    expected_layout,
    expected_dtype,
    value_bounds=None,
    integer_exact=False,
    name="encoder",
):
    """Validate an encoder's native raster before NPY/dual serialization.

    Preserves the caller's input object without mutation, enforces shape/layout,
    element limits, finiteness, optional value bounds, and optional exact
    integrality (without rounding or clipping).
    """
    arr = np.asarray(raster)
    if arr.size == 0:
        raise ValueError(f"Empty {name} raster is not supported")
    if (
        arr.dtype.fields is not None
        or arr.dtype.subdtype is not None
        or arr.dtype.kind not in ("u", "i", "f")
    ):
        raise ValueError(f"Unsupported dtype {arr.dtype!r} in {name} raster")
    if expected_layout == "HW":
        if arr.ndim != 2:
            raise ValueError(
                f"{name} raster must be a 2D HW array (got shape {arr.shape})"
            )
    elif expected_layout == "HWC3":
        if arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(
                f"{name} raster must be a 3D HWC array with 3 channels (got shape {arr.shape})"
            )
    else:
        raise ValueError(f"Unsupported expected_layout: {expected_layout!r}")

    _size(arr.shape)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values (NaN or Inf) detected in {name} raster")

    if value_bounds is not None:
        lo, hi = value_bounds
        if np.any(arr < lo) or np.any(arr > hi):
            raise ValueError(
                f"{name} raster values lie outside expected bounds [{lo}, {hi}]"
            )

    if integer_exact and arr.dtype.kind == "f":
        if not np.array_equal(arr, np.trunc(arr)):
            raise ValueError(f"Non-integer values detected in {name} raster")

    target = _dtype(expected_dtype)
    if target == np.dtype(np.uint8):
        if integer_exact:
            return np.ascontiguousarray(arr, dtype=np.uint8)
        if arr.dtype != np.uint8:
            raise ValueError(f"Expected uint8 {name} raster, got {arr.dtype}")
        return np.ascontiguousarray(arr, dtype=np.uint8)
    return np.ascontiguousarray(_finite_cast(arr, target))


def _write_encoder_npy(
    npy_array,
    npy_path,
    *,
    expected_layout,
    expected_dtype,
    value_bounds=None,
    integer_exact=False,
    name="encoder",
    overwrite=True,
):
    """Validate and atomically write a standalone native NPY raster for an encoder."""
    npy = _validate_encoder_raster(
        npy_array,
        expected_layout=expected_layout,
        expected_dtype=expected_dtype,
        value_bounds=value_bounds,
        integer_exact=integer_exact,
        name=name,
    )
    dst = _path(npy_path, ".npy")
    _validate_non_symlink_ancestors(dst, target_kind="file", allow_system_root_links=True)
    _write_standalone(dst, _npy_writer(npy), overwrite=overwrite)


def _write_encoder_pair(
    npy_array,
    png_writer,
    png_path,
    npy_path,
    *,
    expected_layout,
    expected_dtype,
    value_bounds=None,
    integer_exact=False,
    name="encoder",
):
    """Validate and atomically write a paired legacy PNG and native NPY raster."""
    npy = _validate_encoder_raster(
        npy_array,
        expected_layout=expected_layout,
        expected_dtype=expected_dtype,
        value_bounds=value_bounds,
        integer_exact=integer_exact,
        name=name,
    )
    capture = _capture_of(png_path)
    if capture is not None:
        capture.receive(npy, png_writer)
        return
    png_dst = _path(png_path, ".png")
    npy_dst = _path(npy_path, ".npy")
    _validate_non_symlink_ancestors(png_dst, target_kind="file", allow_system_root_links=True)
    _validate_non_symlink_ancestors(npy_dst, target_kind="file", allow_system_root_links=True)
    _atomic_new_group(
        [
            (png_dst, png_writer),
            (npy_dst, _npy_writer(npy)),
        ]
    )


def _diagnostics(u):
    below = int(np.count_nonzero(u < 0.0))
    above = int(np.count_nonzero(u > 1.0))
    clipped = below + above
    cells = int(u.size)
    return {
        "cells": cells,
        "below_zero": below,
        "above_one": above,
        "exact_zero": int(np.count_nonzero(u == 0.0)),
        "exact_one": int(np.count_nonzero(u == 1.0)),
        "clipped_count": clipped,
        "clipped_fraction": float(clipped / cells) if cells else 0.0,
        "scope": "all native raster cells; no support mask inferred",
    }


def _represent(u, representation, *, dtype=None):
    if representation == "normalized":
        out_dtype = _float_dtype(dtype, default=np.float32)
        return _finite_cast(u, out_dtype)
    if representation == "clipped":
        out_dtype = _float_dtype(dtype, default=np.float32)
        return _finite_cast(np.clip(u, 0.0, 1.0), out_dtype)
    if representation == "quantized":
        if dtype is not None and _dtype(dtype) != np.dtype(np.uint8):
            raise ValueError("representation='quantized' always produces uint8")
        return np.rint(np.clip(u, 0.0, 1.0) * 255.0).astype(np.uint8)
    raise ValueError(
        f"Unknown scalar representation {representation!r}; "
        "expected 'raw', 'normalized', 'clipped', or 'quantized'"
    )


def _resolve_scale(bounds):
    if isinstance(bounds, RasterScale):
        return bounds
    return RasterScale.from_bounds(bounds)


class RasterScale:
    """Optional declarative scalar bounds learned exclusively from TRAIN rasters.

    Provides explicit transformations matching the FINAL-R03 representation family
    without importing or executing historical experimental adapters:
    - ``representation='raw'``: original finite scalar raster (optional float32/float64 cast).
    - ``representation='normalized'`` (F0 profile): ``(z - a) / (b - a)`` without clipping
      (default ``float32``, optional ``float64``).
    - ``representation='clipped'`` (F1 profile): ``clip((z - a) / (b - a), 0, 1)``
      (default ``float32``, optional ``float64``).
    - ``representation='quantized'`` (P8 profile): ``rint(clip(u, 0, 1) * 255)`` as ``uint8``
      using float64 ties-to-even rounding.

    ``RasterScale`` is an optional utility; simple native exports and ``uint8``
    PNG/NPY conversions do not require it. ``transform`` never refits bounds.
    """

    def __init__(self):
        self._bounds = None

    @property
    def bounds(self):
        if self._bounds is None:
            raise RuntimeError("Fit RasterScale or supply bounds via from_bounds() before use")
        return self._bounds

    @classmethod
    def from_bounds(cls, bounds):
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError("bounds must be a 2-element tuple or list (a, b)")
        a, b = (_real(v, "bound") for v in bounds)
        if b <= a or not math.isfinite(b - a):
            raise ValueError(
                f"Bounds must be finite with finite (b - a) > 0; got ({a}, {b})"
            )
        obj = cls()
        obj._bounds = (a, b)
        return obj

    def fit(self, rasters, *, layout="HW"):
        """Fit global scalar bounds (a, b) strictly on caller-supplied TRAIN rasters."""
        self._bounds = None
        a = _scalar(rasters, layout)
        self._bounds = self.from_bounds((float(a.min()), float(a.max()))).bounds
        return self

    def fit_files(self, train_paths):
        """Fit global scalar bounds from a stream of TRAIN scalar HW NPY files."""
        self._bounds = None
        lo, hi = math.inf, -math.inf
        count = 0
        for path in train_paths:
            a, _ = _read_npy(path, "HW")
            lo = min(lo, float(a.min()))
            hi = max(hi, float(a.max()))
            count += 1
        if count == 0:
            raise ValueError("No TRAIN raster paths supplied to fit_files")
        self._bounds = self.from_bounds((lo, hi)).bounds
        return self

    def to_dict(self):
        return {
            "schema_version": _SCHEMA,
            "kind": "scalar_minmax",
            "bounds": list(self.bounds),
        }

    @classmethod
    def from_dict(cls, state):
        if (
            not isinstance(state, dict)
            or set(state) != {"schema_version", "kind", "bounds"}
            or type(state["schema_version"]) is not int
            or state["schema_version"] != _SCHEMA
            or state["kind"] != "scalar_minmax"
        ):
            raise ValueError("Unsupported or malformed RasterScale state dictionary")
        return cls.from_bounds(state["bounds"])

    def _normalized(self, rasters, layout):
        a, b = self.bounds
        z = _scalar(rasters, layout).astype(np.float64, copy=False)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            u = (z - a) / (b - a)
        if not np.isfinite(u).all():
            raise ValueError("Non-finite normalized raster computed before clipping/rounding")
        return u

    def transform(
        self,
        rasters,
        *,
        layout="HW",
        representation="normalized",
        dtype=None,
        return_diagnostics=False,
    ):
        """Transform scalar rasters using frozen bounds (never refits).

        Parameters
        ----------
        rasters : array-like
            2D (``layout='HW'``) or 3D (``layout='NHW'``) finite numeric raster(s).
        layout : {'HW', 'NHW'}, default='HW'
            Explicit input layout.
        representation : {'raw', 'normalized', 'clipped', 'quantized'}, default='normalized'
            Target representation. ``'normalized'`` corresponds to FINAL-R03 F0,
            ``'clipped'`` to F1, and ``'quantized'`` to P8.
        dtype : numpy.dtype or None, optional
            Precision control. Defaults to preserving input dtype for ``'raw'``,
            ``float32`` for ``'normalized'`` and ``'clipped'`` (``float64`` also
            supported), and ``uint8`` for ``'quantized'``.
        return_diagnostics : bool, default=False
            If True, also return global exceedance/clipping counts.
        """
        return_diagnostics = _flag(return_diagnostics, "return_diagnostics")
        if representation == "raw":
            raw = _scalar(rasters, layout)
            out = raw if dtype is None else _finite_cast(raw, dtype)
            if not return_diagnostics:
                return out
            u = self._normalized(rasters, layout)
            return out, _diagnostics(u)
        if representation not in ("normalized", "clipped", "quantized"):
            raise ValueError(
                f"Unknown scalar representation {representation!r}; "
                "expected 'raw', 'normalized', 'clipped', or 'quantized'"
            )
        u = self._normalized(rasters, layout)
        out = _represent(u, representation, dtype=dtype)
        if not return_diagnostics:
            return out
        return out, _diagnostics(u)

    def inverse_transform(
        self,
        values,
        *,
        layout="HW",
        representation="normalized",
        dtype=np.float64,
    ):
        """Reconstruct approximate original-scale scalar values from a scaled raster.

        Notes
        -----
        This reverses only the affine scale ``(a, b)``. It cannot recover
        information lost to clipping, 8-bit quantization (in-range error up to
        ``(b - a) / 510``), colormaps, or tabular-to-image encoding (IMG2TAB-01).
        """
        a, b = self.bounds
        out_dtype = _float_dtype(dtype, default=np.float64)
        arr = _scalar(values, layout)
        if representation in ("normalized", "clipped"):
            if arr.dtype.kind != "f":
                raise ValueError(
                    f"representation={representation!r} requires float32/float64 input"
                )
            u = arr.astype(np.float64, copy=False)
        elif representation == "quantized":
            if arr.dtype != np.uint8:
                raise ValueError("representation='quantized' requires uint8 input")
            u = arr.astype(np.float64) / 255.0
        else:
            raise ValueError(
                f"Unsupported inverse_transform representation {representation!r}"
            )
        with np.errstate(over="ignore", invalid="ignore"):
            rec = a + u * (b - a)
        if not np.isfinite(rec).all():
            raise ValueError("Non-finite values produced during scale inverse_transform")
        return _finite_cast(rec, out_dtype)


def _apply_channel_layout(a, layout, *, output_layout=None, channels=None, drop_opaque_alpha=False):
    drop_opaque_alpha = _flag(drop_opaque_alpha, "drop_opaque_alpha")
    if output_layout is not None and output_layout not in ("HW", "HWC", "CHW"):
        raise ValueError(f"output_layout must be 'HW', 'HWC', or 'CHW' (got {output_layout!r})")
    if layout == "HW":
        a = a[..., None]
    elif layout == "CHW":
        a = np.moveaxis(a, 0, -1)
    if drop_opaque_alpha:
        if a.shape[-1] != 4 or a.dtype != np.uint8 or not np.all(a[..., 3] == 255):
            raise ValueError(
                "drop_opaque_alpha=True is only permitted for fully opaque uint8 RGBA images (alpha == 255)"
            )
        a = a[..., :3]
    if channels is not None:
        channels = _int(channels, "channels", 1)
        if channels not in (1, 3, 4):
            raise ValueError(f"channels must be 1, 3, or 4 (got {channels})")
        if a.shape[-1] == 1 and channels == 3:
            _size((*a.shape[:2], 3))
            a = np.repeat(a, 3, axis=-1)
        elif a.shape[-1] != channels:
            raise ValueError(
                f"Cannot convert {a.shape[-1]} channels to {channels}; "
                "implicit luminance conversion or alpha removal is forbidden"
            )
    if output_layout is None:
        target = "HWC" if (layout == "HW" and a.shape[-1] > 1) else layout
    else:
        target = output_layout
    if target == "HW" and a.shape[-1] != 1:
        raise ValueError(
            "output_layout='HW' requires a single-channel image; "
            "no implicit RGB/RGBA-to-grayscale conversion is performed"
        )
    return a, target


def save_raster(
    raster,
    destination,
    *,
    layout=None,
    representation="raw",
    scale=None,
    dtype=None,
    metadata=False,
    overwrite=False,
):
    """Save an explicit numeric raster to ``.npy`` or a compatible ``uint8`` ``.png``.

    Parameters
    ----------
    raster : array-like
        Finite numeric array (``uint8``, ``float32``, or ``float64``).
    destination : str or Path
        Target ``.npy`` or ``.png`` path. Parent directory must already exist.
    layout : {'HW', 'HWC', 'CHW'} or None, optional
        Explicit layout (only 2D ``'HW'`` is inferred automatically).
    representation : {'raw', 'normalized', 'clipped', 'quantized'}, default='raw'
        ``'raw'`` preserves dtype unless ``dtype`` is specified. Other modes
        require an explicit ``RasterScale`` and scalar ``'HW'`` input.
    scale : RasterScale or None, optional
        Required for ``'normalized'``, ``'clipped'``, and ``'quantized'``; forbidden for ``'raw'``.
    dtype : numpy.dtype or None, optional
        Explicit output dtype (e.g. ``np.float32`` or ``np.float64`` for ``'raw'``,
        ``'normalized'``, ``'clipped'``; ``np.uint8`` for ``'quantized'``).
    metadata : bool, default=False
        If True, write a companion JSON sidecar ``<destination>.json``.
    overwrite : bool, default=False
        Protect existing files by default.
    """
    path = _path(destination)
    a = _array(raster)
    layout = _layout(a.shape, layout)
    details = {
        "source_shape": list(a.shape),
        "source_layout": layout,
        "source_dtype": a.dtype.str,
    }
    if representation == "raw":
        if scale is not None:
            raise ValueError("representation='raw' cannot be combined with scale")
        if dtype is not None:
            a = _finite_cast(a, dtype)
    else:
        if not isinstance(scale, RasterScale) or layout != "HW":
            raise ValueError(
                "Controlled scalar representations require a RasterScale and scalar 'HW' input"
            )
        a, diagnostics = scale.transform(
            a,
            layout="HW",
            representation=representation,
            dtype=dtype,
            return_diagnostics=True,
        )
        details.update(
            {
                "scale": scale.to_dict(),
                "diagnostics": diagnostics,
                "rounding": "nearest_ties_even" if representation == "quantized" else None,
                "clipping": representation in ("clipped", "quantized"),
            }
        )

    suffix = path.suffix.lower()
    if suffix == ".npy":
        writer = _npy_writer(np.ascontiguousarray(a))
    elif suffix == ".png":
        a = _png_pixels(a, layout)
        layout = "HW" if a.ndim == 2 else "HWC"
        writer = _png_writer(a)
        details.update({"png_bit_depth": 8, "png_mode": _png_mode(a)})
    else:
        raise ValueError(f"Output path must have extension '.png' or '.npy' (got {path})")

    return _emit(
        path,
        writer,
        metadata=metadata,
        record=_metadata(a, layout, representation, **details),
        overwrite=overwrite,
    )


def png_to_npy(
    source,
    destination=None,
    *,
    normalized=False,
    dtype=None,
    bounds=None,
    channels=None,
    output_layout=None,
    drop_opaque_alpha=False,
    metadata=False,
    overwrite=False,
):
    """Convert an 8-bit PNG (``L``, ``RGB``, or ``RGBA``) to an NPY array.

    Default behavior preserves exact decoded ``uint8`` pixels, channels, alpha,
    and native layout (``HW`` for ``L``, ``HWC`` for ``RGB``/``RGBA``).

    For floating-point reconstruction from a linear-quantized grayscale ``L`` PNG,
    pass explicit ``bounds=(a, b)`` (or a ``RasterScale``) and target ``dtype``.
    This uses the exact same affine inverse (``RasterScale.inverse_transform``)
    verified by ``npy_to_png(..., mode='linear', exact=True)``: for arbitrary
    floating-point rasters it is approximate (in-range error ``<= (b - a) / 510``);
    for rasters accepted with ``exact=True`` it reproduces numerically equal
    values in the original dtype (numerical value equality does not imply PNG
    byte/metadata identity). Colormapped RGB/RGBA PNGs (e.g. ``viridis``) are
    rejected for ``bounds`` reconstruction because colormaps are not invertible
    to scalar rasters.
    """
    normalized = _flag(normalized, "normalized")
    if normalized and bounds is not None:
        raise ValueError("Specify either normalized=True or bounds=(a, b), not both")

    src = _path(source, ".png")
    dst = _path(destination if destination is not None else src.with_suffix(".npy"), ".npy")
    _different_paths(src, dst)

    a, layout = _read_png(src)
    source_mode = _png_mode(a)

    if bounds is not None:
        if source_mode != "L":
            raise ValueError(
                f"Linear scalar reconstruction with bounds requires an 8-bit grayscale 'L' PNG "
                f"(got mode={source_mode!r}); colormapped RGB/RGBA PNGs cannot be inverted to scalar values"
            )
        scale = _resolve_scale(bounds)
        out_dtype = _float_dtype(dtype, default=np.float64)
        a = scale.inverse_transform(a, layout="HW", representation="quantized", dtype=out_dtype)
        a, target = _apply_channel_layout(
            a,
            "HW",
            output_layout=output_layout,
            channels=channels,
            drop_opaque_alpha=drop_opaque_alpha,
        )
        if target == "HW":
            a = a[..., 0]
        elif target == "CHW":
            a = np.moveaxis(a, -1, 0)
        a = np.ascontiguousarray(a)
        lo, hi = scale.bounds
        record = _metadata(
            a,
            target,
            "reconstructed_linear",
            approximate=True,
            scale=scale.to_dict(),
            divisor=255,
            max_in_range_quantization_error=float((hi - lo) / 510.0),
            source_png_bit_depth=8,
            source_png_mode=source_mode,
        )
        return _emit(dst, _npy_writer(a), metadata=metadata, record=record, overwrite=overwrite)

    a, target = _apply_channel_layout(
        a,
        layout,
        output_layout=output_layout,
        channels=channels,
        drop_opaque_alpha=drop_opaque_alpha,
    )
    if normalized:
        out_dtype = _float_dtype(dtype, default=np.float32)
        a = _finite_cast(a.astype(np.float64) / 255.0, out_dtype)
        rep = "normalized_pixels"
        divisor = 255
    else:
        if dtype is not None and _dtype(dtype) != np.dtype(np.uint8):
            raise ValueError(
                "Raw PNG->NPY conversion preserves uint8 pixels; "
                "pass normalized=True or explicit bounds=(a, b) for floating-point output"
            )
        rep = "decoded_pixels"
        divisor = None

    if target == "HW":
        a = a[..., 0]
    elif target == "CHW":
        a = np.moveaxis(a, -1, 0)
    a = np.ascontiguousarray(a)

    return _emit(
        dst,
        _npy_writer(a),
        metadata=metadata,
        record=_metadata(
            a,
            target,
            rep,
            divisor=divisor,
            source_png_bit_depth=8,
            source_png_mode=source_mode,
        ),
        overwrite=overwrite,
    )


def npy_to_png(
    source,
    destination=None,
    *,
    layout=None,
    mode="pixels",
    bounds=None,
    out_of_range="error",
    cmap=None,
    exact=False,
    metadata=False,
    overwrite=False,
):
    """Convert an NPY raster to an 8-bit PNG with explicit precision/clipping policy.

    Modes
    -----
    - ``mode='pixels'`` (default): lossless writing of ``uint8`` arrays
      (``HW``, ``HWC``, or ``CHW`` with 1, 3, or 4 channels). Rejects floating-point
      inputs so no silent autoscaling or clipping occurs.
    - ``mode='linear'``: explicit linear quantization of a scalar ``HW`` raster
      against ``bounds=(a, b)`` (or a ``RasterScale``) to 8-bit grayscale ``L`` PNG.
      ``out_of_range='error'`` (default) rejects out-of-bounds values;
      ``out_of_range='clip'`` enables explicit clipping.
      Pass ``exact=True`` to require strict numerical round-trip equality in the
      source dtype using the exact same inverse affine transformation as
      ``png_to_npy(..., bounds=bounds, dtype=source_dtype)`` (for integer inputs
      such as ``uint8``, comparison is performed in ``float64`` without integer
      truncation so fractional losses cannot be masked). Clipping is forbidden
      when ``exact=True``. Numerical value equality does not imply PNG file-byte
      or metadata identity, nor scalar recovery from colormaps.
    - ``mode='legacy'``: visual-only matplotlib ``imsave`` with an explicit ``cmap``
      and per-image autoscale; emits a ``UserWarning`` and is not numerically
      invertible.
    """
    exact = _flag(exact, "exact")

    src = _path(source, ".npy")
    dst = _path(destination if destination is not None else src.with_suffix(".png"), ".png")
    _different_paths(src, dst)
    a, layout = _read_npy(src, layout)

    if out_of_range not in ("error", "clip"):
        raise ValueError(f"out_of_range must be 'error' or 'clip' (got {out_of_range!r})")

    if mode == "pixels":
        if bounds is not None or cmap is not None or out_of_range != "error":
            raise ValueError(
                "mode='pixels' does not accept bounds, cmap, or out_of_range='clip'"
            )
        q = _png_pixels(a, layout)
        record = _metadata(
            q,
            "HW" if q.ndim == 2 else "HWC",
            "decoded_pixels",
            exact=True,
            exactness_criterion="decoded_uint8_pixels_equal",
            exactness_scope="decoded pixels only; PNG file bytes/metadata are not preserved",
            png_bit_depth=8,
            png_mode=_png_mode(q),
            source_shape=list(a.shape),
            source_layout=layout,
            source_dtype=a.dtype.str,
        )
        writer = _png_writer(q)
    elif mode == "linear":
        if layout != "HW" or bounds is None or cmap is not None:
            raise ValueError(
                "mode='linear' requires scalar 'HW' layout, explicit bounds (or RasterScale), and cmap=None"
            )
        if exact and out_of_range == "clip":
            raise ValueError("exact=True cannot be combined with out_of_range='clip'")
        scale = _resolve_scale(bounds)
        u = scale._normalized(a, "HW")
        diag = _diagnostics(u)
        if out_of_range == "error" and (diag["below_zero"] or diag["above_one"]):
            raise ValueError(
                f"Raster has {diag['clipped_count']} value(s) outside declared bounds "
                f"{scale.bounds}; set out_of_range='clip' to clip explicitly"
            )
        q = _represent(u, "quantized")
        if exact:
            if a.dtype.kind == "f":
                reconstructed = scale.inverse_transform(
                    q, layout="HW", representation="quantized", dtype=a.dtype
                )
                exact_match = bool(np.array_equal(reconstructed, a))
                max_abs_err = float(
                    np.max(
                        np.abs(
                            reconstructed.astype(np.float64) - a.astype(np.float64)
                        )
                    )
                )
            else:
                # Compare integer inputs in float64 without integer truncation so
                # fractional quantization error can never be masked.
                reconstructed_f64 = scale.inverse_transform(
                    q, layout="HW", representation="quantized", dtype=np.float64
                )
                source_f64 = a.astype(np.float64)
                exact_match = bool(np.array_equal(reconstructed_f64, source_f64))
                max_abs_err = float(np.max(np.abs(reconstructed_f64 - source_f64)))
            if not exact_match:
                raise ValueError(
                    f"Raster is not exactly reconstructible in original dtype {a.dtype} "
                    f"from 8-bit PNG quantization with bounds={scale.bounds} "
                    f"(max absolute reconstruction error={max_abs_err:.6g})"
                )
        lo, hi = scale.bounds
        record = _metadata(
            q,
            "HW",
            "quantized",
            exact=exact,
            exactness_criterion="roundtrip_equal_in_source_dtype" if exact else None,
            exactness_scope=(
                "numerical values only; PNG file bytes/metadata are not preserved "
                "and colormaps are not invertible"
            ),
            scale=scale.to_dict(),
            diagnostics=diag,
            clipping_policy=out_of_range,
            rounding="nearest_ties_even",
            max_theoretical_in_range_error=float((hi - lo) / 510.0),
            png_bit_depth=8,
            png_mode="L",
            source_shape=list(a.shape),
            source_layout=layout,
            source_dtype=a.dtype.str,
        )
        writer = _png_writer(q)
    elif mode == "legacy":
        if (
            layout != "HW"
            or bounds is not None
            or not isinstance(cmap, str)
            or out_of_range != "error"
            or exact
        ):
            raise ValueError(
                "mode='legacy' requires scalar 'HW' layout, an explicit matplotlib cmap, "
                "bounds=None, out_of_range='error', and exact=False"
            )
        import matplotlib.pyplot as plt

        if cmap not in plt.colormaps():
            raise ValueError(f"Unknown matplotlib colormap: {cmap!r}")
        warnings.warn(
            "mode='legacy' applies per-image autoscale and a colormap; "
            "the resulting PNG is visual-only and not numerically invertible",
            UserWarning,
            stacklevel=2,
        )
        writer = lambda p: plt.imsave(p, a, cmap=cmap, format="png")
        record = {
            "schema_version": _SCHEMA,
            "producer": "TINTOlib.utils.image_io",
            "representation": "legacy_visualization",
            "layout": "HWC",
            "shape": [*a.shape, 4],
            "dtype": np.dtype(np.uint8).str,
            "source_layout": "HW",
            "source_shape": list(a.shape),
            "source_dtype": a.dtype.str,
            "png_mode": "RGBA",
            "png_bit_depth": 8,
            "cmap": cmap,
            "autoscale": "per_image",
            "origin": plt.rcParams["image.origin"],
            "source_bounds": [float(a.min()), float(a.max())],
            "metadata_scope": "visual representation; not reversible",
        }
    else:
        raise ValueError(
            f"Unsupported mode {mode!r}; expected 'pixels', 'linear', or 'legacy'"
        )

    return _emit(dst, writer, metadata=metadata, record=record, overwrite=overwrite)


class _DestinationSecurityError(ValueError):
    """Internal subclass of ValueError for symlink/confinement security rejections."""


def _is_authenticated_darwin_root_symlink(comp: Path) -> bool:
    """Allow strictly the standard macOS root system symlinks (/tmp, /var, /etc -> /private/...)."""
    if sys.platform != "darwin":
        return False
    if comp.parent != Path("/") or comp.name not in ("tmp", "var", "etc"):
        return False
    if not comp.is_symlink():
        return False
    expected_private = Path("/private") / comp.name
    try:
        link_target = os.readlink(comp)
        if os.path.normpath(os.path.join("/", link_target)) != str(expected_private):
            return False
        if expected_private.is_symlink() or not expected_private.is_dir():
            return False
        return comp.resolve(strict=True) == expected_private.resolve(strict=True)
    except OSError:
        return False


def _validate_non_symlink_ancestors(
    raw_path: Path,
    *,
    target_kind: str = "dir",
    allow_system_root_links: bool = True,
):
    """Validate every prefix component of a path from root downward without early break."""
    if target_kind not in ("dir", "file"):
        raise ValueError(f"Unsupported target_kind: {target_kind!r}")
    raw_path_obj = Path(os.fspath(raw_path))
    if ".." in raw_path_obj.parts:
        raise _DestinationSecurityError(
            f"Refusing parent-traversal component '..' in destination path: {raw_path}"
        )
    abs_lex = Path(os.path.abspath(os.fspath(raw_path_obj)))
    parts = abs_lex.parts
    if not parts:
        raise _DestinationSecurityError(f"Invalid empty destination path: {raw_path}")

    cur = Path(parts[0])
    for idx in range(1, len(parts)):
        cur = cur / parts[idx]
        is_last = idx == len(parts) - 1
        if not os.path.lexists(cur):
            continue
        is_darwin_sys_link = (
            not is_last
            and allow_system_root_links
            and _is_authenticated_darwin_root_symlink(cur)
        )
        if cur.is_symlink() and not is_darwin_sys_link:
            role = "destination path" if is_last else "destination path ancestor"
            raise _DestinationSecurityError(f"Refusing symlink in {role}: {cur}")
        if is_last:
            if target_kind == "dir" and not cur.is_dir():
                raise _DestinationSecurityError(
                    f"destination_dir must be a regular directory path: {raw_path}"
                )
            if target_kind == "file" and not cur.is_file():
                raise _DestinationSecurityError(
                    f"Destination file path must be a regular file path: {raw_path}"
                )
        elif not cur.is_dir():
            raise _DestinationSecurityError(
                f"Destination ancestor is not a directory: {cur}"
            )
    return abs_lex


def _validate_dest_relpath(
    dst_root: Path,
    rel_dst: Path,
    *,
    metadata: bool = False,
    require_regular_file: bool = False,
):
    """Check every component of ``dst_root / rel_dst`` (and sidecar) for symlinks & confinement."""
    if rel_dst.is_absolute() or ".." in rel_dst.parts:
        raise _DestinationSecurityError(f"Unsafe relative destination path: {rel_dst}")

    cur = dst_root
    for idx, part in enumerate(rel_dst.parts):
        cur = cur / part
        is_last = idx == len(rel_dst.parts) - 1
        if os.path.lexists(cur):
            if cur.is_symlink():
                raise _DestinationSecurityError(
                    f"Refusing symlink in destination {'file' if is_last else 'subdirectory'}: {cur}"
                )
            if is_last and require_regular_file and not cur.is_file():
                raise _DestinationSecurityError(
                    f"Destination file path must be a regular file path: {cur}"
                )

    dst_path = dst_root / rel_dst
    resolved_parent = dst_path.parent.resolve(strict=False)
    resolved_dst = dst_path.resolve(strict=False)
    if resolved_parent != dst_root and not resolved_parent.is_relative_to(dst_root):
        raise _DestinationSecurityError(
            f"Destination subdirectory escapes destination_dir root: {dst_path.parent}"
        )
    if not resolved_dst.is_relative_to(dst_root):
        raise _DestinationSecurityError(
            f"Destination path escapes destination_dir root: {dst_path}"
        )

    if metadata:
        meta_path = Path(str(dst_path) + ".json")
        if os.path.lexists(meta_path):
            if meta_path.is_symlink():
                raise _DestinationSecurityError(
                    f"Refusing symlink destination metadata path: {meta_path}"
                )
        resolved_meta = meta_path.resolve(strict=False)
        if not resolved_meta.is_relative_to(dst_root):
            raise _DestinationSecurityError(
                f"Destination metadata path escapes destination_dir root: {meta_path}"
            )
    return dst_path


def _discover_source_files(src_root, source_ext, *, recursive):
    discovered = []
    ignored_count = 0

    def _walk(current_dir):
        nonlocal ignored_count
        entries = sorted(current_dir.iterdir(), key=lambda p: p.name)
        for entry in entries:
            if entry.is_symlink():
                ignored_count += 1
                continue
            if entry.is_dir():
                if recursive:
                    _walk(entry)
                continue
            if entry.is_file():
                if entry.suffix.lower() == source_ext:
                    rel = entry.relative_to(src_root)
                    discovered.append((rel, entry))
                else:
                    ignored_count += 1

    _walk(src_root)
    discovered.sort(key=lambda item: item[0].as_posix())
    return discovered, ignored_count


def convert_images(
    source_dir,
    destination_dir,
    *,
    target_format,
    recursive=False,
    overwrite=False,
    metadata=False,
    stop_on_error=False,
    max_files=None,
    manifest=False,
    **convert_kwargs,
):
    """Batch-convert a directory (and optional subdirectories) between PNG and NPY.

    Preserves relative paths, directory hierarchy, stems, and deterministic order.
    Never modifies or removes source files, and ignores files whose extension
    does not match the selected source format.

    Parameters
    ----------
    source_dir : str or Path
        Existing directory containing source images.
    destination_dir : str or Path
        Output root directory (created if missing after pre-flight validation).
    target_format : {'npy', 'png'}
        Explicit destination format: ``'npy'`` converts ``.png -> .npy``;
        ``'png'`` converts ``.npy -> .png``.
    recursive : bool, default=False
        If True, traverse subdirectories while preserving relative paths.
    overwrite : bool, default=False
        Protect existing destination files by default (pre-flight ``FileExistsError``).
    metadata : bool, default=False
        Emit per-file ``.json`` metadata sidecars.
    stop_on_error : bool, default=False
        If True, re-raise on the first per-file conversion error; if False,
        record errors in the returned report and continue with remaining files.
    max_files : int or None, optional
        Optional upper bound on discovered source files.
    manifest : bool or str or Path, default=False
        If True, writes ``conversion_report.json`` in ``destination_dir``. If a
        path is provided, writes the JSON report to that exact path.
    **convert_kwargs
        Forwarded to ``png_to_npy`` or ``npy_to_png`` (e.g. ``mode='linear'``,
        ``bounds=(a, b)``, ``out_of_range='clip'``, ``layout='HWC'``,
        ``normalized=True``, ``dtype=np.float32``).

    Returns
    -------
    dict
        Deterministic conversion report with counts, per-file records, and errors.
    """
    recursive = _flag(recursive, "recursive")
    overwrite = _flag(overwrite, "overwrite")
    metadata = _flag(metadata, "metadata")
    stop_on_error = _flag(stop_on_error, "stop_on_error")
    if max_files is not None:
        max_files = _int(max_files, "max_files", 1)

    if target_format not in ("npy", "png"):
        raise ValueError(
            f"target_format must be explicitly 'npy' or 'png' (got {target_format!r})"
        )
    source_ext = ".png" if target_format == "npy" else ".npy"
    target_ext = ".npy" if target_format == "npy" else ".png"
    converter = png_to_npy if target_format == "npy" else npy_to_png

    for forbidden_kw in ("overwrite", "metadata", "source", "destination"):
        if forbidden_kw in convert_kwargs:
            raise TypeError(
                f"Pass {forbidden_kw!r} as an explicit convert_images argument, not in convert_kwargs"
            )

    src_root = _path(source_dir)
    if not src_root.is_dir():
        raise FileNotFoundError(f"source_dir must be an existing directory: {src_root}")
    src_root = src_root.resolve()

    dst_raw = _path(destination_dir)
    _validate_non_symlink_ancestors(dst_raw, target_kind="dir")
    dst_root = dst_raw.resolve()

    if recursive and dst_root != src_root and dst_root.is_relative_to(src_root):
        raise ValueError(
            "destination_dir cannot be nested inside source_dir when recursive=True"
        )

    discovered, ignored_count = _discover_source_files(
        src_root, source_ext, recursive=recursive
    )
    if max_files is not None and len(discovered) > max_files:
        raise ValueError(
            f"Discovered {len(discovered)} files, exceeding max_files={max_files}"
        )

    manifest_path = None
    manifest_raw = None
    manifest_is_implicit = False
    if isinstance(manifest, (bool, np.bool_)):
        if bool(manifest):
            manifest_is_implicit = True
            manifest_path = _validate_dest_relpath(
                dst_root,
                Path("conversion_report.json"),
                metadata=False,
                require_regular_file=True,
            )
    elif manifest is not None:
        manifest_raw = _path(manifest, ".json")
        _validate_non_symlink_ancestors(manifest_raw, target_kind="file")
        manifest_path = manifest_raw.resolve()
    else:
        raise TypeError("manifest must be a bool or a .json path")

    # Pre-flight symlink, confinement, collision, and overwrite validation before any writes.
    plan = []
    seen_targets = {}
    for rel_src, src_path in discovered:
        rel_dst = rel_src.with_suffix(target_ext)
        dst_path = _validate_dest_relpath(dst_root, rel_dst, metadata=metadata)
        if dst_path.resolve() == src_path.resolve():
            raise ValueError(f"Source and destination collide: {src_path}")
        norm_key = rel_dst.as_posix().lower()
        if norm_key in seen_targets:
            raise ValueError(
                f"Destination path collision: {seen_targets[norm_key]} and "
                f"{rel_src.as_posix()} both map to {rel_dst.as_posix()}"
            )
        seen_targets[norm_key] = rel_src.as_posix()
        if not overwrite:
            if os.path.lexists(dst_path):
                raise FileExistsError(
                    f"Destination file already exists (overwrite=False): {dst_path}"
                )
            if metadata:
                meta_path = Path(str(dst_path) + ".json")
                if os.path.lexists(meta_path):
                    raise FileExistsError(
                        f"Destination metadata file already exists (overwrite=False): {meta_path}"
                    )
        plan.append((rel_src, src_path, rel_dst, dst_path))

    if manifest_path is not None:
        if not overwrite and os.path.lexists(manifest_path):
            raise FileExistsError(
                f"Manifest file already exists (overwrite=False): {manifest_path}"
            )
        manifest_key = str(manifest_path).lower()
        for _, _, _, dst_path in plan:
            if str(dst_path.resolve()).lower() == manifest_key or (
                metadata and str((Path(str(dst_path) + ".json")).resolve()).lower() == manifest_key
            ):
                raise ValueError(f"Manifest path collides with output file: {manifest_path}")

    records = []
    errors = []
    converted_count = 0

    for idx, (rel_src, src_path, rel_dst, dst_path) in enumerate(plan):
        # Re-check symlink & confinement right before directory prep/writing
        # (detects ordinary tree mutations; never swallowed by stop_on_error=False).
        _validate_non_symlink_ancestors(dst_raw, target_kind="dir")
        if dst_raw.resolve(strict=False) != dst_root:
            raise _DestinationSecurityError(
                f"Destination root changed unexpectedly: {dst_raw}"
            )
        _validate_dest_relpath(dst_root, rel_dst, metadata=metadata)
        try:
            dst_path.parent.mkdir(parents=True, exist_ok=True)
            converter(
                src_path,
                dst_path,
                metadata=metadata,
                overwrite=overwrite,
                **convert_kwargs,
            )
            converted_count += 1
            records.append(
                {
                    "index": idx,
                    "relative_source": rel_src.as_posix(),
                    "relative_destination": rel_dst.as_posix(),
                    "source": str(src_path),
                    "destination": str(dst_path),
                    "status": "ok",
                    "error_type": None,
                    "error": None,
                }
            )
        except _DestinationSecurityError:
            raise
        except Exception as exc:
            if stop_on_error:
                raise
            entry = {
                "index": idx,
                "relative_source": rel_src.as_posix(),
                "relative_destination": rel_dst.as_posix(),
                "source": str(src_path),
                "destination": str(dst_path),
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            records.append(entry)
            errors.append(entry)

    report = {
        "schema_version": _SCHEMA,
        "source_dir": str(src_root),
        "destination_dir": str(dst_root),
        "source_format": source_ext.lstrip("."),
        "target_format": target_format,
        "recursive": recursive,
        "overwrite": overwrite,
        "metadata": metadata,
        "total_discovered": len(plan),
        "converted_count": converted_count,
        "error_count": len(errors),
        "ignored_count": ignored_count,
        "records": records,
        "errors": errors,
    }

    if manifest_path is not None:
        if manifest_is_implicit:
            _validate_non_symlink_ancestors(dst_raw, target_kind="dir")
            if dst_raw.resolve(strict=False) != dst_root:
                raise _DestinationSecurityError(
                    f"Destination root changed unexpectedly: {dst_raw}"
                )
            _validate_dest_relpath(
                dst_root,
                Path("conversion_report.json"),
                metadata=False,
                require_regular_file=True,
            )
        else:
            _validate_non_symlink_ancestors(manifest_raw, target_kind="file")
            if manifest_raw.resolve(strict=False) != manifest_path:
                raise _DestinationSecurityError(
                    f"Manifest path changed unexpectedly: {manifest_raw}"
                )
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_group([(manifest_path, _json_writer(report))], overwrite=overwrite)

    return report


def _gray_from_rgba(a, layout):
    """Reduce an opaque uint8 RGBA image with R=G=B to one channel; pass one channel through."""
    axis = {"HWC": -1, "CHW": 0}.get(layout)
    if axis is None or a.shape[axis] == 1:
        return a, layout
    if a.shape[axis] != 4 or a.dtype != np.uint8:
        raise ValueError(
            "gray_from_rgba=True needs a single-channel image or a uint8 RGBA one "
            f"(got {a.shape[axis]} channels, {a.dtype})"
        )
    red, green, blue, alpha = np.moveaxis(a, axis, 0)
    if not np.all(alpha == 255):
        raise ValueError("gray_from_rgba=True needs a fully opaque image (alpha == 255)")
    if not (np.array_equal(red, green) and np.array_equal(red, blue)):
        raise ValueError("gray_from_rgba=True needs equal R, G and B channels")
    return red, "HW"


def load_image(
    path,
    *,
    layout=None,
    output_layout=None,
    channels=None,
    divisor=None,
    dtype=None,
    drop_opaque_alpha=False,
    padding=(0, 0),
    value_range=None,
    gray_from_rgba=False,
):
    """Explicitly load a single PNG or NPY image as a contiguous NumPy array.

    Raw values, dtype, and native channels are preserved by default. Any
    scaling (``divisor``), channel replication (``channels=3`` from 1-channel),
    opaque alpha removal (``drop_opaque_alpha=True``), layout transposition
    (``output_layout='CHW'``), or zero-valued bottom/right ``padding`` must be
    requested explicitly. ``value_range`` validates without clipping.

    ``gray_from_rgba=True`` first reduces an opaque uint8 RGBA image with equal R, G
    and B, such as the gray PNG files of the encoders, to its single channel. The
    result is that of loading the same image in mode ``L``, shape ``(H, W)`` by
    default. Images that already have one channel do not change, so both kinds can be
    read together. RGB, transparent or colored images raise ``ValueError``, and so
    does combining it with ``drop_opaque_alpha=True``.
    """
    if _flag(gray_from_rgba, "gray_from_rgba") and _flag(drop_opaque_alpha, "drop_opaque_alpha"):
        raise ValueError("gray_from_rgba=True cannot be combined with drop_opaque_alpha=True")
    p = _path(path)
    suffix = p.suffix.lower()
    if suffix == ".png":
        a, actual = _read_png(p)
        if layout is not None and layout != actual:
            raise ValueError(
                f"PNG layout is fixed by decoded channels ({actual!r}); got layout={layout!r}"
            )
        layout = actual
    elif suffix == ".npy":
        a, layout = _read_npy(p, layout)
    else:
        raise ValueError(f"Input path must be '.png' or '.npy' (got {p})")

    if gray_from_rgba:
        a, layout = _gray_from_rgba(a, layout)

    a, target = _apply_channel_layout(
        a,
        layout,
        output_layout=output_layout,
        channels=channels,
        drop_opaque_alpha=drop_opaque_alpha,
    )

    if divisor is not None:
        divisor = _real(divisor, "divisor")
        if divisor <= 0.0:
            raise ValueError(f"divisor must be strictly positive (got {divisor})")
        out_dtype = _float_dtype(dtype, default=np.float32)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            a = a.astype(np.float64) / divisor
        if not np.isfinite(a).all():
            raise ValueError("Non-finite scaled pixel values produced after division")
        a = _finite_cast(a, out_dtype)
    elif dtype is not None:
        a = _finite_cast(a, dtype)

    if not isinstance(padding, (tuple, list)) or len(padding) != 2:
        raise ValueError("padding must be a 2-tuple (bottom, right)")
    ph, pw = (_int(v, "padding") for v in padding)
    _size((a.shape[0] + ph, a.shape[1] + pw, a.shape[2]))
    if ph or pw:
        a = np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="constant", constant_values=0)

    if value_range is not None:
        if not isinstance(value_range, (tuple, list)) or len(value_range) != 2:
            raise ValueError("value_range must be a 2-tuple (min_val, max_val)")
        lo, hi = (_real(v, "value_range") for v in value_range)
        if hi < lo:
            raise ValueError(f"Invalid value_range: upper bound {hi} < lower bound {lo}")
        if np.any(a < lo) or np.any(a > hi):
            raise ValueError(
                f"Loaded values [{float(np.min(a))}, {float(np.max(a))}] lie outside "
                f"declared value_range=({lo}, {hi})"
            )

    if target == "HW":
        a = a[..., 0]
    elif target == "CHW":
        a = np.moveaxis(a, -1, 0)
    return np.ascontiguousarray(a)


def load_images(paths, *, max_batch_bytes=2 * 1024 ** 3, **kwargs):
    """Load an explicit ordered sequence of PNG/NPY files into a stacked NumPy batch.

    ``paths`` is any iterable; the other keyword arguments are those of
    :func:`load_image`, and its element limit applies to each image. With
    ``gray_from_rgba=True`` single-channel and gray RGBA files can be mixed. The batch is
    limited by memory: ``max_batch_bytes`` (default 2 GiB; ``None`` disables it)
    is checked after the first image, as converted, and before the rest are read.
    Rejects empty sequences and mismatched shapes or dtypes across images.
    """
    if max_batch_bytes is not None:
        max_batch_bytes = _int(max_batch_bytes, "max_batch_bytes", 1)
    paths = list(paths)
    if not paths:
        raise ValueError("Empty image batch")

    first = load_image(paths[0], **kwargs)
    total = len(paths) * first.nbytes
    if max_batch_bytes is not None and total > max_batch_bytes:
        raise ValueError(
            f"Batch of {len(paths)} images of shape {first.shape} and dtype {first.dtype} needs "
            f"{total} bytes, above max_batch_bytes={max_batch_bytes}: at most "
            f"{max_batch_bytes // first.nbytes} of these images fit. Raise max_batch_bytes "
            "(None disables the limit) or load smaller batches."
        )
    batch = np.empty((len(paths), *first.shape), dtype=first.dtype)  # filled in place
    batch[0] = first
    for index in range(1, len(paths)):
        a = load_image(paths[index], **kwargs)
        if a.shape != first.shape or a.dtype != first.dtype:
            raise ValueError(
                f"Batch images must share identical shape and dtype; "
                f"got {a.shape}/{a.dtype} vs {first.shape}/{first.dtype}"
            )
        batch[index] = a
    return batch
