"""Lazy local staging of GCS-hosted Hugging Face model directories."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import stat
import tempfile
from collections.abc import Iterator

import gcsfs
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import cpu_main_path

MODEL_CACHE_DIR_ENV = "GCSFS_SUBSYSTEM_MODEL_CACHE_DIR"
_DEFAULT_CACHE_ROOT = "~/.cache/gcsfs-subsystembenchmarks"
_INDEX_FILE = "model.safetensors.index.json"


def validate_owned_dir(path: str, *, label: str, allow_missing: bool = False) -> bool:
    """Verify ``path`` is a real directory owned by the current uid."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        if allow_missing:
            return False
        raise
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"{label} must not be a symlink: {path}")
    if not stat.S_ISDIR(st.st_mode):
        raise ValueError(f"{label} is not a directory: {path}")
    if st.st_uid != os.getuid():
        raise PermissionError(
            f"{label} {path} is owned by uid {st.st_uid}, expected {os.getuid()}"
        )
    return True


def cache_root() -> str:
    """Return the private directory holding staged ``gs://`` models and locks."""
    override = os.environ.get(MODEL_CACHE_DIR_ENV, "").strip()
    root = os.path.expanduser(override or _DEFAULT_CACHE_ROOT)
    root = root.rstrip(os.sep) or os.sep
    parent = os.path.dirname(root)
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        os.mkdir(root, 0o700)
    except FileExistsError:
        pass
    else:
        os.chmod(root, 0o700)
    validate_owned_dir(root, label="Model cache root")
    return root


def model_dir(model_id: str) -> str:
    """Return the local directory for ``model_id``.

    On ``cpu_main_path()`` a ``gs://bucket/path/<name>`` URI maps to main's
    ``/tmp/<name>``, which ``run-ci.sh`` and ``setup.sh`` pre-stage. Otherwise it maps
    to ``<cache_root>/<name>-<hash>``, where the hash covers the bucket and object path
    so URIs sharing a basename do not collide. Local paths and hub IDs are returned
    unchanged.
    """
    if not model_id.startswith("gs://"):
        return model_id
    path = model_id.removeprefix("gs://").rstrip("/")
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"Invalid GCS model_id {model_id!r}")
    if cpu_main_path():
        return os.path.join("/tmp", parts[-1])
    digest = hashlib.sha256(path.encode()).hexdigest()[:16]
    return os.path.join(cache_root(), f"{parts[-1]}-{digest}")


def safetensors_files(path: str) -> list[str]:
    """Return the complete set of safetensors weight files in ``path``, or ``[]``.

    With ``model.safetensors.index.json`` these are the shards it lists, all of which
    must exist. Without an index they are the unsharded ``*.safetensors`` files; hidden
    files (such as the canonical copy) are ignored, and a lone ``-of-`` shard counts as
    incomplete.
    """
    index_file = os.path.join(path, _INDEX_FILE)
    if os.path.exists(index_file):
        try:
            with open(index_file, encoding="utf-8") as f:
                index = json.load(f)
        except (OSError, ValueError):
            return []
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            return []
        names = list(weight_map.values())
        if not all(_is_weight_filename(s) for s in names):
            return []
        paths = [os.path.join(path, s) for s in sorted(set(names))]
        return paths if all(os.path.isfile(p) for p in paths) else []
    try:
        entries = os.listdir(path)
    except OSError:
        return []
    paths = sorted(
        os.path.join(path, name)
        for name in entries
        if _is_weight_filename(name) and os.path.isfile(os.path.join(path, name))
    )
    if any("-of-" in os.path.basename(p) for p in paths):
        return []
    return paths


def _is_plain_filename(name: object) -> bool:
    return (
        isinstance(name, str)
        and name not in ("", ".", "..")
        and os.path.basename(name) == name
    )


def _is_weight_filename(name: object) -> bool:
    """A visible ``*.safetensors`` file name (hidden canonical copies excluded)."""
    return (
        _is_plain_filename(name)
        and name.endswith(".safetensors")
        and not name.startswith(".")
    )


def _is_staged(path: str) -> bool:
    return os.path.isfile(os.path.join(path, "config.json")) and bool(
        safetensors_files(path)
    )


def local_cache_key(model_id: str) -> str:
    """Stable key under ``cache_root()`` for a local path or hub ID (never ``gs://``)."""
    key = (
        os.path.realpath(model_id) if os.path.exists(model_id) else model_id.rstrip("/")
    )
    return f"local-{hashlib.sha256(key.encode()).hexdigest()[:16]}"


def _lock_path(model_id: str) -> str:
    if model_id.startswith("gs://"):
        return f"{model_dir(model_id)}.lock"
    return os.path.join(cache_root(), f"{local_cache_key(model_id)}.lock")


@contextlib.contextmanager
def model_lock(model_id: str) -> Iterator[None]:
    """Hold an exclusive ``flock`` for ``model_id``.

    The lock file sits next to ``model_dir()`` for ``gs://`` models (``/tmp/<name>.lock``
    on ``cpu_main_path()``, beside main's ``/tmp/<name>``) and under ``cache_root()``
    for local paths and hub IDs.
    """
    lock_path = _lock_path(model_id)
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    locked = False
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"Model lock path is not a regular file: {lock_path}")
        if st.st_uid != os.getuid():
            raise PermissionError(
                f"Model lock file {lock_path} is owned by uid {st.st_uid}, "
                f"expected {os.getuid()}"
            )
        os.fchmod(fd, 0o600)
        fcntl.flock(fd, fcntl.LOCK_EX)
        locked = True
        yield
    finally:
        if locked:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        else:
            os.close(fd)


def _download(fs: gcsfs.GCSFileSystem, prefix: str, dest_dir: str) -> None:
    """Copy the objects directly under ``prefix`` into ``dest_dir``."""
    real_dest = os.path.realpath(dest_dir)
    rpaths, lpaths = [], []
    for entry in fs.ls(prefix, detail=True):
        if entry.get("type") == "directory" or entry["name"].endswith("/"):
            continue
        fname = os.path.basename(entry["name"])
        if not _is_plain_filename(fname):
            raise ValueError(f"Invalid remote object key {entry['name']!r}")
        lpath = os.path.join(dest_dir, fname)
        if os.path.commonpath([real_dest, os.path.realpath(lpath)]) != real_dest:
            raise ValueError(f"Refusing to write outside {dest_dir}: {entry['name']!r}")
        rpaths.append(entry["name"])
        lpaths.append(lpath)
    if rpaths:
        fs.get(rpaths, lpaths)


def _stage_model_locked(model_id: str) -> str:
    """Stage ``model_id`` assuming the caller already holds ``model_lock(model_id)``."""
    target_dir = model_dir(model_id)
    if not model_id.startswith("gs://"):
        if not _is_staged(target_dir):
            raise FileNotFoundError(f"no safetensors in {target_dir}")
        return target_dir

    exists = validate_owned_dir(
        target_dir, label="Model staging target", allow_missing=True
    )
    if exists and _is_staged(target_dir):
        return target_dir

    parent = os.path.dirname(target_dir)
    tmp_dir = tempfile.mkdtemp(prefix=f".{os.path.basename(target_dir)}.", dir=parent)
    try:
        _download(
            gcsfs.GCSFileSystem(),
            model_id.removeprefix("gs://").rstrip("/"),
            tmp_dir,
        )
        if not _is_staged(tmp_dir):
            raise FileNotFoundError(f"no safetensors in {model_id}")
        # Only an incomplete earlier attempt can be here; holding the lock means
        # no other stager is writing it.
        if validate_owned_dir(
            target_dir, label="Model staging target", allow_missing=True
        ):
            shutil.rmtree(target_dir)
        os.replace(tmp_dir, target_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return target_dir


def stage_model(model_id: str) -> str:
    """Return a local directory with ``model_id``'s config and safetensors weights.

    A ``gs://`` model is downloaded into its cache entry unless already staged. A file
    lock serializes stagers of the same entry (concurrent benchmark processes on one
    host), and the download goes to a temporary directory that is renamed into place,
    so a complete entry is never modified.
    """
    if not model_id.startswith("gs://"):
        return _stage_model_locked(model_id)
    with model_lock(model_id):
        return _stage_model_locked(model_id)


def stage_gcs_model(model_id: str) -> str:
    """Stage ``model_id`` if it is a ``gs://`` URI; return other IDs unchanged."""
    if model_id.startswith("gs://"):
        return stage_model(model_id)
    return model_id
