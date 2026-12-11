import logging
import os
import re

try:
    from ._version import __version__  # noqa: F401
except ImportError:
    try:
        from importlib.metadata import PackageNotFoundError, version

        __version__ = version("gcsfs")
    except (ImportError, PackageNotFoundError):
        __version__ = "unknown"

logger = logging.getLogger(__name__)
from .core import GCSFileSystem
from .mapping import GCSMap

_MIN_RAPID_GCS_VERSION = "3.14.1"


def _get_gcs_version():
    try:
        import google.cloud.storage as gcs_sdk

        ver = getattr(gcs_sdk, "__version__", None)
        if ver:
            return ver
    except ImportError:
        pass
    try:
        from importlib.metadata import version

        return version("google-cloud-storage")
    except Exception:
        return None


def _parse_version(ver):
    if not ver:
        return None
    match = re.match(
        r"^(\d+)(?:\.(\d+))?(?:\.(\d+))?(?:(a|b|rc|\.dev)(\d*))?", str(ver)
    )
    if not match:
        return None
    major, minor, micro, pre_tag, pre_num = match.groups()
    release = (int(major), int(minor or 0), int(micro or 0))
    if pre_tag is None:
        return (release, 1, 0, 0)
    pre_order = {".dev": 0, "a": 1, "b": 2, "rc": 3}[pre_tag]
    return (release, 0, pre_order, int(pre_num or 0))


def _is_gcs_version_supported(ver, minimum=_MIN_RAPID_GCS_VERSION):
    parsed = _parse_version(ver)
    min_parsed = _parse_version(minimum)
    return parsed is not None and min_parsed is not None and parsed >= min_parsed


if os.getenv("GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT", "true").lower() in ("true", "1"):
    _gcs_version = _get_gcs_version()
    if not _is_gcs_version_supported(_gcs_version):
        logger.warning(
            "GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT is set, but "
            f"google-cloud-storage>={_MIN_RAPID_GCS_VERSION} is required "
            f"(found {_gcs_version or 'unknown'}). Install 'gcsfs[rapid]' or "
            f"upgrade 'google-cloud-storage>={_MIN_RAPID_GCS_VERSION}' for "
            "Rapid/HNS bucket support; falling back to standard GCSFileSystem."
        )
    else:
        try:
            from .extended_gcsfs import ExtendedGcsFileSystem as GCSFileSystem

            logger.info(
                "gcsfs experimental features enabled via GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT."
            )
        except ImportError as e:
            logger.warning(
                "GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT is set, but failed to import "
                f"experimental features: {e}. Install 'gcsfs[rapid]' or upgrade "
                f"'google-cloud-storage>={_MIN_RAPID_GCS_VERSION}' for Rapid/HNS "
                "bucket support; falling back to standard GCSFileSystem."
            )
            # Fallback to core GCSFileSystem, do not register here

__all__ = ["GCSFileSystem", "GCSMap"]
