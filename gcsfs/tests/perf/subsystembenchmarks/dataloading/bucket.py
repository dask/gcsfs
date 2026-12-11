"""Per-case benchmark bucket lifecycle.

Provisions an isolated bucket per case via gcsfs so Cloud Monitoring metrics (sampled on a 60s
bucket-level grid) accurately partition per case window. Teardown deletes the bucket after use.
"""

import contextlib
import hashlib
import logging
import os
import re
import uuid
from dataclasses import dataclass

from gcsfs.tests.perf.subsystembenchmarks.dataloading import rapid_cache, rcu

BUCKET_TYPES = (
    "regional",
    "zonal",
    "hns",
    *rapid_cache.RAPID_CACHE_BUCKET_TYPES,
    *rcu.RCU_BUCKET_TYPES,
)
_MAX_BUCKET_NAME = 63
_SUFFIX_LEN = 8
_BUCKET_PREFIX_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


def validate_bucket_prefix(
    prefix: str, *, max_len: int = _MAX_BUCKET_NAME - _SUFFIX_LEN - 1
) -> None:
    """Validate a caller-supplied GCS bucket prefix without rewriting it."""
    if not prefix:
        raise ValueError("bucket prefix must not be empty")
    if len(prefix) > max_len:
        raise ValueError(
            f"bucket prefix {prefix!r} is {len(prefix)} chars; "
            f"must be at most {max_len} chars to leave room for the suffix"
        )
    if not _BUCKET_PREFIX_RE.fullmatch(prefix):
        raise ValueError(
            f"bucket prefix {prefix!r} must be lowercase and match "
            f"{_BUCKET_PREFIX_RE.pattern!r} (start with a-z or 0-9, "
            "contain only a-z, 0-9, '_', or '-')"
        )


def bucket_name_of(prefix):
    """Extract GCS bucket name from a gs:// prefix, or "" if non-GCS."""
    if not prefix.startswith("gs://"):
        return ""
    return prefix[len("gs://") :].split("/", 1)[0]


@dataclass(frozen=True)
class BucketSpec:
    """How to create this run's per-case buckets (exported by run.py from its CLI args)."""

    prefix: str
    bucket_type: str
    project: str
    location: str
    zone: str = ""

    @classmethod
    def from_env(cls):
        spec = cls(
            prefix=os.environ.get("GCSFS_SUBSYSTEM_BUCKET_PREFIX", ""),
            bucket_type=os.environ.get("GCSFS_SUBSYSTEM_BUCKET_TYPE", "regional"),
            project=os.environ.get("GCSFS_SUBSYSTEM_PROJECT", ""),
            location=os.environ.get("GCSFS_SUBSYSTEM_LOCATION", ""),
            zone=os.environ.get("GCSFS_SUBSYSTEM_ZONE", ""),
        )
        spec.validate()
        return spec

    def validate(self):
        missing = [
            name
            for name, value in (
                ("GCSFS_SUBSYSTEM_BUCKET_PREFIX", self.prefix),
                ("GCSFS_SUBSYSTEM_PROJECT", self.project),
                ("GCSFS_SUBSYSTEM_LOCATION", self.location),
            )
            if not value
        ]
        if missing:
            raise ValueError(
                f"{', '.join(missing)} unset -- run.py exports these from its CLI args; "
                "the read benchmarks create a bucket per case and cannot run without them"
            )
        if self.bucket_type not in BUCKET_TYPES:
            raise ValueError(
                f"unknown bucket_type {self.bucket_type!r}; expected one of {BUCKET_TYPES}"
            )
        if (
            self.bucket_type
            in ("zonal", *rapid_cache.RAPID_CACHE_BUCKET_TYPES, *rcu.RCU_BUCKET_TYPES)
            and not self.zone
        ):
            raise ValueError(
                f"{self.bucket_type} buckets need GCSFS_SUBSYSTEM_ZONE (the placement zone)"
            )
        validate_bucket_prefix(self.prefix)


def bucket_kwargs(spec):
    """buckets.insert body for this bucket type (gcsfs.mkdir forwards these verbatim)."""
    if spec.bucket_type in ("regional", *rapid_cache.RAPID_CACHE_BUCKET_TYPES):
        return {}
    # HNS requires uniform bucket-level access; RCU buckets use it as well.
    body = {"iam_configuration": {"uniformBucketLevelAccess": {"enabled": True}}}
    if not spec.bucket_type.startswith("standard_rcu_"):
        body["hierarchicalNamespace"] = {"enabled": True}
    if spec.bucket_type == "zonal":
        body["storageClass"] = "RAPID"
        body["customPlacementConfig"] = {"dataLocations": [spec.zone]}
    if spec.bucket_type in rcu.RCU_BUCKET_TYPES:
        # The RCU buckets are throwaway, so soft delete is off: deleted objects
        # free their storage right away.
        body["softDeletePolicy"] = {"retentionDurationSeconds": 0}
    return body


def case_bucket_name(prefix: str, case_id: str, *, deterministic: bool = False) -> str:
    """`<prefix>-<case-slug>-<suffix>`, preserving ``prefix`` verbatim (<=63 chars)."""
    validate_bucket_prefix(prefix)
    slug = re.sub(r"[^a-z0-9-]+", "-", case_id.lower()).strip("-")
    if deterministic:
        suffix = hashlib.sha256(f"{prefix}/{case_id}".encode()).hexdigest()[
            :_SUFFIX_LEN
        ]
    else:
        suffix = uuid.uuid4().hex[:_SUFFIX_LEN]
    head_budget = _MAX_BUCKET_NAME - _SUFFIX_LEN - 1
    slug_budget = head_budget - len(prefix) - 1
    trimmed_slug = slug[:slug_budget].rstrip("-") if slug and slug_budget > 0 else ""
    head = f"{prefix}-{trimmed_slug}" if trimmed_slug else prefix
    return f"{head}-{suffix}"


def _delete(fs, name, spec=None):
    """Best-effort teardown; cloudbuild sweeps the prefix at the end as the safety net."""
    if spec is not None and rapid_cache.is_rapid_cache_bucket_type(spec.bucket_type):
        rapid_cache.disable(fs, name, spec.zone)
    elif spec is not None and spec.bucket_type in rcu.RCU_BUCKET_TYPES:
        rcu.disable(fs, name, spec.zone)
    try:
        fs.rm(f"{name}/", recursive=True)
    except FileNotFoundError:
        pass
    except Exception as exc:
        logging.warning("could not empty benchmark bucket %s: %s", name, exc)
    # GCS refuses buckets.delete for a while after a cache is disabled (an hour for an
    # Anywhere Cache, longer for an RCU cache); objects are already removed above, and
    # Cloud Build's cleanup-leaked-resources sweeps the empty bucket later.
    with contextlib.suppress(Exception):
        fs.rmdir(name)


def _is_owned_already_exists_409(exc: BaseException) -> bool:
    """Return True when ``exc`` is a GCS 409 for a bucket already owned by this caller."""
    from gcsfs.retry import HttpError

    return (
        isinstance(exc, HttpError)
        and (exc.code == 409 or str(exc.code) == "409")
        and "you already own it" in str(exc).lower()
    )


def _hns_enabled(body: dict) -> bool:
    return bool((body.get("hierarchicalNamespace") or {}).get("enabled", False))


def _data_locations(body: dict) -> list[str]:
    locs = (body.get("customPlacementConfig") or {}).get("dataLocations") or []
    return sorted(str(loc).lower() for loc in locs)


def _verify_adoptable(fs, name: str, spec: BucketSpec, exc: BaseException) -> None:
    """Fail closed unless an existing 409 bucket is safe and matches ``spec``."""
    if (
        rapid_cache.is_rapid_cache_bucket_type(spec.bucket_type)
        or spec.bucket_type in rcu.RCU_BUCKET_TYPES
    ):
        raise RuntimeError(
            f"cannot adopt bucket gs://{name} for cache-enabled bucket_type "
            f"{spec.bucket_type!r}; use a fresh --bucket-prefix"
        ) from exc

    resp = fs.call("GET", "b", project=spec.project, prefix=name, json_out=True)
    items = (resp or {}).get("items") or []
    actual = next((item for item in items if item.get("name") == name), None)
    if actual is None:
        raise exc

    body = bucket_kwargs(spec)
    checks = (
        (
            "location",
            spec.location.lower(),
            str(actual.get("location") or "").lower(),
        ),
        (
            "storageClass",
            str(body.get("storageClass", "STANDARD")).lower(),
            str(actual.get("storageClass") or "").lower(),
        ),
        (
            "hierarchicalNamespace.enabled",
            _hns_enabled(body),
            _hns_enabled(actual),
        ),
        (
            "customPlacementConfig.dataLocations",
            _data_locations(body),
            _data_locations(actual),
        ),
    )
    for field, expected, actual_val in checks:
        if actual_val != expected:
            raise RuntimeError(
                f"bucket gs://{name} has {field}={actual_val!r}, expected "
                f"{expected!r}; use a fresh --bucket-prefix"
            ) from exc

    if fs.ls(name, detail=False, versions=True, refresh=True):
        raise RuntimeError(
            f"bucket gs://{name} from a previous attempt still exists and is "
            "non-empty (including noncurrent versions); use a fresh --bucket-prefix"
        ) from exc


@contextlib.contextmanager
def case_bucket(spec, case_id, *, fs=None, deterministic: bool = False):
    """Create this case's bucket, yield its corpus prefix, delete it on the way out."""
    is_rapid_cache = rapid_cache.is_rapid_cache_bucket_type(spec.bucket_type)
    if fs is None:
        import gcsfs

        fs = gcsfs.GCSFileSystem(project=spec.project)
    name = case_bucket_name(spec.prefix, case_id, deterministic=deterministic)
    try:
        fs.mkdir(name, location=spec.location, **bucket_kwargs(spec))
    except Exception as exc:
        if not (deterministic and _is_owned_already_exists_409(exc)):
            raise
        _verify_adoptable(fs, name, spec, exc)
        logging.warning(
            "adopting empty owned deterministic benchmark bucket gs://%s after 409",
            name,
        )
    try:
        if is_rapid_cache:
            rapid_cache.create(
                fs,
                name,
                spec.zone,
                ingest_on_write=rapid_cache.ingest_on_write_for(spec.bucket_type),
            )
            rapid_cache.wait_running(fs, name, spec.zone)
        elif spec.bucket_type in rcu.RCU_BUCKET_TYPES:
            rcu.create(fs, name, spec.zone)
            rcu.wait_for_rcu_layout(name, spec.bucket_type, spec.project)
        yield f"gs://{name}/data/"
    finally:
        _delete(fs, name, spec=spec)


def local_case_bucket(root):
    """Local-directory stand-in for case_bucket for runs without GCS."""

    @contextlib.contextmanager
    def ctx(case_id):
        yield os.path.join(str(root).rstrip("/"), case_id) + "/data/"

    return ctx
