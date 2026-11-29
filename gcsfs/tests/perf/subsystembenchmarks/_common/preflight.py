"""Pre-run permission and resource checks for benchmark pods and VMs."""

from __future__ import annotations

import contextlib
import importlib
import inspect
import logging
import os

from gcsfs.tests.perf.subsystembenchmarks._common import (
    config_loader,
    limitations,
    placement,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading import bucket


class PreflightError(RuntimeError):
    """Raised when pre-run GCS bucket or model read checks fail."""


@contextlib.contextmanager
def _temp_env(overrides: dict[str, str]):
    """Temporarily apply env overrides and restore the prior state on exit."""
    if not overrides:
        yield
        return
    saved = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for key, prev in saved.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def _group_parts(group_dir: str) -> tuple[str, str] | None:
    """Return ``(subsystem, engine)`` for a group under ``subsystembenchmarks/``."""
    ssb_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    rel = os.path.relpath(os.path.abspath(group_dir), ssb_root)
    if rel.startswith("..") or os.path.isabs(rel):
        return None
    parts = rel.split(os.sep)
    if len(parts) != 2:
        return None
    return parts[0], parts[1]


def _group_configurator(group_dir: str):
    """Return the concrete ``BaseBenchmarkConfigurator`` for ``group_dir``, or None."""
    parts = _group_parts(group_dir)
    if parts is None:
        return None
    mod_name = f"gcsfs.tests.perf.subsystembenchmarks.{parts[0]}.{parts[1]}.configs"
    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError:
        return None
    candidates = [
        obj
        for obj in vars(mod).values()
        if isinstance(obj, type)
        and issubclass(obj, config_loader.BaseBenchmarkConfigurator)
        and obj.__module__ == mod.__name__
    ]
    if len(candidates) != 1:
        return None
    return candidates[0](mod.__file__)


def _compile_filter(filter_expr: str):
    """Compile a pytest ``-k`` expression, or return None if unparseable."""
    from _pytest.mark.expression import Expression

    try:
        return Expression.compile(filter_expr)
    except (SyntaxError, ValueError):
        return None


def _matches_filter(case, expr, group_parts: tuple[str, ...] = ()) -> bool:
    """Evaluate a compiled pytest ``-k`` expression against a benchmark case."""
    scenario = getattr(case, "scenario", "")
    framework = getattr(case, "framework", "")
    is_write = "write" in scenario
    op_dir = "write" if is_write else "read"
    if group_parts and group_parts[0] == "dataloading":
        test_file = "test_read.py"
        test_name = "test_read"
    else:
        test_file = "test_checkpoint.py"
        test_name = (
            "test_checkpoint_reshard"
            if framework == "pytorch_reshard"
            else ("test_checkpoint_save" if is_write else "test_checkpoint_load")
        )
    case_name = case.name.lower()
    tokens = (
        *(p.lower() for p in group_parts),
        op_dir,
        test_file,
        f"{test_name}[{case_name}]",
        scenario.lower(),
        framework.lower(),
    )
    return expr.evaluate(lambda ident: any(ident.lower() in tok for tok in tokens))


def _yaml_model_ids(
    group_dir: str, *, model_id_override: str, sweep_axes: str | None
) -> set[str]:
    """Fallback YAML scan for directories without a runnable group ``configs.py``."""
    if model_id_override:
        return {model_id_override} if model_id_override.startswith("gs://") else set()
    data = config_loader.load_group_config(group_dir)
    if not data:
        return set()
    axes_raw = (
        sweep_axes
        if sweep_axes is not None
        else os.environ.get("GCSFS_SUBSYSTEM_SWEEP_AXES", "")
    )
    selected_axes = {"baseline", *axes_raw.split()} if axes_raw.split() else None
    ids: set[str] = set()
    common_mid = (data.get("common") or {}).get("model_id", "")
    if isinstance(common_mid, str) and common_mid.startswith("gs://"):
        ids.add(common_mid)
    for scenario in data.get("scenarios") or []:
        if not isinstance(scenario, dict):
            continue
        scen_mid = scenario.get("model_id", "")
        if isinstance(scen_mid, str) and scen_mid.startswith("gs://"):
            ids.add(scen_mid)
        for variant in scenario.get("variants") or []:
            if not isinstance(variant, dict) or variant.get("enabled") is False:
                continue
            if selected_axes is not None and variant.get("axis") not in selected_axes:
                continue
            var_mid = variant.get("model_id", "")
            if isinstance(var_mid, str) and var_mid.startswith("gs://"):
                ids.add(var_mid)
    return ids


def config_model_ids(
    group_dir: str,
    *,
    model_id_override: str = "",
    sweep_axes: str | None = None,
    cases_filter: str | None = None,
    filter_expr: str = "",
) -> set[str]:
    """Return ``gs://`` model IDs referenced by the selected cases in ``group_dir``.

    Reuses the group's configurator with the current sweep axes, ``--model-id``
    override, ``--cases``/``--filter`` selections, and placement/limitation
    filtering so preflight only checks models that the run will actually use.
    """
    configurator = _group_configurator(group_dir)
    if configurator is None:
        return _yaml_model_ids(
            group_dir, model_id_override=model_id_override, sweep_axes=sweep_axes
        )

    overrides: dict[str, str] = {}
    if model_id_override:
        overrides["GCSFS_SUBSYSTEM_MODEL_ID"] = model_id_override
    if sweep_axes is not None:
        overrides["GCSFS_SUBSYSTEM_SWEEP_AXES"] = sweep_axes

    with _temp_env(overrides):
        cases = configurator.generate_cases()

    raw_cases = (
        cases_filter
        if cases_filter is not None
        else os.environ.get(placement.CASES_ENV, "")
    ).strip()
    if raw_cases:
        wanted = set(raw_cases.split())
        cases = [c for c in cases if c.name in wanted]

    parts = _group_parts(group_dir)
    if filter_expr:
        compiled = _compile_filter(filter_expr)
        if compiled is not None:
            cases = [c for c in cases if _matches_filter(c, compiled, parts or ())]

    if cases:
        group_name = f"{parts[0]}/{parts[1]}" if parts else None
        job_n = placement.job_nodes()
        accel = placement.target_accelerator(probe_devices=False)
        dpn: int | None = None

        kept = []
        for case in cases:
            if (
                group_name is not None
                and limitations.limitation_reason(group_name, case, accel) is not None
            ):
                continue
            if placement.is_host_only(case):
                case_dpn = 1
            else:
                if dpn is None:
                    dpn = placement.devices_per_node()
                case_dpn = dpn
            result = placement.plan(
                case,
                accel,
                case_dpn,
                job_n,
                group=group_name,
                probe_devices=False,
            )
            if isinstance(result, placement.Placement) and (
                job_n is not None or result.active_nodes == 1
            ):
                kept.append(case)
        cases = kept

    ids: set[str] = set()
    for case in cases:
        mid = getattr(case, "model_id", "")
        if isinstance(mid, str) and mid.startswith("gs://"):
            ids.add(mid)
    return ids


def _preflight_bucket_name(bucket_prefix: str) -> str:
    return bucket.case_bucket_name(bucket_prefix, "pf")


def _close_fs(fs) -> None:
    """Close an owned gcsfs instance's gRPC clients and HTTP session."""
    if hasattr(fs, "_close_resources"):
        try:
            import fsspec

            fsspec.asyn.sync(fs.loop, fs._close_resources)
        except Exception as exc:
            logging.warning("could not close preflight gcsfs gRPC clients: %s", exc)
    session = getattr(fs, "session", None)
    if session is None or getattr(session, "closed", False) is True:
        return
    try:
        loop = getattr(fs, "loop", None)
        if (
            loop is not None
            and callable(getattr(loop, "is_running", None))
            and loop.is_running()
            and callable(getattr(session, "close", None))
            and inspect.iscoroutinefunction(session.close)
        ):
            import fsspec

            fsspec.asyn.sync(loop, session.close)
        elif hasattr(fs, "close_session"):
            fs.close_session(loop, session)
    except Exception as exc:
        logging.warning("could not close preflight gcsfs HTTP session: %s", exc)


def check(
    project: str,
    location: str,
    bucket_prefix: str,
    model_ids: set[str],
    *,
    check_bucket: bool = True,
    bucket_kwargs: dict | None = None,
    fs=None,
) -> None:
    """Verify the GCS operations a run needs before running any case.

    Creates and deletes a bucket with ``bucket_kwargs`` (the run's bucket tier, from
    ``dataloading.bucket.bucket_kwargs``), and for each ``gs://`` model lists its files
    and reads one byte (or fetches object metadata when all objects are 0-byte).
    """
    gs_models = sorted(m for m in model_ids if m.startswith("gs://"))
    if not check_bucket and not gs_models:
        return
    bucket_name = _preflight_bucket_name(bucket_prefix) if check_bucket else None
    owned_fs = fs is None
    if owned_fs:
        import gcsfs

        fs = gcsfs.GCSFileSystem(project=project, skip_instance_cache=True)

    try:
        if check_bucket:
            try:
                fs.mkdir(bucket_name, location=location, **(bucket_kwargs or {}))
            except Exception as exc:
                raise PreflightError(
                    f"failed to create preflight bucket gs://{bucket_name} "
                    f"in project {project!r} ({location}): {exc}"
                ) from exc
            try:
                fs.rmdir(bucket_name)
            except Exception as exc:
                raise PreflightError(
                    f"failed to delete preflight bucket gs://{bucket_name}: {exc}"
                ) from exc

        for model_id in gs_models:
            _check_model_readable(fs, model_id)
    finally:
        if owned_fs:
            _close_fs(fs)


def _check_model_readable(fs, model_id: str) -> None:
    try:
        entries = fs.ls(model_id, detail=True)
    except Exception as exc:
        raise PreflightError(f"failed to list model {model_id}: {exc}") from exc
    files = [
        e for e in entries if e.get("type") == "file" and not e["name"].endswith("/")
    ]
    if not files:
        raise PreflightError(
            f"model path {model_id} has no files (empty, only a folder placeholder, "
            "or inaccessible)"
        )
    nonempty = [e for e in files if e.get("size") is None or e["size"] > 0]
    if not nonempty:
        sample = files[0]["name"]
        try:
            if hasattr(fs, "invalidate_cache"):
                fs.invalidate_cache(sample)
            fs.info(sample)
        except Exception as exc:
            raise PreflightError(
                f"failed to read model object gs://{sample}: {exc}"
            ) from exc
        return
    sample = next(
        (e["name"] for e in nonempty if e["name"].rsplit("/", 1)[-1] == "config.json"),
        nonempty[0]["name"],
    )
    try:
        fs.cat_file(sample, start=0, end=1)
    except Exception as exc:
        raise PreflightError(
            f"failed to read model object gs://{sample}: {exc}"
        ) from exc
