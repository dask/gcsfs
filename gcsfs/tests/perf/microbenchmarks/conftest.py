import logging
import multiprocessing
import os
import shutil
import statistics
import subprocess
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Any, List

import pytest

from gcsfs.extended_gcsfs import ExtendedGcsFileSystem
from gcsfs.tests.conftest import _close_gcs
from gcsfs.tests.perf._common.resource_monitor import ResourceMonitor
from gcsfs.tests.perf.microbenchmarks.request_counter import (
    DOWNLOAD,
    LIST,
    OBJECT_GET,
    OTHER,
)
from gcsfs.tests.settings import RCU_WARMUP_SETTLE_SECONDS

MB = 1024 * 1024

# Objects at or below this size are uploaded with a single batched pipe() call.
# Spinning up the process pool below to write a few bytes per file costs far
# more than the upload itself.
SMALL_FILE_UPLOAD_LIMIT = 1 * MB

RCU_Z_BUCKET_TYPES = frozenset({"standard_rcu_z", "hns_rcu_z"})
RCU_WARM_BUCKET_TYPES = frozenset({"standard_rcu_warm", "hns_rcu_warm"})
RCU_COLD_BUCKET_TYPES = frozenset({"standard_rcu_cold", "hns_rcu_cold"})


def _is_rcu_z(bucket_type: str | None) -> bool:
    return bucket_type in RCU_Z_BUCKET_TYPES


def _is_rcu_warm(bucket_type: str | None) -> bool:
    return bucket_type in RCU_WARM_BUCKET_TYPES


def _is_rcu_cold(bucket_type: str | None) -> bool:
    return bucket_type in RCU_COLD_BUCKET_TYPES


def rcu_rapid_write_kwargs(bucket_type: str | None) -> dict:
    """Filesystem kwargs controlling RCU ``RAPID`` vs ``STANDARD`` writes.

    ``*_rcu_z`` must stage and write ``RAPID`` objects, whereas ``*_rcu_warm``
    and ``*_rcu_cold`` must stage ``STANDARD`` objects over HTTP even if
    ``FSSPEC_GCS_RCU_RAPID_WRITE`` is set in the environment.
    """
    if _is_rcu_z(bucket_type):
        return {"rcu_rapid_write": True}
    if _is_rcu_warm(bucket_type) or _is_rcu_cold(bucket_type):
        return {"rcu_rapid_write": False}
    return {}


def parallel_upload_kwargs(params) -> dict:
    """Filesystem kwargs for a case that sets ``parallel_upload``.

    A case that leaves it unset gets none, so it follows the gcsfs default. A
    Zonal bucket uses a parallel upload only for a finalized write, so the case
    that turns the option on also finalizes there.
    """
    parallel_upload = getattr(params, "parallel_upload", None)
    if parallel_upload is None:
        return {}
    kwargs = {"parallel_upload": parallel_upload}
    if parallel_upload and getattr(params, "bucket_type", None) == "zonal":
        kwargs["finalize_on_close"] = True
    return kwargs


def _record_parallel_upload(params, gcs) -> None:
    """Note on an upload case whether its writes use parallel uploads.

    Mirrors the routing in ``_pipe_file`` and ``_put_file``: the option must be
    on, writes on the gRPC path (Zonal, ``*_rcu_z``) must finalize, and the file
    must reach ``parallel_upload_threshold``.
    """
    if not hasattr(params, "parallel_upload"):
        return
    used = bool(getattr(gcs, "parallel_upload", False))
    bucket_type = getattr(params, "bucket_type", None)
    finalize_on_close = getattr(gcs, "finalize_on_close", None)
    if bucket_type == "zonal":
        # Zonal writes stay unfinalized unless finalize_on_close is True.
        used = used and bool(finalize_on_close)
    elif _is_rcu_z(bucket_type):
        # RCU writes finalize unless finalize_on_close is False.
        used = used and (finalize_on_close is None or bool(finalize_on_close))
    threshold = getattr(gcs, "parallel_upload_threshold", None)
    file_size = getattr(params, "file_size_bytes", None)
    if isinstance(threshold, int) and isinstance(file_size, int):
        used = used and file_size >= threshold
    params.parallel_upload_used = used


def get_round_file_paths(params, default_file_paths, round_num: int):
    """Return the file paths to read in ``round_num`` (rotates on ``*_rcu_cold``)."""
    round_paths = getattr(params, "round_file_paths", None)
    if round_paths:
        return round_paths[round_num % len(round_paths)]
    return default_file_paths


def _warm_rcu_files(extended_gcs_factory, file_paths, file_size_bytes: int) -> None:
    """Trigger RCU ingest-on-read on an isolated client, close it, and wait for settle.

    Rapid Cache Ultra with ``admit-on-first-miss`` admits the full object on any
    range read, so reading up to 1 MiB triggers whole-object ingestion without
    buffering multi-GB benchmark files in memory.
    """
    if not file_paths:
        return

    warm_fs = extended_gcs_factory(skip_instance_cache=True)
    read_end = min(file_size_bytes, 1 * MB)
    try:

        def _warm_one(path: str) -> None:
            if read_end > 0:
                warm_fs.cat_file(path, start=0, end=read_end)
            else:
                warm_fs.cat_file(path)

        max_workers = min(32, len(file_paths))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            for future in [executor.submit(_warm_one, p) for p in file_paths]:
                future.result()
    finally:
        _close_gcs(warm_fs)

    if RCU_WARMUP_SETTLE_SECONDS > 0:
        logging.info(
            "Sleeping %.1fs after warm-up reads for RCU cache ingestion.",
            RCU_WARMUP_SETTLE_SECONDS,
        )
        time.sleep(RCU_WARMUP_SETTLE_SECONDS)


def _format_mb(value):
    if value == "N/A":
        return "N/A"
    return f"{float(value) / MB:.2f}"


@pytest.fixture
def gcsfs_benchmark_glob(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a glob benchmark run.
    It creates a directory structure with 0-byte files.
    """
    params = request.param
    yield from _benchmark_listing_fixture_helper(
        extended_gcs_factory, params, "benchmark-glob", teardown=True
    )


@pytest.fixture
def populate_bucket():
    return False


def _random_chunks(total_size, max_chunk=100 * MB):
    """Yield byte chunks summing to ``total_size``, each at most ``max_chunk``.

    A single 1 MiB random block is generated once and repeated to fill each
    chunk. ``os.urandom`` is CPU-bound (~200 MB/s) and otherwise dominates the
    setup time for multi-GB files; repeating a block is several times faster
    and still produces uncompressible bytes for the network/storage layer (GCS
    does not compress object uploads), so measured throughput is unaffected.
    """
    block = os.urandom(min(1 * MB, total_size))
    block_len = len(block)
    remaining = total_size
    while remaining > 0:
        write_size = min(max_chunk, remaining)
        repeats, remainder = divmod(write_size, block_len)
        yield block * repeats + block[:remainder]
        remaining -= write_size


def _write_file(gcs, path, file_size, chunk_size):
    with gcs.open(path, "wb", finalize_on_close=True) as f:
        for chunk in _random_chunks(file_size, chunk_size):
            f.write(chunk)

    actual_size = gcs.info(path)["size"]
    if actual_size != file_size:
        raise RuntimeError(
            f"Data integrity check failed for {path}. "
            f"Expected size: {file_size}, Actual size: {actual_size}"
        )


def _prepare_files_gcloud(file_paths, file_size):
    """Fast parallel upload using gcloud storage cp if available."""
    if not shutil.which("gcloud"):
        return False

    try:
        with tempfile.TemporaryDirectory(prefix="gcsfs-bench-prep-") as tmpdir:
            env = {
                **os.environ,
                "CLOUDSDK_STORAGE_BIDI_STREAMING_FINALIZE_WRITES": "True",
                "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED": "True",
                "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_THRESHOLD": "50M",
                "CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_COMPONENT_SIZE": "50M",
                "CLOUDSDK_STORAGE_PROCESS_COUNT": "16",
                "CLOUDSDK_STORAGE_THREAD_COUNT": "32",
            }
            if len(file_paths) == 1:
                local_file = os.path.join(tmpdir, "source.bin")
                _write_local_file(local_file, file_size)
                cmd = ["gcloud", "storage", "cp", local_file, f"gs://{file_paths[0]}"]
            else:
                base_dir = os.path.commonpath(file_paths)
                local_dir = os.path.join(tmpdir, "sources")
                for path in file_paths:
                    local_path = os.path.join(
                        local_dir, os.path.relpath(path, base_dir)
                    )
                    os.makedirs(os.path.dirname(local_path), exist_ok=True)
                    _write_local_file(local_path, file_size)
                cmd = [
                    "gcloud",
                    "storage",
                    "cp",
                    "-r",
                    f"{local_dir}/*",
                    f"gs://{base_dir}/",
                ]

            res = subprocess.run(cmd, capture_output=True, text=True, env=env)
            if res.returncode != 0:
                logging.warning(
                    "gcloud storage cp failed during fixture preparation, "
                    f"falling back to python upload: {res.stderr}"
                )
                return False
    except Exception as e:
        logging.warning(
            "gcloud storage cp failed during fixture preparation: "
            f"{e!r}, falling back to python upload"
        )
        return False

    return True


def _prepare_files(gcs, file_paths, file_size=0, bucket_type=None):
    if file_size <= SMALL_FILE_UPLOAD_LIMIT:
        content = os.urandom(file_size) if file_size else b""
        pipe_kwargs = (
            {"finalize_on_close": True}
            if isinstance(gcs, ExtendedGcsFileSystem)
            else {}
        )
        try:
            gcs.pipe({path: content for path in file_paths}, **pipe_kwargs)
            return
        except Exception as e:
            pytest.fail(f"Failed to pipe files: {e}")

    if not _is_rcu_z(bucket_type) and len(file_paths) * file_size >= 10240 * MB:
        if _prepare_files_gcloud(file_paths, file_size):
            return

    chunk_size = min(100 * MB, file_size)
    pool_size = 16

    args = [(gcs, path, file_size, chunk_size) for path in file_paths]
    ctx = multiprocessing.get_context("forkserver")
    with ctx.Pool(pool_size) as pool:
        try:
            pool.starmap(_write_file, args)
        except RuntimeError as e:
            pytest.fail(str(e))


def _prepare_folders(gcs, folder_paths):
    for path in folder_paths:
        gcs.mkdir(path, create_parents=True)


def _write_local_file(path, file_size):
    """Create a local source file of the given size for put benchmarks."""
    with open(path, "wb") as f:
        for chunk in _random_chunks(file_size):
            f.write(chunk)


def _benchmark_io_fixture_helper(
    extended_gcs_factory, params, prefix_tag, create_files=False, gcs_kwargs=None
):
    bucket_type = getattr(params, "bucket_type", None)
    gcs_kwargs = {
        **(gcs_kwargs or {}),
        **rcu_rapid_write_kwargs(bucket_type),
        **parallel_upload_kwargs(params),
    }
    gcs = extended_gcs_factory(**gcs_kwargs)
    _record_parallel_upload(params, gcs)

    rounds = getattr(params, "rounds", 1)
    prefix = f"{params.bucket_name}/{prefix_tag}-{uuid.uuid4()}"
    if create_files and _is_rcu_cold(bucket_type) and rounds > 1:
        round_file_paths = [
            [f"{prefix}/round_{r}/file_{i}" for i in range(params.files)]
            for r in range(rounds)
        ]
        file_paths = round_file_paths[0]
        params.round_file_paths = round_file_paths
    else:
        file_paths = [f"{prefix}/file_{i}" for i in range(params.files)]
        params.round_file_paths = [file_paths]

    action = "creating" if create_files else "targeting"
    logging.info(
        f"Setting up benchmark '{params.name}': {action} {params.files} file(s) "
        f"of size {params.file_size_bytes / MB:.2f} MB each."
    )

    try:
        if create_files:
            start_time = time.perf_counter()
            _prepare_files(
                gcs, file_paths, params.file_size_bytes, bucket_type=bucket_type
            )
            if _is_rcu_cold(bucket_type) and rounds > 1:
                for round_idx in range(1, rounds):
                    gcs.copy(
                        round_file_paths[0],
                        round_file_paths[round_idx],
                        batch_size=32,
                    )
            elif _is_rcu_warm(bucket_type):
                _warm_rcu_files(
                    extended_gcs_factory, file_paths, params.file_size_bytes
                )

            if (
                _is_rcu_warm(bucket_type) or _is_rcu_cold(bucket_type)
            ) and params.file_size_bytes <= SMALL_FILE_UPLOAD_LIMIT:
                # Other bucket types stage small files over gRPC/HTTP with gcs itself,
                # and _warm_rcu_files uses a separate instance, so stage and read a
                # sentinel object via gcs (not file_paths, keeping *_rcu_cold targets
                # unread) to initialize its gRPC data client before round 0.
                warmup_path = f"{prefix}/_client_warmup"
                gcs.pipe_file(warmup_path, b"\0")
                gcs.cat_file(warmup_path)

            duration_ms = (time.perf_counter() - start_time) * 1000
            logging.info(
                f"Benchmark '{params.name}' setup created {params.files} files in {duration_ms:.2f} ms."
            )

        yield gcs, file_paths, params

    finally:
        # --- Teardown ---
        logging.info(f"Tearing down benchmark '{params.name}': deleting files.")
        try:
            gcs.rm(prefix, recursive=True)
        except Exception as e:
            logging.error(f"Failed to clean up benchmark files: {e!r}")


@pytest.fixture
def monitor():
    """
    Provides the ResourceMonitor class.
    Usage: with monitor() as m: ...
    """
    return ResourceMonitor


@pytest.fixture
def gcsfs_benchmark_read(extended_gcs_factory, request):
    """
    A fixture that creates temporary files for a benchmark run and cleans
    them up afterward.

    It uses the parameters from the test's parametrization
    to determine how many files to create and of what size.
    """
    params = request.param
    yield from _benchmark_io_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-read",
        create_files=True,
        gcs_kwargs={
            "block_size": params.block_size_bytes,
            "mrd_pool_cache_size": params.mrd_pool_cache_size,
        },
    )


@pytest.fixture
def gcsfs_benchmark_write(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a write benchmark run.
    It provides a GCSFS instance and a list of file paths to write to.
    """
    params = request.param
    yield from _benchmark_io_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-write",
        create_files=False,
        gcs_kwargs={"block_size": params.block_size_bytes},
    )


@pytest.fixture
def gcsfs_benchmark_cat(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a cat benchmark run.
    It creates the objects to be read whole via cat_file()/cat().
    """
    params = request.param
    yield from _benchmark_io_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-cat",
        create_files=True,
    )


@pytest.fixture
def gcsfs_benchmark_pipe(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a pipe benchmark run.
    It provides a GCSFS instance and a list of file paths to pipe to.
    """
    params = request.param
    yield from _benchmark_io_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-pipe",
        create_files=False,
    )


@pytest.fixture
def gcsfs_benchmark_cat_ranges(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a cat_ranges benchmark run.
    It creates the test file(s) and cleans them up afterward.
    """
    params = request.param
    yield from _benchmark_io_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-cat-ranges",
        create_files=True,
    )


def _benchmark_put_fixture_helper(extended_gcs_factory, params, prefix_tag):
    gcs = extended_gcs_factory(
        **rcu_rapid_write_kwargs(getattr(params, "bucket_type", None)),
        **parallel_upload_kwargs(params),
    )
    _record_parallel_upload(params, gcs)

    prefix = f"{params.bucket_name}/{prefix_tag}-{uuid.uuid4()}"
    file_paths = [f"{prefix}/file_{i}" for i in range(params.files)]

    local_dir = tempfile.mkdtemp(prefix="gcsfs-benchmark-put-")
    local_path = os.path.join(local_dir, "source")

    logging.info(
        f"Setting up benchmark '{params.name}': creating local source file of "
        f"size {params.file_size_bytes / MB:.2f} MB at '{local_path}' and "
        f"targeting {params.files} remote destination(s)."
    )

    try:
        start_time = time.perf_counter()
        _write_local_file(local_path, params.file_size_bytes)
        duration_ms = (time.perf_counter() - start_time) * 1000
        logging.info(
            f"Benchmark '{params.name}' setup created local source file in {duration_ms:.2f} ms."
        )

        # NOTE: The source file is written immediately before the benchmark and
        # is shared by every process/round, so it stays resident in the OS page
        # cache. These benchmarks therefore measure upload throughput from a
        # cached source (representative of "upload a file you just produced"),
        # not from cold disk.
        yield gcs, local_path, file_paths, params

        # Verify upload integrity outside the timed region. gcsfs defaults to
        # consistency="none" (no client-side checksum on put), so we assert the
        # uploaded object sizes match the local source. The cache is invalidated
        # first because multi-process uploads run on separate gcs instances.
        gcs.invalidate_cache()
        for path in file_paths:
            actual_size = gcs.info(path)["size"]
            if actual_size != params.file_size_bytes:
                raise RuntimeError(
                    f"Upload integrity check failed for {path}. "
                    f"Expected size: {params.file_size_bytes}, "
                    f"Actual size: {actual_size}"
                )

    finally:
        # --- Teardown ---
        logging.info(
            f"Tearing down benchmark '{params.name}': deleting remote files and local source."
        )
        try:
            gcs.rm(prefix, recursive=True)
        except Exception as e:
            logging.error(f"Failed to clean up benchmark files: {e!r}")
        shutil.rmtree(local_dir, ignore_errors=True)


@pytest.fixture
def gcsfs_benchmark_put(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a put benchmark run.
    It provides a GCSFS instance, a single local source file to upload, and a
    list of remote destination paths to upload it to.
    """
    params = request.param
    yield from _benchmark_put_fixture_helper(
        extended_gcs_factory, params, "benchmark-put"
    )


def _benchmark_listing_fixture_helper(
    extended_gcs_factory,
    params,
    prefix_tag,
    teardown=True,
    create_folders=False,
    require_file_paths=False,
):
    gcs = extended_gcs_factory(
        **rcu_rapid_write_kwargs(getattr(params, "bucket_type", None))
    )

    prefix = f"{params.bucket_name}/{prefix_tag}-{uuid.uuid4()}"

    # Deterministic folder structure generation
    target_dirs = []

    folders = getattr(params, "folders", 0)
    depth = getattr(params, "depth", 0)
    total_files = getattr(params, "files", 0)
    if not (0 < folders <= total_files):
        raise ValueError(
            f"Invalid benchmark configuration for '{params.name}': "
            f"require 0 < folders ({folders}) <= files ({total_files})."
        )
    files_per_folder = total_files // folders

    # Level 0 is the prefix itself
    levels = {0: [prefix]}

    if depth == 0:
        # Flat structure: all folders are direct children of prefix
        current_level_folders = []
        for i in range(folders):
            new_path = f"{prefix}/folder_{i}"
            target_dirs.append(new_path)
            current_level_folders.append(new_path)
        levels[1] = current_level_folders
    else:
        folders_per_level = folders // depth
        remainder = folders % depth

        for d in range(1, depth + 1):
            count = folders_per_level + (1 if d <= remainder else 0)

            parents = levels[d - 1]
            num_parents = len(parents)
            current_level_folders = []

            if num_parents > 0:
                for i in range(count):
                    parent = parents[i % num_parents]
                    new_path = f"{parent}/folder_{d}_{i}"
                    target_dirs.append(new_path)
                    current_level_folders.append(new_path)

            levels[d] = current_level_folders

    try:
        # Create empty folders first if specified
        if create_folders:
            logging.info(
                f"Setting up benchmark '{params.name}': creating {len(target_dirs)} "
                f"folders at depth {depth} with prefix '{prefix}'."
            )
            start_time = time.perf_counter()
            _prepare_folders(gcs, target_dirs)
            duration_ms = (time.perf_counter() - start_time) * 1000
            logging.info(
                f"Benchmark '{params.name}' setup created {len(target_dirs)} folders in {duration_ms:.2f} ms."
            )

        file_paths = []
        for folder in target_dirs:
            for i in range(files_per_folder):
                file_paths.append(f"{folder}/file_{i}")

        params.files = len(file_paths)

        logging.info(
            f"Setting up benchmark '{params.name}': creating {len(file_paths)} "
            f"files at depth {depth} with prefix '{prefix}' distributed across {len(target_dirs)} "
            f"folders and with {files_per_folder} files per folder."
        )

        bucket_type = getattr(params, "bucket_type", None)
        file_size_bytes = getattr(params, "file_size_bytes", 0)
        start_time = time.perf_counter()
        _prepare_files(
            gcs,
            file_paths,
            file_size_bytes,
            bucket_type=bucket_type,
        )

        duration_ms = (time.perf_counter() - start_time) * 1000
        logging.info(
            f"Benchmark '{params.name}' setup created {len(file_paths)} files in {duration_ms:.2f} ms."
        )

        if require_file_paths:
            yield gcs, target_dirs, file_paths, prefix, params
        else:
            yield gcs, target_dirs, prefix, params

    finally:
        if teardown:
            # --- Teardown ---
            logging.info(
                f"Tearing down benchmark '{params.name}': deleting files and folders."
            )
            try:
                gcs.rm(f"{prefix}*", recursive=True)
            except Exception as e:
                logging.error(f"Failed to clean up benchmark files: {e!r}")


@pytest.fixture
def gcsfs_benchmark_listing(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a listing benchmark run.
    It creates a directory structure with 0-byte files.
    """
    params = request.param
    yield from _benchmark_listing_fixture_helper(
        extended_gcs_factory, params, "benchmark-listing", teardown=True
    )


@pytest.fixture
def gcsfs_benchmark_rename(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a rename benchmark run.
    It creates a directory structure with 0-byte files.
    """
    params = request.param
    yield from _benchmark_listing_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-rename",
        teardown=True,
        require_file_paths=True,
    )


@pytest.fixture
def gcsfs_benchmark_delete(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a delete benchmark run.
    It creates a directory structure with 0-byte files but skips teardown.
    """
    params = request.param
    yield from _benchmark_listing_fixture_helper(
        extended_gcs_factory, params, "benchmark-delete", teardown=False
    )


@pytest.fixture
def gcsfs_benchmark_info(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a info benchmark run.
    It creates a directory structure with 0-byte files.
    """
    params = request.param
    yield from _benchmark_listing_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-info",
        teardown=True,
        create_folders=True,
        require_file_paths=True,
    )


@pytest.fixture
def gcsfs_benchmark_open(extended_gcs_factory, request):
    """
    A fixture that sets up the environment for a open benchmark run.
    It creates a directory structure with 0-byte files.
    """
    params = request.param
    yield from _benchmark_listing_fixture_helper(
        extended_gcs_factory,
        params,
        "benchmark-open",
        teardown=True,
        create_folders=True,
        require_file_paths=True,
    )


def pytest_benchmark_generate_json(config, benchmarks, machine_info, commit_info):
    """
    Hook to post-process benchmark results before generating the JSON report.
    """
    for bench in benchmarks:
        if "runs" in bench.get("extra_info", {}):
            bench.stats.data = bench.extra_info["runs"]
            bench.stats.min = bench.extra_info["min_run"]
            bench.stats.max = bench.extra_info["max_run"]
            bench.stats.mean = bench.extra_info["mean_run"]
            bench.stats.median = bench.extra_info["median_run"]
            bench.stats.stddev = bench.extra_info["stddev_run"]
            bench.stats.rounds = bench.extra_info["rounds"]

            del bench.extra_info["runs"]
            del bench.extra_info["min_run"]
            del bench.extra_info["max_run"]
            del bench.extra_info["mean_run"]
            del bench.extra_info["median_run"]
            del bench.extra_info["stddev_run"]

    # Filter out benchmarks interrupted before completing all rounds (e.g. by
    # pytest-timeout, which raises a BaseException subclass and leaves
    # bench.has_error=False with partial or empty bench.stats.data).
    benchmarks[:] = [
        b
        for b in benchmarks
        if b.stats
        and len(getattr(b.stats, "data", None) or ()) >= b.extra_info.get("rounds", 1)
    ]


def publish_benchmark_extra_info(
    benchmark: Any,
    params: Any,
    benchmark_group: str,
    total_bytes: int | None = None,
) -> None:
    """
    Helper function to publish benchmark parameters to the extra_info property.
    """
    benchmark.extra_info["files"] = params.files
    benchmark.extra_info["file_size"] = getattr(params, "file_size_bytes", "N/A")

    c_size = getattr(params, "chunk_size_bytes", 0)
    benchmark.extra_info["chunk_size"] = c_size if c_size > 0 else "N/A"

    min_c = getattr(params, "min_chunk_size_bytes", 0)
    max_c = getattr(params, "max_chunk_size_bytes", 0)
    benchmark.extra_info["min_chunk_size"] = min_c if min_c > 0 else "N/A"
    benchmark.extra_info["max_chunk_size"] = max_c if max_c > 0 else "N/A"

    prob = getattr(params, "seq_probability", None)
    benchmark.extra_info["seq_probability"] = prob if prob is not None else "N/A"

    benchmark.extra_info["block_size"] = getattr(params, "block_size_bytes", "N/A")
    benchmark.extra_info["pattern"] = getattr(params, "pattern", "N/A")
    benchmark.extra_info["num_ranges"] = getattr(params, "num_ranges", "N/A")
    benchmark.extra_info["max_gap"] = getattr(params, "max_gap", "N/A")
    benchmark.extra_info["batch_size"] = getattr(params, "batch_size", "N/A")
    benchmark.extra_info["runtime"] = getattr(params, "runtime", "N/A")
    if total_bytes is None:
        file_size = getattr(params, "file_size_bytes", None)
        files = getattr(params, "files", 1)
        if file_size is not None and file_size != "N/A":
            total_bytes = file_size * files
    benchmark.extra_info["total_bytes"] = (
        total_bytes if total_bytes is not None else "N/A"
    )
    benchmark.extra_info["threads"] = params.threads
    benchmark.extra_info["rounds"] = params.rounds
    benchmark.extra_info["bucket_name"] = params.bucket_name
    benchmark.extra_info["bucket_type"] = params.bucket_type
    benchmark.extra_info["processes"] = params.processes
    benchmark.extra_info["depth"] = getattr(params, "depth", "N/A")
    benchmark.extra_info["folders"] = getattr(params, "folders", "N/A")
    benchmark.extra_info["target_type"] = getattr(params, "target_type", "N/A")
    benchmark.extra_info["mrd_pool_cache_size"] = getattr(
        params, "mrd_pool_cache_size", "N/A"
    )
    benchmark.extra_info["mrd_pool_size"] = getattr(params, "mrd_pool_size", "N/A")
    benchmark.extra_info["engine"] = getattr(params, "engine", "N/A")
    benchmark.extra_info["method"] = getattr(params, "method", "N/A")
    benchmark.extra_info["concurrency"] = getattr(params, "concurrency", "N/A")
    benchmark.extra_info["parallel_upload"] = getattr(
        params, "parallel_upload_used", "N/A"
    )

    # run.py derives the CSV headers from the first benchmark's extra_info, so
    # every group has to declare the request-count columns even when it does
    # not measure them.
    benchmark.extra_info["requests_total"] = "N/A"
    benchmark.extra_info["requests_per_op"] = "N/A"
    benchmark.extra_info["requests_download"] = "N/A"
    benchmark.extra_info["requests_object_get"] = "N/A"
    benchmark.extra_info["requests_list"] = "N/A"
    benchmark.extra_info["requests_other"] = "N/A"

    benchmark.group = benchmark_group


def publish_resource_metrics(benchmark: Any, monitor: ResourceMonitor) -> None:
    """
    Helper function to publish resource monitor results to the extra_info property.
    """
    benchmark.extra_info.update(
        {
            "cpu_max_global": f"{monitor.max_cpu:.2f}",
            "mem_max": f"{monitor.max_mem:.2f}",
            "net_throughput_s": f"{monitor.throughput_s:.2f}",
            "vcpus": monitor.vcpus,
        }
    )


def publish_request_metrics(benchmark: Any, counter: Any, operations: int) -> None:
    """
    Publish the HTTP calls gcsfs issued during the timed region.

    ``operations`` is the number of filesystem operations those calls served,
    which makes ``requests_per_op`` comparable across object sizes: it is the
    round-trip cost of a single read. A whole-object read should cost 1; see
    request_counter.py and fsspec/gcsfs#1048 for why this is worth reporting.
    """
    if counter is None or not operations:
        return

    counts = counter.counts
    benchmark.extra_info.update(
        {
            "requests_total": counter.total,
            "requests_per_op": round(counter.per_operation(operations), 3),
            "requests_download": counts[DOWNLOAD],
            "requests_object_get": counts[OBJECT_GET],
            "requests_list": counts[LIST],
            "requests_other": counts[OTHER],
        }
    )


def publish_fixed_duration_benchmark_extra_info(
    benchmark: Any, total_bytes_per_round: List[int], params: Any
) -> None:
    """
    Calculate statistics for fixed duration benchmarks (total bytes)
    and publish them to extra_info.
    """
    if not total_bytes_per_round:
        return

    # Calculate statistics for total bytes read
    min_bytes = min(total_bytes_per_round)
    max_bytes = max(total_bytes_per_round)
    mean_bytes = statistics.mean(total_bytes_per_round)
    median_bytes = statistics.median(total_bytes_per_round)
    stddev_bytes = (
        statistics.stdev(total_bytes_per_round)
        if len(total_bytes_per_round) > 1
        else 0.0
    )

    # For pytest-benchmark's internal reporting, we map bytes to the 'runs' fields.
    benchmark.extra_info["runs"] = total_bytes_per_round
    benchmark.extra_info["min_run"] = min_bytes
    benchmark.extra_info["max_run"] = max_bytes
    benchmark.extra_info["mean_run"] = mean_bytes
    benchmark.extra_info["median_run"] = median_bytes
    benchmark.extra_info["stddev_run"] = stddev_bytes


def publish_multi_process_benchmark_extra_info(
    benchmark: Any, round_durations_s: List[float], params: Any
) -> None:
    """
    Calculate statistics for multi-process benchmarks and publish them
    to extra_info.
    """
    if not round_durations_s:
        return

    min_time = min(round_durations_s)
    max_time = max(round_durations_s)
    mean_time = statistics.mean(round_durations_s)
    median_time = statistics.median(round_durations_s)
    stddev_time = (
        statistics.stdev(round_durations_s) if len(round_durations_s) > 1 else 0.0
    )

    benchmark.extra_info["runs"] = round_durations_s
    benchmark.extra_info["min_run"] = min_time
    benchmark.extra_info["max_run"] = max_time
    benchmark.extra_info["mean_run"] = mean_time
    benchmark.extra_info["median_run"] = median_time
    benchmark.extra_info["stddev_run"] = stddev_time
