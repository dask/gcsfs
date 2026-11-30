"""Benchmark publishing helpers + pytest-benchmark hooks shared by workload suites.

Kept in a plain module (not a conftest) so non-test code can import it without depending on
pytest's conftest loading. The subsystembenchmarks conftest re-exports the hook functions so
pytest registers them.
"""

import os
import statistics
import types

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, env, placement

# Container image of GKE benchmark pods (set by the GKE chart).
IMAGE_ENV = "SSB_IMAGE"


def pytest_benchmark_update_machine_info(config, machine_info):
    """Stamp the general environment facts attached to benchmark output."""
    machine_info["compute_accelerator_type"] = accelerator.accelerator_type()
    machine_info["distributed_backend"] = accelerator.backend_name()
    machine_info["gpu_model"] = accelerator.model_name()
    machine_info["machine_type"] = env.machine_type()
    machine_info["python_version"] = env.python_version()
    machine_info["group"] = os.environ.get(placement.GROUP_ENV, "")
    # Only accelerator launchers set these; CPU VM output stays identical to main.
    if placement.job_nodes() is not None:
        machine_info["nodes"] = placement.job_nodes()
    if os.environ.get(IMAGE_ENV):
        machine_info["ssb_image"] = os.environ[IMAGE_ENV]


def publish_round_stats(benchmark, round_durations):
    if not round_durations:
        return
    benchmark.extra_info["runs"] = round_durations
    benchmark.extra_info["min_run"] = min(round_durations)
    benchmark.extra_info["max_run"] = max(round_durations)
    benchmark.extra_info["mean_run"] = statistics.mean(round_durations)
    benchmark.extra_info["median_run"] = statistics.median(round_durations)
    benchmark.extra_info["stddev_run"] = (
        statistics.stdev(round_durations) if len(round_durations) > 1 else 0.0
    )
    benchmark.extra_info["measurement_round_count"] = len(round_durations)


def publish_resource_metrics(benchmark, monitor):
    """Resource columns named like macrobenchmarks (process-tree/host scope, not pod scope)."""
    duration = getattr(monitor, "duration", 0.0)
    benchmark.extra_info.update(
        {
            # max_cpu is percent normalized by vCPUs; convert it back to cores.
            "cpu_usage_peak_cores": (monitor.max_cpu * monitor.vcpus / 100.0),
            "memory_usage_peak_bytes": int(monitor.max_mem),
            "network_received_bytes": int(monitor.net_recv),
            "network_sent_bytes": int(monitor.net_sent),
            "network_received_mean_bytes_per_sec": (
                monitor.net_recv / duration if duration > 0 else 0.0
            ),
            "network_sent_mean_bytes_per_sec": (
                monitor.net_sent / duration if duration > 0 else 0.0
            ),
            "host_vcpu_count": monitor.vcpus,
        }
    )


def publish_environment_metadata(benchmark, *, world_size=None):
    """Publish general environment facts and requirements onto benchmark extra_info."""
    from gcsfs.tests.perf.subsystembenchmarks._common.config_loader import (
        requested_sweep_axes,
    )

    sweep_axes = " ".join(requested_sweep_axes()) or "all"
    benchmark.extra_info.update(
        {
            "distributed_backend": accelerator.backend_name(world_size),
            "compute_accelerator_type": accelerator.accelerator_type(),
            "machine_type": env.machine_type(),
            "benchmark_source_commit_sha": env.benchmark_source_commit_sha(),
            "requirements_override": os.environ.get(
                "GCSFS_SUBSYSTEM_REQUIREMENTS_OVERRIDE", ""
            ),
            "requirements_resolved": os.environ.get(
                "GCSFS_SUBSYSTEM_REQUIREMENTS_RESOLVED", "[]"
            ),
            "config_sweep_axes_requested": sweep_axes,
        }
    )
    # Accelerator rows (GKE pods) also record the accelerator model and image so
    # BigQuery can tell them apart; CPU VM rows keep main's columns.
    if accelerator.device_kind() != "cpu" or placement.job_nodes() is not None:
        benchmark.extra_info["accelerator_model"] = accelerator.model_name()
        if os.environ.get(IMAGE_ENV):
            benchmark.extra_info["ssb_image"] = os.environ[IMAGE_ENV]


def _timed_phase_nodes(params) -> int:
    """Return active nodes used by ``params``'s timed run phase (1 for single-node)."""
    if (placement.job_nodes() or 1) <= 1:
        return 1
    if not getattr(params, "MULTI_NODE", False):
        return 1
    world_size = getattr(params, "world_size", None)
    if world_size is None:
        if not hasattr(params, "max_world_size"):
            return 1
        world_size = params.max_world_size()
    accel = accelerator.accelerator_type()
    dpn = placement.devices_per_node()
    timed_params = types.SimpleNamespace(
        MULTI_NODE=True,
        host_only=getattr(params, "host_only", False),
        max_world_size=lambda: world_size,
    )
    result = placement.plan(
        timed_params,
        accel,
        dpn,
        nodes=None,
    )
    if isinstance(result, placement.Skip):
        return 1
    return result.active_nodes


def publish_case_metadata(benchmark, params, window_start, window_end):
    """Publish shared environment facts and common benchmark case parameters."""
    world_size = getattr(params, "world_size", None)
    publish_environment_metadata(benchmark, world_size=world_size)

    benchmark.group = params.scenario
    benchmark.extra_info.update(
        {
            "workload_implementation": params.framework,
            "gcs_bucket_name": params.bucket_name,
            "bucket_type": params.bucket_type,
            "measurement_round_count": params.rounds,
            "workload_scenario": params.scenario,
            "config_sweep_axis": params.sweep_axis,
            "measurement_window_start_unix_seconds": int(window_start),
            "measurement_window_end_unix_seconds": int(window_end),
        }
    )
    if placement.job_nodes() is not None:
        benchmark.extra_info["nodes"] = _timed_phase_nodes(params)


def pytest_benchmark_generate_json(config, benchmarks, machine_info, commit_info):
    """Map self-computed round stats onto pytest-benchmark's exported stats fields."""
    for bench in benchmarks:
        if "runs" in bench.get("extra_info", {}):
            bench.stats.data = bench.extra_info["runs"]
            bench.stats.min = bench.extra_info["min_run"]
            bench.stats.max = bench.extra_info["max_run"]
            bench.stats.mean = bench.extra_info["mean_run"]
            bench.stats.median = bench.extra_info["median_run"]
            bench.stats.stddev = bench.extra_info["stddev_run"]
            bench.stats.rounds = bench.extra_info["measurement_round_count"]
            for k in (
                "runs",
                "min_run",
                "max_run",
                "mean_run",
                "median_run",
                "stddev_run",
            ):
                del bench.extra_info[k]
