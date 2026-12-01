import json
import pathlib
import types

from gcsfs.tests.perf.subsystembenchmarks._common import (
    accelerator,
    benchmark_publish,
    placement,
)


def test_publish_resource_metrics_uses_macrobenchmark_metric_names():
    benchmark = types.SimpleNamespace(extra_info={})
    monitor = types.SimpleNamespace(
        max_cpu=50.0,
        max_mem=1024.0,
        net_recv=400.0,
        net_sent=200.0,
        duration=2.0,
        vcpus=8,
    )

    benchmark_publish.publish_resource_metrics(benchmark, monitor)

    assert benchmark.extra_info == {
        "cpu_usage_peak_cores": 4.0,
        "memory_usage_peak_bytes": 1024,
        "network_received_mean_bytes_per_sec": 200.0,
        "network_sent_mean_bytes_per_sec": 100.0,
        "network_received_bytes": 400,
        "network_sent_bytes": 200,
        "host_vcpu_count": 8,
    }


def _case_params(**overrides):
    defaults = dict(
        framework="pytorch_save",
        bucket_name="bkt",
        bucket_type="regional",
        rounds=1,
        scenario="checkpoint_write",
        sweep_axis="baseline",
        world_size=16,
        MULTI_NODE=True,
        host_only=lambda: False,
        max_world_size=lambda: 16,
    )
    defaults.update(overrides)
    return types.SimpleNamespace(**defaults)


def test_publish_case_metadata_sets_nodes(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(placement.NODES_ENV, "2")

    # Multi-node timed phase: 16 ranks at 8 devices/node -> 2 active nodes.
    bench_multi = types.SimpleNamespace(extra_info={}, group=None)
    benchmark_publish.publish_case_metadata(
        bench_multi, _case_params(world_size=16), 100.0, 200.0
    )
    assert bench_multi.extra_info["nodes"] == 2

    # Asymmetric reshard inside a 2-node job: 16-rank save -> 8-rank timed load -> 1 active node.
    bench_asym = types.SimpleNamespace(extra_info={}, group=None)
    benchmark_publish.publish_case_metadata(
        bench_asym,
        _case_params(world_size=8, max_world_size=lambda: 16),
        100.0,
        200.0,
    )
    assert bench_asym.extra_info["nodes"] == 1

    # Single-node case always reports 1 node even if job_nodes env is set.
    bench_single = types.SimpleNamespace(extra_info={}, group=None)
    benchmark_publish.publish_case_metadata(
        bench_single,
        _case_params(MULTI_NODE=False, world_size=4, max_world_size=lambda: 4),
        100.0,
        200.0,
    )
    assert bench_single.extra_info["nodes"] == 1

    # Minimal stub without max_world_size defaults cleanly to 1 node.
    stub = types.SimpleNamespace(
        framework="fake",
        bucket_name="bkt",
        bucket_type="regional",
        rounds=1,
        scenario="read",
        sweep_axis="baseline",
        world_size=2,
    )
    bench_stub = types.SimpleNamespace(extra_info={}, group=None)
    benchmark_publish.publish_case_metadata(bench_stub, stub, 100.0, 200.0)
    assert bench_stub.extra_info["nodes"] == 1


def test_publish_case_metadata_omits_nodes_without_nodes_flag(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")

    # Unset NODES_ENV (CPU VM runs) -> rows carry no nodes column, as on main.
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    bench_unset = types.SimpleNamespace(extra_info={}, group=None)
    benchmark_publish.publish_case_metadata(
        bench_unset, _case_params(world_size=16), 100.0, 200.0
    )
    assert "nodes" not in bench_unset.extra_info
    info = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info)
    assert "nodes" not in info

    # Explicit NODES_ENV=1 -> single-node run publishes nodes == 1.
    monkeypatch.setenv(placement.NODES_ENV, "1")
    bench_one = types.SimpleNamespace(extra_info={}, group=None)
    benchmark_publish.publish_case_metadata(
        bench_one, _case_params(world_size=16), 100.0, 200.0
    )
    assert bench_one.extra_info["nodes"] == 1


def test_machine_info_records_image_only_when_set(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    monkeypatch.delenv(benchmark_publish.IMAGE_ENV, raising=False)
    info = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info)
    assert "ssb_image" not in info and "nodes" not in info

    monkeypatch.setenv(benchmark_publish.IMAGE_ENV, "example.com/ssb@sha256:abc")
    info = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info)
    assert info["ssb_image"] == "example.com/ssb@sha256:abc"


def test_schema_has_nodes_column():
    root = pathlib.Path(__file__).resolve().parents[5]
    schema_path = (
        root / "cloudbuild" / "subsystembenchmarks" / "subsystembenchmarks_schema.json"
    )
    fields = json.loads(schema_path.read_text())["schema"]["fields"]
    fields_by_name = {f["name"]: f for f in fields}
    assert "nodes" in fields_by_name
    nodes_field = fields_by_name["nodes"]
    assert nodes_field["type"] == "INTEGER"
    assert "mode" not in nodes_field
    assert "timed run phase" in nodes_field["description"]


def test_accelerator_rows_carry_model_and_image(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setenv(accelerator.ACCELERATOR_MODEL_ENV, "tpu7x")
    monkeypatch.setenv(benchmark_publish.IMAGE_ENV, "example.com/ssb@sha256:abc")
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    bench = types.SimpleNamespace(extra_info={})

    benchmark_publish.publish_environment_metadata(bench, world_size=8)

    assert bench.extra_info["accelerator_model"] == "tpu7x"
    assert bench.extra_info["ssb_image"] == "example.com/ssb@sha256:abc"


def test_cpu_rows_keep_main_columns(monkeypatch):
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.setenv(benchmark_publish.IMAGE_ENV, "example.com/ssb@sha256:abc")
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    bench = types.SimpleNamespace(extra_info={})

    benchmark_publish.publish_environment_metadata(bench, world_size=8)

    assert "accelerator_model" not in bench.extra_info
    assert "ssb_image" not in bench.extra_info


def test_schema_has_accelerator_model_and_image_columns():
    root = pathlib.Path(__file__).resolve().parents[5]
    schema_path = (
        root / "cloudbuild" / "subsystembenchmarks" / "subsystembenchmarks_schema.json"
    )
    fields = {
        f["name"]: f for f in json.loads(schema_path.read_text())["schema"]["fields"]
    }
    for name in ("accelerator_model", "ssb_image"):
        assert fields[name]["type"] == "STRING"
        assert "mode" not in fields[name]


def test_schema_has_parallel_upload_column():
    root = pathlib.Path(__file__).resolve().parents[5]
    schema_path = (
        root / "cloudbuild" / "subsystembenchmarks" / "subsystembenchmarks_schema.json"
    )
    fields = {
        f["name"]: f for f in json.loads(schema_path.read_text())["schema"]["fields"]
    }
    assert fields["parallel_upload"]["type"] == "BOOLEAN"
    assert "mode" not in fields["parallel_upload"]
