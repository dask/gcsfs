import pytest

from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning import configs
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.configs import (
    PyTorchLightningCheckpointConfigurator,
)

CONFIG = configs.__file__


def _cases():
    return PyTorchLightningCheckpointConfigurator(CONFIG).generate_cases()


def test_case_ids_unique_and_named():
    cases = _cases()
    for c in cases:
        if c.scenario == "checkpoint_write":
            assert c.name.startswith("save-")
        else:
            assert c.name.startswith("load-")
    assert {c.scenario for c in cases} == {"checkpoint_write", "checkpoint_read"}


def test_default_model_id():
    cases = _cases()
    assert all(
        c.model_id == "gs://huggingface-model-weights/Llama-3.1-8B" for c in cases
    )


def test_model_id_override(monkeypatch):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_MODEL_ID", "custom-model-id")
    cases = _cases()
    assert all(c.model_id == "custom-model-id" for c in cases)
    assert all("custom_model_id" in c.name for c in cases)


def test_cross_topology_cases():
    cases = _cases()
    # Check that cross_size variants got parsed correctly
    cross_size_cases = [
        c for c in cases if getattr(c, "sweep_axis", None) == "cross_size"
    ]
    assert len(cross_size_cases) >= 3, "Expected at least 3 cross_size variants"

    # Check specific variant: fsdp_sharded 4 -> 8
    fsdp_down_up = next(
        (
            c
            for c in cross_size_cases
            if c.strategy == "fsdp_sharded"
            and c.setup_world_size == 4
            and c.world_size == 8
        ),
        None,
    )
    assert fsdp_down_up is not None
    assert fsdp_down_up.setup_tensor_parallel_size == 1  # default

    # Check specific variant: model_parallel_sharded
    mp_case = next(
        (c for c in cross_size_cases if c.strategy == "model_parallel_sharded"), None
    )
    assert mp_case is not None
    assert mp_case.setup_world_size == 8
    assert mp_case.setup_tensor_parallel_size == 4
    assert mp_case.setup_data_parallel_size == 2
    assert mp_case.world_size == 4
    assert mp_case.tensor_parallel_size == 2
    assert mp_case.data_parallel_size == 2


def test_is_distributed_strategy():
    pytest.importorskip("lightning")
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.common import (
        is_distributed_strategy,
    )

    assert not is_distributed_strategy("single")
    assert is_distributed_strategy("ddp")
    assert is_distributed_strategy("fsdp_sharded")
    assert is_distributed_strategy("fsdp_full")
    assert is_distributed_strategy("model_parallel_full")
    assert is_distributed_strategy("model_parallel_sharded")


@pytest.mark.parametrize(
    "bucket_type,expected_token",
    [
        ("rapid_cache_cold", "rccold"),
        ("rapid_cache_warm", "rcwarm"),
        ("standard_rcu_z", "rcuz"),
        ("standard_rcu_warm", "rcuwarm"),
        ("standard_rcu_cold", "rcucold"),
        ("hns_rcu_z", "hnsrcuz"),
        ("hns_rcu_warm", "hnsrcuwarm"),
        ("hns_rcu_cold", "hnsrcucold"),
    ],
)
def test_rapid_cache_bucket_types_produce_expected_id_tokens(
    monkeypatch, bucket_type, expected_token
):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_BUCKET_TYPE", bucket_type)
    cases = _cases()
    assert cases
    assert all(c.bucket_type == bucket_type for c in cases)
    assert all(c.name.endswith(f"-{expected_token}") for c in cases)


@pytest.mark.parametrize(
    "bucket_type, scenarios",
    [
        # Warm and cold only change how loads are staged, so saves run on *_rcu_z
        # only, where run.py turns on RAPID writes.
        ("standard_rcu_warm", {"checkpoint_read"}),
        ("hns_rcu_cold", {"checkpoint_read"}),
        ("standard_rcu_z", {"checkpoint_read", "checkpoint_write"}),
        ("regional", {"checkpoint_read", "checkpoint_write"}),
    ],
)
def test_rcu_warm_and_cold_runs_drop_checkpoint_saves(
    monkeypatch, bucket_type, scenarios
):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_BUCKET_TYPE", bucket_type)
    assert {c.scenario for c in _cases()} == scenarios


def test_parallel_upload_true_runs_only_single_file_saves(monkeypatch):
    """Only Lightning's single-file saves use parallel upload, so a run with it
    on skips loads and sharded saves and distinguishes its case IDs."""
    monkeypatch.delenv("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD", raising=False)
    off_names = {
        c.strategy: c.name
        for c in _cases()
        if c.scenario == "checkpoint_write"
        and c.strategy in {"single", "ddp", "fsdp_full", "model_parallel_full"}
    }
    monkeypatch.setenv("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD", "true")
    cases = _cases()
    assert {c.scenario for c in cases} == {"checkpoint_write"}
    assert {c.strategy for c in cases} == set(off_names)
    assert {c.strategy: c.name for c in cases} == {
        strategy: f"{name}-parallel-upload" for strategy, name in off_names.items()
    }


@pytest.mark.parametrize("value", ["false", None])
def test_parallel_upload_false_or_unset_keeps_every_case(monkeypatch, value):
    monkeypatch.delenv("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD", raising=False)
    every_case = [c.name for c in _cases()]
    if value is not None:
        monkeypatch.setenv("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD", value)
    assert [c.name for c in _cases()] == every_case


def test_public_gcsfs_parallel_upload_env_does_not_filter_cases(monkeypatch):
    """Exporting FSSPEC_GCS_PARALLEL_UPLOAD in a developer shell must not change
    case generation."""
    monkeypatch.delenv("GCSFS_SUBSYSTEM_PARALLEL_UPLOAD", raising=False)
    monkeypatch.delenv("FSSPEC_GCS_PARALLEL_UPLOAD", raising=False)
    every_case = [c.name for c in _cases()]
    monkeypatch.setenv("FSSPEC_GCS_PARALLEL_UPLOAD", "true")
    assert [c.name for c in _cases()] == every_case
