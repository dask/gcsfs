"""Hugging Face read driver wiring for CPU/GPU/TPU delivery.

Helper behavior is covered in dataloading/tests/test_device.py; these tests
check the driver binds the right rank, pins off CPU, and feeds batches.
"""

import dataclasses

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("datasets")
pytest.importorskip("pyarrow")

from gcsfs.tests.perf.subsystembenchmarks._common import (  # noqa: E402
    accelerator,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading import datagen  # noqa: E402
from gcsfs.tests.perf.subsystembenchmarks.dataloading.huggingface_datasets.parameters import (  # noqa: E402
    HFReadParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.huggingface_datasets.read import (  # noqa: E402
    driver as _hf_read,
)

FAKE_GPU = torch.device("meta")


def _ingest(tmp_path, files=4, rows=20):
    prefix = f"file://{tmp_path}/data/"
    manifest = datagen.ingest_dataset(
        prefix,
        fmt="pretok_parquet",
        seq_len=8,
        file_count=files,
        rows_per_file=rows,
        row_group_size=10,
    )
    return prefix, manifest


def _params(manifest, **overrides):
    params = HFReadParameters(
        name="device",
        bucket_name="",
        bucket_type="regional",
        rounds=2,
        scenario="read",
        framework="huggingface_datasets",
        fmt="pretok_parquet",
        seq_len=8,
        file_count=manifest["file_count"],
        rows_per_file=manifest["rows_per_file"],
        row_group_size=10,
        access="sequential",
        num_workers=0,
        batch_size=8,
    )
    return dataclasses.replace(params, **overrides)


@pytest.fixture
def sync_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(accelerator, "synchronize", calls.append)
    return calls


@pytest.fixture
def ranks_on_fake_gpu(monkeypatch):
    ranks = []
    monkeypatch.setattr(
        _hf_read.device_lib,
        "rank_device",
        lambda rank: ranks.append(rank) or FAKE_GPU,
    )
    return ranks


@pytest.fixture
def loader_kwargs(monkeypatch):
    """Record _build_loader kwargs; build unpinned (no accelerator to pin for)."""
    recorded = []
    real_build_loader = _hf_read._build_loader

    def build_loader(ds, **kwargs):
        recorded.append(kwargs)
        return real_build_loader(ds, **{**kwargs, "pin_memory": False})

    monkeypatch.setattr(_hf_read, "_build_loader", build_loader)
    return recorded


def test_build_loader_pins_memory_only_when_requested():
    kwargs = dict(batch_size=2, num_workers=0, prefetch_factor=2)
    assert _hf_read._build_loader([1, 2], **kwargs).pin_memory is False
    assert _hf_read._build_loader([1, 2], pin_memory=True, **kwargs).pin_memory


def test_run_epochs_feeds_rank0_device_with_pinned_loader(
    tmp_path, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    prefix, manifest = _ingest(tmp_path)

    _, rows, _, _ = _hf_read.run_epochs(
        prefix=prefix,
        fmt="pretok_parquet",
        access="sequential",
        num_workers=0,
        batch_size=8,
        rounds=2,
    )

    assert rows == [manifest["sample_count"]] * 2
    assert ranks_on_fake_gpu == [0]
    assert loader_kwargs[0]["pin_memory"] is True
    assert sync_calls == [FAKE_GPU, FAKE_GPU]


def test_run_epochs_on_cpu_neither_pins_nor_synchronizes(
    tmp_path, monkeypatch, sync_calls, loader_kwargs
):
    prefix, manifest = _ingest(tmp_path)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")

    _, rows, _, _ = _hf_read.run_epochs(
        prefix=prefix,
        fmt="pretok_parquet",
        access="sequential",
        num_workers=0,
        batch_size=8,
        rounds=1,
    )

    assert rows == [manifest["sample_count"]]
    assert loader_kwargs[0]["pin_memory"] is False
    assert sync_calls == []


def test_run_rank_epochs_feeds_its_own_rank_device(
    tmp_path, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    prefix, manifest = _ingest(tmp_path)

    per_epoch, _, _ = _hf_read.run_rank_epochs(
        1, 2, prefix, _params(manifest, split_by_node=True, world_size=2)
    )

    assert [rows for _, _, rows in per_epoch] == [manifest["sample_count"] // 2] * 2
    assert ranks_on_fake_gpu == [1]
    assert loader_kwargs[0]["pin_memory"] is True
    assert sync_calls == [FAKE_GPU, FAKE_GPU]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_run_epochs_delivers_batches_on_real_gpu(tmp_path, monkeypatch):
    # The device is explicit (run.py --device); nothing probes the host.
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    monkeypatch.setenv(accelerator.CHILD_MARKER_ENV, "1")
    prefix, manifest = _ingest(tmp_path)
    device = _hf_read.device_lib.rank_device(0)
    assert device is not None and device.type == "cuda"
    loader = _hf_read._build_loader(
        _hf_read._build_dataset(prefix, "pretok_parquet", "sequential", 0).with_format(
            "torch"
        ),
        batch_size=8,
        num_workers=0,
        prefetch_factor=2,
        pin_memory=True,
    )

    batches = list(_hf_read.device_lib.feed(loader, device))

    assert sum(len(b["label"]) for b in batches) == manifest["sample_count"]
    assert all(b["label"].device == device for b in batches)


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
def test_hf_driver_split_by_node_uses_distributed_runner(monkeypatch, kind):
    prefix = "file:///unused/"
    manifest = {"file_count": 4, "rows_per_file": 20, "sample_count": 80}
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    calls = []

    def fake_distributed(entry, pfx, params, **kwargs):
        calls.append((entry, pfx, params, kwargs))
        return ([0.1, 0.2], [manifest["sample_count"]] * 2, 0.05, 0.01)

    monkeypatch.setattr(_hf_read, "run_rank_epochs_distributed", fake_distributed)
    params = _params(manifest, split_by_node=True, world_size=2)
    result = _hf_read.HFReadDriver().run_read(prefix, params, manifest)

    assert len(calls) == 1
    assert calls[0][0] is _hf_read.worker_entry
    assert calls[0][1] == prefix
    assert calls[0][2] == params
    assert result.rows_per_epoch == [manifest["sample_count"]] * 2


@pytest.mark.parametrize(
    "kind, split_by_node, world_size",
    [("tpu", False, 4), ("cuda", False, 1), ("cuda", True, 1), ("tpu", True, 1)],
    ids=["tpu-nosplit-ws4", "cuda-nosplit-ws1", "cuda-split-ws1", "tpu-split-ws1"],
)
def test_hf_single_rank_on_accelerator_runs_isolated(
    monkeypatch, kind, split_by_node, world_size
):
    """Single-rank accelerator cases isolate outside pytest parent and skip torchrun."""
    prefix = "file:///unused/"
    manifest = {"file_count": 4, "rows_per_file": 20, "sample_count": 80}
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    monkeypatch.setattr(
        _hf_read,
        "run_epochs",
        lambda *a, **kw: pytest.fail(f"{kind} single-rank must not call run_epochs"),
    )
    monkeypatch.setattr(
        _hf_read,
        "run_rank_epochs",
        lambda *a, **kw: pytest.fail(
            f"{kind} single-rank must not call run_rank_epochs"
        ),
    )
    monkeypatch.setattr(
        _hf_read,
        "run_rank_epochs_distributed",
        lambda *a, **kw: pytest.fail("single-rank must not launch torchrun"),
    )
    monkeypatch.setattr(
        _hf_read.device_lib,
        "rank_device",
        lambda *a, **kw: pytest.fail(f"{kind} single-rank must not bind in parent"),
    )
    isolated = []

    def fake_isolated(entry, pfx, params, *, extra=None):
        isolated.append((entry, pfx, params.world_size, params.split_by_node, extra))
        return ([0.1], [manifest["sample_count"]], 0.05, 0.01)

    monkeypatch.setattr(_hf_read, "run_single_rank_isolated", fake_isolated)
    params = _params(
        manifest, split_by_node=split_by_node, world_size=world_size, rounds=1
    )
    result = _hf_read.HFReadDriver().run_read(prefix, params, manifest)

    assert isolated == [
        (_hf_read.worker_entry, prefix, 1, split_by_node, {"split": False})
    ]
    assert result.rows_per_epoch == [manifest["sample_count"]]


def test_hf_single_rank_cpu_stays_in_process(tmp_path, monkeypatch, no_launcher):
    """Single-rank CPU runs in-process without spawning a subprocess."""
    prefix, manifest = _ingest(tmp_path)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setattr(
        _hf_read,
        "run_single_rank_isolated",
        lambda *a, **kw: pytest.fail("CPU single-rank must stay in-process"),
    )
    params = _params(manifest, split_by_node=False, world_size=1, rounds=1)
    result = _hf_read.HFReadDriver().run_read(prefix, params, manifest)

    assert result.rows_per_epoch == [manifest["sample_count"]]


def test_run_rank_epochs_split_false_skips_node_split(
    tmp_path, monkeypatch, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    prefix, manifest = _ingest(tmp_path)

    def no_split(*args):
        raise AssertionError("split=False must not split by node")

    monkeypatch.setattr(_hf_read, "_split", no_split)
    per_epoch, _, _ = _hf_read.run_rank_epochs(
        0, 2, prefix, _params(manifest, world_size=2), split=False
    )

    assert [rows for _, _, rows in per_epoch] == [manifest["sample_count"]] * 2


def test_hf_driver_consults_device_pin_memory(
    tmp_path, monkeypatch, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    prefix, manifest = _ingest(tmp_path)
    pin_calls = []
    monkeypatch.setattr(
        _hf_read.device_lib,
        "pin_memory",
        lambda dev: pin_calls.append(dev) or False,
    )

    _hf_read.run_epochs(
        prefix=prefix,
        fmt="pretok_parquet",
        access="sequential",
        num_workers=0,
        batch_size=8,
        rounds=1,
    )
    _hf_read.run_rank_epochs(
        0, 1, prefix, _params(manifest, rounds=1, world_size=1), split=False
    )

    assert pin_calls == [FAKE_GPU, FAKE_GPU]
    assert [kw["pin_memory"] for kw in loader_kwargs] == [False, False]


def test_worker_entry_forwards_split_extra(
    tmp_path, monkeypatch, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    prefix, manifest = _ingest(tmp_path)

    def no_split(*args):
        raise AssertionError("split=False must not split by node")

    monkeypatch.setattr(_hf_read, "_split", no_split)
    per_epoch, _, _ = _hf_read.worker_entry(
        0,
        1,
        prefix,
        _params(manifest, rounds=1, world_size=1),
        None,
        {"split": False},
    )

    assert [rows for _, _, rows in per_epoch] == [manifest["sample_count"]]


@pytest.mark.parametrize("extra", [None, {}], ids=["none", "empty"])
def test_worker_entry_splits_by_node_by_default(
    tmp_path, sync_calls, ranks_on_fake_gpu, loader_kwargs, extra
):
    """Multi-rank accelerator runs pass no ``split``; each rank reads its share."""
    prefix, manifest = _ingest(tmp_path)

    per_epoch, _, _ = _hf_read.worker_entry(
        1,
        2,
        prefix,
        _params(manifest, rounds=1, split_by_node=True, world_size=2),
        None,
        extra,
    )

    assert [rows for _, _, rows in per_epoch] == [manifest["sample_count"] // 2]


@pytest.fixture
def no_launcher(monkeypatch):
    """Fail if a CPU run reaches torchrun or an isolated subprocess."""
    for name in ("run_torchrun", "run_subprocess", "run_json_worker"):
        monkeypatch.setattr(
            launcher,
            name,
            lambda *a, _name=name, **kw: pytest.fail(f"CPU must not call {_name}"),
        )


@pytest.mark.parametrize("world_size", [1, 2])
def test_hf_cpu_split_by_node_spawns_ranks_like_main(
    tmp_path, monkeypatch, no_launcher, world_size
):
    """CPU split_by_node runs main's mp.spawn ranks (even world_size=1)."""
    prefix, manifest = _ingest(tmp_path)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    spawned = []

    def fake_spawn(entry, pfx, params, *rank_args):
        spawned.append((entry, pfx, params.world_size, rank_args))
        return ([0.1], [manifest["sample_count"]], 0.05, 0.01)

    monkeypatch.setattr(_hf_read, "spawn_rank_epochs", fake_spawn)
    params = _params(manifest, split_by_node=True, world_size=world_size, rounds=1)

    result = _hf_read.HFReadDriver().run_read(prefix, params, manifest)

    assert spawned == [(_hf_read._rank_entry, prefix, world_size, ())]
    assert result.rows_per_epoch == [manifest["sample_count"]]


def test_hf_cpu_split_by_node_reads_disjoint_shards_with_real_spawn(
    tmp_path, monkeypatch, no_launcher
):
    """End to end: main's mp.spawn ranks split the corpus on CPU."""
    prefix, manifest = _ingest(tmp_path)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    params = _params(manifest, split_by_node=True, world_size=2, rounds=1)

    result = _hf_read.HFReadDriver().run_read(prefix, params, manifest)

    assert result.rows_per_epoch == [manifest["sample_count"]]
