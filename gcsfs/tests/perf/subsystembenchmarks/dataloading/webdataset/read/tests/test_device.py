"""WebDataset read driver wiring for CPU/GPU/TPU delivery."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("webdataset")
pytest.importorskip("PIL")

from gcsfs.tests.perf.subsystembenchmarks._common import (  # noqa: E402
    accelerator,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.webdataset import (  # noqa: E402
    configs,
    imagegen,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.webdataset.read import (  # noqa: E402
    driver,
)

FAKE_GPU = torch.device("meta")
_TINY_PIXEL_BUDGET = imagegen.FACTOR * imagegen.FACTOR * 4
_FILES, _ROWS = 2, 3


def _params(**overrides):
    cases = configs.WebDatasetReadConfigurator(configs.__file__).generate_cases()
    params = next(c for c in cases if c.sweep_axis == "baseline")
    params.file_count = _FILES
    params.rows_per_file = _ROWS
    params.pixel_budget = _TINY_PIXEL_BUDGET
    params.access = "sequential"
    params.num_workers = 0
    params.batch_size = 2
    params.split_by_node = False
    params.world_size = 1
    params.rounds = 2
    for key, value in overrides.items():
        setattr(params, key, value)
    return params


@pytest.fixture
def prefix(tmp_path):
    root = str(tmp_path) + "/data/"
    imagegen.ingest_tar_shards(
        root,
        fmt="image_tar",
        file_count=_FILES,
        rows_per_file=_ROWS,
        pixel_budget=_TINY_PIXEL_BUDGET,
        image_encoding="jpeg",
        jpeg_quality=75,
        sample_shape="pairs",
    )
    return root


@pytest.fixture
def sync_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(accelerator, "synchronize", calls.append)
    return calls


@pytest.fixture
def ranks_on_fake_gpu(monkeypatch):
    ranks = []
    monkeypatch.setattr(
        driver.device_lib, "rank_device", lambda rank: ranks.append(rank) or FAKE_GPU
    )
    return ranks


@pytest.fixture
def loader_kwargs(monkeypatch):
    """Record build_loader kwargs; build unpinned (no accelerator to pin for)."""
    recorded = []
    real_build_loader = driver.build_loader

    def build_loader(dataset, params, **kwargs):
        recorded.append(kwargs)
        return real_build_loader(dataset, params, **{**kwargs, "pin_memory": False})

    monkeypatch.setattr(driver, "build_loader", build_loader)
    return recorded


def test_build_loader_pins_memory_only_when_requested(prefix):
    params = _params()
    dataset = driver.build_dataset(prefix, params, split_by_node=False)
    assert driver.build_loader(dataset, params).pin_memory is False
    assert driver.build_loader(dataset, params, pin_memory=True).pin_memory is True


def test_run_rank_epochs_feeds_its_rank_device_with_pinned_loader(
    prefix, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    per_epoch, _, _ = driver.run_rank_epochs(
        0, 1, prefix, _params(decode=True), sample_count=_FILES * _ROWS
    )

    assert [rows for _, _, rows in per_epoch] == [_FILES * _ROWS] * 2
    assert ranks_on_fake_gpu == [0]
    assert loader_kwargs[0]["pin_memory"] is True
    assert sync_calls == [FAKE_GPU, FAKE_GPU]


def test_run_rank_epochs_without_decode_skips_the_gpu(
    prefix, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    per_epoch, _, _ = driver.run_rank_epochs(
        0, 1, prefix, _params(decode=False), sample_count=_FILES * _ROWS
    )

    assert [rows for _, _, rows in per_epoch] == [_FILES * _ROWS] * 2
    assert ranks_on_fake_gpu == []
    assert loader_kwargs[0]["pin_memory"] is False
    assert sync_calls == []


@pytest.mark.parametrize("decode", [False, True])
def test_feed_moves_decoded_images_and_leaves_raw_bytes_on_host(
    prefix, sync_calls, decode
):
    params = _params(decode=decode)
    with driver.case_read_env(params):
        dataset = driver.build_dataset(prefix, params, split_by_node=False)
        loader = driver.build_loader(dataset, params)
        batches = list(driver.device_lib.feed(loader, FAKE_GPU))

    samples = [sample for batch in batches for sample in batch]
    images = [image for sample in samples for image in sample["images"]]
    assert len(samples) == _FILES * _ROWS
    assert images
    if decode:
        assert all(image.device == FAKE_GPU for image in images)
    else:
        assert all(isinstance(image, bytes) for image in images)
    assert sync_calls == [FAKE_GPU]


def test_resampled_rounds_still_synchronize_after_stopping_at_target(
    prefix, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    per_epoch, _, _ = driver.run_rank_epochs(
        0,
        1,
        prefix,
        _params(resampled=True, decode=True),
        sample_count=_FILES * _ROWS,
    )

    assert [rows for _, _, rows in per_epoch] == [_FILES * _ROWS] * 2
    assert sync_calls == [FAKE_GPU, FAKE_GPU]


def test_run_rank_epochs_on_cpu_neither_pins_nor_synchronizes(
    prefix, monkeypatch, sync_calls, loader_kwargs
):
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")

    per_epoch, _, _ = driver.run_rank_epochs(
        0, 1, prefix, _params(rounds=1), sample_count=_FILES * _ROWS
    )

    assert per_epoch[0][2] == _FILES * _ROWS
    assert loader_kwargs[0]["pin_memory"] is False
    assert sync_calls == []


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
@pytest.mark.parametrize("decode", [False, True])
def test_split_run_launches_undecoded_ranks_on_cpu(monkeypatch, decode, kind):
    prefix = "file:///unused/"
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    seen = []

    def fake_distributed(entry, pfx, params, *, extra=None, cpu_only=False):
        seen.append((entry, pfx, params, extra, cpu_only))
        return ([0.1], [_FILES * _ROWS], 0.05, 0.01)

    monkeypatch.setattr(driver, "run_rank_epochs_distributed", fake_distributed)
    params = _params(split_by_node=True, world_size=2, decode=decode, rounds=1)
    result = driver.WebDatasetReadDriver().run_read(
        prefix, params, {"sample_count": _FILES * _ROWS}
    )

    assert len(seen) == 1
    entry, pfx, got_params, extra, cpu_only = seen[0]
    assert entry is driver.worker_entry
    assert pfx == prefix
    assert got_params == params
    assert extra == {"cache_root": None, "sample_count": _FILES * _ROWS}
    assert cpu_only is not decode
    assert result.rows_per_epoch == [_FILES * _ROWS]


@pytest.mark.parametrize("kind", ["cuda", "tpu"])
@pytest.mark.parametrize(
    "split_by_node, world_size",
    [(False, 4), (True, 1)],
    ids=["nosplit-ws4", "split-ws1"],
)
def test_accelerator_single_rank_decoded_isolates_in_subprocess(
    monkeypatch, kind, split_by_node, world_size
):
    """Single-rank decoded on CUDA or TPU isolates outside parent without torchrun."""
    prefix = "file:///unused/"
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    parent_binds = []
    monkeypatch.setattr(
        driver.device_lib, "rank_device", lambda r: parent_binds.append(r)
    )
    monkeypatch.setattr(
        driver,
        "run_rank_epochs",
        lambda *a, **kw: pytest.fail(f"{kind} single-rank must not run in-process"),
    )
    monkeypatch.setattr(
        driver,
        "run_rank_epochs_distributed",
        lambda *a, **kw: pytest.fail("single-rank must not launch torchrun"),
    )
    isolated = []

    def fake_isolated(entry, pfx, params, *, extra=None, cpu_only=False):
        isolated.append(
            (entry, pfx, params.world_size, params.split_by_node, extra, cpu_only)
        )
        return ([0.1], [_FILES * _ROWS], 0.05, 0.01)

    monkeypatch.setattr(driver, "run_single_rank_isolated", fake_isolated)
    params = _params(
        split_by_node=split_by_node, world_size=world_size, decode=True, rounds=1
    )
    assert params.host_only() is False
    res = driver.WebDatasetReadDriver().run_read(
        prefix, params, {"sample_count": _FILES * _ROWS}
    )

    assert parent_binds == []
    assert isolated == [
        (
            driver.worker_entry,
            prefix,
            1,
            split_by_node,
            {"cache_root": None, "sample_count": _FILES * _ROWS},
            False,
        )
    ]
    assert res.rows_per_epoch == [_FILES * _ROWS]


def test_wds_host_only_launches_cpu_only(prefix, monkeypatch):
    """decode=False declares host_only(), launches cpu_only=True off CPU, and never binds."""
    assert _params(decode=False).host_only() is True
    assert _params(decode=True).host_only() is False

    binds = []
    monkeypatch.setattr(
        accelerator, "bind_rank", lambda *a, **kw: binds.append(("bind", a, kw))
    )
    monkeypatch.setattr(
        driver.device_lib,
        "rank_device",
        lambda *a, **kw: binds.append(("rank_device", a, kw)),
    )

    # Non-CPU hosts isolate both single-rank and multi-rank undecoded runs with cpu_only=True.
    for kind in ("tpu", "cuda"):
        isolated, distributed = [], []

        def fake_isolated(entry, pfx, params, *, extra=None, cpu_only=False):
            isolated.append((entry, pfx, params.world_size, extra, cpu_only))
            return ([0.1], [_FILES * _ROWS], 0.05, 0.01)

        def fake_distributed(entry, pfx, params, *, extra=None, cpu_only=False):
            distributed.append((entry, pfx, params.world_size, extra, cpu_only))
            return ([0.1], [_FILES * _ROWS], 0.05, 0.01)

        with monkeypatch.context() as mp:
            mp.setattr(accelerator, "device_kind", lambda k=kind: k)
            mp.setattr(
                driver,
                "run_rank_epochs",
                lambda *a, **kw: pytest.fail(
                    f"{kind} host-only run must not execute in-process"
                ),
            )
            mp.setattr(driver, "run_single_rank_isolated", fake_isolated)
            mp.setattr(driver, "run_rank_epochs_distributed", fake_distributed)

            single_params = _params(
                split_by_node=False, world_size=1, decode=False, rounds=1
            )
            res_single = driver.WebDatasetReadDriver().run_read(
                prefix, single_params, {"sample_count": _FILES * _ROWS}
            )
            assert res_single.rows_per_epoch == [_FILES * _ROWS]
            assert isolated == [
                (
                    driver.worker_entry,
                    prefix,
                    1,
                    {"cache_root": None, "sample_count": _FILES * _ROWS},
                    True,
                )
            ]
            assert distributed == []

            multi_params = _params(
                split_by_node=True, world_size=2, decode=False, rounds=1
            )
            res_multi = driver.WebDatasetReadDriver().run_read(
                prefix, multi_params, {"sample_count": _FILES * _ROWS}
            )
            assert res_multi.rows_per_epoch == [_FILES * _ROWS]
            assert distributed == [
                (
                    driver.worker_entry,
                    prefix,
                    2,
                    {"cache_root": None, "sample_count": _FILES * _ROWS},
                    True,
                )
            ]

    # CPU single-rank undecoded stays in-process and never touches bind_rank.
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setattr(
        driver,
        "run_single_rank_isolated",
        lambda *a, **kw: pytest.fail("CPU single-rank must stay in-process"),
    )
    monkeypatch.setattr(
        driver,
        "run_rank_epochs_distributed",
        lambda *a, **kw: pytest.fail("CPU single-rank must not launch torchrun"),
    )
    res_cpu = driver.WebDatasetReadDriver().run_read(
        prefix,
        _params(split_by_node=False, world_size=1, decode=False, rounds=1),
        {"sample_count": _FILES * _ROWS},
    )
    assert res_cpu.rows_per_epoch == [_FILES * _ROWS]
    assert binds == []


def test_wds_host_only_listed_on_4_chip_tpu():
    """decode=False ws=8 cases need 0 TPU chips and appear on a 4-chip TPU host."""
    from gcsfs.tests.perf.subsystembenchmarks._common import placement

    repo_root = Path(__file__).resolve().parents[8]
    run_script = (
        repo_root / "gcsfs" / "tests" / "perf" / "subsystembenchmarks" / "run.py"
    )
    assert run_script.is_file(), f"unexpected repo_root: {repo_root}"

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(repo_root)
    )
    for key in (
        "GCSFS_SUBSYSTEM_NODES",
        "GCSFS_SUBSYSTEM_CASES",
        "GCSFS_SUBSYSTEM_SWEEP_AXES",
        "GCSFS_SUBSYSTEM_CONFIG",
        "GCSFS_BENCHMARK_FILTER",
        "GCSFS_SUBSYSTEM_BUCKET_TYPE",
    ):
        env.pop(key, None)

    proc = subprocess.run(
        [
            sys.executable,
            str(run_script),
            "--group=dataloading/webdataset",
            "--device=tpu",
            "--devices-per-node=4",
            "--list-cases",
        ],
        cwd=str(repo_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    cases = json.loads(proc.stdout)
    enabled = configs.WebDatasetReadConfigurator(configs.__file__).generate_cases()
    assert enabled and all(c.host_only() and c.world_size == 8 for c in enabled)
    assert {entry["id"] for entry in cases} == {c.name for c in enabled}
    assert all(entry["nodes"] == 1 for entry in cases)
    # Contrast: a decoded ws=8 case cannot fit on a 4-device TPU host.
    decoded_ws8 = _params(decode=True, split_by_node=True, world_size=8)
    assert isinstance(placement.plan(decoded_ws8, "tpu", 4, None), placement.Skip)


def test_wds_driver_consults_device_pin_memory(
    prefix, monkeypatch, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    pin_calls = []
    monkeypatch.setattr(
        driver.device_lib,
        "pin_memory",
        lambda dev: pin_calls.append(dev) or False,
    )

    driver.run_rank_epochs(
        0, 1, prefix, _params(decode=True, rounds=1), sample_count=_FILES * _ROWS
    )

    assert pin_calls == [FAKE_GPU]
    assert loader_kwargs[0]["pin_memory"] is False


def test_worker_runs_the_entry_with_rebuilt_params(
    prefix, tmp_path, monkeypatch, sync_calls, ranks_on_fake_gpu, loader_kwargs
):
    """The single-rank worker rebuilds the params dataclass and omits RANK/WORLD_SIZE."""
    from gcsfs.tests.perf.subsystembenchmarks.dataloading import _worker
    from gcsfs.tests.perf.subsystembenchmarks.dataloading import driver as dl_driver
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.tests import _worker_entries

    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    spec_file = str(tmp_path / "spec.json")
    result_file = str(tmp_path / "result.json")
    params = _params(access="shuffled", decode=True, rounds=1)
    _worker_entries.write_spec(
        spec_file, prefix, params, {"cache_root": None, "sample_count": _FILES * _ROWS}
    )

    _worker.main(
        [
            "--entry",
            dl_driver.qualified_name(driver.worker_entry),
            "--spec-file",
            spec_file,
            "--result-file",
            result_file,
        ]
    )

    _, rows, _, _ = _worker_entries.read_result(result_file)
    assert rows == [_FILES * _ROWS]
    assert ranks_on_fake_gpu == [0]
    assert sync_calls == [FAKE_GPU]
    assert "RANK" not in os.environ
    assert "WORLD_SIZE" not in os.environ


@pytest.mark.parametrize("decode", [False, True])
@pytest.mark.parametrize("world_size", [1, 2])
def test_cpu_split_by_node_spawns_ranks_like_main(
    prefix, monkeypatch, world_size, decode
):
    """CPU split_by_node runs main's mp.spawn ranks and never launches workers."""
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    for name in ("run_torchrun", "run_subprocess", "run_json_worker"):
        monkeypatch.setattr(
            launcher,
            name,
            lambda *a, _name=name, **kw: pytest.fail(f"CPU must not call {_name}"),
        )
    spawned = []

    def fake_spawn(entry, pfx, params, *rank_args):
        spawned.append((entry, pfx, params.world_size, rank_args))
        return ([0.1], [_FILES * _ROWS], 0.05, 0.01)

    monkeypatch.setattr(driver, "spawn_rank_epochs", fake_spawn)
    params = _params(split_by_node=True, world_size=world_size, decode=decode, rounds=1)

    result = driver.WebDatasetReadDriver().run_read(
        prefix, params, {"sample_count": _FILES * _ROWS}
    )

    assert spawned == [(driver._rank_entry, prefix, world_size, (None, _FILES * _ROWS))]
    assert result.rows_per_epoch == [_FILES * _ROWS]
