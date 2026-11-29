import contextlib
import json
import pathlib
import time
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("transformers")

from gcsfs.tests.perf.subsystembenchmarks.checkpointing import (  # noqa: E402
    model_staging,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch import (  # noqa: E402
    common,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.layout import (  # noqa: E402
    Layout,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.tests.tiny import (  # noqa: E402
    make_params,
    run_test_ranks,
)


def test_import_fsspec_filesystem_returns_reader_and_writer():
    reader_cls, writer_cls = common.import_fsspec_filesystem()
    assert reader_cls.__name__ == "FsspecReader"
    assert writer_cls.__name__ == "FsspecWriter"


def test_timed_synchronizes_accelerator_inside_the_window(monkeypatch):
    events = []
    cuda = torch.device("cuda", 0)
    monkeypatch.setattr(common.dist, "barrier", lambda: events.append("barrier"))
    monkeypatch.setattr(
        common.accelerator, "synchronize", lambda dev: events.append(("sync", dev))
    )

    begin, end = common.timed(cuda, lambda x: events.append(("fn", x)), 1)
    assert begin <= end
    assert events == ["barrier", ("fn", 1), ("sync", cuda), "barrier"]


def test_warm_up_touches_storage_then_synchronizes(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(
        common.accelerator, "synchronize", lambda dev: events.append(dev)
    )
    common.warm_up(tmp_path.as_uri(), torch.device("cuda", 0))
    assert events == [torch.device("cuda", 0)]


def test_prepare_rejects_bad_layouts_before_staging_and_ensures_canonical(
    tmp_path, tiny_models, monkeypatch
):
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(tmp_path / "cache"))
    events = []
    real_lock = common.model_lock

    @contextlib.contextmanager
    def spy_lock(mid):
        with real_lock(mid):
            events.append(("lock_enter", mid))
            try:
                yield
            finally:
                events.append(("lock_exit", mid))

    real_build_model = common.build_model

    def spy_build_model(mid):
        events.append(("build_model", mid))
        return real_build_model(mid)

    monkeypatch.setattr(common, "model_lock", spy_lock)
    monkeypatch.setattr(common, "build_model", spy_build_model)
    monkeypatch.setattr(
        common, "_stage_model_locked", lambda mid: events.append(("stage", mid))
    )
    monkeypatch.setattr(
        common,
        "ensure_canonical_weights",
        lambda mid: events.append(("canonical", mid)),
    )
    driver = common.DCPDriver()
    fsdp = Layout("fsdp", world_size=2, data_parallel_size=2)
    tp = Layout("tp", world_size=2, tensor_parallel_size=2)

    tied_dir = tmp_path / "tied"
    tied_dir.mkdir()
    with open(f"{tiny_models['llama']}/config.json") as f:
        cfg = json.load(f)
    cfg["tie_word_embeddings"] = True
    (tied_dir / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        driver.prepare(make_params(str(tied_dir)), fsdp)

    olmoe = make_params(tiny_models["olmoe"])
    for layouts in ((tp,), (fsdp, tp)):
        with pytest.raises(ValueError, match="MoE"):
            driver.prepare(olmoe, *layouts)
    assert not any(ev[0] in ("stage", "canonical") for ev in events)
    assert events == [
        ("lock_enter", str(tied_dir)),
        ("build_model", str(tied_dir)),
        ("lock_exit", str(tied_dir)),
        ("lock_enter", tiny_models["olmoe"]),
        ("build_model", tiny_models["olmoe"]),
        ("lock_exit", tiny_models["olmoe"]),
        ("lock_enter", tiny_models["olmoe"]),
        ("build_model", tiny_models["olmoe"]),
        ("lock_exit", tiny_models["olmoe"]),
    ]

    events.clear()
    driver.prepare(olmoe, fsdp, fsdp)
    assert events == [
        ("lock_enter", tiny_models["olmoe"]),
        ("build_model", tiny_models["olmoe"]),
        ("stage", tiny_models["olmoe"]),
        ("canonical", tiny_models["olmoe"]),
        ("lock_exit", tiny_models["olmoe"]),
    ]


def test_prepare_rejects_symlink_staged_dir_before_autoconfig(
    tmp_path, tiny_models, monkeypatch
):
    import os
    import shutil

    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch import (
        model as model_mod,
    )

    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(tmp_path / "cache"))
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    shutil.copyfile(
        os.path.join(tiny_models["llama"], "config.json"),
        decoy / "config.json",
    )

    model_id = "gs://bucket/symlink-decoy"
    staged_dir = model_staging.model_dir(model_id)
    os.symlink(decoy, staged_dir)

    monkeypatch.setattr(
        model_mod.AutoConfig,
        "from_pretrained",
        lambda *a, **k: pytest.fail(
            "AutoConfig.from_pretrained must not open a symlinked staged_dir"
        ),
    )
    monkeypatch.setattr(
        common,
        "_stage_model_locked",
        lambda mid: pytest.fail("_stage_model_locked must not run on symlink"),
    )
    monkeypatch.setattr(
        common,
        "ensure_canonical_weights",
        lambda mid: pytest.fail("ensure_canonical_weights must not run on symlink"),
    )

    driver = common.DCPDriver()
    fsdp = Layout("fsdp", world_size=2, data_parallel_size=2)
    with pytest.raises(ValueError, match="symlink"):
        driver.prepare(make_params(model_id), fsdp)
    assert os.path.islink(staged_dir)


def test_is_checkpoint_file():
    driver = common.DCPDriver()
    assert driver.is_checkpoint_file("ckpt/__0_0.distcp")
    assert driver.is_checkpoint_file("ckpt/.metadata")
    assert not driver.is_checkpoint_file("ckpt/rank0.json")


def test_rank_session_binds_device_and_tears_down(monkeypatch):
    calls = SimpleNamespace(setup=None, destroyed=0, threads=[])
    monkeypatch.setattr(
        common,
        "setup_distributed_env",
        lambda: (setattr(calls, "setup", True), torch.device("cpu"))[1],
    )
    monkeypatch.setattr(
        common.dist,
        "destroy_process_group",
        lambda: setattr(calls, "destroyed", calls.destroyed + 1),
    )
    monkeypatch.setattr(
        common.torch, "set_num_threads", lambda n: calls.threads.append(n)
    )
    with pytest.raises(RuntimeError, match="boom"):
        with common.rank_session() as device:
            assert device == torch.device("cpu")
            raise RuntimeError("boom")
    assert calls.setup is True
    assert calls.destroyed == 1
    assert len(calls.threads) == 1


def test_rank_session_skips_set_num_threads_on_accelerator(monkeypatch):
    calls = SimpleNamespace(destroyed=0, threads=[])
    monkeypatch.setattr(
        common,
        "setup_distributed_env",
        lambda: torch.device("cuda", 0),
    )
    monkeypatch.setattr(
        common.dist,
        "destroy_process_group",
        lambda: setattr(calls, "destroyed", calls.destroyed + 1),
    )
    monkeypatch.setattr(
        common.torch, "set_num_threads", lambda n: calls.threads.append(n)
    )
    with common.rank_session() as device:
        assert device == torch.device("cuda", 0)
    assert calls.destroyed == 1
    assert calls.threads == []


def _fail_rank_in_reverse_order(rank, world_size, port, prefix, params, q):
    del port, params, q
    marker_dir = pathlib.Path(prefix)
    if rank < world_size - 1:
        next_marker = marker_dir / f"rank-{rank + 1}"
        deadline = time.monotonic() + 10.0
        while not next_marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
    (marker_dir / f"rank-{rank}").write_text("done")
    raise ValueError(f"boom-rank-{rank}")


def test_run_test_ranks_drains_all_errors_sorted_by_rank(tmp_path):
    with pytest.raises(RuntimeError) as exc_info:
        run_test_ranks(
            str(tmp_path), make_params(world_size=3), _fail_rank_in_reverse_order, 3
        )

    msg = str(exc_info.value)
    positions = []
    for rank in range(3):
        header = f"rank {rank} raised ValueError: boom-rank-{rank}"
        assert header in msg
        positions.append(msg.index(header))
    assert positions == sorted(positions)
