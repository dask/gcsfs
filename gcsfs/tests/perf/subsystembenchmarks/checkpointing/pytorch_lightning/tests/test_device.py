"""Tests for Lightning's CPU main path and its GPU subprocess/torchrun path."""

from __future__ import annotations

import json
import os
import stat
from types import SimpleNamespace

import pytest

L = pytest.importorskip("lightning.pytorch")
torch = pytest.importorskip("torch")
from lightning.pytorch.strategies import SingleDeviceStrategy  # noqa: E402
from lightning.pytorch.trainer.states import TrainerFn  # noqa: E402

from gcsfs.tests.perf.subsystembenchmarks._common import (  # noqa: E402
    accelerator,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning import (  # noqa: E402
    _worker,
    common,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.parameters import (  # noqa: E402
    PLCheckpointParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.read import (  # noqa: E402
    driver as read_driver,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.write import (  # noqa: E402
    driver as write_driver,
)


def _make_params(
    strategy="ddp",
    world_size=4,
    tp=2,
    dp=2,
    rounds=1,
    model_id="gs://bucket/Llama-3.1-8B",
    setup_world_size=None,
):
    return PLCheckpointParameters(
        name="pl-test",
        bucket_name="",
        bucket_type="regional",
        rounds=rounds,
        scenario="checkpoint_write",
        framework="pytorch_lightning",
        model_id=model_id,
        strategy=strategy,
        world_size=world_size,
        tensor_parallel_size=tp,
        data_parallel_size=dp,
        setup_world_size=setup_world_size,
    )


def test_trainer_device_args(monkeypatch):
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    assert common.trainer_device_args(4) == {"accelerator": "cpu", "devices": 4}

    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    assert common.trainer_device_args(8) == {"accelerator": "gpu", "devices": 8}

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    with pytest.raises(ValueError, match="tpu"):
        common.trainer_device_args(8)


@pytest.mark.parametrize(
    "strategy",
    [
        "ddp",
        "fsdp_sharded",
        "fsdp_full",
        "model_parallel_sharded",
        "model_parallel_full",
    ],
)
@pytest.mark.parametrize(
    "kind,expected_backend",
    [("cpu", "gloo"), ("cuda", "nccl")],
)
def test_strategy_backend_matches_accelerator(
    monkeypatch, strategy, kind, expected_backend
):
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    strat = common.get_strategy(_make_params(strategy=strategy))
    assert strat._process_group_backend == expected_backend


def test_root_device_override_cpu_only(monkeypatch):
    for cls, kwargs in (
        (common.HostAwareFSDPStrategy, {}),
        (
            common.HostAwareModelParallelStrategy,
            {"tensor_parallel_size": 2, "data_parallel_size": 2},
        ),
    ):
        strat = cls(**kwargs)
        monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
        assert strat.root_device == torch.device("cpu")

        monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
        fake_gpu = torch.device("cuda", 3)
        strat.parallel_devices = [fake_gpu]
        strat.cluster_environment = SimpleNamespace(local_rank=lambda: 0)
        assert strat.root_device == fake_gpu


def test_accelerator_read_trainer_uses_device_args_and_disables_logger(monkeypatch):
    events = []

    class _FakeStrategy:
        restore_checkpoint_after_setup = False

        def connect(self, model):
            events.append("connect")

        def setup_environment(self):
            events.append("setup_environment")

        def setup(self, trainer):
            events.append("setup")

    recorded_trainer_args = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            recorded_trainer_args.update(kwargs)
            self.strategy = _FakeStrategy()
            self.state = SimpleNamespace(fn=None)

    fake_model = SimpleNamespace(to=lambda dtype: fake_model, trainer=None)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(_worker, "DummyModel", lambda params: fake_model)
    monkeypatch.setattr(_worker.L, "Trainer", _FakeTrainer)
    monkeypatch.setattr(
        _worker, "_call_configure_model", lambda t: events.append("configure_model")
    )

    trainer = _worker._setup_read_trainer("gs://b/p", _make_params(), world_size=4)
    assert recorded_trainer_args["accelerator"] == "gpu"
    assert recorded_trainer_args["devices"] == 4
    assert recorded_trainer_args["logger"] is False
    assert trainer.state.fn == TrainerFn.FITTING
    assert events == ["connect", "setup_environment", "configure_model", "setup"]


def test_accelerator_single_save_times_in_on_train_end_and_syncs(monkeypatch):
    events = []
    fake_dev = torch.device("cuda", 0)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(
        accelerator, "bind_rank", lambda r: events.append(("bind", r)) or fake_dev
    )
    monkeypatch.setattr(
        accelerator, "synchronize", lambda d: events.append(("sync", d))
    )

    fake_model = SimpleNamespace(to=lambda dtype: fake_model)
    recorded_args = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            recorded_args.update(kwargs)

        def fit(self, model, train_dataloaders=None):
            events.append("fit")
            for cb in recorded_args["callbacks"]:
                cb.on_train_end(self, model)

        def save_checkpoint(self, path):
            events.append(("save", path))

    monkeypatch.setattr(_worker, "DummyModel", lambda params: fake_model)
    monkeypatch.setattr(_worker.L, "Trainer", _FakeTrainer)
    durations = _worker.run_single_save(
        "gs://b/p", _make_params(strategy="single", world_size=1, rounds=1)
    )
    assert len(durations) == 1
    assert recorded_args["accelerator"] == "gpu"
    assert recorded_args["devices"] == 1
    assert recorded_args["logger"] is False
    assert events == [
        ("bind", 0),
        "fit",
        ("save", "gs://b/p/model.ckpt"),
        ("sync", fake_dev),
    ]


def test_distributed_save_and_load_invoke_run_torchrun_and_stage_model(monkeypatch):
    staged = []
    launches = []
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")

    monkeypatch.setattr(write_driver, "stage_gcs_model", lambda m: staged.append(m))
    monkeypatch.setattr(read_driver, "stage_gcs_model", lambda m: staged.append(m))

    def fake_run_torchrun(module, args, *, world_size, rdzv_id, **kwargs):
        launches.append((module, list(args), world_size, rdzv_id))
        if "--result-file" in args:
            rf = args[args.index("--result-file") + 1]
            with open(rf, "w", encoding="utf-8") as f:
                json.dump({"durations": [1.5, 2.5]}, f)
        return True

    monkeypatch.setattr(launcher, "run_torchrun", fake_run_torchrun)

    params = _make_params(strategy="ddp", world_size=4, rounds=2, setup_world_size=2)
    write_driver.PLCheckpointWriteDriver().setup("gs://b/p", params)
    write_res = write_driver.PLCheckpointWriteDriver().run("gs://b/p", params)
    assert write_res.durations == [1.5, 2.5]
    assert write_res.window is None
    assert write_res.resource_metrics is None

    read_driver.PLCheckpointReadDriver().setup("gs://b/p", params)
    read_res = read_driver.PLCheckpointReadDriver().run("gs://b/p", params)
    assert read_res.durations == [1.5, 2.5]
    assert read_res.window is None
    assert read_res.resource_metrics is None

    # Staging happens in setup(), outside the monitored run().
    assert staged == ["gs://bucket/Llama-3.1-8B"] * 2
    expected_mod = (
        "gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning._worker"
    )
    assert [m for m, _, _, _ in launches] == [expected_mod] * 3
    ops = [args[args.index("--op") + 1] for _, args, _, _ in launches]
    assert ops == ["save", "setup_load", "load"]
    world_sizes = [ws for _, _, ws, _ in launches]
    assert world_sizes == [4, 2, 4]


@pytest.fixture
def tiny_llama_dir(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    path = tmp_path / "tiny-llama"
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(path)
    return str(path)


def test_timed_saves_run_before_strategy_teardown(
    monkeypatch, tmp_path, tiny_llama_dir
):
    from lightning.pytorch.strategies.strategy import Strategy

    order = []
    orig_teardown, orig_save = Strategy.teardown, L.Trainer.save_checkpoint
    monkeypatch.setattr(
        Strategy,
        "teardown",
        lambda self: (order.append("teardown"), orig_teardown(self)),
    )
    monkeypatch.setattr(
        L.Trainer,
        "save_checkpoint",
        lambda self, *a, **k: (
            order.append("save_checkpoint"),
            orig_save(self, *a, **k),
        ),
    )
    params = _make_params(
        strategy="single", world_size=1, rounds=2, model_id=tiny_llama_dir
    )

    durations = _worker.run_single_save(str(tmp_path / "ckpt"), params)

    assert order == ["save_checkpoint", "save_checkpoint", "teardown"]
    assert len(durations) == 2
    assert os.path.isfile(tmp_path / "ckpt" / "model.ckpt")


def test_cpu_single_save_keeps_main_timing_after_fit_and_default_logger(
    monkeypatch, tmp_path, tiny_llama_dir
):
    from lightning.pytorch.strategies.strategy import Strategy

    order = []
    orig_teardown, orig_save = Strategy.teardown, L.Trainer.save_checkpoint
    orig_init = L.Trainer.__init__
    trainer_kwargs = {}
    monkeypatch.setattr(
        L.Trainer,
        "__init__",
        lambda self, **k: (trainer_kwargs.update(k), orig_init(self, **k))[1],
    )
    monkeypatch.setattr(
        Strategy,
        "teardown",
        lambda self: (order.append("teardown"), orig_teardown(self)),
    )
    monkeypatch.setattr(
        L.Trainer,
        "save_checkpoint",
        lambda self, *a, **k: (
            order.append("save_checkpoint"),
            orig_save(self, *a, **k),
        ),
    )
    _forbid_launchers(monkeypatch)
    params = _make_params(
        strategy="single", world_size=1, rounds=2, model_id=tiny_llama_dir
    )

    res = write_driver.PLCheckpointWriteDriver().run(str(tmp_path / "ckpt"), params)

    # Main times saves after fit() returned (strategy torn down), with its logger.
    assert order == ["teardown", "save_checkpoint", "save_checkpoint"]
    assert "logger" not in trainer_kwargs and "callbacks" not in trainer_kwargs
    assert len(res.durations) == 2


def _forbid_launchers(monkeypatch):
    """CPU without --nodes must keep main's mp.spawn / in-process path."""
    for name in ("run_torchrun", "run_subprocess"):
        monkeypatch.setattr(
            launcher,
            name,
            lambda *a, _n=name, **k: pytest.fail(f"CPU main path called {_n}"),
        )


def _force_torchrun_path(monkeypatch):
    monkeypatch.setattr(launcher, "use_torchrun", lambda *a, **k: True)


def test_cpu_distributed_save_and_load_use_main_mp_spawn(monkeypatch):
    _forbid_launchers(monkeypatch)
    monkeypatch.setattr(
        write_driver,
        "stage_gcs_model",
        lambda m: pytest.fail("CPU reads the pre-staged model"),
    )
    monkeypatch.setattr(
        read_driver,
        "stage_gcs_model",
        lambda m: pytest.fail("CPU reads the pre-staged model"),
    )
    calls = []

    def fake_run_split(prefix, params, target_fn, world_size_override=None):
        calls.append((target_fn, world_size_override))
        return [1.0, 2.0]

    monkeypatch.setattr(write_driver, "run_split", fake_run_split)
    monkeypatch.setattr(read_driver, "run_split", fake_run_split)
    params = _make_params(strategy="ddp", world_size=4, rounds=2, setup_world_size=2)

    write_driver.PLCheckpointWriteDriver().setup("gs://b/p", params)
    assert write_driver.PLCheckpointWriteDriver().run("gs://b/p", params).durations == [
        1.0,
        2.0,
    ]
    read_driver.PLCheckpointReadDriver().setup("gs://b/p", params)
    assert read_driver.PLCheckpointReadDriver().run("gs://b/p", params).durations == [
        1.0,
        2.0,
    ]
    assert calls == [
        (write_driver._rank_save, None),
        (read_driver._rank_setup_checkpoint, 2),
        (read_driver._rank_load, None),
    ]
    assert read_driver.PLCheckpointReadDriver().read_count(params) == 4


def test_cpu_load_step_matches_main(monkeypatch):
    events = []
    strategy = SimpleNamespace(
        load_checkpoint=lambda p, **kw: events.append(("load", p, kw)) or {"state": 1},
        load_model_state_dict=lambda ck: events.append("model"),
        load_optimizer_state_dict=lambda ck: events.append("optim"),
    )
    read_driver._load_step(SimpleNamespace(strategy=strategy), "ckpt")
    # Main's timed step (no restore), but never unpickling GCS objects (FSDP and
    # ModelParallel default to torch.load(weights_only=False)).
    assert events == [("load", "ckpt", {"weights_only": True})]


def test_accelerator_load_step_restricts_unpickling_to_weights():
    events = []
    strategy = SimpleNamespace(
        load_checkpoint=lambda p, **kw: events.append(("load", p, kw)) or {"state": 1},
        load_model_state_dict=lambda ck: events.append("model"),
        load_optimizer_state_dict=lambda ck: events.append("optim"),
    )
    _worker._load_step(SimpleNamespace(strategy=strategy), "ckpt")
    assert events == [("load", "ckpt", {"weights_only": True}), "model", "optim"]


@pytest.mark.timeout(300)
def test_ddp_cpu_saves_via_mp_spawn_complete_two_rounds(
    monkeypatch, tmp_path, tiny_llama_dir
):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    _forbid_launchers(monkeypatch)
    params = _make_params(
        strategy="ddp", world_size=2, rounds=2, model_id=tiny_llama_dir
    )

    res = write_driver.PLCheckpointWriteDriver().run(str(tmp_path / "ddp"), params)

    assert len(res.durations) == 2
    assert all(d > 0 for d in res.durations)
    assert os.path.isfile(tmp_path / "ddp" / "model.ckpt")


@pytest.mark.timeout(300)
@pytest.mark.torchrun
def test_ddp_timed_saves_via_torchrun_complete_two_rounds(
    monkeypatch, tmp_path, tiny_llama_dir
):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    _force_torchrun_path(monkeypatch)
    params = _make_params(
        strategy="ddp", world_size=2, rounds=2, model_id=tiny_llama_dir
    )

    res = write_driver.PLCheckpointWriteDriver().run(str(tmp_path / "ddp"), params)

    assert len(res.durations) == 2
    assert all(d > 0 for d in res.durations)
    assert os.path.isfile(tmp_path / "ddp" / "model.ckpt")


class _TinyModule(L.LightningModule):
    def __init__(self, params=None, fill: float = 0.0):
        super().__init__()
        self.lin = torch.nn.Linear(4, 4, bias=False)
        torch.nn.init.constant_(self.lin.weight, fill)

    def training_step(self, batch, _batch_idx):
        return self.lin(batch).sum()

    def configure_optimizers(self):
        # lr=0 preserves `fill` in weights while populating AdamW moments/step.
        return torch.optim.AdamW(self.parameters(), lr=0.0)


def _save_tiny_checkpoint(tmp_path, fill: float = 1.0) -> str:
    ckpt_path = os.path.join(str(tmp_path), "model.ckpt")
    src = _TinyModule(fill=fill)
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    loader = torch.utils.data.DataLoader(torch.ones(2, 4), batch_size=1)
    trainer.fit(src, train_dataloaders=loader)
    trainer.save_checkpoint(ckpt_path)
    return ckpt_path


def test_accelerator_load_step_restores_model_weights(monkeypatch, tmp_path):
    ckpt_path = _save_tiny_checkpoint(tmp_path, fill=1.0)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setattr(
        _worker, "DummyModel", lambda params: _TinyModule(params, fill=0.0)
    )
    params = _make_params(strategy="single", world_size=1, rounds=1)

    trainer = _worker._setup_read_trainer(str(tmp_path), params, world_size=1)
    assert torch.all(trainer.lightning_module.lin.weight == 0.0)

    _worker._load_step(trainer, ckpt_path)
    assert torch.all(trainer.lightning_module.lin.weight == 1.0)


def test_accelerator_load_step_restores_optimizer_state(monkeypatch, tmp_path):
    ckpt_path = _save_tiny_checkpoint(tmp_path, fill=1.0)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setattr(
        _worker, "DummyModel", lambda params: _TinyModule(params, fill=0.0)
    )
    params = _make_params(strategy="single", world_size=1, rounds=1)

    trainer = _worker._setup_read_trainer(str(tmp_path), params, world_size=1)
    assert len(trainer.strategy.optimizers) == 1
    assert not trainer.strategy.optimizers[0].state

    _worker._load_step(trainer, ckpt_path)

    assert len(trainer.strategy.optimizers) == 1
    opt_state = trainer.strategy.optimizers[0].state
    assert len(opt_state) == 1
    param_state = next(iter(opt_state.values()))
    assert "exp_avg" in param_state
    assert "exp_avg_sq" in param_state
    assert param_state["step"].item() == 1.0
    assert param_state["exp_avg"].device == trainer.strategy.root_device


def test_accelerator_read_trainer_moves_model_to_root_device(monkeypatch, tmp_path):
    class _MetaSingleDeviceStrategy(SingleDeviceStrategy):
        def setup_environment(self) -> None:
            # CPUAccelerator.setup_device rejects non-CPU devices; keep the
            # rest of SingleDeviceStrategy.setup / model_to_device intact so
            # we verify real module movement onto a root_device != cpu.
            pass

    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setattr(
        _worker, "DummyModel", lambda params: _TinyModule(params, fill=0.0)
    )
    params = _make_params(strategy="single", world_size=1, rounds=1)
    strategy = _MetaSingleDeviceStrategy(device=torch.device("meta"))

    trainer = _worker._setup_read_trainer(
        str(tmp_path), params, world_size=1, strategy=strategy
    )

    assert trainer.strategy.root_device == torch.device("meta")
    assert next(trainer.lightning_module.parameters()).device == (
        trainer.strategy.root_device
    )


def test_cuda_single_routes_through_subprocess(monkeypatch, tmp_path):
    # CUDA single must never bind CUDA in the parent; it routes save,
    # setup_load, and load through run_single_worker -> launcher.run_subprocess.
    staged = []
    launches = []

    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(
        accelerator,
        "bind_rank",
        lambda r: pytest.fail(f"bind_rank({r}) must not run in parent on CUDA"),
    )
    monkeypatch.setattr(write_driver, "stage_gcs_model", lambda m: staged.append(m))
    monkeypatch.setattr(read_driver, "stage_gcs_model", lambda m: staged.append(m))

    def fake_run_subprocess(module, args, **kwargs):
        spec_file = args[args.index("--spec-file") + 1]
        assert stat.S_IMODE(os.stat(os.path.dirname(spec_file)).st_mode) == 0o700
        with open(spec_file, encoding="utf-8") as f:
            spec = json.load(f)
        launches.append((module, list(args), spec))
        if "--result-file" in args:
            rf = args[args.index("--result-file") + 1]
            with open(rf, "w", encoding="utf-8") as f:
                json.dump({"durations": [0.5, 0.75]}, f)

    monkeypatch.setattr(launcher, "run_subprocess", fake_run_subprocess)
    monkeypatch.setattr(
        launcher,
        "run_torchrun",
        lambda *a, **k: pytest.fail("single strategy must not invoke torchrun"),
    )

    params = _make_params(strategy="single", world_size=1, tp=1, dp=1, rounds=2)
    write_driver.PLCheckpointWriteDriver().setup("gs://b/p", params)
    write_res = write_driver.PLCheckpointWriteDriver().run("gs://b/p", params)
    assert write_res.durations == [0.5, 0.75]

    read_driver.PLCheckpointReadDriver().setup("gs://b/p", params)
    read_res = read_driver.PLCheckpointReadDriver().run("gs://b/p", params)
    assert read_res.durations == [0.5, 0.75]

    expected_mod = (
        "gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning._worker"
    )
    assert staged == ["gs://bucket/Llama-3.1-8B"] * 2
    assert [m for m, _, _ in launches] == [expected_mod] * 3
    ops = [args[args.index("--op") + 1] for _, args, _ in launches]
    assert ops == ["single_save", "single_setup_load", "single_load"]
    assert ["--result-file" in args for _, args, _ in launches] == [True, False, True]
    assert all(spec["prefix"] == "gs://b/p" for _, _, spec in launches)
    assert all(spec["params"]["strategy"] == "single" for _, _, spec in launches)

    # CPU single stays in-process (main's path) without spawning a subprocess.
    bound = []
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    monkeypatch.setattr(
        accelerator,
        "bind_rank",
        lambda r: bound.append(r) or torch.device("cpu"),
    )
    monkeypatch.setattr(
        launcher,
        "run_subprocess",
        lambda *a, **k: pytest.fail("CPU single must stay in-process"),
    )
    monkeypatch.setattr(write_driver, "DummyModel", lambda p: _TinyModule(p, fill=1.0))
    monkeypatch.setattr(read_driver, "DummyModel", lambda p: _TinyModule(p, fill=1.0))
    monkeypatch.setattr(write_driver, "DummyDataset", lambda **k: torch.ones(2, 4))
    monkeypatch.setattr(read_driver, "DummyDataset", lambda **k: torch.ones(2, 4))

    cpu_params = _make_params(
        strategy="single", world_size=1, tp=1, dp=1, rounds=2, model_id="local"
    )
    cpu_write = write_driver.PLCheckpointWriteDriver().run(
        str(tmp_path / "cpu-write"), cpu_params
    )
    assert len(cpu_write.durations) == 2
    assert os.path.isfile(tmp_path / "cpu-write" / "model.ckpt")

    read_prefix = str(tmp_path / "cpu-read")
    read_driver.PLCheckpointReadDriver().setup(read_prefix, cpu_params)
    assert os.path.isfile(tmp_path / "cpu-read" / "model.ckpt")
    cpu_read = read_driver.PLCheckpointReadDriver().run(read_prefix, cpu_params)
    assert len(cpu_read.durations) == 2
    assert bound == []  # main's CPU path never binds a device


def test_single_worker_subprocess_roundtrip(monkeypatch, tmp_path, tiny_llama_dir):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")

    params = _make_params(
        strategy="single",
        world_size=1,
        tp=1,
        dp=1,
        rounds=2,
        model_id=tiny_llama_dir,
    )

    save_dir = str(tmp_path / "single-save")
    save_data = common.run_single_worker(
        "single_save", save_dir, params, expect_result=True
    )
    assert save_data is not None
    assert len(save_data["durations"]) == 2
    assert all(d > 0 for d in save_data["durations"])
    assert os.path.isfile(os.path.join(save_dir, "model.ckpt"))

    load_dir = str(tmp_path / "single-load")
    setup_data = common.run_single_worker("single_setup_load", load_dir, params)
    assert setup_data is None
    assert os.path.isfile(os.path.join(load_dir, "model.ckpt"))

    load_data = common.run_single_worker(
        "single_load", load_dir, params, expect_result=True
    )
    assert load_data is not None
    assert len(load_data["durations"]) == 2
    assert all(d > 0 for d in load_data["durations"])


@pytest.mark.timeout(300)
@pytest.mark.parametrize(
    "torchrun",
    [
        pytest.param(False, id="mp_spawn"),
        pytest.param(True, marks=pytest.mark.torchrun, id="torchrun"),
    ],
)
def test_ddp_read_completes_two_rounds(monkeypatch, tmp_path, tiny_llama_dir, torchrun):
    for key in ("RANK", "LOCAL_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT"):
        monkeypatch.delenv(key, raising=False)
    if torchrun:
        _force_torchrun_path(monkeypatch)
    else:
        _forbid_launchers(monkeypatch)

    params = _make_params(
        strategy="ddp", world_size=2, tp=1, dp=2, rounds=2, model_id=tiny_llama_dir
    )
    ddp_dir = str(tmp_path / "ddp-read")
    driver = read_driver.PLCheckpointReadDriver()
    driver.setup(ddp_dir, params)
    assert os.path.isfile(os.path.join(ddp_dir, "model.ckpt"))

    res = driver.run(ddp_dir, params)
    assert len(res.durations) == 2
    assert all(d > 0 for d in res.durations)


def test_read_load_synchronizes_setup_before_first_round_timer(monkeypatch):
    fake_dev = torch.device("cuda", 0)
    fake_trainer = object()
    params = _make_params(strategy="single", world_size=1, rounds=2)

    # Single-process load: bind -> _setup_read_trainer -> synchronize -> timed rounds.
    single_events = []
    clock = iter([10.0, 11.0, 20.0, 22.0])

    def _record_perf_counter(events_list):
        def _tick():
            events_list.append("perf_counter")
            return next(clock)

        return _tick

    monkeypatch.setattr(
        accelerator,
        "bind_rank",
        lambda r: single_events.append(("bind", r)) or fake_dev,
    )
    monkeypatch.setattr(
        accelerator,
        "synchronize",
        lambda d: single_events.append(("sync", d)),
    )
    monkeypatch.setattr(
        _worker,
        "_setup_read_trainer",
        lambda *a, **k: single_events.append("setup_read_trainer") or fake_trainer,
    )
    monkeypatch.setattr(
        _worker,
        "_load_step",
        lambda t, p: single_events.append(("load_step", p)),
    )
    monkeypatch.setattr(
        _worker.time, "perf_counter", _record_perf_counter(single_events)
    )

    durations = _worker.run_single_load("gs://b/p", params)
    assert durations == [1.0, 2.0]
    assert single_events == [
        ("bind", 0),
        "setup_read_trainer",
        ("sync", fake_dev),
        "perf_counter",
        ("load_step", "gs://b/p/model.ckpt"),
        ("sync", fake_dev),
        "perf_counter",
        "perf_counter",
        ("load_step", "gs://b/p/model.ckpt"),
        ("sync", fake_dev),
        "perf_counter",
    ]

    # Distributed worker _run_load: _setup_read_trainer -> synchronize -> barrier/timer/rounds.
    dist_events = []
    clock = iter([10.0, 11.0, 20.0, 22.0])
    dist_params = _make_params(strategy="ddp", world_size=2, rounds=2)

    monkeypatch.setattr(
        accelerator,
        "synchronize",
        lambda d: dist_events.append(("sync", d)),
    )
    monkeypatch.setattr(_worker.dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(_worker.dist, "barrier", lambda: dist_events.append("barrier"))
    monkeypatch.setattr(_worker, "get_strategy", lambda p: "fake-strategy")
    monkeypatch.setattr(
        _worker,
        "_setup_read_trainer",
        lambda *a, **k: dist_events.append("setup_read_trainer") or fake_trainer,
    )
    monkeypatch.setattr(
        _worker,
        "_load_step",
        lambda t, p: dist_events.append(("load_step", p)),
    )
    monkeypatch.setattr(_worker.time, "perf_counter", _record_perf_counter(dist_events))
    gathered = []
    monkeypatch.setattr(
        _worker,
        "_gather_and_write",
        lambda durs, rounds, rf: (
            dist_events.append("gather"),
            gathered.append((durs, rounds, rf)),
        ),
    )

    _worker._run_load("gs://b/p", dist_params, device=fake_dev, result_file="out.json")
    assert gathered == [([(10.0, 11.0), (20.0, 22.0)], 2, "out.json")]
    assert dist_events == [
        "setup_read_trainer",
        ("sync", fake_dev),
        "barrier",
        "perf_counter",
        ("load_step", "gs://b/p/model.ckpt"),
        ("sync", fake_dev),
        "barrier",
        "perf_counter",
        "barrier",
        "perf_counter",
        ("load_step", "gs://b/p/model.ckpt"),
        ("sync", fake_dev),
        "barrier",
        "perf_counter",
        "gather",
    ]
