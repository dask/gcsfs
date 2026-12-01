"""Subprocess and torchrun worker entrypoint for PyTorch Lightning checkpoint benchmarks."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Sequence

import lightning.pytorch as L
import torch
import torch.distributed as dist
from lightning.pytorch.trainer.call import _call_configure_model
from lightning.pytorch.trainer.states import TrainerFn
from torch.utils.data import DataLoader

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import (
    reduce_durations,
    setup_distributed_env,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.common import (
    DummyDataset,
    DummyModel,
    get_strategy,
    trainer_device_args,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.parameters import (
    PLCheckpointParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.read.driver import (
    setup_checkpoint_for_load,
)


class _TimedSaves(L.Callback):
    """Times ``trainer.save_checkpoint()`` rounds at the end of training.

    ``fit()`` tears the strategy down before it returns, which moves the module and
    optimizer state to CPU, so saves timed after ``fit()`` would skip the
    device-to-host copy a real training-time checkpoint pays.
    """

    def __init__(self, ckpt_path, rounds, device, distributed):
        super().__init__()
        self.ckpt_path = ckpt_path
        self.rounds = rounds
        self.device = device
        self.distributed = distributed
        self.durations = []

    def on_train_end(self, trainer, pl_module):
        for _ in range(self.rounds):
            if self.distributed:
                dist.barrier()
            begin = time.perf_counter()
            trainer.save_checkpoint(self.ckpt_path)
            accelerator.synchronize(self.device)
            if self.distributed:
                dist.barrier()
            end = time.perf_counter()
            self.durations.append((begin, end) if self.distributed else end - begin)


def _fit_and_time_saves(prefix, params, world_size, device, distributed):
    """Fits one step and returns the timed save rounds (per-rank pairs if distributed)."""
    timed_saves = _TimedSaves(
        os.path.join(prefix, "model.ckpt"), params.rounds, device, distributed
    )
    trainer_args = {
        "default_root_dir": prefix,
        **trainer_device_args(world_size),
        "max_steps": 1,
        "precision": "bf16-mixed",
        "enable_checkpointing": False,
        "logger": False,
        "callbacks": [timed_saves],
    }
    if distributed:
        trainer_args["strategy"] = get_strategy(params)
    trainer = L.Trainer(**trainer_args)
    model = DummyModel(params).to(torch.bfloat16)
    dataloader = DataLoader(
        DummyDataset(in_features=4096), batch_size=2 if distributed else 1
    )
    trainer.fit(model, train_dataloaders=dataloader)
    return timed_saves.durations


def run_single_save(prefix, params) -> list[float]:
    device = accelerator.bind_rank(0)
    return _fit_and_time_saves(prefix, params, 1, device, distributed=False)


def _setup_read_trainer(prefix, params, world_size=1, strategy=None):
    trainer_args = {
        "default_root_dir": prefix,
        **trainer_device_args(world_size),
        "max_steps": 1,
        "precision": "bf16-mixed",
        "enable_checkpointing": False,
        "logger": False,
    }
    if strategy is not None:
        trainer_args["strategy"] = strategy

    model = DummyModel(params)
    model = model.to(torch.bfloat16)
    trainer = L.Trainer(**trainer_args)
    trainer.strategy.connect(model)
    model.trainer = trainer
    trainer.state.fn = TrainerFn.FITTING
    trainer.strategy.setup_environment()
    _call_configure_model(trainer)
    trainer.strategy.setup(trainer)

    return trainer


def _load_step(trainer, ckpt_path) -> None:
    # FSDP/ModelParallel otherwise torch.load(weights_only=False) the GCS objects.
    ck = trainer.strategy.load_checkpoint(ckpt_path, weights_only=True)
    trainer.strategy.load_model_state_dict(ck)
    trainer.strategy.load_optimizer_state_dict(ck)


def run_single_setup_load(prefix, params):
    accelerator.bind_rank(0)
    trainer_args = {
        "default_root_dir": prefix,
        **trainer_device_args(1),
        "max_steps": 1,
        "precision": "bf16-mixed",
        "enable_checkpointing": False,
        "logger": False,
    }
    return setup_checkpoint_for_load(prefix, params, trainer_args, is_distributed=False)


def run_single_load(prefix, params) -> list[float]:
    device = accelerator.bind_rank(0)
    ckpt_path = os.path.join(prefix, "model.ckpt")
    trainer = _setup_read_trainer(prefix, params, world_size=1)
    accelerator.synchronize(device)

    durations = []
    for _ in range(params.rounds):
        begin = time.perf_counter()
        _load_step(trainer, ckpt_path)
        accelerator.synchronize(device)
        end = time.perf_counter()
        durations.append(end - begin)

    return durations


def _write_result(result_file: str | None, durations: list[float]) -> None:
    if result_file is None:
        raise ValueError("--result-file is required for timed worker ops")
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump({"durations": durations}, f)


def _gather_and_write(
    durations: list[tuple[float, float]],
    rounds: int,
    result_file: str | None,
) -> None:
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    gathered = [None] * world_size if rank == 0 else None
    dist.gather_object(durations, gathered, dst=0)
    if rank == 0:
        reduced = reduce_durations(gathered, world_size, rounds)
        _write_result(result_file, reduced)
    dist.barrier()


def _run_setup_load(prefix: str, params: PLCheckpointParameters) -> None:
    world_size = dist.get_world_size()
    trainer_args = {
        "default_root_dir": prefix,
        **trainer_device_args(world_size),
        "max_steps": 1,
        "precision": "bf16-mixed",
        "enable_checkpointing": False,
        "logger": False,
    }
    setup_checkpoint_for_load(prefix, params, trainer_args, is_distributed=True)
    dist.barrier()


def _run_load(
    prefix: str,
    params: PLCheckpointParameters,
    *,
    device,
    result_file: str | None,
) -> None:
    world_size = dist.get_world_size()
    ckpt_path = os.path.join(prefix, "model.ckpt")
    trainer = _setup_read_trainer(
        prefix, params, world_size=world_size, strategy=get_strategy(params)
    )
    accelerator.synchronize(device)
    durations: list[tuple[float, float]] = []
    for _ in range(params.rounds):
        dist.barrier()
        t_start = time.perf_counter()
        _load_step(trainer, ckpt_path)
        accelerator.synchronize(device)
        dist.barrier()
        t_end = time.perf_counter()
        durations.append((t_start, t_end))
    _gather_and_write(durations, params.rounds, result_file)


def _run_save(
    prefix: str,
    params: PLCheckpointParameters,
    *,
    device,
    result_file: str | None,
) -> None:
    world_size = dist.get_world_size()
    durations = _fit_and_time_saves(
        prefix, params, world_size, device, distributed=True
    )
    _gather_and_write(durations, params.rounds, result_file)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Subprocess/torchrun worker for PyTorch Lightning checkpoint benchmarks."
    )
    parser.add_argument(
        "--op",
        required=True,
        choices=(
            "setup_load",
            "load",
            "save",
            "single_setup_load",
            "single_load",
            "single_save",
        ),
    )
    parser.add_argument("--spec-file", required=True)
    parser.add_argument("--result-file", default=None)
    args = parser.parse_args(argv)

    with open(args.spec_file, encoding="utf-8") as f:
        spec = json.load(f)
    prefix = spec["prefix"]
    params = PLCheckpointParameters(**spec["params"])

    if args.op.startswith("single_"):
        if args.op == "single_setup_load":
            run_single_setup_load(prefix, params)
        elif args.op == "single_load":
            _write_result(args.result_file, run_single_load(prefix, params))
        elif args.op == "single_save":
            _write_result(args.result_file, run_single_save(prefix, params))
        return

    device = setup_distributed_env()
    try:
        if args.op == "setup_load":
            _run_setup_load(prefix, params)
        elif args.op == "load":
            _run_load(prefix, params, device=device, result_file=args.result_file)
        elif args.op == "save":
            _run_save(prefix, params, device=device, result_file=args.result_file)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
