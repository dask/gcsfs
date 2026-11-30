"""Driver for Ray checkpoint load benchmark."""

from __future__ import annotations

import contextlib
import dataclasses
import os
import shutil
import time
from collections.abc import Mapping

import ray
import ray.train
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_model_state_dict,
    set_optimizer_state_dict,
    set_state_dict,
)

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import (
    cpu_main_path,
    reduce_durations,
    setup_distributed_env,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.driver import (
    CheckpointDriver,
    CheckpointResult,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.model_staging import (
    stage_gcs_model,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch.common import (
    is_sharded_strategy,
    resolve_storage,
    run_ray_workers,
    run_subprocess_worker,
    setup_model_and_optimizer,
    shutdown_ray,
    stage_checkpoint_locally,
    upload_checkpoint,
)


@ray.remote(num_cpus=1)
class RayCheckpointSetupWorker:
    """Ray Actor that creates the initial checkpoint on storage for load benchmarks."""

    def __init__(
        self,
        rank,
        world_size,
        port,
        prefix,
        params,
        rank_env: Mapping[str, str] | None = None,
    ):
        if rank_env:
            os.environ.update(rank_env)
        self.rank = rank
        self.world_size = world_size
        self.port = port
        self.prefix = prefix
        self.params = params

    def setup_and_save(self):
        local_dir = None
        try:
            device = setup_distributed_env(self.rank, self.world_size, self.port)
            model, optimizer = setup_model_and_optimizer(self.params, device)
            fs, arrow_fs, base_path = resolve_storage(self.prefix)
            destination_ckpt = f"{base_path.rstrip('/')}/model.ckpt"

            local_dir = stage_checkpoint_locally(
                model,
                optimizer,
                self.params,
                self.rank,
                staging_prefix="ray-setup-ckpt",
            )
            if local_dir is not None:
                arrow_fs.create_dir(destination_ckpt)
            upload_checkpoint(
                local_dir,
                self.params,
                self.rank,
                arrow_fs,
                fs,
                destination_ckpt,
            )
        finally:
            if local_dir and os.path.exists(local_dir):
                shutil.rmtree(local_dir, ignore_errors=True)
            if dist.is_initialized():
                dist.destroy_process_group()


@ray.remote(num_cpus=1)
class RayCheckpointLoadWorker:
    """Ray Actor executing distributed checkpoint load operations."""

    def __init__(
        self,
        rank,
        world_size,
        port,
        prefix,
        params,
        rank_env: Mapping[str, str] | None = None,
    ):
        if rank_env:
            os.environ.update(rank_env)
        self.rank = rank
        self.world_size = world_size
        self.port = port
        self.prefix = prefix
        self.params = params

    def setup(self):
        self.device = setup_distributed_env(self.rank, self.world_size, self.port)
        self.model, self.optimizer = setup_model_and_optimizer(self.params, self.device)
        self.fs, self.arrow_fs, self.base_path = resolve_storage(self.prefix)
        self.destination_ckpt = f"{self.base_path.rstrip('/')}/model.ckpt"

    def load_rounds(self):
        try:
            durations = []
            is_sharded = is_sharded_strategy(self.params.strategy)
            for round_idx in range(self.params.rounds):
                # Broadcast the Checkpoint instance from rank 0 so all workers on the host
                # share the same Checkpoint and UUID. Ray's as_directory() uses this UUID to
                # coordinate file-locking and deduplicate the download across workers on the
                # same host, and clean up the directory after all workers exit.
                ckpt_list = [
                    (
                        ray.train.Checkpoint(
                            path=self.destination_ckpt, filesystem=self.arrow_fs
                        )
                        if self.rank == 0
                        else None
                    )
                ]
                dist.broadcast_object_list(ckpt_list, src=0)
                checkpoint = ckpt_list[0]

                dist.barrier()
                t_start = time.perf_counter()

                directory_context = (
                    checkpoint.as_directory()
                    if is_sharded or self.rank == 0
                    else contextlib.nullcontext(None)
                )
                with directory_context as local_dir:
                    if is_sharded:
                        options = StateDictOptions(
                            full_state_dict=False,
                            cpu_offload=False,
                        )
                        model_state, opt_state = get_state_dict(
                            self.model, self.optimizer, options=options
                        )
                        app_state = {"model": model_state, "optimizer": opt_state}
                        dcp.load(
                            {"app": app_state},
                            storage_reader=dcp.FileSystemReader(local_dir),
                        )
                        set_state_dict(
                            self.model,
                            self.optimizer,
                            model_state_dict=app_state["model"],
                            optim_state_dict=app_state["optimizer"],
                            options=options,
                        )
                        del app_state, model_state, opt_state
                    else:
                        options = StateDictOptions(
                            full_state_dict=True,
                            cpu_offload=False,
                            # Main's CPU path broadcasts even for a single rank.
                            broadcast_from_rank0=(
                                self.world_size > 1 or self.device.type == "cpu"
                            ),
                        )
                        if self.rank == 0:
                            ckpt_file = os.path.join(local_dir, "checkpoint.pt")
                            state = torch.load(
                                ckpt_file, map_location="cpu", weights_only=True
                            )
                            model_state = state["model"]
                            opt_state = state["optimizer"]
                        else:
                            model_state = {}
                            opt_state = {}

                        set_model_state_dict(
                            self.model,
                            model_state,
                            options=options,
                        )
                        set_optimizer_state_dict(
                            self.model,
                            self.optimizer,
                            opt_state,
                            options=options,
                        )
                        if self.rank == 0:
                            del state, model_state, opt_state

                    accelerator.synchronize(self.device)
                    dist.barrier()
                    t_end = time.perf_counter()
                    durations.append((t_start, t_end))

            return durations
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def run_ray_setup(prefix, params, *, tmp_root: str | None = None):
    """Writes the source checkpoint with the setup topology across Ray actor workers."""
    setup_params = dataclasses.replace(
        params,
        world_size=params.setup_world_size,
        tensor_parallel_size=params.setup_tensor_parallel_size,
        data_parallel_size=params.setup_data_parallel_size,
    )
    run_ray_workers(
        RayCheckpointSetupWorker,
        params.setup_world_size,
        prefix,
        setup_params,
        run_method="setup_and_save",
        tmp_root=tmp_root,
    )


def run_ray_load(prefix, params, *, tmp_root: str | None = None):
    """Runs single or distributed checkpoint load benchmark across Ray actor workers."""
    world_size = params.world_size
    results = run_ray_workers(
        RayCheckpointLoadWorker,
        world_size,
        prefix,
        params,
        setup_method="setup",
        run_method="load_rounds",
        tmp_root=tmp_root,
    )
    return reduce_durations(results, world_size, params.rounds)


class RayCheckpointReadDriver(CheckpointDriver):
    """Driver for Ray checkpoint load benchmarks."""

    def setup(self, prefix: str, params):
        """Generates the source checkpoint on storage using setup topology."""
        if not cpu_main_path():
            stage_gcs_model(params.model_id)
            run_subprocess_worker("setup_load", prefix, params)
            return
        try:
            run_ray_setup(prefix, params)
        finally:
            shutdown_ray()

    def run(self, prefix: str, params) -> CheckpointResult:
        """Executes the checkpoint load benchmark across Ray actor workers."""
        if not cpu_main_path():
            data = run_subprocess_worker("load", prefix, params, expect_result=True)
            return CheckpointResult(durations=data["durations"])
        try:
            durations = run_ray_load(prefix, params)
            return CheckpointResult(durations=durations)
        finally:
            shutdown_ray()

    def read_count(self, params) -> int:
        """Ray transfers a single copy of the checkpoint from storage per node."""
        return 1
