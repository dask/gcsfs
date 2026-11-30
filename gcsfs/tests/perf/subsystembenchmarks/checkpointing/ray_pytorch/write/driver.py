"""Driver for Ray checkpoint save benchmark."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Mapping

import ray
import torch.distributed as dist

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
    resolve_storage,
    run_ray_workers,
    run_subprocess_worker,
    setup_model_and_optimizer,
    shutdown_ray,
    stage_checkpoint_locally,
    upload_checkpoint,
)


@ray.remote(num_cpus=1)
class RayCheckpointSaveWorker:
    """Ray Actor executing distributed checkpoint save operations."""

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

    def save_rounds(self):
        """Runs the save rounds and returns the per-round GCS upload windows."""
        try:
            durations = []
            for round_idx in range(self.params.rounds):
                local_dir = None
                try:
                    local_dir = stage_checkpoint_locally(
                        self.model,
                        self.optimizer,
                        self.params,
                        self.rank,
                        staging_prefix=f"ray-ckpt-r{round_idx}",
                    )
                    if local_dir is not None:
                        self.arrow_fs.create_dir(self.destination_ckpt)

                    # Timed GCS window: bounded by barriers so every rank reports
                    # the same interval, whether or not it owns data to upload.
                    dist.barrier()
                    t_start = time.perf_counter()
                    upload_checkpoint(
                        local_dir,
                        self.params,
                        self.rank,
                        self.arrow_fs,
                        self.fs,
                        self.destination_ckpt,
                    )
                    t_end = time.perf_counter()
                    durations.append((t_start, t_end))
                finally:
                    if local_dir and os.path.exists(local_dir):
                        shutil.rmtree(local_dir, ignore_errors=True)
            return durations
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def run_ray_save(prefix, params, *, tmp_root: str | None = None):
    """Runs single or distributed checkpoint save benchmark across Ray actor workers."""
    world_size = params.world_size
    results = run_ray_workers(
        RayCheckpointSaveWorker,
        world_size,
        prefix,
        params,
        setup_method="setup",
        run_method="save_rounds",
        tmp_root=tmp_root,
    )
    return reduce_durations(results, world_size, params.rounds)


class RayCheckpointWriteDriver(CheckpointDriver):
    """Driver for Ray checkpoint save benchmarks."""

    def setup(self, prefix: str, params):
        """Stages GCS model weights for the accelerator path (CPU: pre-staged)."""
        if not cpu_main_path():
            stage_gcs_model(params.model_id)

    def run(self, prefix: str, params) -> CheckpointResult:
        """Executes the checkpoint save benchmark across Ray actor workers."""
        if not cpu_main_path():
            data = run_subprocess_worker("save", prefix, params, expect_result=True)
            return CheckpointResult(durations=data["durations"])
        try:
            durations = run_ray_save(prefix, params)
            return CheckpointResult(durations=durations)
        finally:
            shutdown_ray()
