import functools

import fsspec
import torch.distributed as dist
import torch.distributed.checkpoint as dcp

from gcsfs.tests.perf.subsystembenchmarks._common import nodes
from gcsfs.tests.perf.subsystembenchmarks.checkpointing._dist import (
    cpu_main_path,
    run_split,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.driver import (
    CheckpointResult,
    ResourceSnapshot,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch import common
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.common import (
    DCPDriver,
    build_state,
    import_fsspec_filesystem,
    rank_session,
    reader_for,
    spawn_with_stats,
    step_prefix,
    timed,
    warm_up,
    write_stats,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.model import (
    RUN_SEED,
    SETUP_SEED,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.planners import (
    RecordingLoadPlanner,
    RecordingSavePlanner,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.reference import (
    load_shared_weights,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.state import (
    assert_loaded_state,
    expected_bytes_requested,
)

_, FsspecWriter = import_fsspec_filesystem()


def _rank_save(rank, world_size, port, prefix, params, q, *, weights, stats_dir):
    with rank_session(rank, world_size, port) as device:
        layout = params.target_layout()
        state = build_state(params, layout, SETUP_SEED, weights, device)
        warm_up(prefix, device)

        durations = []
        for r in range(params.rounds):
            planner = RecordingSavePlanner()
            writer = FsspecWriter(step_prefix(prefix, r))
            durations.append(
                timed(device, dcp.save, state, storage_writer=writer, planner=planner)
            )
            if r > 0:
                if rank == 0:
                    prev_fs, prev_root = fsspec.core.url_to_fs(
                        step_prefix(prefix, r - 1)
                    )
                    prev_fs.rm(prev_root, recursive=True)
                dist.barrier()

        write_stats(stats_dir, rank, {"bytes_written": planner.bytes_written})
        q.put(durations)


def _rank_verify_saved(rank, world_size, port, step_prefix, params, q, *, weights):
    with rank_session(rank, world_size, port) as device:
        layout = params.target_layout()
        state = build_state(params, layout, RUN_SEED, weights, device)
        planner = RecordingLoadPlanner()
        dcp.load(state, storage_reader=reader_for(step_prefix), planner=planner)
        assert_loaded_state(
            rank,
            state,
            planner.bytes_requested,
            expected_bytes_requested(state),
            SETUP_SEED,
            weights,
            device,
        )
        q.put(None)


class PyTorchCheckpointWriteDriver(DCPDriver):
    def setup(self, prefix, params):
        self.prepare(params, params.target_layout())

    def run(self, prefix, params):
        if not cpu_main_path():
            return self._run_torchrun(prefix, params)
        weights = load_shared_weights(params.model_id)
        try:
            world_size = params.target_layout().world_size
            ranks, stats = spawn_with_stats(
                prefix, params, _rank_save, world_size, weights
            )
            ranks.join()
            max_written = max(s["bytes_written"] for s in stats)
        except BaseException:
            weights.clear()
            raise

        def _verify() -> None:
            try:
                run_split(
                    step_prefix(prefix, params.rounds - 1),
                    params,
                    functools.partial(_rank_verify_saved, weights=weights),
                    world_size_override=world_size,
                )
            finally:
                weights.clear()

        return CheckpointResult(
            durations=ranks.durations,
            extra_columns={"dcp_write_bytes_per_rank_max": max_written},
            verify=_verify,
            close=weights.clear,
        )

    def _run_torchrun(self, prefix, params):
        node_group = nodes.NodeGroup.from_env()
        world_size = params.target_layout().world_size

        def _verify() -> None:
            common.run_worker(
                "verify_saved",
                step_prefix(prefix, params.rounds - 1),
                params,
                world_size=world_size,
                rdzv_id=f"{params.name}-verify",
                node_group=node_group,
            )

        data = common.run_worker(
            "save",
            prefix,
            params,
            world_size=world_size,
            rdzv_id=f"{params.name}-save",
            node_group=node_group,
            expect_result=True,
        )
        if data is None:
            return CheckpointResult(durations=[], verify=_verify)

        stats = data["stats"]
        max_written = max(s["bytes_written"] for s in stats)
        return CheckpointResult(
            durations=data["durations"],
            extra_columns={"dcp_write_bytes_per_rank_max": max_written},
            verify=_verify,
            window=tuple(data["window"]),
            resource_metrics=ResourceSnapshot(**data["resource_metrics"]),
        )
