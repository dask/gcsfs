import dataclasses
import logging
import os

from gcsfs.tests.perf.subsystembenchmarks._common.config_loader import (
    OneFactorConfigurator,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.rcu import rcu_state

_BUCKET = {
    "regional": "reg",
    "zonal": "zon",
    "hns": "hns",
    "rapid_cache_cold": "rccold",
    "rapid_cache_warm": "rcwarm",
    "standard_rcu_z": "rcuz",
    "standard_rcu_warm": "rcuwarm",
    "standard_rcu_cold": "rcucold",
    "hns_rcu_z": "hnsrcuz",
    "hns_rcu_warm": "hnsrcuwarm",
    "hns_rcu_cold": "hnsrcucold",
}
_STRATEGY = {
    # pytorch_lightning and ray_pytorch: fsdp_* is FSDP1 (FSDPStrategy),
    # model_parallel_* is FSDP2 + TP (ModelParallelStrategy).
    "single": "sgl",
    "ddp": "ddp",
    "fsdp_sharded": "fsdp-shd",
    "fsdp_full": "fsdp-full",
    "model_parallel_full": "mp-full",
    "model_parallel_sharded": "mp-shd",
    # pytorch (native torch.distributed): fsdp/hsdp always mean FSDP2
    # (fully_shard), and checkpoints are always sharded DCP.
    "fsdp": "fsdp",
    "hsdp": "hsdp",
    "tp": "tp",
    "fsdp_tp": "fsdp-tp",
    "hsdp_tp": "hsdp-tp",
    "pp": "pp",
    "pp_fsdp": "pp-fsdp",
    "pp_fsdp_tp": "pp-fsdp-tp",
    "pp_hsdp_tp": "pp-hsdp-tp",
    "ep": "ep",
}

_RUN_LEVEL_KEYS = ("bucket_type",)


def _model_id_slug(model_id: str) -> str:
    name = os.path.basename(model_id.rstrip("/"))
    return name.lower().replace("-", "_").replace(".", "_")


@dataclasses.dataclass
class CheckpointParameters:
    """Parameters for a checkpoint save benchmark case."""

    name: str
    bucket_name: str
    bucket_type: str
    rounds: int
    scenario: str
    framework: str

    model_id: str
    strategy: str  # a key of _STRATEGY
    world_size: int = 1
    tensor_parallel_size: int = 1
    data_parallel_size: int = 1
    setup_world_size: int = None
    setup_tensor_parallel_size: int = None
    setup_data_parallel_size: int = None
    sweep_axis: str = "baseline"

    def __post_init__(self):
        if self.setup_world_size is None:
            self.setup_world_size = self.world_size
        if self.setup_tensor_parallel_size is None:
            self.setup_tensor_parallel_size = self.tensor_parallel_size
        if self.setup_data_parallel_size is None:
            self.setup_data_parallel_size = self.data_parallel_size

    def max_world_size(self) -> int:
        return max(self.world_size, self.setup_world_size or self.world_size)

    def host_only(self) -> bool:
        return False

    def extra_columns(self):
        """Loader-specific CSV columns."""
        return {
            "world_size": self.world_size,
            "tensor_parallel_size": self.tensor_parallel_size,
            "data_parallel_size": self.data_parallel_size,
            "setup_world_size": self.setup_world_size,
            "setup_tensor_parallel_size": self.setup_tensor_parallel_size,
            "setup_data_parallel_size": self.setup_data_parallel_size,
        }

    def benchmark_name(self):
        """Stable, param-encoding pytest-benchmark id using swept values."""
        op = "load" if "read" in self.scenario else "save"
        parts = [
            op,
            _model_id_slug(self.model_id),
            _STRATEGY[self.strategy],
        ]

        # Encode setup topology if it differs from load topology (cross_size axis)
        setup_ws = getattr(self, "setup_world_size", None) or self.world_size
        setup_tp = (
            getattr(self, "setup_tensor_parallel_size", None)
            or self.tensor_parallel_size
        )
        setup_dp = (
            getattr(self, "setup_data_parallel_size", None) or self.data_parallel_size
        )

        if self.strategy in ("model_parallel_full", "model_parallel_sharded"):
            if (
                setup_tp != self.tensor_parallel_size
                or setup_dp != self.data_parallel_size
            ):
                parts.append(f"setup-tp{setup_tp}dp{setup_dp}")
            parts.append(f"tp{self.tensor_parallel_size}dp{self.data_parallel_size}")

        if setup_ws != self.world_size:
            parts.append(f"setup-ws{setup_ws}")
        if self.world_size > 1:
            parts.append(f"ws{self.world_size}")

        parts.append(_BUCKET[self.bucket_type])
        return "-".join(parts)


class OneFactorCheckpointConfigurator(OneFactorConfigurator):
    """Checkpointing-family pins for generic one-factor config mechanics."""

    RUN_LEVEL_KEYS = _RUN_LEVEL_KEYS
    ENV_OVERRIDE_KEYS = {"model_id": "GCSFS_SUBSYSTEM_MODEL_ID"}

    def shared_keys(self, scenario, common_config):
        return dict(
            rounds=common_config.get("rounds", 1),
            scenario=scenario["scenario"],
            bucket_type=os.environ.get("GCSFS_SUBSYSTEM_BUCKET_TYPE", "regional"),
            model_id=os.environ.get(
                "GCSFS_SUBSYSTEM_MODEL_ID", common_config.get("model_id")
            ),
        )

    def build_cases(self, scenario, common_config, include_disabled=False):
        # Warm and cold only change how a load's checkpoint is staged, so saves run
        # on *_rcu_z only, where run.py turns on RAPID writes.
        bucket_type = os.environ.get("GCSFS_SUBSYSTEM_BUCKET_TYPE", "regional")
        if "write" in scenario["scenario"] and rcu_state(bucket_type) in (
            "warm",
            "cold",
        ):
            logging.info(
                "skipping %s scenarios on %s: saves run on *_rcu_z only",
                scenario["scenario"],
                bucket_type,
            )
            return []
        return super().build_cases(scenario, common_config, include_disabled)

    def validate_case(self, p):
        if p.rounds < 1:
            raise ValueError(
                f"rounds must be >= 1, got {p.rounds!r} for case {p.benchmark_name()!r}"
            )
