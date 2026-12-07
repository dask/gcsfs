from gcsfs.tests.perf.subsystembenchmarks.checkpointing.configurator import (
    OneFactorCheckpointConfigurator,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning.parameters import (
    PLCheckpointParameters,
)


class PyTorchLightningCheckpointConfigurator(OneFactorCheckpointConfigurator):
    FRAMEWORK = "pytorch_lightning"
    PARAMS_CLASS = PLCheckpointParameters
    # Lightning saves these checkpoints as one file with fs.pipe(), which gcsfs
    # can upload with parallel upload. Sharded saves write with fs.open().
    PARALLEL_UPLOAD_STRATEGIES = frozenset(
        {"single", "ddp", "fsdp_full", "model_parallel_full"}
    )
