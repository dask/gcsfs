from dataclasses import dataclass
from typing import Optional

from gcsfs.tests.perf.microbenchmarks.parameters import IOBenchmarkParameters


@dataclass
class PipeBenchmarkParameters(IOBenchmarkParameters):
    """
    Defines the parameters for a pipe benchmark test case.
    """

    # None follows the gcsfs default. False and True set the option.
    parallel_upload: Optional[bool] = None
