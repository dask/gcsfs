"""Ray Data read driver wiring for CPU/GPU/TPU delivery and isolated TPU worker."""

import itertools
import json
import logging
import os
import sys
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("ray")

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from gcsfs.tests.perf.subsystembenchmarks._common import (  # noqa: E402
    accelerator,
    child_env,
    launcher,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.driver import (  # noqa: E402
    ReadResult,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.parameters import (  # noqa: E402
    RayDataReadParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import (  # noqa: E402
    driver,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.tests._worker_entries import (  # noqa: E402
    write_spec,
)

FAKE_GPU = torch.device("meta")
_FEATURES = dict(seq_len=2, feature_column_count=6, projected_feature_count=3)


def _params(**overrides):
    values = dict(
        name="device",
        bucket_name="",
        bucket_type="regional",
        rounds=2,
        scenario="read",
        framework="ray_data",
        fmt="pretok_parquet",
        file_count=4,
        rows_per_file=5,
        access="sequential",
        num_workers=0,
        batch_size=4,
        prefetch_factor=2,
        split_by_node=False,
        world_size=1,
    )
    values.update(overrides)
    return RayDataReadParameters(**values)


@pytest.fixture(scope="module")
def ray_cluster():
    driver.ensure_ray_initialized()
    yield
    driver.shutdown_ray()


def _write_shards(root, fmt):
    for i in range(4):
        if fmt == "pretok_parquet":
            table = pa.table({"tokens": [[1, 2, 3]] * 5, "label": [i] * 5})
        else:
            table = pa.table({"text": [f"doc {i}"] * 5, "label": [i] * 5})
        pq.write_table(table, root / f"shard_{i:05d}.parquet")
    return str(root)


@pytest.fixture
def sync_calls(monkeypatch):
    calls = []
    monkeypatch.setattr(accelerator, "synchronize", calls.append)
    return calls


@pytest.fixture
def cpu_batches_from_ray(monkeypatch):
    """Ray itself stays on CPU: pinning pretok batches needs a real GPU."""
    real_kwargs = driver._torch_batch_kwargs

    def kwargs(params, shuffle_seed, collate_fn, device):
        return real_kwargs(params, shuffle_seed, collate_fn, None)

    monkeypatch.setattr(driver, "_torch_batch_kwargs", kwargs)


def test_uses_actors_on_accelerators_without_features(monkeypatch):
    for kind in ("cuda", "tpu"):
        monkeypatch.setattr(accelerator, "device_kind", lambda k=kind: k)
        assert driver._uses_actors(_params()) is True
        assert driver._uses_actors(_params(**_FEATURES)) is False

    monkeypatch.setattr(accelerator, "device_kind", lambda: "cpu")
    assert driver._uses_actors(_params()) is False
    assert driver._uses_actors(_params(**_FEATURES)) is False


def test_cpu_ray_init_keeps_mains_arguments(monkeypatch):
    calls = []
    monkeypatch.setattr(driver.ray, "is_initialized", lambda: False)
    monkeypatch.setattr(driver.ray, "init", lambda **kw: calls.append(kw))
    driver.ensure_ray_initialized()
    driver.ensure_ray_initialized(isolated=True)

    main_kwargs = dict(
        include_dashboard=False,
        ignore_reinit_error=True,
        logging_level=driver.logging.WARNING,
    )
    assert calls == [main_kwargs, {"address": "local", **main_kwargs}]


def test_cpu_ray_get_waits_like_main(monkeypatch):
    seen = []
    monkeypatch.setattr(driver.ray, "get", lambda refs, **kw: seen.append(kw) or refs)
    assert driver._ray_get(["r"]) == ["r"]
    driver._ray_get(["r"], timeout=driver.RAY_GET_TIMEOUT_SECONDS)
    assert seen == [{}, {"timeout": driver.RAY_GET_TIMEOUT_SECONDS}]


def test_cuda_shard_consumer_binds_the_gpu_ray_assigned(monkeypatch):
    """Ray pins a GPU actor to one device via CUDA_VISIBLE_DEVICES: index 0."""
    bound = []
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(
        driver.device_lib, "rank_device", lambda idx: bound.append(idx) or FAKE_GPU
    )
    driver._ShardConsumer.__ray_actor_class__(3, _params(), "src", {})
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    driver._ShardConsumer.__ray_actor_class__(3, _params(), "src", {})
    assert bound == [0, 3]


def test_shard_consumer_consume_delivers_batches_and_synchronizes(
    ray_cluster, tmp_path, monkeypatch, sync_calls, cpu_batches_from_ray
):
    """_ShardConsumer.consume passes self._device into _consume_batches."""
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(driver.device_lib, "rank_device", lambda idx: FAKE_GPU)
    params = _params()
    arrow_fs, paths = driver.resolve_parquet_source(
        _write_shards(tmp_path, "pretok_parquet")
    )
    dataset = driver.build_dataset(arrow_fs, paths, params)

    consumer = driver._ShardConsumer.__ray_actor_class__(0, params, dataset, {})
    first_batch, end, rows = consumer.consume(None, None)

    assert first_batch is not None and end >= first_batch
    assert rows == 20
    assert sync_calls == [FAKE_GPU]


def test_torch_batch_kwargs_on_cpu_match_todays_arguments():
    kwargs = driver._torch_batch_kwargs(_params(), None, None, None)
    assert kwargs["device"] == torch.device("cpu")
    assert kwargs["pin_memory"] is False


def test_torch_batch_kwargs_on_gpu_pin_pretok_batches():
    kwargs = driver._torch_batch_kwargs(_params(), None, None, FAKE_GPU)
    assert kwargs["device"] == FAKE_GPU
    assert kwargs["pin_memory"] is True


def test_torch_batch_kwargs_on_gpu_skip_pinning_with_custom_collate():
    collate = driver._TextParquetCollateFn()
    kwargs = driver._torch_batch_kwargs(
        _params(fmt="text_parquet"), None, collate, FAKE_GPU
    )
    assert kwargs["device"] == FAKE_GPU
    assert kwargs["pin_memory"] is False
    assert kwargs["collate_fn"] is collate


def test_text_parquet_labels_reach_device_and_strings_survive(
    ray_cluster, tmp_path, sync_calls
):
    # Unmocked: Ray gets device=FAKE_GPU but no pinning, and leaves this
    # non-tensor batch on the host for feed to move.
    params = _params(fmt="text_parquet")
    arrow_fs, paths = driver.resolve_parquet_source(
        _write_shards(tmp_path, "text_parquet")
    )
    dataset = driver.build_dataset(arrow_fs, paths, params)

    batches = list(
        driver._iter_batches(
            dataset, params, None, driver._TextParquetCollateFn(), FAKE_GPU
        )
    )

    assert sum(len(b["text"]) for b in batches) == 20
    assert all(isinstance(t, str) for b in batches for t in b["text"])
    assert all(b["label"].device == FAKE_GPU for b in batches)
    assert sync_calls == [FAKE_GPU]


def test_single_rank_binds_rank0_and_synchronizes_each_round(
    ray_cluster, tmp_path, monkeypatch, sync_calls, cpu_batches_from_ray
):
    ranks = []
    monkeypatch.setattr(
        driver.device_lib, "rank_device", lambda rank: ranks.append(rank) or FAKE_GPU
    )
    params = _params()
    arrow_fs, paths = driver.resolve_parquet_source(
        _write_shards(tmp_path, "pretok_parquet")
    )

    _, rows, _ = driver.run_single_rank(
        driver.build_dataset(arrow_fs, paths, params), params
    )

    assert rows == [20, 20]
    assert ranks == [0]
    assert sync_calls == [FAKE_GPU, FAKE_GPU]


def test_consume_shard_binds_its_gpu_and_synchronizes(
    ray_cluster, tmp_path, monkeypatch, sync_calls, cpu_batches_from_ray
):
    """The task body, run locally: delivers batches and synchronizes the bound device."""
    ranks = []
    monkeypatch.setattr(
        driver.device_lib, "rank_device", lambda rank: ranks.append(rank) or FAKE_GPU
    )
    params = _params()
    arrow_fs, paths = driver.resolve_parquet_source(
        _write_shards(tmp_path, "pretok_parquet")
    )
    (split,) = driver.build_dataset(arrow_fs, paths, params).streaming_split(
        n=1, equal=False
    )

    _, _, rows = driver._consume_shard._function(split, params, None, None)

    assert rows == 20
    assert ranks == [0]
    assert sync_calls == [FAKE_GPU]


def test_cuda_multi_rank_uses_one_rank_pinned_actor_per_gpu(
    fake_tpu_actors, monkeypatch
):
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    dataset = _CountingDataset()
    params = _params(split_by_node=True, world_size=4, rounds=3)

    _, rows, _ = driver.run_multi_rank(dataset, params)

    assert dataset.split_calls == 1
    assert [init[2] for init in fake_tpu_actors["inits"]] == [{"num_gpus": 1}] * 4
    assert fake_tpu_actors["ready"] == [0, 1, 2, 3]
    assert len(fake_tpu_actors["consume"]) == 12
    assert rows == [20, 20, 20]


def test_feature_columns_skip_the_accelerator(
    ray_cluster, tmp_path, monkeypatch, sync_calls
):
    ranks, resource_calls = [], []
    monkeypatch.setattr(
        driver.device_lib, "rank_device", lambda rank: ranks.append(rank) or FAKE_GPU
    )
    monkeypatch.setattr(accelerator, "ray_resources", resource_calls.append)
    monkeypatch.setattr(accelerator, "device_kind", lambda: "cuda")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    params = _params(**_FEATURES)
    prefix = f"{tmp_path}/features/"
    params.ingest(prefix)
    arrow_fs, paths = driver.resolve_parquet_source(prefix)
    dataset = driver.build_dataset(arrow_fs, paths, params)

    _, rows, _ = driver.run_single_rank(dataset, params)
    (split,) = dataset.streaming_split(n=1, equal=False)
    _, _, shard_rows = driver._consume_shard._function(split, params, None, None)
    multi = _params(split_by_node=True, world_size=2, **_FEATURES)
    _, multi_rows, _ = driver.run_multi_rank(dataset, multi)

    assert rows == [20, 20] and shard_rows == 20 and multi_rows == [20, 20]
    assert ranks == [] and sync_calls == []
    assert resource_calls == []


class _FakeActor:
    def __init__(self, log, rank, source, opts, rank_env, fail_consume=False):
        self.log = log
        self.rank = rank
        self.fail_consume = fail_consume
        log["inits"].append((rank, source, opts))
        log["rank_envs"].append(dict(rank_env))

    class _Method:
        def __init__(self, fn):
            self._fn = fn

        def remote(self, *args, **kwargs):
            return self._fn(*args, **kwargs)

    @property
    def ready(self):
        return self._Method(lambda: self.log["ready"].append(self.rank) or True)

    @property
    def consume(self):
        def run(seed, collate):
            self.log["consume"].append((self.rank, seed))
            if self.fail_consume:
                raise RuntimeError("consume boom")
            return (10.0 + self.rank, 20.0 + self.rank, 5)

        return self._Method(run)


@pytest.fixture
def fake_tpu_actors(monkeypatch):
    """Simulated TPU host whose _ShardConsumer actors run in-process."""
    log = {
        "inits": [],
        "rank_envs": [],
        "ready": [],
        "consume": [],
        "killed": [],
        "fail_consume": False,
        "get_timeouts": [],
    }

    class _ConsumerCls:
        def options(self, **opts):
            class _Bound:
                def remote(self, rank, params, source, rank_env):
                    return _FakeActor(
                        log,
                        rank,
                        source,
                        opts,
                        rank_env,
                        fail_consume=log["fail_consume"],
                    )

            return _Bound()

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.setattr(driver, "_ShardConsumer", _ConsumerCls())
    monkeypatch.setattr(driver, "timestamp", itertools.count(0.0).__next__)

    def fake_get(refs, *, timeout=None):
        log["get_timeouts"].append(timeout)
        return list(refs) if isinstance(refs, list) else refs

    monkeypatch.setattr(driver.ray, "get", fake_get)
    # Ray registers one device per rank, as on the live tpu7x-4t (TPU: 8) and
    # a2-ultragpu-8g (GPU: 8) hosts.
    log["cluster_resources"] = {"CPU": 224.0, "TPU": 8.0, "GPU": 8.0}
    monkeypatch.setattr(
        driver.ray, "cluster_resources", lambda: dict(log["cluster_resources"])
    )
    monkeypatch.setattr(
        driver.ray,
        "kill",
        lambda actor, no_restart=True: log["killed"].append((actor.rank, no_restart)),
    )
    return log


class _CountingDataset:
    """Dataset stand-in that counts streaming_split calls."""

    def __init__(self, dataset=None):
        self._dataset = dataset
        self.split_calls = 0

    def streaming_split(self, n, equal=False):
        self.split_calls += 1
        if self._dataset is None:
            return [f"split-{i}" for i in range(n)]
        return self._dataset.streaming_split(n, equal=equal)


def test_tpu_multi_rank_gives_each_actor_its_split_once(fake_tpu_actors, monkeypatch):
    monkeypatch.setenv(child_env.CHILD_MARKER_ENV, "1")
    monkeypatch.setenv("MASTER_ADDR", "localhost")
    monkeypatch.setenv("MASTER_PORT", "21000")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "2x2")
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:30001")
    dataset = _CountingDataset()
    params = _params(split_by_node=True, world_size=4, rounds=2)

    durations, rows, _ = driver.run_multi_rank(
        dataset, params, get_timeout=driver.RAY_GET_TIMEOUT_SECONDS
    )

    assert dataset.split_calls == 1
    assert fake_tpu_actors["inits"] == [
        (r, f"split-{r}", {"resources": {"TPU": 1.0}}) for r in range(4)
    ]
    assert fake_tpu_actors["rank_envs"] == [
        {
            child_env.CHILD_MARKER_ENV: "1",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "21000",
            "TORCH_TPU_TOPOLOGY": "2x2",
            "TORCH_TPU_SLICEBUILDER_ADDRESSES": "localhost:30001",
            "RANK": str(r),
            "LOCAL_RANK": str(r),
            "WORLD_SIZE": "4",
        }
        for r in range(4)
    ]
    assert fake_tpu_actors["ready"] == [0, 1, 2, 3]
    assert len(fake_tpu_actors["consume"]) == 8
    assert rows == [20, 20]
    assert len(durations) == 2 and all(d > 0 for d in durations)
    assert fake_tpu_actors["killed"] == [(r, True) for r in range(4)]
    # One bounded get for actor readiness, then one per round.
    assert fake_tpu_actors["get_timeouts"] == [driver.RAY_GET_TIMEOUT_SECONDS] * 3


def _raise_get_timeout(refs, *, timeout):
    raise driver.ray.exceptions.GetTimeoutError(f"timed out after {timeout}s")


@pytest.mark.parametrize("multi", [True, False], ids=["multi", "single"])
def test_tpu_actor_get_timeout_fails_fast_and_kills_actors(
    fake_tpu_actors, monkeypatch, multi
):
    monkeypatch.setattr(driver.ray, "get", _raise_get_timeout)
    cancelled = []
    monkeypatch.setattr(
        driver.ray, "cancel", lambda ref, force: cancelled.append((ref, force))
    )
    params = _params(split_by_node=multi, world_size=2 if multi else 1)
    run = driver.run_multi_rank if multi else driver.run_single_rank
    source = _CountingDataset() if multi else "fake-ds"

    with pytest.raises(TimeoutError, match="did not finish within"):
        run(source, params, get_timeout=driver.RAY_GET_TIMEOUT_SECONDS)

    assert fake_tpu_actors["consume"] == []
    killed = [(0, True), (1, True)] if multi else [(0, True)]
    assert fake_tpu_actors["killed"] == killed
    # Actor tasks cannot be force-cancelled; killing the actors stops them.
    assert cancelled == []


@pytest.mark.parametrize("kind", ["tpu", "cuda"])
@pytest.mark.parametrize("multi", [True, False], ids=["multi", "single"])
def test_actors_fail_fast_when_ray_registers_too_few_devices(
    fake_tpu_actors, monkeypatch, kind, multi
):
    """A rank Ray cannot place must raise, not wait out ready()'s 3600 s timeout."""
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    name = "TPU" if kind == "tpu" else "GPU"
    # e.g. one TPU device node per two-TensorCore chip, or failed detection.
    fake_tpu_actors["cluster_resources"] = {"CPU": 224.0, name: 4.0 if multi else 0.0}
    params = _params(split_by_node=multi, world_size=8 if multi else 1)
    run = driver.run_multi_rank if multi else driver.run_single_rank
    source = _CountingDataset() if multi else "fake-ds"

    with pytest.raises(
        accelerator.AcceleratorSetupError, match=f"registered .* {name}"
    ):
        run(source, params, get_timeout=driver.RAY_GET_TIMEOUT_SECONDS)

    assert fake_tpu_actors["inits"] == []
    assert fake_tpu_actors["get_timeouts"] == []
    if multi:
        assert source.split_calls == 0


def test_actor_consume_timeout_kills_actors_without_cancelling_tasks(
    fake_tpu_actors, monkeypatch
):
    real_get = driver.ray.get
    calls = 0

    def timeout_on_consume(refs, *, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            return real_get(refs, timeout=timeout)
        raise driver.ray.exceptions.GetTimeoutError(f"timed out after {timeout}s")

    monkeypatch.setattr(driver.ray, "get", timeout_on_consume)
    cancelled = []
    monkeypatch.setattr(
        driver.ray, "cancel", lambda ref, force: cancelled.append((ref, force))
    )
    params = _params(split_by_node=True, world_size=2)

    with pytest.raises(TimeoutError, match="did not finish within"):
        driver.run_multi_rank(
            _CountingDataset(), params, get_timeout=driver.RAY_GET_TIMEOUT_SECONDS
        )

    assert fake_tpu_actors["ready"] == [0, 1]
    assert fake_tpu_actors["killed"] == [(0, True), (1, True)]
    assert cancelled == []


def test_host_task_get_timeout_cancels_tasks_and_fails_fast(monkeypatch):
    # Feature-column cases on an accelerator host run in a cpu_only child,
    # whose device is CPU, but whose gets are still bounded.
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    refs = []

    class _Task:
        def options(self, **options):
            assert options == {}
            return self

        def remote(self, split, params, shuffle_seed, collate_fn):
            refs.append(f"ref-{split}")
            return refs[-1]

    monkeypatch.setattr(driver, "_consume_shard", _Task())
    monkeypatch.setattr(driver.ray, "get", _raise_get_timeout)
    cancelled = []
    monkeypatch.setattr(
        driver.ray, "cancel", lambda ref, force: cancelled.append((ref, force))
    )
    params = _params(split_by_node=True, world_size=2, **_FEATURES)

    with pytest.raises(TimeoutError, match="did not finish within"):
        driver.run_multi_rank(
            _CountingDataset(), params, get_timeout=driver.RAY_GET_TIMEOUT_SECONDS
        )

    assert refs == ["ref-split-0", "ref-split-1"]
    assert cancelled == [("ref-split-0", True), ("ref-split-1", True)]


def test_ray_get_timeout_is_bounded_by_the_round_barrier_timeout():
    assert (
        driver.RAY_GET_TIMEOUT_SECONDS == driver.dl_driver.ROUND_BARRIER_TIMEOUT_SECONDS
    )
    assert 0 < driver.RAY_GET_TIMEOUT_SECONDS < float("inf")


def test_tpu_multi_rank_kills_actors_on_consume_failure(fake_tpu_actors):
    fake_tpu_actors["fail_consume"] = True
    dataset = _CountingDataset()
    params = _params(split_by_node=True, world_size=2, rounds=2)

    with pytest.raises(RuntimeError, match="consume boom"):
        driver.run_multi_rank(dataset, params)

    assert fake_tpu_actors["killed"] == [(0, True), (1, True)]


def test_tpu_single_rank_gives_the_actor_its_dataset_once(fake_tpu_actors, monkeypatch):
    parent_binds = []
    monkeypatch.setattr(driver.device_lib, "rank_device", parent_binds.append)
    monkeypatch.setenv(child_env.CHILD_MARKER_ENV, "1")
    params = _params(split_by_node=False, world_size=1, rounds=2)

    durations, rows, _ = driver.run_single_rank("fake-ds", params)

    assert parent_binds == []
    assert fake_tpu_actors["inits"] == [(0, "fake-ds", {"resources": {"TPU": 1.0}})]
    assert fake_tpu_actors["rank_envs"] == [{child_env.CHILD_MARKER_ENV: "1"}]
    assert "WORLD_SIZE" not in fake_tpu_actors["rank_envs"][0]
    assert fake_tpu_actors["consume"] == [(0, None), (0, None)]
    assert rows == [5, 5]
    assert len(durations) == 2 and all(d > 0 for d in durations)
    assert fake_tpu_actors["killed"] == [(0, True)]


def test_shard_consumer_assigns_rank_env_over_inherited(monkeypatch):
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    observed = []

    def fake_rank_device(rank):
        observed.append(
            (
                rank,
                os.environ.get("RANK"),
                os.environ.get("LOCAL_RANK"),
                os.environ.get("WORLD_SIZE"),
                os.environ.get("MASTER_ADDR"),
                os.environ.get("MASTER_PORT"),
                os.environ.get("TORCH_TPU_TOPOLOGY"),
            )
        )
        return FAKE_GPU

    monkeypatch.setattr(driver.device_lib, "rank_device", fake_rank_device)
    consumer_cls = driver._ShardConsumer.__ray_actor_class__
    params = _params(split_by_node=True, world_size=2)

    consumer = consumer_cls(
        1,
        params,
        "split-1",
        rank_env={
            "RANK": "1",
            "LOCAL_RANK": "1",
            "WORLD_SIZE": "2",
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "21000",
            "TORCH_TPU_TOPOLOGY": "2x1",
        },
    )

    assert consumer._device == FAKE_GPU
    assert observed == [(1, "1", "1", "2", "localhost", "21000", "2x1")]


@pytest.mark.parametrize(
    "exc",
    [driver.ray.exceptions.RayError("actor 0 died"), RuntimeError("rpc error")],
    ids=["ray-error", "runtime-error"],
)
def test_kill_actors_continues_after_error(monkeypatch, exc):
    killed = []

    def fake_kill(actor, *, no_restart=True):
        killed.append((actor, no_restart))
        if actor == "actor-0":
            raise exc

    monkeypatch.setattr(driver.ray, "kill", fake_kill)

    driver._kill_actors(["actor-0", "actor-1"])

    assert killed == [("actor-0", True), ("actor-1", True)]


def _write_labeled_shards(root, count):
    for i in range(count):
        table = pa.table({"tokens": [[1, 2, 3]] * 5, "label": [i] * 5})
        pq.write_table(table, root / f"shard_{i:05d}.parquet")
    return str(root)


def _shard_order(labels):
    order = []
    for label in labels:
        if not order or order[-1] != label:
            order.append(label)
    return order


@pytest.fixture
def preserve_order():
    ctx = driver.ray.data.DataContext.get_current()
    previous = ctx.execution_options.preserve_order
    ctx.execution_options.preserve_order = True
    yield
    ctx.execution_options.preserve_order = previous


class _RecordingSource:
    """Dataset or split wrapper that logs the shard labels each pass reads."""

    def __init__(self, source, log_dir, tag="rank0"):
        self._source, self._log_dir, self._tag = source, log_dir, tag
        self.split_calls = 0

    def streaming_split(self, n, equal=False):
        self.split_calls += 1
        splits = self._source.streaming_split(n, equal=equal)
        return [
            _RecordingSource(split, self._log_dir, f"rank{i}")
            for i, split in enumerate(splits)
        ]

    def iter_torch_batches(self, **kwargs):
        import time

        labels = []
        for batch in self._source.iter_torch_batches(**kwargs):
            labels.extend(int(v) for v in batch["label"])
            yield batch
        path = os.path.join(self._log_dir, f"{time.time_ns()}-{self._tag}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(labels, f)


def _round_orders(log_dir, passes_per_round):
    paths = sorted(log_dir.iterdir())
    rounds = []
    for i in range(0, len(paths), passes_per_round):
        group = []
        for path in paths[i : i + passes_per_round]:
            tag = path.stem.split("-", 1)[1]
            group.append((tag, tuple(_shard_order(json.loads(path.read_text())))))
        rounds.append(tuple(sorted(group)))
    return rounds


@pytest.mark.parametrize("path", ["cpu-multi", "tpu-single", "tpu-multi"])
def test_shuffled_rounds_read_files_in_a_new_order(
    ray_cluster, tmp_path, monkeypatch, preserve_order, request, path
):
    """Real Ray tasks/actors: every round reshuffles files, with exact rows."""
    from ray import cloudpickle

    # Ray workers cannot import this test module, so ship _RecordingSource by value.
    module = sys.modules[__name__]
    cloudpickle.register_pickle_by_value(module)
    request.addfinalizer(lambda: cloudpickle.unregister_pickle_by_value(module))
    multi = path.endswith("multi")
    params = _params(
        access="shuffled",
        file_shuffle=True,
        rounds=3,
        file_count=6,
        split_by_node=multi,
        world_size=2 if multi else 1,
    )
    if path.startswith("tpu"):
        # The TPU actor path, scheduled on this CPU-only test cluster.
        monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
        monkeypatch.setattr(accelerator, "ray_resources", lambda ws: {})
        monkeypatch.setattr(accelerator, "check_ray_capacity", lambda res, ws: None)
    shards = tmp_path / "shards"
    shards.mkdir()
    log_dir = tmp_path / "log"
    log_dir.mkdir()
    arrow_fs, paths = driver.resolve_parquet_source(_write_labeled_shards(shards, 6))
    source = _RecordingSource(driver.build_dataset(arrow_fs, paths, params), log_dir)

    run = driver.run_multi_rank if multi else driver.run_single_rank
    _, rows, _ = run(source, params)

    assert rows == [30, 30, 30]
    assert source.split_calls == (1 if multi else 0)
    rounds = _round_orders(log_dir, passes_per_round=2 if multi else 1)
    assert len(rounds) == 3
    for round_orders in rounds:
        assert sorted(s for _, order in round_orders for s in order) == list(range(6))
    assert len(set(rounds)) == 3, rounds


@pytest.mark.parametrize(
    "overrides, expected_cpu_only",
    [
        (dict(split_by_node=True, world_size=4), False),
        (dict(split_by_node=False, world_size=1), False),
        (dict(split_by_node=True, world_size=4, **_FEATURES), True),
    ],
    ids=["tpu-multi", "tpu-single", "tpu-features"],
)
def test_run_read_on_tpu_delegates_to_isolated_subprocess(
    monkeypatch, overrides, expected_cpu_only
):
    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    ensured = []
    launched = []

    monkeypatch.setattr(driver, "ensure_ray_initialized", lambda: ensured.append(True))
    monkeypatch.setattr(
        driver,
        "_run_read_in_process",
        lambda *a, **kw: pytest.fail("isolated run must not execute in-process"),
    )

    def fake_run_subprocess(module, args, *, env=None, cpu_only=False):
        spec_file = args[args.index("--spec-file") + 1]
        result_file = args[args.index("--result-file") + 1]
        with open(spec_file, encoding="utf-8") as f:
            spec = json.load(f)
        launched.append((module, spec, env, cpu_only))
        with open(result_file, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "durations": [1.5, 1.25],
                    "rows": [20, 20],
                    "ttfb": 0.2,
                    "build_seconds": 0.4,
                },
                f,
            )

    monkeypatch.setattr(launcher, "run_subprocess", fake_run_subprocess)

    params = _params(**overrides)
    result = driver.RayDataReadDriver().run_read("gs://b/p/", params, manifest=None)

    assert params.host_only() is expected_cpu_only
    assert ensured == []
    assert len(launched) == 1
    module, spec, env, cpu_only = launched[0]
    assert (
        module
        == "gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read._worker"
    )
    assert spec["prefix"] == "gs://b/p/"
    assert spec["params"]["world_size"] == overrides["world_size"]
    assert env is None
    assert cpu_only is expected_cpu_only
    assert result == ReadResult([1.5, 1.25], [20, 20], 0.2, 0.4)


@pytest.mark.parametrize("kind", ["cpu", "cuda", "tpu"])
@pytest.mark.parametrize("has_features", [False, True], ids=["tensors", "features"])
def test_run_read_isolates_every_non_cpu_run(monkeypatch, kind, has_features):
    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    ensured, isolated, in_process = [], [], []
    monkeypatch.setattr(driver, "ensure_ray_initialized", lambda: ensured.append(True))
    monkeypatch.setattr(
        driver,
        "_run_read_isolated",
        lambda prefix, params: isolated.append((prefix, params))
        or ReadResult([1.0], [20], 0.1, 0.2),
    )
    monkeypatch.setattr(
        driver,
        "_run_read_in_process",
        lambda prefix, params: in_process.append((prefix, params))
        or ReadResult([1.0], [20], 0.1, 0.2),
    )

    overrides = dict(split_by_node=True, world_size=4)
    if has_features:
        overrides.update(_FEATURES)
    params = _params(**overrides)

    result = driver.RayDataReadDriver().run_read("gs://b/p/", params, manifest=None)

    assert params.host_only() is has_features
    assert result.rows_per_epoch == [20]
    if kind == "cpu":
        assert ensured == [True]
        assert in_process == [("gs://b/p/", params)]
        assert isolated == []
    else:
        assert ensured == []
        assert in_process == []
        assert isolated == [("gs://b/p/", params)]


def _install_fake_tpu_distributed(monkeypatch, fn):
    fake_tpu_dist = types.ModuleType("torch.tpu.distributed")
    fake_tpu_dist.set_tpu_launch_env = fn
    fake_tpu = types.ModuleType("torch.tpu")
    fake_tpu.distributed = fake_tpu_dist
    monkeypatch.setitem(sys.modules, "torch.tpu", fake_tpu)
    monkeypatch.setitem(sys.modules, "torch.tpu.distributed", fake_tpu_dist)
    monkeypatch.setattr(torch, "tpu", fake_tpu, raising=False)


def test_worker_multi_rank_tpu_sets_launch_env_after_ray_init_and_shuts_down(
    tmp_path, monkeypatch
):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.delenv("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS", raising=False)

    events = []

    def fake_set_tpu_launch_env(*, nnodes, nproc_per_node):
        os.environ["TORCH_TPU_TOPOLOGY"] = "2x2"
        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"] = "localhost:30001"
        events.append(
            (
                "set_tpu_launch_env",
                nnodes,
                nproc_per_node,
                os.environ.get("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"),
                os.environ.get("MASTER_ADDR"),
                bool(os.environ.get("MASTER_PORT")),
            )
        )

    _install_fake_tpu_distributed(monkeypatch, fake_set_tpu_launch_env)

    initialized = {"state": False}

    def fake_ray_init(**kwargs):
        initialized["state"] = True
        events.append(
            (
                "ray_init",
                kwargs,
                os.environ.get("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS"),
                "TORCH_TPU_TOPOLOGY" in os.environ,
            )
        )

    def fake_ray_shutdown():
        initialized["state"] = False
        events.append(("ray_shutdown",))

    class _FakeDataContext:
        enable_progress_bars = True
        target_max_block_size = 0

    monkeypatch.setattr(driver.ray, "is_initialized", lambda: initialized["state"])
    monkeypatch.setattr(driver.ray, "init", fake_ray_init)
    monkeypatch.setattr(driver.ray, "shutdown", fake_ray_shutdown)
    monkeypatch.setattr(
        driver.ray.data.DataContext, "get_current", staticmethod(_FakeDataContext)
    )

    def fake_run_in_process(prefix, params, **kw):
        assert isinstance(params, RayDataReadParameters)
        assert params.has_features is False
        events.append(
            (
                "run",
                prefix,
                params.world_size,
                os.environ.get("TORCH_TPU_TOPOLOGY"),
                os.environ.get("MASTER_ADDR"),
            )
        )
        return ReadResult([1.1, 1.2], [20, 20], 0.05, 0.3)

    monkeypatch.setattr(driver, "_run_read_in_process", fake_run_in_process)

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    write_spec(
        str(spec_file), "gs://b/p/", _params(split_by_node=True, world_size=4), None
    )

    _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert events == [
        (
            "ray_init",
            {
                "address": "local",
                "include_dashboard": False,
                "ignore_reinit_error": True,
                "logging_level": logging.WARNING,
            },
            "1",
            False,
        ),
        ("set_tpu_launch_env", 1, 4, "1", "localhost", True),
        ("run", "gs://b/p/", 4, "2x2", "localhost"),
        ("ray_shutdown",),
    ]
    assert json.loads(result_file.read_text()) == {
        "durations": [1.1, 1.2],
        "rows": [20, 20],
        "ttfb": 0.05,
        "build_seconds": 0.3,
    }


@pytest.mark.parametrize(
    "split_by_node, world_size",
    [(True, 4), (False, 1), (False, 4)],
    ids=["tpu-multi", "tpu-single", "tpu-nosplit-ws4"],
)
def test_isolated_worker_sets_master_for_multi_rank_tpu(
    tmp_path, monkeypatch, split_by_node, world_size
):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    # Seed dirty inherited rank/TPU vars (and NOSET_TPU) to prove scrubbing.
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("TORCH_TPU_TOPOLOGY", "stale")
    monkeypatch.setenv("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS", "1")
    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    monkeypatch.delenv("GCSFS_SUBSYSTEM_PORT_BASE", raising=False)

    tpu_calls = []

    def fake_set_tpu_launch_env(**kwargs):
        tpu_calls.append(kwargs)
        os.environ["TORCH_TPU_TOPOLOGY"] = "2x2"

    _install_fake_tpu_distributed(monkeypatch, fake_set_tpu_launch_env)
    monkeypatch.setattr(driver, "ensure_ray_initialized", lambda **kw: None)
    monkeypatch.setattr(driver, "shutdown_ray", lambda: None)

    env_at_run = {}

    def fake_run(prefix, params, **kw):
        env_at_run.update(os.environ)
        return ReadResult([0.5], [20], 0.1, 0.2)

    monkeypatch.setattr(driver, "_run_read_in_process", fake_run)

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    write_spec(
        str(spec_file),
        "gs://b/p/",
        _params(split_by_node=split_by_node, world_size=world_size),
        None,
    )

    _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert "WORLD_SIZE" not in env_at_run
    assert "RANK" not in env_at_run
    assert "LOCAL_RANK" not in env_at_run
    assert env_at_run.get(child_env.CHILD_MARKER_ENV) == "1"
    if split_by_node and world_size > 1:
        assert env_at_run.get("MASTER_ADDR") == "localhost"
        port = int(env_at_run["MASTER_PORT"])
        assert 1 <= port <= 65535
        assert env_at_run.get("TORCH_TPU_TOPOLOGY") == "2x2"
        assert env_at_run.get("RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS") == "1"
        assert tpu_calls == [{"nnodes": 1, "nproc_per_node": world_size}]
    else:
        assert "MASTER_ADDR" not in env_at_run
        assert "MASTER_PORT" not in env_at_run
        assert "TORCH_TPU_TOPOLOGY" not in env_at_run
        assert "RAY_EXPERIMENTAL_NOSET_TPU_VISIBLE_CHIPS" not in env_at_run
        assert tpu_calls == []


def test_ray_tpu_master_port_comes_from_port_block(tmp_path, monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks._common import ports
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    monkeypatch.setenv("GCSFS_SUBSYSTEM_PORT_BASE", "21000")
    monkeypatch.setattr(ports, "_port_is_free", lambda port: port >= 21002)
    monkeypatch.delenv("MASTER_PORT", raising=False)

    _install_fake_tpu_distributed(monkeypatch, lambda **kwargs: None)
    monkeypatch.setattr(driver, "ensure_ray_initialized", lambda **kw: None)
    monkeypatch.setattr(driver, "shutdown_ray", lambda: None)

    env_at_run = {}

    def fake_run(prefix, params, **kw):
        env_at_run.update(os.environ)
        return ReadResult([0.5], [20], 0.1, 0.2)

    monkeypatch.setattr(driver, "_run_read_in_process", fake_run)

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    write_spec(
        str(spec_file), "gs://b/p/", _params(split_by_node=True, world_size=4), None
    )

    _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert env_at_run.get("MASTER_ADDR") == "localhost"
    assert int(env_at_run["MASTER_PORT"]) == 21002


@pytest.mark.parametrize("kind", ["tpu", "cuda"])
def test_worker_rejects_world_size_above_host_devices(tmp_path, monkeypatch, kind):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setattr(accelerator, "device_kind", lambda: kind)
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 4)
    inits = []
    monkeypatch.setattr(
        driver, "ensure_ray_initialized", lambda **kw: inits.append(True)
    )
    monkeypatch.setattr(
        driver,
        "_run_read_in_process",
        lambda *a, **kw: pytest.fail("must fail before running read"),
    )

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    write_spec(
        str(spec_file), "gs://b/p/", _params(split_by_node=True, world_size=8), None
    )

    with pytest.raises(ValueError, match=f"exceeds 4 {kind}"):
        _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert inits == []


def test_worker_tpu_rejects_unsupported_local_world_size_before_ray_init(
    tmp_path, monkeypatch
):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    inits = []
    monkeypatch.setattr(
        driver, "ensure_ray_initialized", lambda **kw: inits.append(True)
    )
    monkeypatch.setattr(
        driver,
        "_run_read_in_process",
        lambda *a, **kw: pytest.fail("must fail before running read"),
    )

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    write_spec(
        str(spec_file), "gs://b/p/", _params(split_by_node=True, world_size=3), None
    )

    with pytest.raises(accelerator.AcceleratorSetupError, match="1, 2, 4, 8"):
        _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert inits == []


def test_host_only_worker_still_isolates_and_bounds_ray(tmp_path, monkeypatch):
    """A host-only child runs with GCSFS_SUBSYSTEM_DEVICE=cpu (cpu_only), yet it
    is still the isolated accelerator child: private cluster and bounded gets."""
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    calls = []
    monkeypatch.setattr(
        driver, "ensure_ray_initialized", lambda **kw: calls.append(("init", kw))
    )
    monkeypatch.setattr(driver, "shutdown_ray", lambda: None)

    def fake_run(prefix, params, **kw):
        calls.append(("run", kw))
        return ReadResult([0.5], [20], 0.1, 0.2)

    monkeypatch.setattr(driver, "_run_read_in_process", fake_run)
    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    params = _params(split_by_node=True, world_size=2, **_FEATURES)
    write_spec(str(spec_file), "gs://b/p/", params, None)

    _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert calls == [
        ("init", {"isolated": True}),
        ("run", {"get_timeout": driver.RAY_GET_TIMEOUT_SECONDS}),
    ]


def test_host_only_accelerator_read_ignores_inherited_ray_address(
    tmp_path, monkeypatch
):
    """End to end through the real isolated child: a host-only (feature-column)
    case on an accelerator host must start its own local cluster."""
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    # An unusable address: attaching to it fails fast instead of hanging.
    monkeypatch.setenv("RAY_ADDRESS", "not-an-address")
    params = _params(split_by_node=True, world_size=2, rounds=1, **_FEATURES)
    prefix = f"{tmp_path}/features/"
    manifest = params.ingest(prefix)

    result = driver.RayDataReadDriver().run_read(prefix, params, manifest)

    assert result.rows_per_epoch == [manifest["sample_count"]]


def test_worker_shuts_down_ray_on_run_error(tmp_path, monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks.dataloading.ray_data.read import _worker

    monkeypatch.setattr(accelerator, "device_kind", lambda: "tpu")
    monkeypatch.setattr(accelerator, "local_device_count", lambda: 8)
    shutdowns = []
    monkeypatch.setattr(driver, "ensure_ray_initialized", lambda **kw: None)
    monkeypatch.setattr(driver, "shutdown_ray", lambda: shutdowns.append(True))

    def boom(prefix, params, **kw):
        raise RuntimeError("worker boom")

    monkeypatch.setattr(driver, "_run_read_in_process", boom)

    spec_file = tmp_path / "spec.json"
    result_file = tmp_path / "result.json"
    write_spec(
        str(spec_file), "gs://b/p/", _params(split_by_node=False, world_size=1), None
    )

    with pytest.raises(RuntimeError, match="worker boom"):
        _worker.main(["--spec-file", str(spec_file), "--result-file", str(result_file)])

    assert shutdowns == [True]
    assert not result_file.exists()
