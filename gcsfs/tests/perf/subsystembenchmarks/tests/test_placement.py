import dataclasses
import os
import types
from unittest import mock

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import (
    accelerator,
    benchmark_publish,
    cli,
    nodes,
    placement,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.configurator import (
    CheckpointParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.configurator import ReadParameters
from gcsfs.tests.perf.subsystembenchmarks.tests._device import fake_device


def _node_counts(suite_dir, filter_expr=None):
    return sorted({e["nodes"] for e in cli.collect_cases(suite_dir, filter_expr)})


def _case(name="c", ws=8, *, multi_node=False, host_only=False):
    return types.SimpleNamespace(
        name=name,
        max_world_size=lambda: ws,
        host_only=lambda: host_only,
        strategy="fsdp",
        MULTI_NODE=multi_node,
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for key in (
        accelerator.DEVICE_ENV,
        placement.NODES_ENV,
        placement.DEVICES_PER_NODE_ENV,
        placement.COLLECTED_CASES_FILE_ENV,
        placement.GROUP_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    yield


@pytest.fixture
def on_cpu(monkeypatch):
    fake_device(monkeypatch, "cpu", 0)


@pytest.fixture
def on_cuda_8(monkeypatch):
    fake_device(monkeypatch, "cuda", 8)


@pytest.fixture
def on_cuda_4(monkeypatch):
    fake_device(monkeypatch, "cuda", 4)


@pytest.fixture
def on_tpu_4(monkeypatch):
    fake_device(monkeypatch, "tpu", 4)


def test_nodes_needed():
    assert [placement.nodes_needed(w, 8) for w in (1, 8, 9, 16, 17)] == [
        1,
        1,
        2,
        2,
        3,
    ]
    with pytest.raises(ValueError):
        placement.nodes_needed(0, 8)
    with pytest.raises(ValueError):
        placement.nodes_needed(8, 0)


def test_plan_rejects_indivisible_multi_node():
    case = _case(ws=8, multi_node=True)
    result = placement.plan(case, "gpu", devices_per_node=3, nodes=None)
    assert isinstance(result, placement.Skip)
    assert "not evenly divisible" in result.reason


def test_plan_host_only_needs_zero_devices():
    case = _case(ws=8, host_only=True)
    with mock.patch.object(
        accelerator, "local_device_count", side_effect=AssertionError("must not probe")
    ):
        assert placement.plan(
            case, "tpu", devices_per_node=4, nodes=None
        ) == placement.Placement(active_nodes=1, local_nprocs=8, devices_needed=0)
        assert placement.plan(
            case, "tpu", devices_per_node=4, nodes=2
        ) == placement.Skip("needs 1 node; job has 2")


@pytest.mark.parametrize("ws, dpn, num_nodes", [(12, 8, 2), (16, 8, 3)])
def test_plan_tpu_partial_slice_skipped(ws, dpn, num_nodes):
    case = _case(ws=ws, multi_node=True)
    with mock.patch.object(accelerator, "local_device_count", return_value=dpn):
        result = placement.plan(case, "tpu", devices_per_node=dpn, nodes=num_nodes)
    assert result == placement.Skip(
        "partial multi-host TPU slices are unsupported by TorchTPU"
    )


def test_plan_checks_every_phase_world_size():
    """A reshard whose 8-rank source phase needs a partial TPU slice must skip at
    selection, not crash in setup() after creating the bucket and staging the model."""
    case = _case(ws=16, multi_node=True)
    case.phase_world_sizes = lambda: (16, 8)
    partial = placement.Skip(
        "8-rank phase: partial multi-host TPU slices are unsupported by TorchTPU"
    )
    assert placement.plan(case, "tpu", 4, nodes=4) == partial
    # --list-cases (nodes unset) sizes phases on the job's node count too.
    assert placement.plan(case, "tpu", 4, nodes=None) == partial
    # The 8-rank phase fits one 8-TensorCore host of a 2-host slice.
    assert placement.plan(case, "tpu", 8, nodes=2) == placement.Placement(2, 8, 8)
    # GPU phases may use a subset of the job's nodes.
    assert placement.plan(case, "gpu", 4, nodes=4) == placement.Placement(4, 4, 4)


def test_list_cases_drops_reshard_whose_source_needs_partial_tpu_slice(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    reshard_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "checkpointing", "pytorch_reshard"
    )
    target = "load-llama_3_1_8b-hsdp-tp-dpr2dp4tp2-ws16-from-hsdp-tp-dpr2dp2tp2-ws8-reg"
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    assert {"id": target, "nodes": 2} in cli.collect_cases(reshard_dir)
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    assert target not in {c["id"] for c in cli.collect_cases(reshard_dir)}


def test_plan_never_reads_local_device_count():
    case = _case(ws=8, multi_node=True)
    with mock.patch.object(
        accelerator, "local_device_count", side_effect=AssertionError("must not probe")
    ) as probe:
        result = placement.plan(case, "tpu", devices_per_node=4, nodes=2)
    assert result == placement.Placement(
        active_nodes=2, local_nprocs=4, devices_needed=4
    )
    probe.assert_not_called()


def test_plan_world_size_cpu_only_never_probes():
    group = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    with (
        mock.patch.object(
            placement, "devices_per_node", side_effect=AssertionError("must not call")
        ) as dpn_mock,
        mock.patch.object(
            accelerator,
            "local_device_count",
            side_effect=AssertionError("must not probe"),
        ) as probe_mock,
    ):
        assert placement.plan_world_size(4, "cpu", 16, None) == placement.Placement(
            active_nodes=1, local_nprocs=4, devices_needed=4
        )
        assert placement.plan_world_size(16, "cpu", 8, group) == placement.Placement(
            active_nodes=2, local_nprocs=8, devices_needed=8
        )
    dpn_mock.assert_not_called()
    probe_mock.assert_not_called()


def test_plan_world_size_asymmetric_and_validation():
    pod0 = nodes.NodeGroup(
        node_rank=0, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    pod1 = nodes.NodeGroup(
        node_rank=1, num_nodes=2, leader_addr="leader", rdzv_port=29400
    )
    # Asymmetric reshard: setup_world_size=8 on 2x8 runs on leader only.
    assert placement.plan_world_size(8, "cuda", 8, pod0) == placement.Placement(
        active_nodes=1, local_nprocs=8, devices_needed=8
    )
    assert placement.plan_world_size(8, "cuda", 8, pod1) == placement.Placement(
        active_nodes=1, local_nprocs=0, devices_needed=8
    )
    # Single-node CUDA allows sharing GPUs; single-node TPU rejects oversubscription.
    assert placement.plan_world_size(8, "cuda", 1, None) == placement.Placement(
        active_nodes=1, local_nprocs=8, devices_needed=1
    )
    with pytest.raises(accelerator.AcceleratorSetupError, match="local_nprocs=8"):
        placement.plan_world_size(8, "tpu", 4, None)
    assert placement.plan_world_size(4, "tpu", 4, None) == placement.Placement(
        active_nodes=1, local_nprocs=4, devices_needed=4
    )
    # A partial multi-host TPU slice raises ValueError.
    with pytest.raises(ValueError, match="partial multi-host TPU slices"):
        placement.plan_world_size(12, "tpu", 8, pod0)
    # Indivisible, too many nodes, and multi_node_ok=False raise ValueError.
    with pytest.raises(ValueError, match="not evenly divisible"):
        placement.plan_world_size(8, "gpu", 3, pod0)
    with pytest.raises(ValueError, match="requires 3 nodes"):
        placement.plan_world_size(24, "gpu", 8, pod0)
    with pytest.raises(ValueError, match="needs 16 devices; host has 8"):
        placement.plan_world_size(16, "gpu", 8, pod0, multi_node_ok=False)


def test_plan_normalizes_cuda_to_gpu():
    case = _case(ws=8)
    assert placement.plan(case, "cuda", 8, None) == placement.plan(case, "gpu", 8, None)
    with pytest.raises(ValueError, match="Unsupported accelerator"):
        placement.plan(case, "xpu", 8, None)


def test_plan_defaults_host_only_false_when_method_absent():
    bare_case = types.SimpleNamespace(name="bare", max_world_size=lambda: 4)
    assert placement.plan(bare_case, "gpu", 4, None) == placement.Placement(
        active_nodes=1, local_nprocs=4, devices_needed=4
    )


def test_base_parameters_default_host_only_false():
    read_params = ReadParameters(
        name="r",
        bucket_name="b",
        bucket_type="regional",
        rounds=1,
        scenario="read",
        framework="f",
        fmt="fmt",
        file_count=1,
        rows_per_file=1,
        access="sequential",
        num_workers=0,
        batch_size=1,
    )
    ckpt_params = CheckpointParameters(
        name="c",
        bucket_name="b",
        bucket_type="regional",
        rounds=1,
        scenario="checkpoint_write",
        framework="f",
        model_id="m",
        strategy="single",
    )
    assert read_params.host_only() is False
    assert ckpt_params.host_only() is False


def test_limitation_registry_removed():
    import importlib.util

    assert (
        importlib.util.find_spec(
            "gcsfs.tests.perf.subsystembenchmarks._common.limitations"
        )
        is None
    )
    assert [f.name for f in dataclasses.fields(placement.Skip)] == ["reason"]


def test_legacy_placement_helpers_removed():
    for removed in ("case_nodes", "skip_reason", "_width_reason", "OUTCOME_FILE_ENV"):
        assert not hasattr(placement, removed), removed


def test_skip_wider_than_host_on_accelerator():
    assert placement.plan(_case(ws=16), "gpu", 8, None) == placement.Skip(
        "needs 16 devices; host has 8"
    )
    assert placement.plan(_case(ws=8), "gpu", 8, None) == placement.Placement(
        active_nodes=1, local_nprocs=8, devices_needed=8
    )


def test_no_width_skip_on_cpu_up_to_16(on_cpu):
    dpn = placement.devices_per_node()
    assert placement.plan(_case(ws=16), "cpu", dpn, None) == placement.Placement(
        active_nodes=1, local_nprocs=16, devices_needed=16
    )
    assert placement.plan(_case(ws=32), "cpu", dpn, None) == placement.Skip(
        "needs 32 devices; host has 16"
    )


def test_cpu_select_without_nodes_keeps_main_rules(on_cpu, monkeypatch):
    # Even an explicit devices-per-node does not cap CPU cases without --nodes.
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    monkeypatch.setattr(
        placement, "plan", lambda *a, **kw: pytest.fail("CPU must not use planner")
    )
    cases = [
        _case("ray32", 32),
        _case("dcp16", 16, multi_node=True),
        _case("dcp32", 32, multi_node=True),
    ]
    marks = {p.id: p.marks for p in placement.select(cases)}
    assert marks["ray32"] == () and marks["dcp16"] == ()
    (skip,) = marks["dcp32"]
    assert skip.mark.kwargs["reason"] == "needs 32 ranks, run has 1x16"


def test_select_keeps_only_matching_nodes(on_cpu, monkeypatch):
    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    cases = [
        _case("w8", 8, multi_node=True),
        _case("w16a", 16, multi_node=True),
        _case("w16b", 16, multi_node=True),
        _case("single16", 16),
    ]
    selected = placement.select(cases)
    assert [p.id for p in selected] == ["w16a", "w16b"]
    assert all(not p.marks for p in selected)


def test_select_uses_devices_per_node_env_over_cuda_count(on_cuda_4, monkeypatch):
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(placement.NODES_ENV, "1")
    selected = placement.select([_case("w8", 8)])
    assert [p.id for p in selected] == ["w8"]
    assert selected[0].marks == ()


def test_list_cases_dcp_group_nodes(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    suite_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "checkpointing", "pytorch_save"
    )
    assert _node_counts(suite_dir) == [1, 2]
    assert _node_counts(suite_dir, filter_expr="pp-hsdp-tp") == [2]


def test_machine_info_records_nodes_only_with_nodes_flag(on_cpu, monkeypatch):
    info = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info)
    assert "nodes" not in info
    monkeypatch.setenv(placement.NODES_ENV, "1")
    info1 = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info1)
    assert info1["nodes"] == 1
    monkeypatch.setenv(placement.NODES_ENV, "2")
    info2 = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info2)
    assert info2["nodes"] == 2


@pytest.mark.parametrize(
    "case, per_node, accel, expected",
    [
        (_case(ws=8), 8, "gpu", placement.Placement(1, 8, 8)),
        (_case(ws=16), 8, "gpu", placement.Skip("needs 16 devices; host has 8")),
        (_case(ws=16, multi_node=True), 8, "gpu", placement.Placement(2, 8, 8)),
        (_case(ws=16, multi_node=True), 8, "tpu", placement.Placement(2, 8, 8)),
        (_case(ws=8), 1, "cuda", placement.Skip("needs 8 devices; host has 1")),
        (_case(ws=8), 4, "tpu", placement.Skip("needs 8 devices; host has 4")),
        (_case(ws=4), 4, "tpu", placement.Placement(1, 4, 4)),
        (_case(ws=8), 4, "cpu", placement.Skip("needs 8 devices; host has 4")),
        (_case(ws=8), 16, "cpu", placement.Placement(1, 8, 8)),
    ],
)
def test_plan_sizing_table(case, per_node, accel, expected):
    assert placement.plan(case, accel, per_node, nodes=None) == expected


def test_dataloading_ranks_own_one_gpu_each():
    read_params = types.SimpleNamespace(
        name="r", max_world_size=lambda: 8, host_only=lambda: False
    )
    assert not hasattr(ReadParameters, "GPU_RANKS_SHARE_DEVICES")
    assert not hasattr(placement, "devices_needed")
    assert placement.plan(read_params, "gpu", 4, None) == placement.Skip(
        "needs 8 devices; host has 4"
    )
    assert placement.plan(read_params, "gpu", 8, None) == placement.Placement(
        active_nodes=1, local_nprocs=8, devices_needed=8
    )


def test_select_multi_node_job_drops_single_node_cases(on_cpu, monkeypatch):
    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    cases = [_case("wds8", 8), _case("ray8", 8)]
    assert placement.select(cases) == []


def test_list_cases_keeps_single_node_groups_on_one_node(monkeypatch):
    pytest.importorskip("webdataset")
    pytest.importorskip("ray")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    root = os.path.dirname(os.path.dirname(__file__))
    for group in ("dataloading/webdataset", "checkpointing/ray_pytorch"):
        assert _node_counts(os.path.join(root, group)) == [1], group
    save_dir = os.path.join(root, "checkpointing", "pytorch_save")
    assert _node_counts(save_dir) == [1, 2]


def test_list_cases_off_cluster_tpu_never_probes_and_drops_indivisible(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "checkpointing", "pytorch_save"
    )
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    assert _node_counts(save_dir) == [2, 4]

    # All pytorch_save cases are ws=8 or ws=16, neither evenly divisible by 3.
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "3")
    assert cli.collect_cases(save_dir) == []


def test_is_host_only():
    assert placement.is_host_only(_case(host_only=True)) is True
    assert placement.is_host_only(_case(host_only=False)) is False
    assert placement.is_host_only(types.SimpleNamespace(host_only=True)) is True
    assert placement.is_host_only(types.SimpleNamespace()) is False


def test_probe_helpers_removed():
    for removed in ("target_accelerator", "_check_tpu_device_count"):
        assert not hasattr(placement, removed), removed


def test_devices_per_node_comes_from_accelerator(monkeypatch):
    assert placement.DEVICES_PER_NODE_ENV is accelerator.DEVICES_PER_NODE_ENV
    assert placement.devices_per_node() == accelerator.CPU_MAX_RANKS
    fake_device(monkeypatch, "tpu", 4)
    assert placement.devices_per_node() == 4


@pytest.mark.parametrize("ws", [3, 5, 6, 7])
def test_plan_tpu_skips_local_ranks_torchtpu_cannot_slice(ws):
    result = placement.plan(_case(ws=ws), "tpu", 8, None)
    assert isinstance(result, placement.Skip)
    assert "1, 2, 4, 8" in result.reason


@pytest.mark.parametrize("ws", [1, 2, 4, 8])
def test_plan_tpu_keeps_supported_local_ranks(ws):
    assert placement.plan(_case(ws=ws), "tpu", 8, None) == placement.Placement(
        active_nodes=1, local_nprocs=ws, devices_needed=ws
    )


def test_plan_tpu_multi_node_checks_ranks_per_host():
    result = placement.plan(_case(ws=12, multi_node=True), "tpu", 6, 2)
    assert isinstance(result, placement.Skip)
    assert "1, 2, 4, 8" in result.reason


def test_plan_tpu_host_only_ignores_tensorcore_rule():
    result = placement.plan(_case(ws=3, host_only=True), "tpu", 8, None)
    assert isinstance(result, placement.Placement)


def test_plan_skips_devices_a_framework_does_not_support():
    case = _case(ws=8)
    case.UNSUPPORTED_DEVICES = ("tpu",)
    result = placement.plan(case, "tpu", 8, None)
    assert isinstance(result, placement.Skip)
    assert "tpu" in result.reason
    assert isinstance(placement.plan(case, "cuda", 8, None), placement.Placement)


@pytest.mark.parametrize("declared", ["cuda", "gpu"])
@pytest.mark.parametrize("accel", ["cuda", "gpu"])
def test_plan_unsupported_devices_treats_cuda_and_gpu_alike(declared, accel):
    case = _case(ws=8)
    case.UNSUPPORTED_DEVICES = (declared,)
    assert isinstance(placement.plan(case, accel, 8, None), placement.Skip)
    assert isinstance(placement.plan(case, "cpu", 8, None), placement.Placement)


def test_list_cases_lightning_on_tpu_is_empty(monkeypatch):
    pytest.importorskip("lightning")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    suite_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "checkpointing",
        "pytorch_lightning",
    )
    assert cli.collect_cases(suite_dir) == []
