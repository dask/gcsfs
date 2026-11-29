import os
import types
from unittest import mock

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import (
    accelerator,
    benchmark_publish,
    cli,
    limitations,
    nodes,
    placement,
)
from gcsfs.tests.perf.subsystembenchmarks.checkpointing.configurator import (
    CheckpointParameters,
)
from gcsfs.tests.perf.subsystembenchmarks.dataloading.configurator import ReadParameters


def _case(name="c", ws=8, *, multi_node=False, gpu_share=False, host_only=False):
    return types.SimpleNamespace(
        name=name,
        max_world_size=lambda: ws,
        host_only=lambda: host_only,
        strategy="fsdp",
        MULTI_NODE=multi_node,
        GPU_RANKS_SHARE_DEVICES=gpu_share,
    )


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    accelerator.reset_cache()
    for key in (
        accelerator.DEVICE_ENV,
        placement.NODES_ENV,
        placement.DEVICES_PER_NODE_ENV,
        placement.COLLECTED_CASES_FILE_ENV,
        placement.GROUP_ENV,
    ):
        monkeypatch.delenv(key, raising=False)
    yield
    accelerator.reset_cache()


@pytest.fixture
def on_cpu(monkeypatch):
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("cpu", 0, "none"))


@pytest.fixture
def on_cuda_8(monkeypatch):
    monkeypatch.setattr(
        accelerator, "_probe_accelerator", lambda: ("cuda", 8, "NVIDIA H200")
    )


@pytest.fixture
def on_cuda_4(monkeypatch):
    monkeypatch.setattr(
        accelerator, "_probe_accelerator", lambda: ("cuda", 4, "NVIDIA H200")
    )


@pytest.fixture
def on_tpu_4(monkeypatch):
    monkeypatch.setattr(accelerator, "_probe_accelerator", lambda: ("tpu", 4, "v6e"))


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


def test_plan_limitation_applies_after_nodes_filter(monkeypatch):
    entry = limitations.Limitation(
        group="checkpointing/pytorch_lightning",
        accelerator="tpu",
        applies=lambda p: True,
        reason="unsupported; see limitations.md#lightning-tpu",
    )
    monkeypatch.setattr(limitations, "KNOWN", (entry,))
    case = _case("pl", ws=4)

    with mock.patch.object(accelerator, "local_device_count", return_value=4):
        result_nodes2 = placement.plan(
            case,
            "tpu",
            devices_per_node=4,
            nodes=2,
            group="checkpointing/pytorch_lightning",
        )
    assert isinstance(result_nodes2, placement.Skip)
    assert result_nodes2.limitation is False
    assert "needs 1 node" in result_nodes2.reason

    result_unfiltered = placement.plan(
        case,
        "tpu",
        devices_per_node=4,
        nodes=None,
        group="checkpointing/pytorch_lightning",
    )
    assert result_unfiltered == placement.Skip(entry.reason, limitation=True)

    result_nodes1 = placement.plan(
        case,
        "tpu",
        devices_per_node=4,
        nodes=1,
        group="checkpointing/pytorch_lightning",
    )
    assert result_nodes1 == placement.Skip(entry.reason, limitation=True)


def test_plan_rejects_indivisible_multi_node():
    case = _case(ws=8, multi_node=True)
    result = placement.plan(case, "gpu", devices_per_node=3, nodes=None)
    assert isinstance(result, placement.Skip)
    assert result.limitation is False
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


def test_plan_tpu_devices_per_node_mismatch_is_error():
    case = _case(ws=8, multi_node=True)
    with mock.patch.object(accelerator, "local_device_count", return_value=8):
        with pytest.raises(
            accelerator.AcceleratorSetupError,
            match="--devices-per-node=4 but this TPU host exposes 8 devices",
        ):
            placement.plan(case, "tpu", devices_per_node=4, nodes=2)


def test_plan_skips_device_count_check_when_listing():
    case = _case(ws=8, multi_node=True)
    with mock.patch.object(
        accelerator, "local_device_count", side_effect=AssertionError("must not probe")
    ) as probe:
        result = placement.plan(
            case, "tpu", devices_per_node=4, nodes=2, probe_devices=False
        )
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
    with mock.patch.object(accelerator, "local_device_count", return_value=4):
        with pytest.raises(accelerator.AcceleratorSetupError, match="local_nprocs=8"):
            placement.plan_world_size(8, "tpu", 4, None)
    # Multi-node TPU mismatch raises AcceleratorSetupError; partial slice raises ValueError.
    with mock.patch.object(accelerator, "local_device_count", return_value=8):
        with pytest.raises(
            accelerator.AcceleratorSetupError,
            match="--devices-per-node=4 but this TPU host exposes 8 devices",
        ):
            placement.plan_world_size(8, "tpu", 4, pod0)
        with pytest.raises(ValueError, match="partial multi-host TPU slices"):
            placement.plan_world_size(12, "tpu", 8, pod0)
    # Indivisible, too many nodes, and multi_node_ok=False raise ValueError.
    with pytest.raises(ValueError, match="not evenly divisible"):
        placement.plan_world_size(8, "gpu", 3, pod0)
    with pytest.raises(ValueError, match="requires 3 nodes"):
        placement.plan_world_size(24, "gpu", 8, pod0)
    with pytest.raises(ValueError, match="needs 16 devices; host has 8"):
        placement.plan_world_size(16, "gpu", 8, pod0, multi_node_ok=False)


def test_plan_normalizes_cuda_to_gpu(monkeypatch):
    entry = limitations.Limitation(
        group="g",
        accelerator="gpu",
        applies=lambda p: True,
        reason="gpu-only limitation",
    )
    monkeypatch.setattr(limitations, "KNOWN", (entry,))
    shared = _case(ws=8, gpu_share=True)
    assert placement.plan(shared, "cuda", 1, None) == placement.Placement(
        active_nodes=1, local_nprocs=8, devices_needed=1
    )
    assert placement.plan(shared, "cuda", 1, None, group="g") == placement.Skip(
        entry.reason, limitation=True
    )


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


def test_legacy_placement_helpers_removed():
    for removed in ("case_nodes", "skip_reason", "_width_reason"):
        assert not hasattr(placement, removed), removed


def test_skip_wider_than_host_on_accelerator():
    assert placement.plan(
        _case(ws=16), "gpu", 8, None, group="checkpointing/pytorch_save"
    ) == placement.Skip("needs 16 devices; host has 8")
    assert placement.plan(
        _case(ws=8), "gpu", 8, None, group="checkpointing/pytorch_save"
    ) == placement.Placement(active_nodes=1, local_nprocs=8, devices_needed=8)


def test_no_width_skip_on_cpu_up_to_16(on_cpu):
    dpn = placement.devices_per_node()
    assert placement.plan(
        _case(ws=16), "cpu", dpn, None, group="checkpointing/pytorch_save"
    ) == placement.Placement(active_nodes=1, local_nprocs=16, devices_needed=16)
    assert placement.plan(
        _case(ws=32), "cpu", dpn, None, group="checkpointing/pytorch_save"
    ) == placement.Skip("needs 32 devices; host has 16")


def test_select_keeps_only_matching_nodes(on_cpu, monkeypatch):
    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    cases = [
        _case("w8", 8, multi_node=True),
        _case("w16a", 16, multi_node=True),
        _case("w16b", 16, multi_node=True),
        _case("single16", 16),
    ]
    selected = placement.select(cases, group="checkpointing/pytorch_save")
    assert [p.id for p in selected] == ["w16a", "w16b"]
    assert all(not p.marks for p in selected)


def test_select_drops_limited_cases_that_do_not_match_nodes(on_tpu_4, monkeypatch):
    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    cases = [_case("pl1", 1), _case("pl8", 8)]
    assert placement.select(cases, group="checkpointing/pytorch_lightning") == []


def test_select_uses_devices_per_node_env_over_probe(on_cuda_4, monkeypatch):
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(placement.NODES_ENV, "1")
    monkeypatch.setattr(
        accelerator,
        "local_device_count",
        lambda: pytest.fail("should not probe local count"),
    )
    selected = placement.select([_case("w8", 8)], group="checkpointing/pytorch_save")
    assert [p.id for p in selected] == ["w8"]
    assert selected[0].marks == ()


def test_select_marks_limitations_as_skipped(on_cuda_8, monkeypatch):
    entry = limitations.Limitation(
        group="g",
        accelerator="gpu",
        applies=lambda p: p.name == "bad",
        reason="broken; see limitations.md#bad",
    )
    monkeypatch.setattr(limitations, "KNOWN", (entry,))
    selected = placement.select([_case("ok", 8), _case("bad", 8)], group="g")
    assert selected[0].marks == ()
    skip, limitation = selected[1].marks
    assert skip.mark.name == "skip"
    assert skip.mark.kwargs["reason"] == entry.reason
    assert limitation.mark.name == "limitation"


def test_collect_node_counts_dcp_group(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    suite_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "checkpointing", "pytorch_save"
    )
    assert cli.collect_node_counts(suite_dir) == [1, 2]
    assert cli.collect_node_counts(suite_dir, filter_expr="pp-hsdp-tp") == [2]


def test_machine_info_records_nodes(on_cpu, monkeypatch):
    info = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info)
    assert info["nodes"] == 1
    monkeypatch.setenv(placement.NODES_ENV, "2")
    info2 = {}
    benchmark_publish.pytest_benchmark_update_machine_info(None, info2)
    assert info2["nodes"] == 2


def test_select_during_node_count_listing_skips_limitations_not_multi_node_width(
    on_cpu, monkeypatch
):
    entry = limitations.Limitation(
        group="checkpointing/pytorch_lightning",
        accelerator="tpu",
        applies=lambda p: True,
        reason="unsupported; see limitations.md#lightning-tpu",
    )
    monkeypatch.setattr(limitations, "KNOWN", (entry,))
    monkeypatch.setenv(placement.COLLECTED_CASES_FILE_ENV, "/tmp/unused.json")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "8")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")

    (dcp_param,) = placement.select(
        [_case("w16", 16, multi_node=True)], group="checkpointing/pytorch_save"
    )
    assert dcp_param.marks == ()

    (pl_param,) = placement.select(
        [_case("pl", 8)], group="checkpointing/pytorch_lightning"
    )
    assert pl_param.marks[0].mark.kwargs["reason"] == entry.reason


@pytest.mark.parametrize(
    "case, per_node, accel, expected",
    [
        (_case(ws=8), 8, "gpu", placement.Placement(1, 8, 8)),
        (_case(ws=16), 8, "gpu", placement.Skip("needs 16 devices; host has 8")),
        (_case(ws=16, multi_node=True), 8, "gpu", placement.Placement(2, 8, 8)),
        (_case(ws=16, multi_node=True), 8, "tpu", placement.Placement(2, 8, 8)),
        (_case(ws=8, gpu_share=True), 1, "gpu", placement.Placement(1, 8, 1)),
        (_case(ws=8, gpu_share=True), 1, "cuda", placement.Placement(1, 8, 1)),
        (
            _case(ws=8, gpu_share=True),
            4,
            "tpu",
            placement.Skip("needs 8 devices; host has 4"),
        ),
        (
            _case(ws=8, gpu_share=True),
            4,
            "cpu",
            placement.Skip("needs 8 devices; host has 4"),
        ),
        (_case(ws=8, gpu_share=True), 16, "cpu", placement.Placement(1, 8, 8)),
    ],
)
def test_plan_sizing_table(case, per_node, accel, expected):
    assert (
        placement.plan(case, accel, per_node, nodes=None, probe_devices=False)
        == expected
    )


def test_gpu_dataloading_ranks_share_devices():
    shared = _case(ws=8, gpu_share=True)
    assert placement.plan(
        shared, "gpu", 4, None, group="dataloading/huggingface_datasets"
    ) == placement.Placement(active_nodes=1, local_nprocs=8, devices_needed=1)
    assert placement.plan(
        _case(ws=8), "gpu", 4, None, group="checkpointing/ray_pytorch"
    ) == placement.Skip("needs 8 devices; host has 4")


def test_tpu_dataloading_ranks_stay_exclusive():
    assert placement.plan(
        _case(ws=8, gpu_share=True), "tpu", 4, None, group="dataloading/webdataset"
    ) == placement.Skip("needs 8 devices; host has 4")
    assert placement.plan(
        _case(ws=4, gpu_share=True), "tpu", 4, None, group="dataloading/webdataset"
    ) == placement.Placement(active_nodes=1, local_nprocs=4, devices_needed=4)


def test_select_multi_node_job_drops_single_node_cases(on_cpu, monkeypatch):
    monkeypatch.setenv(placement.NODES_ENV, "2")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    cases = [_case("wds8", 8, gpu_share=True), _case("ray8", 8)]
    assert placement.select(cases, group="dataloading/webdataset") == []


def test_select_limited_group_does_not_probe_devices_when_listing(on_cpu, monkeypatch):
    entry = limitations.Limitation(
        group="checkpointing/pytorch_lightning",
        accelerator="tpu",
        applies=lambda p: True,
        reason="unsupported; see limitations.md#lightning-tpu",
    )
    monkeypatch.setattr(limitations, "KNOWN", (entry,))
    monkeypatch.setenv(placement.COLLECTED_CASES_FILE_ENV, "/tmp/unused.json")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    monkeypatch.setattr(
        accelerator, "local_device_count", lambda: pytest.fail("should not probe")
    )
    (param,) = placement.select(
        [_case("pl", 8)], group="checkpointing/pytorch_lightning"
    )
    assert param.marks[0].mark.kwargs["reason"] == entry.reason


def test_list_node_counts_keeps_single_node_groups_on_one_node(monkeypatch):
    pytest.importorskip("webdataset")
    pytest.importorskip("ray")
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    root = os.path.dirname(os.path.dirname(__file__))
    for group in ("dataloading/webdataset", "checkpointing/ray_pytorch"):
        assert cli.collect_node_counts(os.path.join(root, group)) == [1], group
    save_dir = os.path.join(root, "checkpointing", "pytorch_save")
    assert cli.collect_node_counts(save_dir) == [2, 4]


def test_list_cases_without_devices_per_node_skips_probe_for_limited_group(monkeypatch):
    pytest.importorskip("lightning")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    pl_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "checkpointing",
        "pytorch_lightning",
    )
    assert cli.collect_cases(pl_dir) == []


def test_list_cases_off_cluster_tpu_never_probes_and_drops_indivisible(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    save_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "checkpointing", "pytorch_save"
    )
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    assert cli.collect_node_counts(save_dir) == [2, 4]

    # All pytorch_save cases are ws=8 or ws=16, neither evenly divisible by 3.
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "3")
    assert cli.collect_cases(save_dir) == []


def test_is_host_only_and_target_accelerator_no_probe(monkeypatch):
    assert placement.is_host_only(_case(host_only=True)) is True
    assert placement.is_host_only(_case(host_only=False)) is False
    assert placement.is_host_only(types.SimpleNamespace(host_only=True)) is True
    assert placement.is_host_only(types.SimpleNamespace()) is False

    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    monkeypatch.setattr(
        accelerator,
        "_probe_accelerator",
        lambda: pytest.fail("must not probe when probe_devices=False"),
    )
    assert placement.target_accelerator(probe_devices=False) == "gpu"
    monkeypatch.setenv(accelerator.DEVICE_ENV, "tpu")
    assert placement.target_accelerator(probe_devices=False) == "tpu"
