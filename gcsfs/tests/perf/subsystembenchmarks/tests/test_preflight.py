import os
from unittest.mock import MagicMock

import pytest

from gcsfs.tests.perf.subsystembenchmarks import run
from gcsfs.tests.perf.subsystembenchmarks._common import preflight


def test_preflight_reports_missing_model_read():
    fake_fs = MagicMock()
    fake_fs.ls.side_effect = PermissionError("403 Forbidden")

    model_id = "gs://private-models/Llama-3.1-8B"
    with pytest.raises(preflight.PreflightError) as exc:
        preflight.check(
            "my-project",
            "us-central1",
            "ssb-pf",
            {model_id},
            fs=fake_fs,
        )
    assert model_id in str(exc.value)
    fake_fs.mkdir.assert_called_once()
    fake_fs.rmdir.assert_called_once()


def test_preflight_reports_bucket_create_failure():
    fake_fs = MagicMock()
    fake_fs.mkdir.side_effect = PermissionError("storage.buckets.create denied")

    with pytest.raises(preflight.PreflightError, match="create.*ssb-pf-pf-"):
        preflight.check(
            "my-project",
            "us-central1",
            "ssb-pf",
            set(),
            fs=fake_fs,
        )


@pytest.mark.parametrize("rmdir_error", [None, FileNotFoundError("404")])
def test_preflight_deletes_bucket_when_interrupted_during_create(rmdir_error):
    """Pod termination (SIGINT) can land after GCS created the bucket."""
    fake_fs = MagicMock()
    fake_fs.mkdir.side_effect = KeyboardInterrupt
    fake_fs.rmdir.side_effect = rmdir_error

    with pytest.raises(KeyboardInterrupt):
        preflight.check("my-project", "us-central1", "ssb-pf", set(), fs=fake_fs)
    created_name = fake_fs.mkdir.call_args.args[0]
    fake_fs.rmdir.assert_called_once_with(created_name)


def _model_listing(*entries):
    return [{"name": name, "type": kind} for name, kind in entries]


def test_preflight_creates_and_deletes_bucket_and_reads_models():
    fake_fs = MagicMock()
    fake_fs.ls.return_value = _model_listing(
        ("bucket/Llama-3.1-8B", "directory"),
        ("bucket/Llama-3.1-8B/LICENSE", "file"),
        ("bucket/Llama-3.1-8B/config.json", "file"),
    )

    preflight.check(
        "my-project",
        "us-central1",
        "ssb-test",
        {"gs://bucket/Llama-3.1-8B"},
        fs=fake_fs,
    )
    created_name = fake_fs.mkdir.call_args.args[0]
    assert created_name.startswith("ssb-test-pf-")
    assert fake_fs.mkdir.call_args.kwargs == {"location": "us-central1"}
    fake_fs.rmdir.assert_called_once_with(created_name)
    fake_fs.ls.assert_called_once_with("gs://bucket/Llama-3.1-8B", detail=True)
    fake_fs.cat_file.assert_called_once_with(
        "bucket/Llama-3.1-8B/config.json", start=0, end=1
    )


def test_preflight_forwards_bucket_kwargs_to_mkdir():
    fake_fs = MagicMock()
    kwargs = {
        "iam_configuration": {"uniformBucketLevelAccess": {"enabled": True}},
        "storageClass": "RAPID",
    }
    preflight.check(
        "my-project", "us-central1", "ssb-z", set(), bucket_kwargs=kwargs, fs=fake_fs
    )
    assert fake_fs.mkdir.call_args.kwargs == {"location": "us-central1", **kwargs}


def test_preflight_rejects_model_prefix_without_files():
    fake_fs = MagicMock()
    fake_fs.ls.return_value = _model_listing(("bucket/model", "directory"))
    with pytest.raises(preflight.PreflightError, match="has no files"):
        preflight.check(
            "p",
            "us-central1",
            "ssb",
            {"gs://bucket/model"},
            check_bucket=False,
            fs=fake_fs,
        )
    fake_fs.cat_file.assert_not_called()


def test_preflight_reports_unreadable_model_object():
    fake_fs = MagicMock()
    fake_fs.ls.return_value = _model_listing(("bucket/model/weights.bin", "file"))
    fake_fs.cat_file.side_effect = PermissionError("403 storage.objects.get denied")
    with pytest.raises(preflight.PreflightError, match="bucket/model/weights.bin"):
        preflight.check(
            "p",
            "us-central1",
            "ssb",
            {"gs://bucket/model"},
            check_bucket=False,
            fs=fake_fs,
        )


def test_preflight_uses_gcsfs_even_when_storage_emulator_host_set(monkeypatch):
    """run.py exports STORAGE_EMULATOR_HOST=https://storage.googleapis.com, which makes
    google.cloud.storage.Client() default to AnonymousCredentials. preflight must use
    gcsfs.GCSFileSystem(project=project) instead."""
    monkeypatch.setenv("STORAGE_EMULATOR_HOST", "https://storage.googleapis.com")
    fake_fs = MagicMock()
    created_with = []

    def fake_ctor(*, project=None, skip_instance_cache=False):
        created_with.append((project, skip_instance_cache))
        return fake_fs

    import gcsfs

    monkeypatch.setattr(gcsfs, "GCSFileSystem", fake_ctor)
    preflight.check("my-project", "us-central1", "ssb-gpu", set())
    assert created_with == [("my-project", True)]
    fake_fs.mkdir.assert_called_once()
    fake_fs.rmdir.assert_called_once()


def test_config_model_ids_includes_pinned_variants(monkeypatch):
    from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, placement

    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    monkeypatch.delenv(placement.DEVICES_PER_NODE_ENV, raising=False)

    ssb_root = os.path.dirname(os.path.dirname(__file__))
    save_dir = os.path.join(ssb_root, "checkpointing", "pytorch_save")
    ids = preflight.config_model_ids(save_dir)
    assert ids == {
        "gs://gcs-aiml-huggingface-model-weights/Llama-3.1-8B",
        "gs://gcs-aiml-huggingface-model-weights/OLMoE-1B-7B-0924",
    }

    overridden = preflight.config_model_ids(
        save_dir, model_id_override="gs://custom-bkt/MyModel"
    )
    assert overridden == {"gs://custom-bkt/MyModel"}

    hf_override = preflight.config_model_ids(save_dir, model_id_override="gpt2")
    assert hf_override == set()

    hf_dir = os.path.join(ssb_root, "dataloading", "huggingface_datasets")
    assert preflight.config_model_ids(hf_dir) == set()


def test_config_model_ids_filters_capacity_without_nodes_env(monkeypatch):
    import types

    from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, placement

    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, "4")
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")

    ssb_root = os.path.dirname(os.path.dirname(__file__))
    save_dir = os.path.join(ssb_root, "checkpointing", "pytorch_save")

    # On a 4-device single node, no ws=8 or ws=16 case fits on 1 node.
    assert preflight.config_model_ids(save_dir) == set()

    # A model used only by ws=16 cases is excluded on a 4-device host without NODES_ENV,
    # while a ws=4 case and a host-only case are retained.
    cases = [
        types.SimpleNamespace(
            name="small-ws4",
            model_id="gs://bkt/small",
            max_world_size=lambda: 4,
            host_only=lambda: False,
            MULTI_NODE=True,
        ),
        types.SimpleNamespace(
            name="large-ws16",
            model_id="gs://bkt/large",
            max_world_size=lambda: 16,
            host_only=lambda: False,
            MULTI_NODE=True,
        ),
        types.SimpleNamespace(
            name="host-only-ws8",
            model_id="gs://bkt/host-only",
            max_world_size=lambda: 8,
            host_only=lambda: True,
            MULTI_NODE=False,
        ),
    ]
    fake_cfg = types.SimpleNamespace(generate_cases=lambda: list(cases))
    monkeypatch.setattr(preflight, "_group_configurator", lambda _dir: fake_cfg)
    assert preflight.config_model_ids(save_dir) == {
        "gs://bkt/small",
        "gs://bkt/host-only",
    }

    # Host-only cases alone must not lazily probe devices_per_node().
    monkeypatch.delenv(placement.DEVICES_PER_NODE_ENV, raising=False)
    monkeypatch.setattr(
        placement,
        "devices_per_node",
        lambda: pytest.fail("must not call devices_per_node for host-only cases"),
    )
    host_only_cfg = types.SimpleNamespace(generate_cases=lambda: [cases[2]])
    monkeypatch.setattr(preflight, "_group_configurator", lambda _dir: host_only_cfg)
    assert preflight.config_model_ids(save_dir) == {"gs://bkt/host-only"}


@pytest.mark.parametrize("dpn", [None, "4", "8", "32"])
def test_config_model_ids_matches_select_on_cpu_without_nodes(monkeypatch, dpn):
    """A CPU run without --nodes keeps main's skips and ignores devices per node,
    so preflight must check exactly the models of the cases select() runs."""
    import types

    from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, placement

    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    if dpn is None:
        monkeypatch.delenv(placement.DEVICES_PER_NODE_ENV, raising=False)
    else:
        monkeypatch.setenv(placement.DEVICES_PER_NODE_ENV, dpn)

    ssb_root = os.path.dirname(os.path.dirname(__file__))
    save_dir = os.path.join(ssb_root, "checkpointing", "pytorch_save")
    assert preflight.config_model_ids(save_dir) == {
        "gs://gcs-aiml-huggingface-model-weights/Llama-3.1-8B",
        "gs://gcs-aiml-huggingface-model-weights/OLMoE-1B-7B-0924",
    }

    too_wide = accelerator.CPU_MAX_RANKS * 2
    cases = [
        types.SimpleNamespace(
            name="dcp-fits",
            model_id="gs://bkt/fits",
            max_world_size=lambda: 8,
            host_only=lambda: False,
            MULTI_NODE=True,
        ),
        types.SimpleNamespace(
            name="dcp-too-wide",
            model_id="gs://bkt/too-wide",
            max_world_size=lambda: too_wide,
            host_only=lambda: False,
            MULTI_NODE=True,
        ),
        types.SimpleNamespace(
            name="lightning-wide",
            model_id="gs://bkt/lightning",
            max_world_size=lambda: too_wide,
            host_only=lambda: False,
            MULTI_NODE=False,
        ),
    ]
    run_ids = {
        p.values[0].model_id for p in placement.select(list(cases)) if not p.marks
    }
    assert run_ids == {"gs://bkt/fits", "gs://bkt/lightning"}
    fake_cfg = types.SimpleNamespace(generate_cases=lambda: list(cases))
    monkeypatch.setattr(preflight, "_group_configurator", lambda _dir: fake_cfg)
    assert preflight.config_model_ids(save_dir) == run_ids


def test_run_py_preflight_flag(monkeypatch, tmp_path):
    from unittest import mock

    calls = []
    monkeypatch.setattr(
        preflight,
        "check",
        lambda project, location, bucket_prefix, model_ids, **kw: calls.append(
            ("preflight", project, location, bucket_prefix, model_ids, kw)
        ),
    )
    monkeypatch.setattr(
        run.cli,
        "run_suite",
        lambda *a, **kw: calls.append(("run_suite",)) or (0, None),
    )
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GCSFS_SUBSYSTEM_NODES", None)
        os.environ.pop("GCSFS_SUBSYSTEM_DEVICES_PER_NODE", None)
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=checkpointing/pytorch_save",
                    "--device=cpu",
                    "--bucket-prefix=ssb-pf",
                    "--project=proj",
                    "--location=us-central1",
                    "--preflight",
                    f"--results-dir={tmp_path}",
                ]
            )
    assert exc.value.code == 1  # no rows, as on main
    assert calls[0][0] == "preflight"
    assert calls[0][1:4] == ("proj", "us-central1", "ssb-pf")
    assert "gs://gcs-aiml-huggingface-model-weights/Llama-3.1-8B" in calls[0][4]
    assert calls[0][5] == {"bucket_kwargs": {}}
    assert calls[1] == ("run_suite",)


def test_run_py_preflight_uses_the_run_bucket_type(monkeypatch, tmp_path):
    from unittest import mock

    seen = {}
    monkeypatch.setattr(
        preflight, "check", lambda *a, **kw: seen.update(kw.get("bucket_kwargs"))
    )
    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (0, None))
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("GCSFS_SUBSYSTEM_NODES", None)
        with pytest.raises(SystemExit):
            run.main(
                [
                    "--group=dataloading/webdataset",
                    "--bucket-prefix=ssb-pf",
                    "--project=proj",
                    "--location=us-central1",
                    "--bucket-type=zonal",
                    "--zone=us-central1-a",
                    "--preflight",
                    f"--results-dir={tmp_path}",
                ]
            )
    assert seen["storageClass"] == "RAPID"
    assert seen["customPlacementConfig"] == {"dataLocations": ["us-central1-a"]}


def test_run_py_preflight_skips_follower_nodes(monkeypatch, tmp_path):
    from unittest import mock

    from gcsfs.tests.perf.subsystembenchmarks._common import nodes

    calls = []
    monkeypatch.setattr(
        preflight,
        "check",
        lambda *a, **kw: calls.append("preflight"),
    )
    monkeypatch.setattr(
        run.cli,
        "run_suite",
        lambda *a, **kw: calls.append("run_suite") or (0, None),
    )
    with mock.patch.dict(
        os.environ,
        {nodes.NODE_RANK_ENV: "1", nodes.LEADER_ADDR_ENV: "pod-0.svc"},
        clear=False,
    ):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=checkpointing/pytorch_save",
                    "--nodes=2",
                    "--devices-per-node=8",
                    "--bucket-prefix=ssb-pf",
                    "--project=proj",
                    "--location=us-central1",
                    "--preflight",
                    f"--results-dir={tmp_path}",
                ]
            )
    assert exc.value.code == 0
    assert calls == ["run_suite"]


def test_preflight_bucket_name_uses_prefix_verbatim():
    prefix = "gcsfs-ci-ssb-hns_rcu_warm-deadbeef"
    name = preflight._preflight_bucket_name(prefix)
    assert name.startswith(f"{prefix}-pf-")
    assert len(name) <= 63

    for bad in ("", "Bad!", "-", "-lead", "bad.dot", "a" * 55):
        with pytest.raises(ValueError):
            preflight._preflight_bucket_name(bad)

    fake_fs = MagicMock()
    with pytest.raises(ValueError):
        preflight.check("my-project", "us-central1", "Bad!", set(), fs=fake_fs)
    fake_fs.mkdir.assert_not_called()


def test_preflight_reads_nonempty_object():
    fake_fs = MagicMock()
    fake_fs.ls.return_value = [
        {"name": "bucket/model/empty.bin", "type": "file", "size": 0},
        {"name": "bucket/model/config.json", "type": "file", "size": 10},
    ]
    preflight.check(
        "p",
        "us-central1",
        "ssb",
        {"gs://bucket/model"},
        check_bucket=False,
        fs=fake_fs,
    )
    fake_fs.cat_file.assert_called_once_with("bucket/model/config.json", start=0, end=1)
    fake_fs.info.assert_not_called()

    # Empty config.json is skipped in favor of a non-empty sibling object.
    fake_fs.reset_mock()
    fake_fs.ls.return_value = [
        {"name": "bucket/model/config.json", "type": "file", "size": 0},
        {"name": "bucket/model/weights.bin", "type": "file", "size": 128},
    ]
    preflight.check(
        "p",
        "us-central1",
        "ssb",
        {"gs://bucket/model"},
        check_bucket=False,
        fs=fake_fs,
    )
    fake_fs.cat_file.assert_called_once_with("bucket/model/weights.bin", start=0, end=1)
    fake_fs.info.assert_not_called()

    # When only 0-byte objects exist, verify with info() and never issue a byte range.
    fake_fs.reset_mock()
    fake_fs.ls.return_value = [
        {"name": "bucket/model/empty.bin", "type": "file", "size": 0},
    ]
    preflight.check(
        "p",
        "us-central1",
        "ssb",
        {"gs://bucket/model"},
        check_bucket=False,
        fs=fake_fs,
    )
    fake_fs.cat_file.assert_not_called()
    fake_fs.info.assert_called_once_with("bucket/model/empty.bin")

    fake_fs.reset_mock()
    fake_fs.info.side_effect = PermissionError("403 storage.objects.get denied")
    with pytest.raises(preflight.PreflightError, match="bucket/model/empty.bin"):
        preflight.check(
            "p",
            "us-central1",
            "ssb",
            {"gs://bucket/model"},
            check_bucket=False,
            fs=fake_fs,
        )


def test_preflight_closes_owned_filesystem(monkeypatch):
    from unittest.mock import create_autospec

    import aiohttp
    import fsspec

    import gcsfs

    real_cls = gcsfs.GCSFileSystem
    created_kwargs = []
    mocks = []

    def _make_mock_fs(*, loop_running=True):
        mock_fs = create_autospec(real_cls, instance=True)
        mock_session = create_autospec(aiohttp.ClientSession, instance=True)
        mock_session.closed = False
        mock_fs.session = mock_session
        if loop_running:
            mock_fs.loop = fsspec.asyn.get_loop()
        else:
            mock_loop = MagicMock()
            mock_loop.is_running.return_value = False
            mock_fs.loop = mock_loop
        return mock_fs

    def fake_ctor(**kwargs):
        created_kwargs.append(kwargs)
        mock_fs = _make_mock_fs()
        mocks.append(mock_fs)
        return mock_fs

    monkeypatch.setattr(gcsfs, "GCSFileSystem", fake_ctor)

    # Success path closes owned filesystem's gRPC resources and HTTP session.
    preflight.check("my-project", "us-central1", "ssb-own", set())
    assert created_kwargs == [{"project": "my-project", "skip_instance_cache": True}]
    owned = mocks[-1]
    if hasattr(owned, "_close_resources"):
        owned._close_resources.assert_awaited_once()
    owned.session.close.assert_awaited_once()

    # Failure path still closes owned filesystem.
    def fail_ctor(**kwargs):
        mock_fs = _make_mock_fs()
        mock_fs.mkdir.side_effect = PermissionError("denied")
        mocks.append(mock_fs)
        return mock_fs

    monkeypatch.setattr(gcsfs, "GCSFileSystem", fail_ctor)
    with pytest.raises(preflight.PreflightError):
        preflight.check("my-project", "us-central1", "ssb-own", set())
    failed_owned = mocks[-1]
    if hasattr(failed_owned, "_close_resources"):
        failed_owned._close_resources.assert_awaited_once()
    failed_owned.session.close.assert_awaited_once()

    # Non-running loop falls back to fs.close_session(loop, session).
    stopped_fs = _make_mock_fs(loop_running=False)
    preflight._close_fs(stopped_fs)
    stopped_fs.close_session.assert_called_once_with(
        stopped_fs.loop, stopped_fs.session
    )

    # Caller-provided filesystem is NOT closed.
    caller_fs = _make_mock_fs()
    preflight.check("my-project", "us-central1", "ssb-own", set(), fs=caller_fs)
    if hasattr(caller_fs, "_close_resources"):
        caller_fs._close_resources.assert_not_awaited()
    caller_fs.session.close.assert_not_awaited()
    caller_fs.close_session.assert_not_called()


def test_close_fs_actually_closes_real_gcsfs_session():
    import fsspec

    import gcsfs

    fs = gcsfs.GCSFileSystem(token="anon", skip_instance_cache=True)
    fsspec.asyn.sync(fs.loop, fs._set_session)
    assert fs.session is not None
    assert fs.session.closed is False

    preflight._close_fs(fs)

    assert fs.session.closed is True


def test_config_model_ids_respects_sweep_axes_and_filters(monkeypatch, tmp_path):
    from unittest import mock

    from gcsfs.tests.perf.subsystembenchmarks._common import accelerator, placement

    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    monkeypatch.delenv(placement.NODES_ENV, raising=False)
    monkeypatch.delenv(placement.DEVICES_PER_NODE_ENV, raising=False)

    ssb_root = os.path.dirname(os.path.dirname(__file__))
    save_dir = os.path.join(ssb_root, "checkpointing", "pytorch_save")
    llama = "gs://gcs-aiml-huggingface-model-weights/Llama-3.1-8B"
    olmoe = "gs://gcs-aiml-huggingface-model-weights/OLMoE-1B-7B-0924"

    # Baseline sweep excludes the OLMoE model/strategy variants.
    assert preflight.config_model_ids(save_dir, sweep_axes="baseline") == {llama}

    # Inherited GCSFS_SUBSYSTEM_SWEEP_AXES is honored when sweep_axes is omitted.
    monkeypatch.setenv("GCSFS_SUBSYSTEM_SWEEP_AXES", "baseline")
    assert preflight.config_model_ids(save_dir) == {llama}
    monkeypatch.delenv("GCSFS_SUBSYSTEM_SWEEP_AXES")

    # --filter / -k expressions (case tokens, bracketed node names, path parts).
    assert preflight.config_model_ids(save_dir, filter_expr="olmoe") == {olmoe}
    assert preflight.config_model_ids(save_dir, filter_expr="not olmoe") == {llama}
    assert preflight.config_model_ids(
        save_dir, filter_expr="test_checkpoint_save[save-llama_3_1_8b-fsdp-ws8-reg]"
    ) == {llama}
    assert preflight.config_model_ids(
        save_dir, filter_expr="test_checkpoint_save[save-olmoe_1b_7b_0924-fsdp-ws8-reg]"
    ) == {olmoe}
    assert preflight.config_model_ids(save_dir, filter_expr="checkpointing") == {
        llama,
        olmoe,
    }
    assert preflight.config_model_ids(save_dir, filter_expr="write and not olmoe") == {
        llama
    }

    # --cases exact case IDs select only those cases' models.
    assert preflight.config_model_ids(
        save_dir, cases_filter="save-llama_3_1_8b-fsdp-ws8-reg"
    ) == {llama}

    # Multi-node placement filters out 1-node OLMoE variants on a 2x8 job.
    monkeypatch.setenv("GCSFS_SUBSYSTEM_NODES", "2")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_DEVICES_PER_NODE", "8")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_DEVICE", "cuda")
    assert preflight.config_model_ids(save_dir) == {llama}
    monkeypatch.delenv("GCSFS_SUBSYSTEM_NODES")
    monkeypatch.delenv("GCSFS_SUBSYSTEM_DEVICES_PER_NODE")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_DEVICE", "cpu")

    # run.py forwards sweep axes and filters to preflight.config_model_ids.
    seen_models = []
    monkeypatch.setattr(
        preflight,
        "check",
        lambda project, location, bucket_prefix, model_ids, **kw: seen_models.append(
            model_ids
        ),
    )
    monkeypatch.setattr(run.cli, "run_suite", lambda *a, **kw: (0, None))
    with mock.patch.dict(os.environ, {}, clear=False):
        with pytest.raises(SystemExit) as exc:
            run.main(
                [
                    "--group=checkpointing/pytorch_save",
                    "--device=cpu",
                    "--sweep-axes=baseline",
                    "--bucket-prefix=ssb-pf",
                    "--project=proj",
                    "--location=us-central1",
                    "--preflight",
                    f"--results-dir={tmp_path}",
                ]
            )
    assert exc.value.code == 1  # no rows, as on main
    assert seen_models == [{llama}]
