import errno
import json
import multiprocessing as mp
import os
import shutil
import stat
import threading
import time
import traceback

import pytest

from gcsfs.tests.perf.subsystembenchmarks._common import accelerator
from gcsfs.tests.perf.subsystembenchmarks.checkpointing import model_staging


class _FakeFS:
    def __init__(self, entries, files, get_delay=0.0):
        self._entries = entries
        self._files = files
        self._get_delay = get_delay
        self.ls_calls = []
        self.get_calls = []

    def ls(self, prefix, detail=False):
        self.ls_calls.append((prefix, detail))
        return list(self._entries)

    def get(self, rpaths, lpaths):
        self.get_calls.append((list(rpaths), list(lpaths)))
        time.sleep(self._get_delay)
        for rpath, lpath in zip(rpaths, lpaths):
            with open(lpath, "w") as f:
                f.write(self._files[rpath])


def _model_fs(prefix, get_delay=0.0):
    names = {"config.json": "{}", "model.safetensors": "weights"}
    entries = [{"name": f"{prefix}/", "type": "directory"}] + [
        {"name": f"{prefix}/{n}", "type": "file"} for n in names
    ]
    return _FakeFS(
        entries, {f"{prefix}/{n}": v for n, v in names.items()}, get_delay=get_delay
    )


@pytest.fixture
def cache_dir(tmp_path, monkeypatch):
    """Private model cache of the accelerator path (inherited by spawned children)."""
    path = tmp_path / "cache"
    path.mkdir()
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(path))
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    return path


def _leftovers(cache_dir):
    """Cache entries other than staged models and their lock files."""
    return sorted(p.name for p in cache_dir.iterdir() if p.name.startswith("."))


def test_model_dir_keys_gcs_uris_by_bucket_and_path(cache_dir):
    a = model_staging.model_dir("gs://bucket-a/models/Llama-3.1-8B/")
    assert os.path.dirname(a) == str(cache_dir)
    assert os.path.basename(a).startswith("Llama-3.1-8B-")
    assert model_staging.model_dir("gs://bucket-a/models/Llama-3.1-8B") == a
    assert model_staging.model_dir("gs://bucket-b/models/Llama-3.1-8B") != a
    assert model_staging.model_dir("gs://bucket-a/other/Llama-3.1-8B") != a
    assert model_staging.model_dir("/local/models/gpt2") == "/local/models/gpt2"
    assert model_staging.model_dir("gpt2") == "gpt2"


def test_model_dir_on_cpu_main_path_is_mains_prestaged_tmp_dir(tmp_path, monkeypatch):
    # run-ci.sh / setup.sh pre-stage gs://.../<name> into /tmp/<name> for CPU runs.
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(tmp_path / "cache"))
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cpu")
    assert model_staging.model_dir("gs://bucket/models/Llama-3.1-8B/") == (
        "/tmp/Llama-3.1-8B"
    )
    assert model_staging.model_dir("/local/models/gpt2") == "/local/models/gpt2"
    assert not (tmp_path / "cache").exists()
    with pytest.raises(ValueError, match="Invalid GCS model_id"):
        model_staging.model_dir("gs://bucket/..")


def test_cache_root_default_is_private(monkeypatch, tmp_path):
    monkeypatch.delenv(model_staging.MODEL_CACHE_DIR_ENV, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))

    root = model_staging.cache_root()
    expected = str(tmp_path / ".cache" / "gcsfs-subsystembenchmarks")
    assert root == expected
    st = os.lstat(root)
    assert stat.S_ISDIR(st.st_mode)
    assert stat.S_IMODE(st.st_mode) == 0o700
    assert st.st_uid == os.getuid()
    monkeypatch.setenv(accelerator.DEVICE_ENV, "cuda")
    assert os.path.dirname(model_staging.model_dir("gs://b/gpt2")) == root

    # Env override still works and creates a private root.
    override = tmp_path / "custom" / "cache"
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(override))
    assert model_staging.cache_root() == str(override)
    override_st = os.lstat(override)
    assert stat.S_IMODE(override_st.st_mode) == 0o700
    assert override_st.st_uid == os.getuid()

    # Rejects symlinks (including trailing slash and dangling symlinks).
    real_dir = tmp_path / "real"
    real_dir.mkdir()
    link = tmp_path / "link-cache"
    link.symlink_to(real_dir)
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, f"{link}/")
    with pytest.raises(ValueError, match="symlink"):
        model_staging.cache_root()

    dangling = tmp_path / "dangling-cache"
    dangling.symlink_to(tmp_path / "missing-target")
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(dangling))
    with pytest.raises(ValueError, match="symlink"):
        model_staging.cache_root()

    # Rejects non-directories.
    regular_file = tmp_path / "not-a-dir"
    regular_file.write_text("x")
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(regular_file))
    with pytest.raises(ValueError, match="not a directory"):
        model_staging.cache_root()

    # Rejects directories not owned by the current uid.
    monkeypatch.setenv(model_staging.MODEL_CACHE_DIR_ENV, str(override))
    monkeypatch.setattr(model_staging.os, "getuid", lambda: override_st.st_uid + 1)
    with pytest.raises(PermissionError, match="owned by uid"):
        model_staging.cache_root()


@pytest.mark.parametrize(
    "bad_id",
    [
        "gs://",
        "gs:///",
        "gs:///gpt2",
        "gs://bucket/.",
        "gs://bucket/..",
        "gs://bucket/sub/..",
        "gs://bucket//gpt2",
    ],
)
def test_model_dir_rejects_traversal_and_empty_segments(bad_id):
    with pytest.raises(ValueError, match="Invalid GCS model_id"):
        model_staging.model_dir(bad_id)


def test_stage_model_downloads_atomically_via_temp_dir_and_replace(
    cache_dir, monkeypatch
):
    fake_fs = _model_fs("bucket/Llama-3.1-8B")
    monkeypatch.setattr(model_staging.gcsfs, "GCSFileSystem", lambda: fake_fs)
    replace_calls = []
    real_replace = os.replace

    def spy_replace(src, dst):
        replace_calls.append((src, dst))
        return real_replace(src, dst)

    monkeypatch.setattr(model_staging.os, "replace", spy_replace)

    target = model_staging.stage_model("gs://bucket/Llama-3.1-8B")
    assert target == model_staging.model_dir("gs://bucket/Llama-3.1-8B")
    assert fake_fs.ls_calls == [("bucket/Llama-3.1-8B", True)]
    assert len(fake_fs.get_calls) == 1
    [(src, dst)] = replace_calls
    assert os.path.dirname(src) == str(cache_dir)
    assert dst == target
    with open(os.path.join(target, "model.safetensors")) as f:
        assert f.read() == "weights"
    assert _leftovers(cache_dir) == []

    # Already staged: no GCS access.
    assert model_staging.stage_model("gs://bucket/Llama-3.1-8B") == target
    assert len(fake_fs.ls_calls) == 1


def test_concurrent_stagers_download_once(cache_dir, monkeypatch):
    fake_fs = _model_fs("b/gpt2", get_delay=0.2)
    monkeypatch.setattr(model_staging.gcsfs, "GCSFileSystem", lambda: fake_fs)
    results, errors = [], []

    def stage():
        try:
            results.append(model_staging.stage_model("gs://b/gpt2"))
        except BaseException as exc:  # pragma: no cover - reported below
            errors.append(exc)

    threads = [threading.Thread(target=stage) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == []
    assert results == [model_staging.model_dir("gs://b/gpt2")] * 4
    assert len(fake_fs.get_calls) == 1
    assert _leftovers(cache_dir) == []


@pytest.mark.parametrize("bad_key", ["bucket/model/..", "bucket/model/."])
def test_stage_model_rejects_dot_and_dotdot_remote_keys(
    cache_dir, monkeypatch, bad_key
):
    fake_fs = _FakeFS([{"name": bad_key, "type": "file"}], {})
    monkeypatch.setattr(model_staging.gcsfs, "GCSFileSystem", lambda: fake_fs)

    with pytest.raises(ValueError, match="Invalid remote object key"):
        model_staging.stage_model("gs://bucket/model")

    assert fake_fs.get_calls == []
    assert not os.path.exists(model_staging.model_dir("gs://bucket/model"))
    assert _leftovers(cache_dir) == []


def test_stage_model_rejects_commonpath_escape(cache_dir, monkeypatch):
    fake_fs = _FakeFS([{"name": "bucket/model/config.json", "type": "file"}], {})
    monkeypatch.setattr(model_staging.gcsfs, "GCSFileSystem", lambda: fake_fs)
    outside = str(cache_dir.parent / "escaped")
    real_realpath = os.path.realpath
    monkeypatch.setattr(
        model_staging.os.path,
        "realpath",
        lambda p: outside if p.endswith("config.json") else real_realpath(p),
    )

    with pytest.raises(ValueError, match="Refusing to write outside"):
        model_staging.stage_model("gs://bucket/model")

    assert fake_fs.get_calls == []
    assert _leftovers(cache_dir) == []


def test_stage_model_restages_incomplete_sharded_safetensors(cache_dir, monkeypatch):
    target = model_staging.model_dir("gs://b/sharded-model")
    os.makedirs(target)
    # An interrupted copy: a -of- shard without index.json.
    for name, text in (
        ("config.json", "{}"),
        ("model-00001-of-00002.safetensors", "partial"),
    ):
        with open(os.path.join(target, name), "w") as f:
            f.write(text)

    index = {
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors",
        }
    }
    files = {
        "b/sharded-model/config.json": "{}",
        "b/sharded-model/model.safetensors.index.json": json.dumps(index),
        "b/sharded-model/model-00001-of-00002.safetensors": "s1",
        "b/sharded-model/model-00002-of-00002.safetensors": "s2",
    }
    fake_fs = _FakeFS([{"name": n, "type": "file"} for n in files], files)
    monkeypatch.setattr(model_staging.gcsfs, "GCSFileSystem", lambda: fake_fs)

    assert model_staging.stage_model("gs://b/sharded-model") == target
    assert len(fake_fs.get_calls) == 1

    # A shard listed by index.json is missing -> staged again.
    os.unlink(os.path.join(target, "model-00002-of-00002.safetensors"))
    assert model_staging.stage_model("gs://b/sharded-model") == target
    assert len(fake_fs.get_calls) == 2
    assert _leftovers(cache_dir) == []


def test_stage_model_raises_when_missing_safetensors(tmp_path, cache_dir, monkeypatch):
    local = tmp_path / "empty-local"
    local.mkdir()
    with pytest.raises(FileNotFoundError, match="no safetensors"):
        model_staging.stage_model(str(local))

    fake_fs = _FakeFS(
        [{"name": "b/empty/config.json", "type": "file"}], {"b/empty/config.json": "{}"}
    )
    monkeypatch.setattr(model_staging.gcsfs, "GCSFileSystem", lambda: fake_fs)
    with pytest.raises(FileNotFoundError, match="no safetensors"):
        model_staging.stage_model("gs://b/empty")
    assert not os.path.exists(model_staging.model_dir("gs://b/empty"))
    assert _leftovers(cache_dir) == []


@pytest.mark.parametrize(
    "index",
    [
        "not json",
        json.dumps([]),
        json.dumps({"weight_map": {}}),
        json.dumps({"weight_map": {"a": "../model.safetensors"}}),
        json.dumps({"weight_map": {"a": 1}}),
        # Unhashable / mixed-type values must not raise from sorted(set(...)).
        json.dumps({"weight_map": {"a": ["model.safetensors"]}}),
        json.dumps({"weight_map": {"a": "model.safetensors", "b": 1}}),
        # Only real weight shards count, never other files or hidden copies.
        json.dumps({"weight_map": {"a": "config.json"}}),
        json.dumps({"weight_map": {"a": ".canonical.safetensors"}}),
    ],
)
def test_safetensors_files_rejects_bad_index(tmp_path, index):
    (tmp_path / "model.safetensors").write_text("w")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / ".canonical.safetensors").write_text("c")
    (tmp_path / "model.safetensors.index.json").write_text(index)
    assert model_staging.safetensors_files(str(tmp_path)) == []


def test_safetensors_files_lists_unsharded_files_without_hidden_copies(tmp_path):
    (tmp_path / "model.safetensors").write_text("w")
    (tmp_path / ".canonical.safetensors").write_text("c")
    assert model_staging.safetensors_files(str(tmp_path)) == [
        str(tmp_path / "model.safetensors")
    ]


def test_safetensors_files_handles_glob_metacharacters_in_dir(tmp_path):
    # Local --model-id directories may contain glob metacharacters.
    model = tmp_path / "Llama-[8B]"
    model.mkdir()
    (model / "model.safetensors").write_text("w")
    (model / "not-weights.safetensors").mkdir()
    assert model_staging.safetensors_files(str(model)) == [
        str(model / "model.safetensors")
    ]


def test_stage_gcs_model_passes_through_non_gcs_and_stages_gcs(monkeypatch):
    called = []
    monkeypatch.setattr(
        model_staging, "stage_model", lambda mid: called.append(mid) or "/cache/gpt2"
    )

    assert model_staging.stage_gcs_model("gpt2") == "gpt2"
    assert model_staging.stage_gcs_model("/local/model") == "/local/model"
    assert model_staging.stage_gcs_model("") == ""
    assert called == []

    assert model_staging.stage_gcs_model("gs://bucket/gpt2") == "/cache/gpt2"
    assert called == ["gs://bucket/gpt2"]


def test_stage_model_rejects_symlink_target(tmp_path, cache_dir, monkeypatch):
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    (decoy / "config.json").write_text("{}")
    (decoy / "model.safetensors").write_text("evil-weights")

    target = model_staging.model_dir("gs://b/symlink-model")
    os.symlink(decoy, target)

    monkeypatch.setattr(
        model_staging.gcsfs,
        "GCSFileSystem",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected GCS call")),
    )
    with pytest.raises(ValueError, match="symlink"):
        model_staging.stage_model("gs://b/symlink-model")
    assert os.path.islink(target)
    assert (decoy / "model.safetensors").read_text() == "evil-weights"

    # Dangling symlink at target is also rejected.
    dangling_target = model_staging.model_dir("gs://b/dangling-model")
    os.symlink(tmp_path / "does-not-exist", dangling_target)
    with pytest.raises(ValueError, match="symlink"):
        model_staging.stage_model("gs://b/dangling-model")
    assert os.path.islink(dangling_target)


def test_stage_model_rejects_regular_file_target(cache_dir, monkeypatch):
    target = model_staging.model_dir("gs://b/file-model")
    with open(target, "w", encoding="utf-8") as f:
        f.write("sentinel")

    monkeypatch.setattr(
        model_staging.gcsfs,
        "GCSFileSystem",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected GCS call")),
    )
    with pytest.raises(ValueError, match="not a directory"):
        model_staging.stage_model("gs://b/file-model")
    with open(target, encoding="utf-8") as f:
        assert f.read() == "sentinel"


def test_stage_model_rejects_foreign_owned_target(cache_dir, monkeypatch):
    target = model_staging.model_dir("gs://b/foreign-model")
    os.makedirs(target)
    real_lstat = os.lstat

    def fake_lstat(path):
        st = real_lstat(path)
        if os.path.normpath(path) == os.path.normpath(target):
            return os.stat_result(
                (
                    st.st_mode,
                    st.st_ino,
                    st.st_dev,
                    st.st_nlink,
                    os.getuid() + 1,
                    st.st_gid,
                    st.st_size,
                    st.st_atime,
                    st.st_mtime,
                    st.st_ctime,
                )
            )
        return st

    monkeypatch.setattr(model_staging.os, "lstat", fake_lstat)
    monkeypatch.setattr(
        model_staging.gcsfs,
        "GCSFileSystem",
        lambda: (_ for _ in ()).throw(AssertionError("unexpected GCS call")),
    )
    with pytest.raises(PermissionError, match="owned by uid"):
        model_staging.stage_model("gs://b/foreign-model")


def test_model_lock_permissions_symlink_rejection_and_non_gcs_ids(tmp_path, cache_dir):
    gcs_id = "gs://bucket/models/Llama-3.1-8B"
    expected_lock = f"{model_staging.model_dir(gcs_id)}.lock"
    with model_staging.model_lock(gcs_id):
        st = os.lstat(expected_lock)
        assert stat.S_ISREG(st.st_mode)
        assert stat.S_IMODE(st.st_mode) == 0o600

    # Pre-planted symlink at the lock path is rejected via O_NOFOLLOW.
    evil_id = "gs://bucket/models/symlink-lock"
    evil_lock = f"{model_staging.model_dir(evil_id)}.lock"
    decoy_file = tmp_path / "decoy.lock"
    decoy_file.write_text("untouched")
    os.symlink(decoy_file, evil_lock)
    with pytest.raises(OSError) as exc_info:
        with model_staging.model_lock(evil_id):
            pass
    assert exc_info.value.errno == errno.ELOOP
    assert decoy_file.read_text() == "untouched"

    # Non-gs:// model IDs (local paths and HF Hub IDs) lock cleanly inside cache_root().
    local_dir = tmp_path / "local-model"
    local_dir.mkdir()
    for mid in (str(local_dir), f"{local_dir}/", "meta-llama/Llama-3.1-8B"):
        with model_staging.model_lock(mid):
            pass
    assert sorted(p.name for p in local_dir.iterdir()) == []
    assert _leftovers(cache_dir) == []


def test_model_lock_tightens_loose_files_and_rejects_fifo_and_foreign_owner(
    cache_dir, monkeypatch
):
    loose_id = "gs://bucket/models/loose-lock"
    loose = f"{model_staging.model_dir(loose_id)}.lock"
    os.close(os.open(loose, os.O_CREAT | os.O_WRONLY, 0o600))
    os.chmod(loose, 0o644)
    with model_staging.model_lock(loose_id):
        assert stat.S_IMODE(os.lstat(loose).st_mode) == 0o600

    fifo_id = "gs://bucket/models/fifo-lock"
    os.mkfifo(f"{model_staging.model_dir(fifo_id)}.lock")
    with pytest.raises(ValueError, match="not a regular file"):
        with model_staging.model_lock(fifo_id):
            pass

    foreign_id = "gs://bucket/models/foreign-lock"
    foreign = f"{model_staging.model_dir(foreign_id)}.lock"
    real_fstat = os.fstat

    def fake_fstat(fd):
        st = real_fstat(fd)
        if os.path.samestat(st, os.stat(foreign)):
            return os.stat_result(
                (st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid + 1)
                + tuple(st)[5:]
            )
        return st

    os.close(os.open(foreign, os.O_CREAT | os.O_WRONLY, 0o600))
    monkeypatch.setattr(model_staging.os, "fstat", fake_fstat)
    with pytest.raises(PermissionError, match="owned by uid"):
        with model_staging.model_lock(foreign_id):
            pass


def _prepare_worker(cache_dir_str, model_id, counter_path, barrier, err_q):
    try:
        os.environ[model_staging.MODEL_CACHE_DIR_ENV] = cache_dir_str
        from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch import (
            common,
            reference,
        )
        from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.layout import (
            Layout,
        )
        from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.tests.tiny import (
            make_params,
        )

        orig_from_pretrained = reference.AutoModelForCausalLM.from_pretrained

        def slow_from_pretrained(*args, **kwargs):
            fd = os.open(counter_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
            try:
                os.write(fd, b"1\n")
            finally:
                os.close(fd)
            time.sleep(0.4)
            return orig_from_pretrained(*args, **kwargs)

        reference.AutoModelForCausalLM.from_pretrained = slow_from_pretrained
        params = make_params(model_id)
        layout = Layout("fsdp", world_size=2, data_parallel_size=2)

        barrier.wait(timeout=30)
        common.DCPDriver().prepare(params, layout)
    except BaseException as exc:  # pragma: no cover - reported in parent
        err_q.put((type(exc).__name__, str(exc), traceback.format_exc()))
        raise


def test_prepare_serializes_canonicalization(tmp_path, cache_dir):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.reference import (
        CANONICAL_FILENAME,
    )
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch.tests.tiny import (
        tiny_model_dir,
    )

    src_dir = tiny_model_dir(tmp_path / "src", kind="llama", num_layers=1)
    model_id = "gs://bucket/tiny-llama"
    target_dir = model_staging.model_dir(model_id)
    os.makedirs(target_dir)
    for fname in ("config.json", "model.safetensors"):
        shutil.copyfile(os.path.join(src_dir, fname), os.path.join(target_dir, fname))

    counter_path = str(tmp_path / "from_pretrained_calls.log")
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    err_q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_prepare_worker,
            args=(str(cache_dir), model_id, counter_path, barrier, err_q),
        )
        for _ in range(2)
    ]
    for p in procs:
        p.start()
    try:
        for p in procs:
            p.join(timeout=60)
            assert not p.is_alive(), "prepare worker hung (possible lock deadlock)"
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)

    if not err_q.empty():
        exc_type, exc_msg, tb = err_q.get()
        raise AssertionError(f"worker raised {exc_type}: {exc_msg}\n{tb}")
    assert [p.exitcode for p in procs] == [0, 0]

    with open(counter_path, encoding="utf-8") as f:
        calls = f.read().splitlines()
    assert len(calls) == 1
    assert os.path.isfile(os.path.join(target_dir, CANONICAL_FILENAME))
    lock_st = os.lstat(f"{target_dir}.lock")
    assert stat.S_IMODE(lock_st.st_mode) == 0o600


@pytest.mark.parametrize(
    ("model_id", "expected_local_only"),
    [
        ("gs://bucket/Llama-3.1-8B", True),
        ("meta-llama/Llama-3.1-8B", False),
    ],
)
def test_lightning_and_ray_loaders_pass_local_files_only_for_gcs(
    cache_dir, monkeypatch, model_id, expected_local_only
):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("lightning.pytorch")
    pytest.importorskip("ray")
    from types import SimpleNamespace

    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.pytorch_lightning import (
        common as pl_common,
    )
    from gcsfs.tests.perf.subsystembenchmarks.checkpointing.ray_pytorch import (
        common as ray_common,
    )

    calls = []

    def fake_from_pretrained(path, **kwargs):
        calls.append((path, dict(kwargs)))
        return torch.nn.Linear(2, 2, dtype=torch.bfloat16)

    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained
    )

    params = SimpleNamespace(model_id=model_id)
    pl_common.DummyModel(params)
    ray_common.load_benchmark_model(params)

    expected_path = model_staging.model_dir(model_id)
    assert len(calls) == 2
    for path, kwargs in calls:
        assert path == expected_path
        assert kwargs.get("local_files_only") is expected_local_only
