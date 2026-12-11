import re
from unittest.mock import create_autospec

import pytest

import gcsfs
from gcsfs.retry import HttpError
from gcsfs.tests.perf.subsystembenchmarks.dataloading import bucket


def _spec(**over):
    kw = dict(
        prefix="pfx-regional-abcd1234",
        bucket_type="regional",
        project="proj",
        location="us-central1",
    )
    kw.update(over)
    return bucket.BucketSpec(**kw)


class _FakeFS:
    def __init__(self, fail_rm=False):
        self.made, self.removed, self.rmdirs = [], [], []
        self.api_calls = []
        self.fail_rm = fail_rm

    def mkdir(self, name, **kwargs):
        self.made.append((name, kwargs))

    def rm(self, path, recursive=False):
        if self.fail_rm:
            raise FileNotFoundError(path)
        self.removed.append(path)

    def rmdir(self, name):
        self.rmdirs.append(name)

    def call(self, method, path, *, json=None, json_out=False):
        self.api_calls.append((method, path, json))
        return {"state": "RUNNING"}


def test_regional_body_is_plain():
    assert bucket.bucket_kwargs(_spec()) == {}


def test_hns_body_enables_hns_and_ubla():
    body = bucket.bucket_kwargs(_spec(bucket_type="hns"))
    assert body["hierarchicalNamespace"] == {"enabled": True}
    assert body["iam_configuration"]["uniformBucketLevelAccess"]["enabled"] is True
    assert "customPlacementConfig" not in body


def test_zonal_body_pins_placement_and_rapid():
    body = bucket.bucket_kwargs(_spec(bucket_type="zonal", zone="us-central1-a"))
    assert body["storageClass"] == "RAPID"
    assert body["customPlacementConfig"] == {"dataLocations": ["us-central1-a"]}
    assert body["hierarchicalNamespace"] == {"enabled": True}


def test_zonal_requires_a_zone():
    with pytest.raises(ValueError, match="GCSFS_SUBSYSTEM_ZONE"):
        _spec(bucket_type="zonal").validate()


def test_missing_env_names_the_missing_vars():
    with pytest.raises(ValueError, match="GCSFS_SUBSYSTEM_BUCKET_PREFIX"):
        _spec(prefix="").validate()
    with pytest.raises(ValueError, match="GCSFS_SUBSYSTEM_LOCATION"):
        _spec(location="").validate()


def test_uppercase_prefix_is_rejected():
    with pytest.raises(ValueError, match="must be lowercase"):
        _spec(prefix="Pfx-Region").validate()


def test_from_env_reads_what_run_py_exports(monkeypatch):
    monkeypatch.setenv("GCSFS_SUBSYSTEM_BUCKET_PREFIX", "pfx")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_BUCKET_TYPE", "hns")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_PROJECT", "p")
    monkeypatch.setenv("GCSFS_SUBSYSTEM_LOCATION", "us-central1")
    spec = bucket.BucketSpec.from_env()
    assert (spec.prefix, spec.bucket_type, spec.project) == ("pfx", "hns", "p")


def test_case_bucket_name_is_unique_and_legal():
    a = bucket.case_bucket_name("pfx", "read-hf-ptpq-stream-seq")
    b = bucket.case_bucket_name("pfx", "read-hf-ptpq-stream-seq")
    assert a != b
    assert a.startswith("pfx-read-hf-ptpq-stream-seq-")
    assert 3 <= len(a) <= 63


def test_case_bucket_name_truncates_to_the_gcs_limit():
    name = bucket.case_bucket_name("a" * 40, "read-hf-" + "x" * 60)
    assert len(name) <= 63
    assert not name.startswith("-") and "--" not in name.strip("-")


@pytest.mark.parametrize(
    "prefix",
    [
        "pfx",
        "gcsfs-ci-ssb-hns_rcu_warm-deadbeef",
        "0abc_1-2",
        "a" * 54,
    ],
)
def test_validate_bucket_prefix_accepts_legal_prefixes(prefix):
    bucket.validate_bucket_prefix(prefix)


@pytest.mark.parametrize(
    "prefix",
    [
        "",
        "Bad!",
        "Bad.Prefix",
        "-",
        "-x",
        "_x",
        "Pfx-Region",
        "a" * 55,
        "abc\n",
    ],
)
def test_validate_bucket_prefix_rejects_invalid_prefixes(prefix):
    with pytest.raises(ValueError):
        bucket.validate_bucket_prefix(prefix)


def test_case_bucket_name_preserves_prefix_verbatim_and_trims_only_slug():
    rcu_prefix = "gcsfs-ci-ssb-hns_rcu_warm-deadbeef"
    name = bucket.case_bucket_name(rcu_prefix, "read-hf-ptpq")
    assert name.startswith(f"{rcu_prefix}-read-hf-ptpq-")
    assert len(name) <= 63

    max_prefix = "a" * 54
    max_name = bucket.case_bucket_name(max_prefix, "read-hf-long-case")
    assert max_name.startswith(f"{max_prefix}-")
    assert len(max_name) == 63

    with pytest.raises(ValueError):
        bucket.case_bucket_name("Bad!", "case1")
    with pytest.raises(ValueError):
        bucket.case_bucket_name("a" * 55, "case1")


def test_bucket_spec_rejects_illegal_prefix_characters():
    with pytest.raises(ValueError):
        _spec(prefix="bad!prefix").validate()
    _spec(prefix="gcsfs-ci-ssb-hns_rcu_warm-deadbeef").validate()


def test_case_bucket_name_deterministic_is_stable_and_disjoint_for_long_similar_ids():
    p = "my-very-long-subsystem-benchmark-prefix-20261128"
    a = bucket.case_bucket_name(
        p, "load-llama_3_1_8b-pp2dp2tp2-from-fsdp-regional", deterministic=True
    )
    b = bucket.case_bucket_name(
        p, "load-llama_3_1_8b-pp2dp2tp2-from-hsdp-regional", deterministic=True
    )
    assert a == bucket.case_bucket_name(
        p, "load-llama_3_1_8b-pp2dp2tp2-from-fsdp-regional", deterministic=True
    )
    assert a != b
    for name in (a, b):
        assert len(name) <= 63
        assert re.fullmatch(r"[a-z0-9][a-z0-9-]*[a-z0-9]", name)


def test_case_bucket_name_default_stays_random():
    a = bucket.case_bucket_name("pfx", "read-hf-ptpq-stream-seq")
    b = bucket.case_bucket_name("pfx", "read-hf-ptpq-stream-seq", deterministic=False)
    assert a != b


@pytest.mark.parametrize("bad_prefix", ["a" * 55, "", "---"])
def test_case_bucket_name_rejects_invalid_or_overlong_prefix(bad_prefix):
    with pytest.raises(ValueError):
        bucket.case_bucket_name(bad_prefix, "case-1", deterministic=True)


def test_case_bucket_forwards_deterministic_flag():
    fs1 = _FakeFS()
    fs2 = _FakeFS()
    spec = _spec()
    with bucket.case_bucket(spec, "load-gpt2", fs=fs1, deterministic=True) as p1:
        with bucket.case_bucket(spec, "load-gpt2", fs=fs2, deterministic=True) as p2:
            assert p1 == p2
            assert p1 == (
                f"gs://{bucket.case_bucket_name(spec.prefix, 'load-gpt2', deterministic=True)}/data/"
            )


def test_bucket_name_of_reads_the_bucket_back_out_of_a_prefix():
    assert bucket.bucket_name_of("gs://pfx-read-hf-x-abcd1234/data/") == (
        "pfx-read-hf-x-abcd1234"
    )
    # Local runs have no bucket name.
    assert bucket.bucket_name_of("/tmp/case/data/") == ""


def test_case_bucket_creates_then_deletes():
    fs = _FakeFS()
    with bucket.case_bucket(_spec(bucket_type="hns"), "read-hf-x", fs=fs) as prefix:
        name = bucket.bucket_name_of(prefix)
        assert prefix == f"gs://{name}/data/"
        assert fs.made == [
            (
                name,
                {
                    "location": "us-central1",
                    **bucket.bucket_kwargs(_spec(bucket_type="hns")),
                },
            )
        ]
        assert fs.removed == []
    assert fs.removed == [f"{name}/"]
    assert fs.rmdirs == [name]


def test_case_bucket_deletes_even_when_the_case_raises():
    fs = _FakeFS()
    with pytest.raises(RuntimeError, match="boom"):
        with bucket.case_bucket(_spec(), "read-hf-x", fs=fs):
            raise RuntimeError("boom")
    assert fs.rmdirs and fs.rmdirs[0].startswith("pfx-regional-abcd1234-read-hf-x-")


def test_empty_bucket_still_gets_dropped():
    fs = _FakeFS(fail_rm=True)
    with bucket.case_bucket(_spec(), "read-hf-x", fs=fs) as prefix:
        pass
    assert fs.rmdirs == [bucket.bucket_name_of(prefix)]


@pytest.mark.parametrize("bucket_type", ["rapid_cache_cold", "rapid_cache_warm"])
def test_rapid_cache_types_require_zone_and_use_regional_bucket_body(bucket_type):
    with pytest.raises(ValueError, match="GCSFS_SUBSYSTEM_ZONE"):
        _spec(bucket_type=bucket_type).validate()
    spec = _spec(bucket_type=bucket_type, zone="us-central1-a")
    spec.validate()
    assert bucket.bucket_kwargs(spec) == {}


def test_case_bucket_creates_waits_and_disables_rapid_cache():
    fs = _FakeFS()
    spec = _spec(bucket_type="rapid_cache_warm", zone="us-central1-a")
    with bucket.case_bucket(spec, "read-wds-x", fs=fs) as prefix:
        name = bucket.bucket_name_of(prefix)
        assert (
            "POST",
            f"b/{name}/anywhereCaches",
            {"zone": "us-central1-a", "ingestOnWrite": True},
        ) in fs.api_calls
        assert ("GET", f"b/{name}/anywhereCaches/us-central1-a", None) in fs.api_calls
    assert (
        "POST",
        f"b/{name}/anywhereCaches/us-central1-a/disable",
        None,
    ) in fs.api_calls
    assert fs.removed == [f"{name}/"]


@pytest.mark.parametrize("bucket_type", ["standard_rcu_z", "hns_rcu_cold"])
def test_rcu_types_need_a_zone(bucket_type):
    with pytest.raises(ValueError, match="GCSFS_SUBSYSTEM_ZONE"):
        _spec(bucket_type=bucket_type).validate()
    _spec(bucket_type=bucket_type, zone="us-central1-c").validate()


@pytest.mark.parametrize(
    "bucket_type, hns", [("standard_rcu_warm", False), ("hns_rcu_z", True)]
)
def test_rcu_body_enables_ubla_and_only_hns_rcu_gets_hns(bucket_type, hns):
    body = bucket.bucket_kwargs(_spec(bucket_type=bucket_type, zone="us-central1-c"))
    assert body["iam_configuration"]["uniformBucketLevelAccess"]["enabled"] is True
    assert ("hierarchicalNamespace" in body) == hns
    assert "storageClass" not in body
    assert "customPlacementConfig" not in body


@pytest.mark.parametrize("bucket_type", bucket.BUCKET_TYPES)
def test_only_rcu_bodies_turn_off_soft_delete(bucket_type):
    body = bucket.bucket_kwargs(_spec(bucket_type=bucket_type, zone="us-central1-c"))
    if bucket_type in bucket.rcu.RCU_BUCKET_TYPES:
        assert body["softDeletePolicy"] == {"retentionDurationSeconds": 0}
    else:
        assert "softDeletePolicy" not in body


def test_rcu_case_creates_its_cache_and_disables_it_on_the_way_out(monkeypatch):
    waits = []
    monkeypatch.setattr(bucket.rcu, "wait_for_rcu_layout", lambda *a: waits.append(a))
    fs = _FakeFS()
    spec = _spec(bucket_type="standard_rcu_warm", zone="us-central1-c")
    with pytest.raises(RuntimeError, match="boom"):
        with bucket.case_bucket(spec, "read-hf-x", fs=fs) as prefix:
            name = bucket.bucket_name_of(prefix)
            assert prefix == f"gs://{name}/data/"
            assert fs.api_calls == [
                (
                    "POST",
                    f"b/{name}/rapidCaches",
                    {
                        "zone": "us-central1-c",
                        "cacheType": "rapid-cache-ultra",
                        "admissionPolicy": "admit-on-first-miss",
                    },
                )
            ]
            # Staging must not start before gcsfs sees the bucket as RCU.
            assert waits == [(name, "standard_rcu_warm", "proj")]
            raise RuntimeError("boom")
    assert fs.api_calls[1:] == [
        ("POST", f"b/{name}/rapidCaches/us-central1-c/disable", None)
    ]
    assert fs.removed == [f"{name}/"]
    assert fs.rmdirs == [name]


_CLOUDBUILD_SWEEP_RE = re.compile(
    r"^gcsfs-ci-ssb-(ci|regional|zonal|hns|rapid_cache_cold|rapid_cache_warm|"
    r"standard_rcu_z|standard_rcu_warm|standard_rcu_cold|"
    r"hns_rcu_z|hns_rcu_warm|hns_rcu_cold)-[0-9a-f]{8}-"
)


@pytest.mark.parametrize("deterministic", [True, False])
def test_case_bucket_name_preserves_underscore_prefix(deterministic):
    prefix = "gcsfs-ci-ssb-hns_rcu_warm-62b31d50"
    name = bucket.case_bucket_name(prefix, "case1", deterministic=deterministic)
    assert name.startswith(f"{prefix}-")
    assert _CLOUDBUILD_SWEEP_RE.match(name)
    assert len(name) <= 63


@pytest.mark.parametrize("deterministic", [True, False])
@pytest.mark.parametrize(
    "bad_prefix, expected_rule",
    [
        ("Bad.Prefix", "lowercase"),
        ("-x", "start with a-z or 0-9"),
        ("", "must not be empty"),
        ("a" * 60, "at most 54 chars"),
    ],
)
def test_case_bucket_name_rejects_invalid_prefix(
    deterministic, bad_prefix, expected_rule
):
    with pytest.raises(ValueError, match=expected_rule):
        bucket.case_bucket_name(bad_prefix, "case1", deterministic=deterministic)


def _owned_409_error():
    return HttpError(
        {
            "code": 409,
            "message": (
                "Your previous request to create the named bucket succeeded "
                "and you already own it."
            ),
        }
    )


def _mock_409_fs(items=None, ls_result=None, *, err=None):
    fs = create_autospec(gcsfs.GCSFileSystem, instance=True)
    fs.mkdir.side_effect = err if err is not None else _owned_409_error()
    if items is not None:
        fs.call.return_value = {"items": items}
    if ls_result is not None:
        fs.ls.return_value = ls_result
    return fs


def test_case_bucket_adopts_empty_owned_bucket_on_409():
    spec = _spec()
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "STANDARD",
            }
        ],
        ls_result=[],
    )

    with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True) as prefix:
        assert prefix == f"gs://{expected_name}/data/"
        fs.call.assert_called_once_with(
            "GET", "b", project=spec.project, prefix=expected_name, json_out=True
        )
        fs.ls.assert_called_once_with(
            expected_name, detail=False, versions=True, refresh=True
        )
        fs.rm.assert_not_called()
        fs.rmdir.assert_not_called()

    fs.rm.assert_called_once_with(f"{expected_name}/", recursive=True)
    fs.rmdir.assert_called_once_with(expected_name)


def test_case_bucket_409_non_empty_raises_actionable():
    spec = _spec()
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "STANDARD",
            }
        ],
        ls_result=[f"{expected_name}/data/ckpt.pt"],
    )

    with pytest.raises(RuntimeError, match="use a fresh --bucket-prefix"):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True):
            pytest.fail("non-empty 409 bucket must not be yielded")

    fs.ls.assert_called_once_with(
        expected_name, detail=False, versions=True, refresh=True
    )
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


def test_409_adopts_matching_bucket():
    spec = _spec()
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": f"{expected_name}-other",
                "location": "EUROPE-WEST4",
                "storageClass": "NEARLINE",
            },
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "STANDARD",
            },
        ],
        ls_result=[],
    )

    with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True) as prefix:
        assert prefix == f"gs://{expected_name}/data/"
        fs.call.assert_called_once_with(
            "GET", "b", project=spec.project, prefix=expected_name, json_out=True
        )
        fs.ls.assert_called_once_with(
            expected_name, detail=False, versions=True, refresh=True
        )

    fs.rm.assert_called_once_with(f"{expected_name}/", recursive=True)
    fs.rmdir.assert_called_once_with(expected_name)


def test_409_adopts_matching_zonal_bucket():
    spec = _spec(bucket_type="zonal", zone="us-central1-a")
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "RAPID",
                "hierarchicalNamespace": {"enabled": True},
                "customPlacementConfig": {"dataLocations": ["US-CENTRAL1-A"]},
            }
        ],
        ls_result=[],
    )

    with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True) as prefix:
        assert prefix == f"gs://{expected_name}/data/"

    fs.rm.assert_called_once_with(f"{expected_name}/", recursive=True)
    fs.rmdir.assert_called_once_with(expected_name)


@pytest.mark.parametrize("bucket_type", ["rapid_cache_warm", "standard_rcu_z"])
def test_409_rejects_rapid_cache_and_rcu_types(bucket_type):
    spec = _spec(bucket_type=bucket_type, zone="us-central1-a")
    fs = _mock_409_fs(items=[], ls_result=[])

    with pytest.raises(RuntimeError, match="use a fresh --bucket-prefix"):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True):
            pytest.fail("cache-enabled 409 bucket must not be adopted")

    fs.call.assert_not_called()
    fs.ls.assert_not_called()
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


def test_409_rejects_bucket_outside_project():
    spec = _spec()
    err = _owned_409_error()
    fs = _mock_409_fs(items=[], ls_result=[], err=err)

    with pytest.raises(HttpError) as exc_info:
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True):
            pytest.fail("bucket outside project must not be adopted")

    assert exc_info.value is err
    fs.ls.assert_not_called()
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


def test_409_rejects_location_mismatch():
    spec = _spec()
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "EUROPE-WEST4",
                "storageClass": "STANDARD",
            }
        ],
        ls_result=[],
    )

    with pytest.raises(RuntimeError, match="location.*use a fresh --bucket-prefix"):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True):
            pytest.fail("location-mismatched bucket must not be adopted")

    fs.ls.assert_not_called()
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


def test_409_rejects_layout_mismatch():
    spec = _spec(bucket_type="hns")
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "STANDARD",
            }
        ],
        ls_result=[],
    )

    with pytest.raises(
        RuntimeError, match="hierarchicalNamespace.*use a fresh --bucket-prefix"
    ):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True):
            pytest.fail("layout-mismatched bucket must not be adopted")

    fs.ls.assert_not_called()
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


def test_409_rejects_storage_class_and_zone_mismatch():
    spec = _spec(bucket_type="zonal", zone="us-central1-a")
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs_sc = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "STANDARD",
                "hierarchicalNamespace": {"enabled": True},
                "customPlacementConfig": {"dataLocations": ["US-CENTRAL1-A"]},
            }
        ],
        ls_result=[],
    )
    with pytest.raises(RuntimeError, match="storageClass.*use a fresh --bucket-prefix"):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs_sc, deterministic=True):
            pytest.fail("storageClass-mismatched bucket must not be adopted")
    fs_sc.ls.assert_not_called()
    fs_sc.rm.assert_not_called()
    fs_sc.rmdir.assert_not_called()

    fs_zone = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "RAPID",
                "hierarchicalNamespace": {"enabled": True},
                "customPlacementConfig": {"dataLocations": ["US-CENTRAL1-B"]},
            }
        ],
        ls_result=[],
    )
    with pytest.raises(
        RuntimeError,
        match=r"customPlacementConfig\.dataLocations.*use a fresh --bucket-prefix",
    ):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs_zone, deterministic=True):
            pytest.fail("zone-mismatched bucket must not be adopted")
    fs_zone.ls.assert_not_called()
    fs_zone.rm.assert_not_called()
    fs_zone.rmdir.assert_not_called()


def test_409_rejects_noncurrent_versions():
    spec = _spec()
    expected_name = bucket.case_bucket_name(
        spec.prefix, "load-gpt2", deterministic=True
    )
    fs = _mock_409_fs(
        items=[
            {
                "name": expected_name,
                "location": "US-CENTRAL1",
                "storageClass": "STANDARD",
            }
        ],
        ls_result=["x#1"],
    )

    with pytest.raises(RuntimeError, match="use a fresh --bucket-prefix"):
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=True):
            pytest.fail("bucket with noncurrent versions must not be adopted")

    fs.ls.assert_called_once_with(
        expected_name, detail=False, versions=True, refresh=True
    )
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


@pytest.mark.parametrize(
    "deterministic, error_response",
    [
        (
            False,
            {
                "code": 409,
                "message": (
                    "Your previous request to create the named bucket succeeded "
                    "and you already own it."
                ),
            },
        ),
        (
            True,
            {
                "code": 409,
                "message": (
                    "Sorry, that name is not available. Please try a different one."
                ),
            },
        ),
        (
            True,
            {"code": 500, "message": "Internal error"},
        ),
    ],
)
def test_case_bucket_reraises_when_409_not_adopted(deterministic, error_response):
    spec = _spec()
    err = HttpError(error_response)
    fs = create_autospec(gcsfs.GCSFileSystem, instance=True)
    fs.mkdir.side_effect = err

    with pytest.raises(HttpError) as exc_info:
        with bucket.case_bucket(spec, "load-gpt2", fs=fs, deterministic=deterministic):
            pytest.fail("bucket error must not be swallowed")

    assert exc_info.value is err
    fs.ls.assert_not_called()
    fs.rm.assert_not_called()
    fs.rmdir.assert_not_called()


def test_case_bucket_defaults_to_random_names_so_cpu_reruns_never_collide():
    spec = _spec()
    with bucket.case_bucket(spec, "load-gpt2", fs=_FakeFS()) as p1:
        with bucket.case_bucket(spec, "load-gpt2", fs=_FakeFS()) as p2:
            assert p1 != p2
