Changelog
=========

Note: in some releases, there are no changes, because we always guarantee
releasing in step with fsspec.

Unreleased
----------

* ``get()`` / ``get_file()`` on Zonal and RCU buckets now honours ``consistency``
  (``"size"``, ``"md5"`` or ``"crc32c"``, from the call or the filesystem default)
  on single-stream gRPC downloads. A hash mismatch raises ``ChecksumError`` and
  the local file is removed. If the object metadata has no such hash,
  ``NotImplementedError`` is raised instead of skipping the check; this is always
  the case for ``"md5"`` on Zonal buckets, whose objects have no MD5.
* Fix generation parsing for object names containing literal ``#``, ``?``,
  or URL-like text (#1129).
* Reject generation-qualified overwrites instead of silently using live
  objects. Zonal append is unchanged (#1129).
* **gcsfs now requires** ``requests>=2.33.0`` (released 2026-03-25). Older
  releases have known security advisories (CVE-2024-35195, CVE-2024-47081 and
  CVE-2026-25645), and ``google-api-core>=2.31.0`` already requires this
  version, so most installs are unaffected. If your environment pins an older
  ``requests``, or ``urllib3<1.26`` or ``certifi<2023.5.7`` (which
  ``requests`` 2.33.0 no longer accepts), upgrade them with
  ``pip install -U "requests>=2.33.0"`` (the ``requests`` API is unchanged
  across 2.x), or stay on gcsfs 2026.10.x until you can.
* **The storage control gRPC channel (bucket-layout lookup and HNS folder
  operations) now sends keepalive pings** (every 30 s while a call is open,
  20 s to answer). A connection that dies silently in the middle of a call is
  now replaced within that call, instead of every later call on it (the
  bucket-layout lookup on the first operation on each bucket, and HNS ``mv``,
  ``makedirs``, ``rm``, ``info``) timing out after its 60 s retry budget until
  the operating system gives up on the socket, which can take about 15 minutes.
* **HTTP requests no longer wait forever for a response.** ``requests_timeout``
  now defaults to a 30 s connect and 60 s read timeout with no total limit, so
  a request whose response never arrives fails and is retried instead of
  hanging the call, while long uploads and downloads that keep receiving data
  are unaffected. A ``timeout`` in ``session_kwargs`` is now honored when
  ``requests_timeout`` is not given (#633). Pass
  ``requests_timeout=aiohttp.ClientTimeout()`` to restore the old unbounded
  behavior.
* **Bucket layout lookup failures no longer change HNS results or slow down
  emulators.** Previously any failed ``get_storage_layout`` lookup silently
  fell back to flat-bucket behavior and was repeated on every operation:
  against fake-gcs-server and other ``http://`` endpoints each operation
  spent 30-100 s retrying a lookup that can never succeed there, and on HNS
  buckets a transient failure made ``mv`` of a folder move nothing,
  ``makedirs`` and ``rmdir`` do nothing, and ``rm -r`` leave folders behind.
  Now ``http://`` endpoints skip the lookup; other non-default endpoints try
  once until a lookup succeeds on that instance (after which they follow the
  default endpoint's rules); on an endpoint known to serve Storage Control,
  only an explicit list of non-retryable errors (``PermissionDenied``,
  anonymous ``Unauthenticated``, ``InvalidArgument``, ``FailedPrecondition``,
  and ``MethodNotImplemented``) falls back, plus ``Unauthenticated`` for a
  caller with a client certificate (mTLS) until a lookup succeeds on the
  instance, since the gRPC lookup presents no certificate and certificate-bound
  tokens are accepted only over mTLS. Fallbacks are stored separately
  from real answers and re-checked after 5 minutes (or immediately on
  ``invalidate_storage_layout_cache()``); missing buckets are never remembered.
  Any other error — transient failures after retries, rejected credentials for
  a non-anonymous caller, or unexpected statuses such as ``Cancelled`` and
  ``Aborted`` — raises instead of falling back: during a Storage Control
  outage, the first operation on a bucket fails after about 60 s instead of
  silently using flat semantics (#1110).
* With ``token=None`` and no default credentials, the gRPC clients of
  ``ExtendedGcsFileSystem`` now use anonymous credentials, as they already
  did for ``token="anon"``, instead of looking for default credentials
  themselves on every bucket-layout lookup (#1109).
* An empty ``GOOGLE_CLOUD_UNIVERSE_DOMAIN`` is treated as unset
  (``googleapis.com``), as in google-cloud-storage. Before, requests went to
  ``https://storage.``, and the gRPC clients of ``ExtendedGcsFileSystem``
  failed to start.
* Creating or deleting a bucket through ``ExtendedGcsFileSystem`` now forgets
  its cached layout. Before, a bucket deleted and created again with another
  layout kept the old one on the same filesystem instance; for example, a
  bucket recreated as HNS stayed cached as flat and ``makedirs`` created no
  folder.
* ``sign()`` now works with credentials that have no private key, such as
  Compute Engine and GKE Workload Identity credentials. When the credentials
  cannot sign, the URL is signed through the IAM Credentials ``signBlob`` API
  using the service account's email and access token; the service account
  needs the ``roles/iam.serviceAccountTokenCreator`` role on itself.
  ``service_account_email`` and ``access_token`` can also be passed explicitly,
  and explicitly passed ``credentials`` are used as given (#653).
* **Recursive** ``rm()`` **now limits how many batch delete requests are in
  flight**: at most 4 by default on standard buckets and 15 on HNS (including
  zonal) buckets (new ``concurrency`` argument, e.g.
  ``fs.rm(path, recursive=True, concurrency=10)``). Deletes count as writes,
  so these defaults stay well below the initial write rate of each bucket type
  (see the
  `request rate guidelines <https://cloud.google.com/storage/docs/request-rate>`_
  and the `HNS overview <https://cloud.google.com/storage/docs/hns-overview>`_),
  leaving headroom for other writes to the same bucket. Pass a higher
  ``concurrency`` for buckets that have already scaled up.
* Restored the ``USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING`` environment variable and the
  ``use_experimental_adaptive_prefetching`` ``open()`` argument. Setting either to false
  when ``cache_type`` is not set turns off the default ``adaptive`` cache and falls back
  to ``readahead``, as in 2026.8.x (#1172).
* **Automatic usage telemetry for HTTP and gRPC requests.** ``gcsfs`` now
  attaches a web-safe base64-encoded ``GcsfsFeatures`` protobuf payload in the
  ``x-goog-storage-gcsfs-features`` header (for both HTTP requests and gRPC
  Storage Control RPCs / Rapid and Rapid Cache Ultra stream opens), recording
  only:

  - the outermost recognized calling framework (19 libraries: ``pandas``,
    ``polars``, ``dask``, ``ray``, ``spark``, ``pyarrow``, ``duckdb``,
    ``xarray``, ``fastparquet``, ``torch``, ``torchdata``, ``lightning``,
    ``datasets``, ``transformers``, ``orbax``, ``tensorstore``,
    ``tensorflow``, ``jax``, and the Agent Development Kit ``google.adk`` as
    ``adk``; other ``google`` packages such as ``google-auth`` and
    ``google-cloud-storage`` are not reported as a framework),
  - the top-level public filesystem method name or post-open file operation
    (``file_read``, ``file_write``, etc.),
  - whether five allowlisted method flags (``recursive``, ``detail``,
    ``withdirs``, ``prefix``, ``cache_options``) are enabled (truthy,
    including defaults) on the outermost call, never raw argument values, and
  - the compute environment category (``gce``, ``gke``, or ``oth``), detected
    once per process without blocking storage calls (GCP hardware is recognized
    on Linux and Windows; other operating systems report ``oth``).

  The ``User-Agent`` header carries no usage-attribution tokens (only
  ``python-gcsfs/<version>`` and, on HTTP reads, the existing
  ``cache_type/<type>[:e|:d]`` token). No user data, paths, argument values,
  credentials, or cluster/instance names are ever collected. Telemetry can be
  disabled immediately at any time by setting ``DO_NOT_TRACK=1`` or
  ``GCSFS_NO_TELEMETRY=true``. See :doc:`telemetry` for details (#1097, #1098,
  #1054, #1128, #1140, #1145, #1148, #1155, #1160, #1161, #1162, #1164, #1165,
  #1176, #1193, #1220).
* **Zero-copy gRPC reads for Rapid and Rapid Cache Ultra buckets.** When opening
  a gRPC read stream (``init_mrd``), ``gcsfs`` sets
  ``GCS_PYTHON_CLIENT_ZERO_COPY_BIDI_READ=1`` if unset (set ``=0`` to keep the
  SDK's generated parser) and passes ``accepts_memoryview=True`` to
  ``AsyncMultiRangeDownloader.download_ranges`` when the installed
  ``google-cloud-storage`` supports that keyword, while the read sinks
  (``PartialView`` and ``DirectMemmoveBuffer``) copy directly from any
  contiguous bytes-like object (raising ``ValueError`` for non-contiguous
  views) (#1195).

2026.12.0
---------

* fix(zonal): honour consistency on single-stream gRPC downloads (#1221)
* fix(grpc): use TLS channel for anonymous gRPC on non-HTTP endpoints (#1230)
* feat(subsystembenchmarks): add Cloud Build GKE pipeline and lifecycle scripts (#1232)
* feat(subsystembenchmarks): add GKE JobSet Helm chart, pod launcher, and run-gke.sh (#1231)
* feat(subsystembenchmarks): enable GPU and TPU support for dataloading workloads (#1228)
* feat(subsystembenchmarks): add multi-node GPU/TPU checkpointing and lazy GCS model staging (#1229)
* Fix versioned reads for URL-like object names (#1129)
* feat(subsystembenchmarks): add accelerator, multi-node launcher, placement, and preflight foundations (#1227)
* test(core): keep generation-pinning unit tests off real GCS (#1235)
* fix(cloudbuild): isolate manual subsystem and macrobenchmark runs from BigQuery ingestion (#1234)
* feat(microbenchmarks): add opt-in parallel upload variant of pipe and put (#1233)
* docs(telemetry): update user, changelog, and developer docs for release (#1226)
* feat(macrobenchmarks): add adk-agent workload for FsspecArtifactService (#1219)
* feat(telemetry): track enabled method parameters (#1164)
* test: stop zonal unit tests from connecting to real GCS over gRPC (#1224)
* fix(macrobenchmarks): use --set-literal for requirements and guard optional DATASET_BUCKET (#1225)
* refactor(telemetry): send HTTP telemetry only in X-Goog-Storage-Gcsfs-Features (#1220)
* fix(extended_gcsfs): fall back to flat behavior only on definitive bucket-layout answers (#1203)
* build(deps): require requests>=2.33.0 (#1222)
* feat(parallel-upload): route large put_file writes (#1215)
* fix(macrobenchmarks): avoid premature worker state_dict load in datasets >= 5.1 (#1217)
* feat(parallel-upload): route large pipe_file writes (#1211)
* feat(subsystembenchmarks): DCP save driver and pytorch_{save,load,reshard} groups (#1214)
* feat(parallel-upload): add opt-in options and SDK wrapper module (#1206)
* feat(subsystembenchmarks): real-model DCP loads and reshards with bytes-fetched metrics (#1213)
* feat(telemetry): track top-level method calls (#1162)
* feat(subsystembenchmarks): layouts, CUDA devices and real-weight state for checkpointing/pytorch (#1212)
* ci: move isort hook to PyCQA/isort and drop seed-isort-config (#1210)
* fix(extended_gcsfs): send gRPC keepalive pings on the storage control channel (#1205)
* chore(deps): bump https://github.com/pycqa/flake8 (#1207)
* chore(deps): bump https://github.com/psf/black-pre-commit-mirror from 25.11.0 to 26.10.1 (#1208)
* fix(core): bound every HTTP request with a default connect and read timeout (#1202)
* fix(zonal): honor generation= keyword across gRPC read paths (#1194)
* feat(agents): add always-on security rule and security-audit skill (#1209)
* fix(zonal): request only the remaining bytes for the last chunk in get_file (#1198)
* fix(core): close a failed GCSFile open and stop its prefetcher (#1200)
* feat(zonal): support kms_key_name on Zonal gRPC writes and reject unsupported paths (#1187)
* ci: pin pre-commit hook revisions to commit SHAs with Dependabot (#1196)
* feat(zonal): opt into zero-copy BidiReadObject reads and accept memoryview chunks (#1195)
* fix(core): preserve source generations and validate destination in _merge (#1190)
* fix(zonal): leave a partial object unfinalized when a with block raises (#1199)
* fix(core): simplify simple_upload multipart body and default content_type=None in _pipe_file (#1188)
* feat(telemetry): send X-Goog-Storage-Gcsfs-Features on HTTP calls (#1161)
* feat(telemetry): send structured feature metadata on gRPC calls (#1160)
* fix(credentials): send access_token via POST body and sanitize tokeninfo exceptions (#1189)
* fix(macrobenchmarks): pin helm by SHA-256 and bump weekly via shell workflow (#1178)
* docs(subsystembenchmarks): document securing the per-PR CI trigger (#1181)
* fix(core): default rm concurrency of 4 for standard and 15 for HNS buckets (#1197)
* feat(telemetry): detect Compute Engine BIOS on Windows hosts (#1165)
* feat(telemetry): recognize Agent Development Kit (google.adk) as fw/adk (#1193)
* fix(core): cap recursive rm at 5 concurrent batch delete requests (#1169)
* fix(ci): scope E2E VM OAuth and normalize test bucket prefixes (#1191)
* docs(telemetry): add execution flow docstring to wrapper.py and update telemetry.rst (#1155)
* refactor(telemetry): require call_scoped_only in collect_tokens_map (#1176)
* fix(macrobenchmarks): validate and shell-quote seeded checkpoint path (#1182)
* chore(deps): bump the github-actions group with 8 updates (#1184)
* fix(core): randomize multipart upload boundary and reject CRLF in content_type (#1186)
* fix: quote Storage Insights URL path segments in InventoryReport (#1185)
* build(benchmarks): bump subsystem and macro benchmark dependencies (#1175)
* ci: pin GitHub Actions to commit SHAs and default workflow tokens to read-only (#1179)
* fix(ci): report Codecov checks as commit statuses (#1166)
* feat: restore USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING opt-out support (#1172)
* chore(release): stop bumping the fsspec lower bound on every release (#1174)
* feat: store default cache_type on GCSFileSystem and apply on open (#1173)
* feat(subsystembenchmarks): add projected wide-table reads and gcsfs cache options to ray_data (#1168)
* feat(telemetry): add EnvironmentDetector for the env dimension (#1128)
* fix: accept any bytes-like object in ZonalFile.write and pipe_file (#1171)
* feat(macrobenchmarks): add Rapid Cache Ultra bucket types (#1159)
* test(rcu): add live RCU integration tests and Cloud Build E2E suites (#1153)
* fix(zonal): make flush a no-op for read-mode ZonalFile (#1167)
* feat(rcu): write to RCU buckets over HTTP by default, with an rcu_rapid_write opt-in (#1163)
* feat(subsystembenchmarks): add Rapid Cache Ultra bucket types (#1158)
* feat(benchmarks): add RCU bucket types to microbenchmarks and Cloud Build (#1152)
* fix(ci): stop swallowing bucket deletion failures in cleanup.sh (#1151)
* fix(zonal): keep details size in MRDPool when MRD has no persisted_size (#1156)
* feat(telemetry): extend framework telemetry to ExtendedGcsFileSystem and ZonalFile, add e2e tests (#1140)
* feat(hns): fast LRO poller for folder renames (#1096)
* fix(hns): delete coexisting object when directory shares its name in rm (#1143)
* fix(zonal): clean up failed ZonalFile opens; support size= and pickling of read handles (#1139)
* fix(ci): run each test job on its matrix Python version and drop Python 3.10 (#1147)
* fix(subsystembenchmarks): list Anywhere Caches with gcloud, not python3 (#1149)
* feat(rcu): add layout cache invalidation and handle mid-run RCU disablement (#1138)
* feat(rcu): route Rapid Cache Ultra writes to the gRPC appendable writer (#1135)
* fix(cloudbuild): run Python steps on a Python image, not the gcloud image (#1144)
* fix(telemetry): don't bind mocks in bind_gcs_sync_methods; make fork regression test hang-proof (#1148)
* feat(rcu): detect Rapid Cache Ultra buckets and route reads to MRD (#1134)
* feat(zonal): pass Preconditions to AsyncAppendableObjectWriter (#1131)
* fix(telemetry): bind sync wrappers per instance to fix fork hang with cached filesystems (#1145)
* ci(subsystembenchmarks): add per-PR lightweight CI suite (_MODE=ci) (#1141)
* feat(telemetry): integrate upstream framework telemetry into User-Agent header (3/3) (#1054)
* refactor(extended_gcsfs): replace BucketType with BucketLayout and routing helpers (#1133)
* fix(macrobenchmarks): retry GKE control plane in other zones on stockout (#1132)
* fix(benchmarks): finalize Zonal gcloud fixture uploads and filter incomplete timed-out benchmarks (#1126)
* test(micro): pin microbenchmark requirements to match subsystem benchmarks (#1130)
* macrobenchmarks: add TorchTitan Llama 3.1 70B GPU macrobenchmark workload (#1103)
* fix(zonal): use MRD `persisted_size` in `_get_file_concurrent` (#1125)
* test(micro): Skip invalid `files < folders` combinations in listing/delete microbenchmarks (#1124)
* fix(hns): update cached ancestor dircache listings on recursive folder creation (#1120)
* fix(hns): strip trailing slash in folder operations for dircache updates (#1119)
* feat(telemetry): add sync/async method wrappers and context propagation helpers (2/3) (#1098)
* Perf: Skip redundant placeholder deletion in _rmdir during unbounded recursive rm (#1117)
* test: set a real event loop on mocked GCSFileSystem in prefetcher tests (#1105)
* Align ExtendedGcsFileSystem._rm default batchsize to 100 (#1116)
* Accept if_generation_match on writes (compare-and-swap) (#1102)
* fix(cloudbuild): retry OS Login ssh-key import on concurrent-mutation conflict (#1108)
* feat: sign URLs through the IAM signBlob API when credentials have no private key (#1100)
* Raise ChecksumError for SizeChecker mismatches (#1107)
* fix: bind AdaptiveReadaheadCache prefetcher to gcsfs.loop after reset_lock (#1104)
* feat(subsystembenchmarks): expert-parallel case on OLMoE for checkpointing/pytorch (#1091)
* feat(telemetry): add core telemetry context, framework detector, and usage tracker (1/3) (#1097)
* feat(subsystembenchmarks): add PyTorch DCP checkpoint load benchmark (#1088)
* perf(zonal): split cat_ranges across pooled MRD streams (#1078)
* bench(cat_ranges): add many-range and large-range microbenchmark scenarios (#1093)
* refactor(subsystembenchmarks): share checkpoint dist helpers and let drivers own the size filter (#1087)
* docs(perf): rewrite subsystem and macro benchmark READMEs (#1090)
* feat(subsystembenchmarks): add per-case rapid_cache_cold and rapid_cache_warm bucket types (#1085)
* perf(zonal): open MRDPool streams in parallel outside the pool lock (#1077)

2026.10.0
---------

**New Features**

**Mutual TLS (mTLS) for HTTP requests when a client certificate is configured.** When ``google-auth`` is configured to use a client certificate (``GOOGLE_API_USE_CLIENT_CERTIFICATE=true``, or a certificate config with a ``workload`` section) and a default client certificate source exists, GCSFS now presents that certificate on its HTTP session and, for the default ``googleapis.com`` universe, defaults to ``https://storage.mtls.googleapis.com``, as ``google-cloud-storage`` does. This is needed for access tokens bound to a client certificate (e.g. Agent Identity), which GCS accepts only over mTLS.

* ``endpoint_url`` and ``STORAGE_EMULATOR_HOST`` still take precedence over the mTLS endpoint. If ``session_kwargs`` provides a ``connector``, it is used as-is and the certificate is not presented.
* Set ``GOOGLE_API_USE_MTLS_ENDPOINT=never`` to keep the regular endpoint (the certificate is still presented).
* No behavior change when no client certificate is configured.
* **Known limitations:** gRPC connections (used for Rapid bucket reads/writes, bucket-type detection, and hierarchical namespace folder operations) do not present the client certificate and stay on the regular endpoint. The certificate is loaded when the HTTP session is created and is not reloaded if it rotates.

(#1080)

**Migrate adaptive prefetcher to native fsspec** ``AdaptiveReadaheadCache``: The internal ``gcsfs.prefetcher`` module has been removed from GCSFS and upstreamed into ``fsspec>=2026.9.0``, and GCSFS now uses ``cache_type="adaptive"`` as its default streaming read caching policy. The prefetcher is still enabled by default when ``cache_type`` is not set, and ``max_prefetch_size`` and ``concurrency`` passed to ``open()`` still apply. To use a different cache or disable prefetching, pass ``cache_type`` explicitly (e.g. ``cache_type="none"``). For configuration options, architecture, and benchmarks, see https://github.com/fsspec/gcsfs/blob/main/docs/source/prefetcher.rst

* Removed experimental configuration flags ``USE_EXPERIMENTAL_ADAPTIVE_PREFETCHING`` and ``use_experimental_adaptive_prefetching``. **(Warning)** They are now silently ignored: if you used them to turn prefetching off, set ``cache_type`` explicitly instead.
* Bumped minimum ``fsspec`` dependency to ``>=2026.9.0``.

(#993)

**Bug Fixes & Improvements**

* **401 Invalid Credentials responses are now retried in single-request** ``get_file()`` **downloads.** The error body was previously not read before validation, so the retry check never saw the "Invalid Credentials" message. Additionally, 401 responses whose message contains lowercase "invalid" (e.g. ``invalid_token``) now raise ``HttpError`` instead of ``ValueError``, so requests that GCSFS retries are retried on them when the message contains "Invalid Credentials". (#1084)
* **Fixed errors and deadlocks when files are closed from the event loop thread or by the garbage collector.** Previously this could raise ``NotImplementedError`` or deadlock the fsspec I/O event loop. Files closed in those situations are now torn down on a dedicated background worker thread; errors during these deferred closes are logged rather than raised. ``ZonalFile`` read-pool and write-stream teardown now run independently, each bounded by a timeout (default 60 s), so a read-side failure no longer skips write finalization. Files should still be closed explicitly (e.g. ``with fs.open(...)``): a file still open at interpreter shutdown is marked closed without being flushed. (#1009, #1025, #1031, #1040)
* **Fixed paths for objects whose names start with** ``/``. Listing and ``info()`` results previously dropped the bucket name for such objects (returning ``/name``); they now return ``bucket//name``. (#1044)
* ``rm()`` **now raises the original error when a whole delete batch fails**, instead of an unrelated ``TypeError``. Aggregation of batch results is also linear instead of quadratic. (#1060)
* **Lower CPU overhead in recursive** ``find()`` (also used by ``glob()``, ``du()``, and recursive ``rm()``/``get()``/``copy()`` path expansion): directory entries are now built once per unique directory. In an in-memory benchmark that excludes network time, this step was up to 14x faster on deep hierarchies. (#1046)
* **Opening an existing object for reading no longer calls** ``mimetypes.guess_type()`` when GCS metadata already provides ``contentType``. (#1059)
* **Rapid (zonal) bucket gRPC reads now report the cache type** in request metadata (``x-goog-api-client``), as HTTP reads already do in the ``User-Agent``. (#1019)
* **Bumped minimum** ``google-cloud-storage`` **dependency to** ``>=3.14.1``. (#1039, #1050)

**Contributor Tooling: Agent Skills**

The repository now includes AI coding-agent skills under ``_agents/skills/`` (https://github.com/fsspec/gcsfs/tree/main/_agents/skills) for performance work on GCSFS:

* ``create-microbenchmark``: instructions for scaffolding a new microbenchmark for a given method under ``gcsfs/tests/perf/microbenchmarks``. The agent first checks that no benchmark for that method exists yet, and asks for confirmation if a method it calls is already benchmarked. (#1012)
* ``autoresearch-profiling``: instructions for profile-guided performance optimization. The agent picks a profiler (py-spy, cProfile, or memory_profiler) to find bottlenecks, then runs modify → verify → keep/discard iterations against microbenchmark or subsystem-benchmark metrics. The iteration loop requires the separate ``autoresearch`` skill, which is not included in this repository. (#1071)

2026.8.1
--------

* Default ``cat_file`` concurrency to 1 (#1051, fixes #1048).
  Restores single-request sequential reads without range headers or extra round-trips
  for small objects (e.g. Zarr, Xarray, Parquet metadata). Callers can still explicitly
  pass ``concurrency=...`` to ``cat_file`` for concurrent fetches of large files.

2026.8.0
--------

**Adaptive Concurrent Prefetching is now the default read path**

**Enhanced read path via adaptive concurrent prefetching is now the default  in GCSFS.**
Starting with this version, GCSFS predicts the next byte range an application will read, fetches it in the background across several concurrent HTTP requests, and keeps the bytes in memory before next read() is called. Network round-trips overlap with application compute instead of blocking calls where compute has to wait for data to be fetched. We are also enabling read concurrency, so a single reader is no longer limited by the bandwidth of a single HTTP connection.

GCSFS prefetcher adapts to workload read IO patterns. It tracks the rolling average of recent read sizes and scales the prefetch window linearly with the detected sequential streak, rather than using a fixed block size or exponential doubling. This is inline to what modern Linux kernels will do to balance prefetch and memory footprint. When the pattern turns random read i.e. we are not able to leverage the prefetched buffer to answer the next read() call, it drains the buffer to zero, so that random-access workloads pay no bandwidth or memory penalty.

**Why this matters for AI/ML workloads**

* **Model loading and checkpoint restore are typically large sequential reads - and prefetcher shines there.** In our benchmarking, a single-stream sequential throughput improved from 23.69 MB/s to 658.71 MB/s for 1 MB I/O, and from 156 MB/s to 736 MB/s for 16 MB I/O.
* **Training data pipelines stay fed.** Parquet and sharded dataset reads issue small-to-medium sequential ranges that previously suffered from low throughput, but now achieve significantly more; at 16 MB I/O throughput rises from 150 MB/s to 730 MB/s. Reducing the wait time for data loading improves accelerator goodput(amount of time accelerator is utilised for training than waiting).
* **Multi-worker dataloader scaling.** The prefetcher manufactures its own parallelism per worker instead of relying on process count alone.
* **Accelerate the throughput even further with Rapid Buckets.** With Rapid Buckets single node throughput reaches 21 GiB/s with  16-process sequentially reading at 16 MiB I/O compared to standard buckets with 48processes.

**Adaptive prefetcher (cache_type="adaptive") is enabled by default** when ``cache_type`` is not explicitly set, using ``DEFAULT_GCSFS_CONCURRENCY=4`` for both Standard and Rapid buckets. Users can also explicitly specify ``cache_type="adaptive"`` or choose an alternative caching strategy (e.g., ``cache_type="readahead"``, ``cache_type="readahead_chunked"``, or ``cache_type="none"``).

**(Warning) Impact on memory:** Prefetching trades memory for throughput. Peak memory rises from ~170 MB to 600 MB on single-stream reads for 16 MB IO size and varies with requested IO sizes, and would be materially more under high process counts. Please ensure that   application memory  limits accordingly to use prefetcher without any Out of Memory(OOM) issues. To put a hard limit, you can configure ``cache_options={"max_prefetch_size": <bytes>}``.

For  details on architecture, tuning, full benchmark tables, along with known limitations please refer to : https://github.com/fsspec/gcsfs/blob/main/docs/source/prefetcher.rst

(#795, #805, #818, #877)

**Bug Fixes & Improvements**

* Zero-cost local backward seeks in PrefetchConsumer - Parquet footer and ZIP directory reads are served from the existing buffer instead of re-issuing a network request. (#930)
* Concurrent downloads cap task count against a minimum chunk size, removing per-task overhead on small ranges. (#926)
* Generation consistency across parallel fetches, guaranteeing every chunk comes from the same object version. (#921)
* Fixed silent truncation on short reads in zonal bucket downloads. (#920)
* Zero-copy read and write paths via memoryview, cutting CPU and transient memory in the hot path. (#840, #907, #928)
* Graceful fallback where ctypes.pythonapi is unavailable. (#938)


2026.7.0
--------

* fix(macrobenchmarks): fix cloud build machine type networkPerformanceConfig error (#951)
* fix(macrobenchmarks): use random optimizer moments, not zeros, in CPU sim (#949)
* test(macrobench): use default DDP timeout in llama CPU simulation (#947)
* Update release process documentation (#945)
* Add permissions and path filters to release-on-merge workflow (#944)
* fix(cleanup): retry GKE cluster deletion on failure (#943)
* fix(macrobenchmarks): remove HNS validation and external model bucket check (#942)
* fix: seed timer at training start to avoid AttributeError (#941)
* Automate monthly release process (#916)
* refactor(macrobench): share helm args and update cloudbuild config (#940)
* test(perf): add microbenchmarks for put operations (#939)
* Update benchmarking tables schema and values under ReadAhead Cache (#934)
* support environment where ctypes.pythonapi is not available (#938)
* Enhance CPU simulator logging and throughput metrics (#937)
* ci: isolate macrobenchmark GKE cluster in a dedicated VPC network (#933)
* macrobenchmarks: parameterize macrobenchmarks (#936)
* macrobenchmarks: add checkpoint seeding and reduce emulator ranks to 4 (#935)
* Implement zero-cost local backward seeks in PrefetchConsumer (#930)
* Add cache_type in user-agent fo http client  (#908)
* Fix root cache invalidation (#931)
* Use memoryview to enable zero-copy in _pipe_file (#928)
* Fix ValueError message for invalid access in GCSFileSystem (#932)
* feat(macrobench): add BigQuery ingestion pipeline with dynamic schema evolution (#915)
* Fix silent truncation on short reads in zonal bucket downloads (#920)
* Fix generation threading in gcsfs url and concurrent fetches (#921)
* macrobenchmarks: Parameterize training strategy and simulated step compute; generalize requirements (#927)
* Implement makedirs for HNS buckets (#906)
* docs: update benchmarking sections with single-threaded data (#925)
* Optimize concurrent downloads by capping task count based on minimum chunk size (#926)
* ci: add macrobenchmark infrastructure unit tests (#924)
* prefetcher docs: update no cache benchmark tables for Standard buckets (#922)
* perf(benchmarks): increase pipe benchmark size and exclude setup overhead from write benchmark (#917)
* feat(macrobench): add metrics calculation and summary assembly engine (#913)
* feat(macrobench): add metrics extraction and storage engine (#912)
* feat(macrobench): add GKE orchestration scripts and Cloud Build pipeline (#914)
* feat(macrobench): add Llama 3.1 8B CPU simulator workload (hf-pytorch-lightning-cpu) (#911)
* Update prefetcher.rst with Rapid Buckets performance numbers (#909)
* fix: force schema recreation for staging external table in ingestion pipeline (#910)
* Implement zero-copy in write path of standard bucket (#907)
* updated latest fsspec version in pyproject.toml (#903)
* chore: update build configurations and database schema (#904)
* Remove GCE_METADATA_MTLS_MODE export from e2e pipeline (#905)
* chore(benchmarks): make create-vm wait for cleanup-leaked-resources (#902)
* Remove 48 process rapid read benchmark (#901)
* Fix order-independent assertion in test_read_block_zb (#897)

2026.6.0
--------

* check finalized state to optimize MRD pool initialization (#896)
* fix streaming upload alignment for non-final chunks (#894)
* optimize _rm batchsize and speed up tests (#893)
* optimize E2E tests: parallelize resource creation and enable parallel test execution (#892)
* fix CPU and Memory monitoring aggregation logic (#891)
* update Codecov config (#890)
* remove mrd_supports_multi_request and assume it's always true (#884)
* fix multi-process benchmark child process crash handling (#883)
* fix ZonalFile generation parameter overwriting (#882)
* fix ResourceMonitor thread shutdown latency affecting benchmark durations (#881)
* fix generation parameter not forwarded to GCSFile in open() (#880)
* route GCSMap through dynamically resolved GCSFileSystem (#879)
* fix multiple _info() calls in _process_limits_to_offset_and_length (#878)
* introduce async API in Prefetcher and integrate it with disk reads (#877)
* clean up zonal/HNS test markers and GHA exports (#876)
* cache metadata details from MRDPoolCache info lookup to avoid redundant network calls (#874)
* add a comprehensive performance micro-benchmark suite targeting fs.glob() (#873)
* refactor directory cache updates and optimize caching logic (#870)
* create flat bucket dynamically (#869)
* enable exp reads (#868)
* clean up duplicate tests (#867)
* block release pipeline on Google Cloud Build E2E integration tests (#866)
* use conda-forge for docs to avoid Anaconda SSL error (#865)
* add log for download range for Rapid Bucket (#863)
* update read performance microbenchmark config to use 1 file (#861)
* add open microbenchmark (#860)
* fix multiprocessing emulator _get_bucket_type calls (#859)
* merge HNS and flat bucket deletion routing in rm (#858)
* fix teardown order in close_resources() (#857)
* refcount in-flight MRDs in MRDPool (#856)
* fix off-by-one error in upload_chunk shortfall recursion (#855)
* fix concurrent MRD reuse by tracking in-flight MRDs on close (#854)
* fix swapped arguments in _process_object inside inventory_report.py (#853)
* optimize benchmarks pipeline, fix quota leaks and handle manual builds (#851)
* update default value of mrd_pool_size in micro benchmark to None and add pool parameters to benchmark schema (#850)
* fix BigQuery ingestion errors and improve Cloud Build robustness (#849)
* use pytest markers to gate Rapid/HNS tests (#848)
* fix Storage Control endpoint resolution for TPC (#847)
* add mrd pool cache (#846)
* run tests concurrently in CI (#845)
* document intentional non-caching and fallback behavior for UNKNOWN bucket layouts (#844)
* improve test speed and emulator compatibility (#843)
* add Pipe function in microbenchmark (#842)
* add support for testing against fsspec HEAD (#841)
* implement zero-copy optimization for single-read operations (#840)
* pass trailing / to createFolder as per documentation (#839)
* add multi-threaded fixed-duration read microbenchmarks (#838)
* remove fsspec exclusion following prefix fix (#837)
* add mixed pattern in gcsfs microbenchmarks (#822)
* refactor prefetcher code (#818)

2026.5.0
--------

* add pypi environment to release workflow (#836)
* fix HttpError message formatting and handle None content in validate_response (#835)
* adjust fsspec dependency version constraint (#834)
* add support for partial prefixes in find method for HNS buckets (#831)
* fix issue with special characters in rm method (#831)
* update zonal doc (#828)
* add workflow to automate PyPI package publishing on release (#824)
* enable branch-wise tracking in benchmarks (#819)
* update the benchmark config, and fix the block size propagation (#808)
* integrate prefetcher engine with zonal buckets (#805)

2026.4.0
--------

* add fallback when missing __version__ (#826)
* use project ID in gRPC, if set (#825)
* fix location lookup in put_file (#821)
* error message formatting in rm_files (#820)
* requestor pays in ExtendedGcs (#817)
* logging error->warning in storage layout API (#816)
* fix prefetcher docs (#815)
* cleanup on failure in cloud build benchmarks (#812)
* benchmark updates (#812, 811, 810, 802)
* migrate setuptools to hatch (#809)
* retreive coroutine exceptions (#807)
* honour NO_GCE_CHECK (#803)
* update README (#801)
* use moveTo in standard buckets (#800)
* typos (#798, 796, 794)
* prefetcher for standard buckets (#795)

2026.3.0
--------

**Support for Rapid and hierarchical buckets is moved from opt-in to default.**
**The default implementation is now ExtendedGcsFileSystem**. This still
defers to GCSFileSystem for operations on "normal" buckets (i.e., not
zonal, rapid, hierarchical). Set GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT to
disable.

* docs for zonal/rapid storage support (#792, 788, 781)
* test/ci/cov fixes (#785, 772, 766, 765, 764)
* fix zonalfile writes to track byte count (#777)
* benchmarks (#775, 770, 767, 762)
* fix folder rename race (HNS) (#771)
* create zonal buckets (#769)
* graceful close (#763)
* list: pass only valid kwargs (#759)
* make mv_file atomic (#758)

2026.2.0
--------

* New readahead-chunks cacher (#754, 750)
* test coverage (#752)
* info() integration tests for hierarchical (#749)
* more benchmark work (#748, 745)
* zonal file downloads (#744)
* rm for hierarchical (#742)

2026.1.0
--------

New opt-in support for hierarchical buckets.

* Support alternative GCP Universes (#732)
* overrides for HNS buckets (#731, 730, 727
* CI for HNS and zonal buckets (#729, 721, 719)
* Zonal bucket write mode (#726)
* CI auth fixes (#720, 725
* Microbenchmarks framework (#722)
* capture generation value after upload (#718)


2025.12.0
---------

* Fix CI when run against rela SGC buckets (#71)
* Run extended rests when env var is set (#712)
* Support py3.14 and drop 3.9 (#709)
* Introduce ExtendedGcsFileSystem for Zonal Bucket gRPC Read Path (#707)

2025.10.0
---------

* fix info() performance regression (#705)
* add CoC (#703)
* mkdir should not create bucket by default (#701)
* add anonymous tracker to docs (#700)

2025.9.0
--------

* fix slow ls iterations (#697)
* Ensure right error type for get() on nonexistent (#695)

2025.7.0
--------

* acknowledge Anaconda support (#691)
* less refreshing for CI (#690)

2025.5.1
--------

* Fix token timezone comparison (#683, 688)

2025.5.0
--------

* Avoid deprecated utcnow (#680)
* Add support for specifying Cloud KMS keys when creating files (#679)
* Yet another fix for isdir (#676)
* Create warning for appending mode 'a' operations (#675)
* add userProject to batch deletion query (#673)

2025.3.2
--------

no changes

2025.3.1
--------

* Fix find with path not ending with "/" (#668)
* remove "beta" note from doc (#666)
* don't check expiry of creds that don't expire (#665)

2025.3.0
--------

* Improvements for credentials refresh under high load (#658)

2025.2.0
--------

* guess upload file MIME types (#655)
* better shutdown cleanup (#657)

2024.12.0
---------

* Exclusive write (#651)
* Avoid IndexError on integer seconds (#649)
* note on non-posixness (#648)
* handle chache_timeout=0 (#646)

2024.10.0
---------

* Remove race condition in credentials (#643)
* fix md5 hash order logic (#640)

2024.9.0
--------

* In case error in a pure string (#631)

2024.6.1
--------

no changes

2024.6.0
--------

* Add seek(0) to request data to prevent issues on retries (#624)

2024.5.0
--------

* swap order of "gcs", "gs" protocols (#620)
* fix get_file for relative lpath (#618)

2024.3.1
--------

* fix expiration= for sign() (#613)
* do populate dircache in ls() (#612)
* allow passing extra options to mkdir (#610)
* credentials docs (#609)
* retry in bulk rm (#608)
* clean up loop on close (#606)

2024.2.0
--------

* doc for passing tokens (#603)

2023.12.2
---------

no changes

2023.12.1
---------

no changes

2023.12.0
---------

* use same version when paginating list (#591)
* fix double asterisk glob test (#589)

2023.10.0
---------

* Fix for transactions of small files (#586)

2023.9.2
--------

* CI updates (#582)

2023.9.1
--------

* small fixes following #573 (#578)

2023.9.0
--------

* bulk operations edge cases (#576, 572)
* inventory report based file listing (#573)
* pickle HttpError (#571)
* avoid warnings (#569)
* maxdepth in find() (#566)
* invalidate dircache (#564)
* standard metadata field names (#563)
* performance of building cache in find() (#561)


2023.6.0
--------

* allow raw/session token for auth (#554)
* fix listings_expiry_time kwargs (#551)
* allow setting fixed metadata on put/pipe (#550)

2023.5.0
--------

* Allow emulator host without protocol (#548)
* Prevent upload retry from closing the file being sent (#540)

2023.4.0
--------

No changes

2023.3.0
--------

* Don't let find() mess up dircache (#531)
* Drop py3.7 (#529)
* Update docs (#528)
* Make times UTC (#527)
* Use BytesIO for large bodies (#525)
* Fix: Don't append generation when it is absent (#523)
* get/put/cp consistency tests (#521)

2023.1.0
--------

* Support create time (#516, 518)
* defer async session creation (#513, 514)
* support listing of file versions (#509)
* fix ``sign`` following versioned split protocol (#513)

2022.11.0
---------

* implement object versioning (#504)

2022.10.0
---------

* bump fsspec to 2022.10.0 (#503)

2022.8.1
--------

* don't install prerelease aiohttp (#490)

2022.7.1
--------

* Try cloud auth by default (#479)

2022.5.0
--------

* invalidate listings cache for simple put/pipe (#474)
* conform _mkdir and _cat_file to upstream (#471)

2022.3.0
--------

(note that this release happened in 2022.4, but we label as 2022.3 to match
fsspec)

* bucket exists workaround (#464)
* dirmarkers (#459)
* check connection (#457)
* browser connection now uses local server (#456)
* bucket location (#455)
* ensure auth is closed (#452)

2022.02.0
---------

* fix list_buckets without cache (#449)
* drop py36 (#445)

2022.01.0
---------

* update refname for versions (#442)

2021.11.1
---------

* don't touch cache when doing find with a prefix (#437)

2021.11.0
---------

* move to fsspec org
* add support for google fixed_key_metadata (#429)
* deprecate `content_encoding` parameter of setxattrs method (#429)
* use emulator for resting instead of vcrpy (#424)

2021.10.1
---------

* url signing (#411)
* default callback (#422)

2021.10.0
---------

* min version for decorator
* default callback in get (#422)

2021.09.0
---------

* correctly recognise 404 (#419)
* fix for .details due to upstream (#417)
* callbacks in get/put (#416)
* "%" in paths (#415)

2021.08.1
---------

* don't retry 404s (#406)

2021.07.0
---------

* fix find/glob with a prefix (#399)

2021.06.1
---------

* kwargs to aiohttpClient session
* graceful timeout when disconnecting at finalise (#397)

2021.06.0
---------

* negative ranges in cat_file (#394)

2021.05.0
---------

* no credentials bug fix (#390)
* use googleapis.com (#388)
* more retries (#387, 385, 380)
* Code cleanup (#381)
* license to match stated one (#378)
* deps updated (#376)

Version 2021.04.0
-----------------

* switch to calver and fsspec pin

Version 0.8.0
-------------

* keep up with fsspec 0.9.0 async
* one-shot find
* consistency checkers
* retries for intermittent issues
* timeouts
* partial cat
* http error status
* CI to GHA

Version 0.7.0
-------------

* async operations via aiohttp


Version 0.6.0
-------------

* **API-breaking**: Changed requester-pays handling for ``GCSFileSystem``.

  The ``user_project`` keyword has been removed, and has been replaced with
  the ``requester_pays`` keyword. If you're working with a ``requester_pays`` bucket
  you will need to explicitly pass ``requester_pays-True``. This will include your
  ``project`` ID in requests made to GCS.

Version 0.5.3
-------------

* ``GCSFileSystem`` now validates that the ``project`` provided, if any, matches the
  Google default project when using ``token-'google_default'`` to authenticate (:pr:`219`).
* Fixed bug in ``GCSFileSystem.cat`` on objects in requester-pays buckets (:pr:`217`).

Version 0.5.2
-------------

* Fixed bug in ``user_project`` fallback for default Google authentication (:pr:`213`)

Version 0.5.1
-------------

* ``user_project`` now falls back to the ``project`` if provided (:pr:`208`)

Version 0.5.0
-------------

* Added the ability to make requester-pays requests with the ``user_project`` parameter (:pr:`206`)

Version 0.4.0
-------------

* Improved performance when serializing filesystem objects (:pr:`182`)
* Fixed authorization errors when using ``gcsfs`` within multithreaded code (:pr:`183`, :pr:`192`)
* Added contributing instructions (:pr:`185`)
* Improved performance for :meth:`gcsfs.GCSFileSystem.info` (:pr:`187`)
* Fixed bug in :meth:`gcsfs.GCSFileSystem.info` raising an error (:pr:`190`)

.. raw:: html

    <script data-goatcounter="https://gcsfs.goatcounter.com/count"
        async src="//gc.zgo.at/count.js"></script>
