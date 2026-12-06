# GCSFS Macrobenchmarks Automation

## Introduction

This directory contains the Cloud Build automation that runs the GCSFS
macrobenchmark end to end: it provisions an **ephemeral** GKE cluster, runs the
selected CPU workload as a Kubernetes JobSet, scrapes the resulting metrics from
Cloud Logging and Cloud Monitoring into a single summary CSV, uploads it to a
results bucket, and (via a second pipeline) ingests it into BigQuery for
historical analysis. `_WORKLOAD` selects either the existing
`hf-datasets-pytorch-lightning` simulation or the `ray-data-ray-train-pytorch` Ray
Data/Ray Train workload.

The retained Cloud Build flow is CPU-default: it creates the existing CPU node
pool and the Ray chart leaves `workload.gpu=false`. GPU provisioning is outside
this pipeline. To run the Ray workload on GPUs, deploy its chart directly to an
already provisioned GPU-capable node pool with `--set workload.gpu=true`; this
does not introduce a `_USE_GPU`, `_GPU_TYPE`, or `_GPU_COUNT_PER_NODE`
substitution.

The workload being run -- what it simulates and what each metric means -- is
documented separately in
[`gcsfs/tests/perf/macrobenchmarks/README.md`](../../gcsfs/tests/perf/macrobenchmarks/README.md).
**This README is the operational guide: how to stand the benchmark up in your own
GCP project and get the metrics.**

There are two pipelines:

* **Run pipeline** (`macrobenchmarks-cloudbuild.yaml`) -- provisions infra, runs
  the workload, scrapes metrics, tears infra down.
* **Ingestion pipeline** (`macrobenchmarks-ingestion-cloudbuild.yaml`) -- loads
  the summary CSVs from the results bucket into BigQuery.

## Cost and runtime

> **A run bills real compute and storage in your own project.** With the
> defaults it provisions **2 × `c4-standard-192`** (192 vCPU each) plus a GKE
> control plane and a small system node pool, copies your entire dataset into a
> fresh per-run bucket, and can run for **up to 6 hours** (the pipeline timeout).
>
> The infrastructure is ephemeral and torn down at the end of every run (and a
> best-effort `cleanup-leaked-resources` step reaps orphans from prior failed
> builds), but a hard crash can still leave billable resources behind -- check
> your project after failures.
>
> **The footprint is tunable.** `c4-standard-192` is only the default. You can
> reduce cost with a smaller `_MACHINE_TYPE`, fewer `_NODES`, fewer
> `_RANKS_PER_NODE`, fewer `_DATALOADER_WORKERS`, or a smaller model -- all of
> which lower the CPU/memory the run needs. (Note the 4-ranks/node cap exists so
> a checkpoint-restoring run fits host RAM; see the substitutions notes below.)

## Prerequisites

Before creating the triggers, set up the following in your GCP project.

1. **APIs**: Cloud Build, GKE (`container`), Compute Engine, Cloud Storage, Cloud
   Logging, Cloud Monitoring, and BigQuery.

2. **A private Cloud Build worker pool** named **exactly**
   `cloud-build-worker-pool`, in the same `LOCATION` you run the builds from.
   Both pipeline YAMLs hardcode
   `options.pool.name = projects/${PROJECT_ID}/locations/${LOCATION}/workerPools/cloud-build-worker-pool`.

3. **A GKE node service account** (passed as `_GKE_SERVICE_ACCOUNT`). The nodes
   run with `cloud-platform` scope, but scope is not IAM -- grant it at minimum:
   * `roles/storage.objectAdmin` -- read the dataset, write/read/delete checkpoints.
   * `roles/logging.logWriter` -- pods emit the metric logs the scraper reads.
   * `roles/monitoring.metricWriter` -- system metrics.

4. **The Cloud Build service account** that executes the pipelines. Grant it at
   minimum:
   * `roles/container.admin` -- create the cluster and node pools.
   * `roles/compute.networkAdmin` -- create the dedicated VPC and subnet.
   * `roles/storage.admin` -- create/describe/delete the run buckets and upload results.
   * `roles/logging.viewer` and `roles/monitoring.viewer` -- scrape metrics.
   * `roles/iam.serviceAccountUser` on the GKE node service account -- so the
     build can attach it to the cluster.
   * `roles/bigquery.admin` (ingestion pipeline) -- create the dataset/tables and
     run the load query. `roles/bigquery.dataEditor` + `roles/bigquery.jobUser`
     is a tighter alternative.

   > These are starting points -- tighten to least privilege for your
   > environment.

5. **A pre-existing dataset bucket** (`_DATASET_PATH`) holding `*.parquet` shards
   with a `text` column. It must already match the run's **region** and
   **bucket type** -- `init-variables` hard-fails a mismatch before provisioning
   anything. (Regional/HNS buckets in `region`; zonal/RAPID buckets placed in
   `_ZONE`.)

6. **Gated Llama 3.1 8B access**: either set `_HF_TOKEN` and let `_MODEL_ID`
   point at the HuggingFace repo, or pre-stage the weights + tokenizer to a
   `gs://` path and set `_MODEL_ID` to it (the default).

7. **The build overrides under test**: supplied via `_REQUIREMENTS` as
   whitespace-separated pip specs/URLs and installed last on every pod. The
   Lightning and Ray workloads both need only the gcsfs build under test --
   the Ray workload runs on the released Ray pinned in its chart. Include a
   SHA-256 URL fragment and record the artifact checksum with the run:

   ```text
   _REQUIREMENTS="https://.../gcsfs.whl#sha256=<sha256>"
   ```

   The Ray launcher checks the required callback/iterator capabilities after
   installing these overrides and fails before starting the cluster workload if
   the wrong wheel was supplied.

## Run pipeline flow

`macrobenchmarks-cloudbuild.yaml` runs these steps (each step's logic lives in
`scripts/<step>.sh`):

| Step | What it does |
| :--- | :----------- |
| `init-variables` | Validates all substitutions and the operator-supplied buckets, derives the region and run identifiers. **Fails fast before anything is provisioned or billed.** |
| `cleanup-leaked-resources` | Best-effort reap of orphaned infra from prior failed builds with the same `_INFRA_PREFIX`. |
| `create-buckets` | Creates the per-run checkpoint bucket and per-run dataset bucket (copying `_DATASET_PATH` in), and ensures the shared results bucket exists. |
| `create-cluster` | Creates the dedicated VPC/subnet, the GKE cluster + a `_MACHINE_TYPE` node pool in `_ZONE` (with TIER_1 networking when enabled), and installs the JobSet controller. If the control plane can't be created in `_ZONE`, it retries in the region's other zones. |
| `rcu-stage` | RCU bucket types only: stages the dataset in the state the type measures and checks its storage class (see [Rapid Cache Ultra bucket types](#rapid-cache-ultra-bucket-types)). |
| `seed-checkpoint` | When `_SEED_CHECKPOINT=true` and no external checkpoint is given, generates a per-run checkpoint so the measured run exercises the **restore** path. |
| `rcu-prepare-reads` | RCU bucket types only: checks the seed checkpoint's storage class, then warms the cache (warm) or replaces the objects the seed run read (cold). |
| `run-workload` | `helm install`s the chart and polls the JobSet to completion, recording start/end timestamps for the scrape. |
| `scrape-metrics` | Parses Cloud Logging into raw CSVs, aggregates them into one summary row (retrying for ingestion lag), and folds in system metrics. Runs on `python:3.12-slim` (the gcloud image ships no system `python3`). |
| `upload-summary` | Uploads the summary CSV from `scrape-metrics` to the results bucket. |
| `cleanup-helm` / `cleanup-cluster` / `delete-buckets` | Tear down the workload, cluster/network, and per-run buckets (skipped when `_SKIP_CLEANUP=true`). |
| `check-failure` | Fails the build if any earlier step recorded a failure (steps run with `allowFailure` so cleanup always happens). |

## Substitutions reference

### Required (no default)

| Substitution | Description |
| :----------- | :---------- |
| `_INFRA_PREFIX` | Prefix for all created resources (cluster, network, buckets, BigQuery dataset). Also selects the shared results bucket `gs://<_INFRA_PREFIX>-macrobench-results`. |
| `_ZONE` | GCP zone for the workload node pool and zonal buckets (e.g. `us-central1-a`), and the preferred zone for the cluster's control plane (which may fall back to another zone in the region). The region is derived from it. |
| `_GKE_SERVICE_ACCOUNT` | Email of the node service account (see prerequisites). |
| `_DATASET_PATH` | `gs://` directory of `*.parquet` shards (with a `text` column) to train on. Must match the run's region and bucket type. Not used by `adk-agent`. |
| `_REQUIREMENTS` | Whitespace-separated immutable pip specs/URLs installed last. Every workload requires the gcsfs build under test; the Ray workload needs nothing else. |
| `_HF_TOKEN` | HuggingFace token. Required only when `_MODEL_ID` is a gated HF repo (not a `gs://` path). |

### Tuning / optional (with defaults)

| Substitution | Default | Description |
| :----------- | :------ | :---------- |
| `_WORKLOAD` | `hf-datasets-pytorch-lightning` | Workload directory under `gcsfs/tests/perf/macrobenchmarks/workloads/`: `hf-datasets-pytorch-lightning`, `ray-data-ray-train-pytorch` or `adk-agent`. The retained Cloud Build path is CPU-default for all of them. |
| `_BUCKET_TYPE` | `regional` | `regional`, `zonal`, `hns`, or a Rapid Cache Ultra type `{standard,hns}_rcu_{z,warm,cold}` (see below). `_DATASET_PATH` is copied into a fresh per-run bucket of this type, so its own type need not match. |
| `_MACHINE_TYPE` | `c4-standard-192` | Node machine type for the workload pool. |
| `_ENABLE_TIER1_NETWORKING` | `true` | Enable TIER_1 high-bandwidth egress (requires gVNIC / C-series). |
| `_NODES` | `2` | Number of workload nodes. |
| `_RANKS_PER_NODE` | `4` | Processes per node (stand-ins for GPU chips). |
| `_STEPS` | `100` | Training steps. |
| `_CHECKPOINT_INTERVAL` | `25` | Steps between checkpoint writes. |
| `_CKPT_TO_KEEP` | `1` | Checkpoints retained (older ones are deleted). |
| `_MODEL_ID` | `gs://huggingface-model-weights/Llama-3.1-8B` | HF repo id or `gs://` pre-staged weights. |
| `_CHECKPOINT_LOAD_PATH` | `""` | External `gs://` checkpoint to resume from (exercises restore). |
| `_SEED_CHECKPOINT` | `true` | Auto-generate a per-run seed checkpoint and restore from it. |
| `_TRAINING_STRATEGY` | `ddp` | `ddp`, `fsdp_sharded`, `fsdp_full`, `model_parallel_sharded`, or `model_parallel_full`. |
| `_TENSOR_PARALLEL_SIZE` | `4` | Tensor parallel size (used only for `model_parallel_*` strategies). |
| `_DATA_PARALLEL_SIZE` | `2` | Data parallel size (used only for `model_parallel_*` strategies). |
| `_SIMULATED_STEP_COMPUTE_SECONDS` | `1.0` | Per-step sleep standing in for GPU compute. |
| `_PER_DEVICE_BATCH` | `8` | Per-rank micro-batch size. |
| `_GRAD_ACCUM` | `1` | Gradient-accumulation steps. |
| `_DATALOADER_WORKERS` | `16` | Dataloader worker processes per rank. |
| `_IMAGE` | `nvcr.io/nvidia/pytorch:26.10-py3` | Container image for the pods. |
| `_TORCH_DISTRIBUTED_TIMEOUT_SECONDS` | `900` | Per-collective Torch distributed timeout in seconds. |
| `_WORKLOAD_TIMEOUT_SECONDS` | `14400` | Workload/JobSet completion timeout in seconds (default 4 hours). |
| `_JOBSET_VERSION` | `v0.12.0` | JobSet controller release to install. |
| `_SKIP_CLEANUP` | `false` | Leave infra standing after the run (for debugging). |
| `_RUN_SOURCE` | `manual` | `manual` or `scheduled`. Only `scheduled` runs upload under `branch=<branch>/` for BigQuery ingestion; manual runs upload under `manual/branch=<branch>/` so ad-hoc runs on `main` stay off the dashboard. |
| `_RCU_WARMUP_SETTLE_SECONDS` | `""` | `*_rcu_warm` only: seconds to wait after the warm-up reads. Empty means 120 + 1.5 per GiB of the warmed objects. |
| `_SCENARIO` | `iterative-workspace` | `adk-agent` only: `iterative-workspace`, `genmedia-pipeline` or `hitl-handoff`. Each scenario is its own `workload_name` (`adk-<scenario>`). |

### Interaction notes

* **Restore precedence**: `_CHECKPOINT_LOAD_PATH` (if set) wins and the
  `seed-checkpoint` step no-ops. Otherwise, with `_SEED_CHECKPOINT=true`, the run
  restores from the auto-generated per-run seed. With both empty/false it is a
  fresh run with no restore measured.
* **Ranks/node cap**: keep `_RANKS_PER_NODE` at 4 on `c4-standard-192`. A
  restoring run's per-rank peak RSS roughly doubles (resident model+optimizer
  plus the `torch.load`'d checkpoint, ~92GB); 8 ranks × 92GB OOMs the 720GB host.
* **ADK workload**: `_WORKLOAD=adk-agent` needs `_SEED_CHECKPOINT=false`, an
  empty `_CHECKPOINT_LOAD_PATH` and a `regional`, `zonal` or `hns`
  `_BUCKET_TYPE`. It needs no `_DATASET_PATH`. Its artifacts go to the per-run
  checkpoint bucket, and no dataset bucket is created. Its chart installs
  `google-adk[fsspec]` from `requirements.txt` before `_REQUIREMENTS`, so a
  custom ADK build can be supplied alongside `gcsfs` in `_REQUIREMENTS`. Set
  `_IMAGE` to a plain Python image that includes `git` (for `git+https`
  requirements), such as `python:3.12`, with `_NODES=1` and
  `_MACHINE_TYPE=c4-standard-48` (the smallest C4 machine that supports
  `TIER_1` networking).
* **Region/type coupling**: `_BUCKET_TYPE`, `_ZONE`, and `_DATASET_PATH` must
  agree, and the results bucket must be co-located with the build `LOCATION` (the
  BigQuery dataset is created there and cannot read a cross-region bucket).

### Rapid Cache Ultra bucket types

`standard_rcu_{z,warm,cold}` (flat) and `hns_rcu_{z,warm,cold}` (HNS) give both
per-run buckets an admit-on-first-miss Rapid Cache Ultra cache in `_ZONE`, the
workload node pool's zone. The suffix sets the state of the objects the
measured run reads:

| State | Dataset | Seed checkpoint | Before `run-workload` |
| :-- | :-- | :-- | :-- |
| `z` | Copied in by gcsfs with `rcu_rapid_write=True` (`RAPID`), in a Job on the workload node pool | Written by gcsfs with `gcsfs.rcuRapidWrite=true` (`RAPID`) | Nothing |
| `warm` | Copied in by gcloud (`STANDARD`) | Written over HTTP (`STANDARD`, default) | A Job reads the first MiB of every dataset and seed object from `_ZONE`, then the step waits `_RCU_WARMUP_SETTLE_SECONDS` |
| `cold` | Copied in by gcloud (`STANDARD`) | Written over HTTP (`STANDARD`, default) | Restore runs copy the dataset in again and the seed to a new prefix, because the seed run read them from `_ZONE` |

* The storage class of every staged object is checked by listing, except the cold-restore re-copies, which gcloud writes as `STANDARD`.
* Writes to RCU buckets default to HTTP (`STANDARD` objects). `*_rcu_z` sets
  `gcsfs.rcuRapidWrite=true` (`FSSPEC_GCS_RCU_RAPID_WRITE="true"`) on both the
  seed and workload releases so checkpoint saves write `RAPID` objects;
  `*_rcu_warm` and `*_rcu_cold` leave it `false`, so their checkpoint saves
  write `STANDARD` objects over HTTP (only `z` rows measure `RAPID` saves;
  schedule fresh runs on `z` only).
* Requirements: the project is allowlisted for Rapid Cache Ultra (flat buckets
  have their own allowlist), `_ZONE` supports it, the gcsfs in `_REQUIREMENTS`
  supports it (`rcu-stage` checks this), and `_CHECKPOINT_LOAD_PATH` is empty.
* Warm rows are only meaningful where the zone ingests objects on read.
* Bucket-level read metrics may not count bytes served by the cache. Compare
  `standard_rcu_z` with a `zonal` run before trusting the read-bytes and
  amplification columns of RCU rows.
* `delete-buckets` disables the caches asynchronously, so deleting the buckets
  can fail; `cleanup-leaked-resources` deletes them in a later build.

## Setting up the triggers

Create two Cloud Build triggers (adjust the substitution values for your
project):

**Run trigger:**
```bash
gcloud builds triggers create manual \
  --name=gcsfs-macrobench-run \
  --region=<LOCATION> \
  --repo=<YOUR_REPO> --repo-type=<GITHUB|CLOUD_SOURCE_REPOSITORIES> \
  --branch=main \
  --build-config=cloudbuild/macrobenchmarks/macrobenchmarks-cloudbuild.yaml \
  --substitutions=_INFRA_PREFIX=gcsfs-macrobench,_ZONE=us-central1-a,_GKE_SERVICE_ACCOUNT=<SA_EMAIL>,_DATASET_PATH=gs://<YOUR_DATASET_BUCKET>/parquet,_REQUIREMENTS=gcsfs,_HF_TOKEN=<TOKEN_IF_NEEDED>
```

**Ingestion trigger** (run after the run pipeline, or on a schedule):
```bash
gcloud builds triggers create manual \
  --name=gcsfs-macrobench-ingest \
  --region=<LOCATION> \
  --repo=<YOUR_REPO> --repo-type=<GITHUB|CLOUD_SOURCE_REPOSITORIES> \
  --branch=main \
  --build-config=cloudbuild/macrobenchmarks/macrobenchmarks-ingestion-cloudbuild.yaml \
  --substitutions=_INFRA_PREFIX=gcsfs-macrobench,_DATASET_NAME=macrobenchmarks
```

`_INFRA_PREFIX` **must match** between the two triggers -- the ingestion pipeline
reads `gs://<_INFRA_PREFIX>-macrobench-results/branch=*.csv` and writes to a
dataset named `<_INFRA_PREFIX>_<_DATASET_NAME>` (hyphens collapsed to
underscores).

Leave `_RUN_SOURCE` unset on the run trigger itself (so ad-hoc Cloud Build UI
and `gcloud builds triggers run` runs default to `manual` and upload under
`manual/branch=...`, outside BigQuery ingestion). For scheduled runs, pass
`_RUN_SOURCE=scheduled` per invocation in the Cloud Scheduler regional `:run`
request with `Content-Type: application/json` and body
`{"source":{"substitutions":{"_RUN_SOURCE":"scheduled"}}}` (or pass
`--substitutions=_RUN_SOURCE=scheduled` for an intentional one-off publish).
Note that Cloud Build UI **Retry** on a scheduled build and Cloud Scheduler
**Force run** both inherit `_RUN_SOURCE=scheduled`; use Triggers → Run or
`gcloud builds triggers run` for ad-hoc debugging.

## Metrics: summary schema, results, and ingestion

### Where results land

Each run uploads one summary CSV to:

```
gs://<_INFRA_PREFIX>-macrobench-results/branch=<branch>/<YYYYMMDD>/<run_id>/<timestamp>.csv         # _RUN_SOURCE=scheduled (ingested)
gs://<_INFRA_PREFIX>-macrobench-results/manual/branch=<branch>/<YYYYMMDD>/<run_id>/<timestamp>.csv  # _RUN_SOURCE=manual (default, not ingested)
```

### Summary schema

The summary row is one wide record. Its columns -- and their BigQuery types --
are defined once in
[`macrobenchmarks_schema.json`](macrobenchmarks_schema.json) (the single source
of truth; the calculator derives its CSV header from it). The columns, by family:

* **Run configuration**: `run_id`, `workload_name`, `requirements`, `image`,
  `bucket_type`, `zone`, `region`, `machine_type`, `nodes`, `ranks_per_node`,
  `steps`, `checkpoint_interval`, `checkpoints_to_keep`, `dataset_path`,
  `model_id`, `training_strategy`, `simulated_step_compute_seconds`,
  `per_device_train_batch_size`, `gradient_accumulation_steps`,
  `global_batch_size`, `dataloader_num_workers`.
* **Step time**: `mean_step_time`, `stable_window_avg_step_time`,
  `stable_window_total_step_duration`, `training_window_avg_step_time`,
  `training_window_total_step_duration`.
* **Checkpoint write / restore / delete**: `checkpoint_<op>_time_{min,max,avg,stddev,p50,p90,p99,p100}`,
  `num_checkpoint_<op>_datapoints`, plus `checkpoint_restore_time_initial`.
* **Data loading**: `accelerator_blocked_time`, `accelerator_blocked_percent`.
  Ray also populates `data_wait_total_time`, `data_wait_iterator_setup_time`,
  and `data_wait_batch_fetch_time` from the same bottleneck iterator snapshot.
  These four families are defined per workload and are only comparable within a
  single `workload_name`: Lightning measures profiler spans around the fit
  loop's dataloader calls, Ray measures its iterator's cumulative blocked
  timers. `num_data_wait_spans` is Lightning-only -- Ray's equivalent counter
  counts every batch fetch, so it is deliberately left `N/A` rather than put a
  differently-scaled value in a shared column.
* **System / resource**: `cpu_usage_{peak,mean}_cores`,
  `memory_usage_{peak,mean}_bytes`, `memory_limit_utilization_peak`,
  `cpu_limit_utilization_peak`,
  `network_{received,sent}_{peak,mean}_bytes_per_sec`.
* **Read amplification**: `checkpoint_read_bytes`, `checkpoint_read_request_count`,
  `checkpoint_restored_bytes`, `checkpoint_read_amplification_ratio`,
  `dataset_read_bytes`, `dataset_read_request_count`, `dataset_size_bytes`,
  `dataset_sample_count`, `dataset_read_amplification_ratio`.

`global_batch_size` is derived, not passed in. For `model_parallel_*` strategies
it is `per_device_batch x grad_accum x data_parallel_size`, because
tensor-parallel ranks cooperate on one sample rather than each consuming their
own; every other strategy uses `nodes x ranks_per_node`. The model-parallel case
changed with the Ray workload and applies to both workloads, so a `model_parallel_*`
series that spans that change will step -- compare across it with care.

The per-metric aggregation logic lives in `metrics/` (`calculate.py`,
`stats.py`, `parsers/hf.py`, `parsers/ray_train.py`, `monitoring.py`). Both
workloads emit the same Lightning-style text records for shared metrics and use
regex parsers; Ray adds one record for its iterator snapshot. Ray actors write
each metric atomically to the container's original stdout, bypassing Ray's
asynchronous worker-log forwarding. Its strict profile still makes missing
steps, checkpoint commits/sizes, dataset build, data-leader snapshots, required
restores, or retention deletions fail collection and prevent summary upload.
External Cloud Monitoring enrichment remains best effort and can leave its
fields `N/A`.

### Ingestion into BigQuery

`macrobenchmarks-ingestion-cloudbuild.yaml`:

1. Ensures the dataset `<_INFRA_PREFIX>_<_DATASET_NAME>` exists (created in
   `LOCATION`).
2. Recreates an external **`staging`** table pointing at `branch=*.csv` in the
   results bucket (excluding `manual/`), using `macrobenchmarks_schema.json`.
3. Runs `ingest.sql`, which maintains a **`history`** table partitioned by
   `run_date`: it auto-evolves the schema when new columns appear, extracts
   metadata (`run_date`, `build_id`, `run_timestamp`) from the source path,
   excludes `manual/` URIs as defense-in-depth, and inserts new rows --
   deduplicating on `source_uri` so re-runs don't double-count.

After ingestion, the metrics are available as rows in the **`history`** table of
the `<_INFRA_PREFIX>_<_DATASET_NAME>` BigQuery dataset.
