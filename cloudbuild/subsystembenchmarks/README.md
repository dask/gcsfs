# GCSFS Subsystem Benchmarks Automation

## Introduction

This directory contains the Cloud Build automation for running GCSFS subsystem
benchmarks on an ephemeral Compute Engine VM and retaining their results for
historical analysis. It installs the selected benchmark group, runs every
selected case, uploads JSON and CSV artifacts to Cloud Storage, and uses a
separate pipeline to ingest CSV rows into BigQuery.

The workload itself -- what it exercises, its timing boundaries, and how to run
it directly for debugging -- is documented in the
[subsystem benchmark workload guide](../../gcsfs/tests/perf/subsystembenchmarks/README.md).
This README is the operational guide for provisioning and running it in a GCP
project.

There are three pipelines:

- **Run pipeline** (`subsystembenchmarks-cloudbuild.yaml`): provisions the VM,
  runs the selected group, uploads results, and cleans up ephemeral resources.
- **GKE run pipeline** (`subsystembenchmarks-gke-cloudbuild.yaml`): runs the
  selected group on a shared GPU or TPU GKE cluster (see
  [Scheduled GPU and TPU runs](#scheduled-gpu-and-tpu-runs-via-cloud-build)).
- **Ingestion pipeline** (`subsystembenchmarks-ingestion-cloudbuild.yaml`):
  exposes uploaded CSVs through a staging table and appends unseen results to a
  partitioned BigQuery history table.

## Cost and cleanup

> **A run creates billable resources in your project.** The default machine is
> one `c4-standard-192` VM with a 50 GB Hyperdisk Balanced boot disk,
> TIER_1 networking, and gVNIC. The pipeline may run for up to four hours. Each
> benchmark case also creates a temporary GCS bucket, uploads a synthetic
> corpus, and reads that corpus for every configured round.
>
> The VM, temporary OS Login key, and case buckets are cleaned up after normal
> success or failure. A best-effort preflight step deletes matching VMs older
> than ten hours, and the final bucket sweep removes case buckets left by a
> failed benchmark. A cancelled build or hard platform failure can still skip
> cleanup, so inspect Compute Engine and Cloud Storage after abnormal runs.

The results bucket, `gs://<_INFRA_PREFIX>-run-results`, is intentionally
persistent. Its objects continue to incur storage charges until removed.

## Prerequisites

Set up the following before creating the triggers.

1. **APIs:** Cloud Build, Compute Engine, Cloud Storage, Cloud Monitoring,
   BigQuery, IAM, and OS Login.

2. **Private worker pool:** all three YAML files use a pool named exactly
   `cloud-build-worker-pool` in the build's `LOCATION`:

   ```text
   projects/<PROJECT_ID>/locations/<LOCATION>/workerPools/cloud-build-worker-pool
   ```

3. **Network reachability:** the run pipeline connects to the benchmark VM with
   `gcloud compute ssh --internal-ip`. The worker pool network must be able to
   reach the VM's VPC interface on TCP port 22. The YAML does not select a
   network, so Compute Engine uses the project's default network. The pipeline
   applies the `allow-ssh` network tag but does not create a firewall rule.

4. **A VM service account:** pass its email as `_VM_SERVICE_ACCOUNT`. The VM
   uses it to create, populate, and delete per-case buckets; upload artifacts to
   the persistent results bucket; and query Cloud Monitoring for read metrics.

5. **A trigger source that supplies branch metadata:** `BRANCH_NAME` must be set
   and must not resolve to `unknown`. The uploaded artifact path uses its
   sanitized value.

### Service accounts and IAM

The Cloud Build service account and the benchmark VM service account have
different responsibilities. The following predefined roles are practical
starting points, not a least-privilege prescription; tighten them for your
project.

**Cloud Build service account:**

- `roles/compute.instanceAdmin.v1` to create, inspect, and delete the benchmark
  VM.
- `roles/compute.osAdminLogin` to add the temporary OS Login key, connect to the
  VM, and run the setup script with `sudo`.
- `roles/storage.admin` to create the persistent results bucket and support the
  cleanup pipeline.
- `roles/iam.serviceAccountUser` on the VM service account so the build can
  attach it to the VM.
- `roles/bigquery.admin` for the ingestion pipeline. A narrower combination of
  BigQuery dataset/table write permissions and `roles/bigquery.jobUser` can be
  used instead.
- Read access to objects in the results bucket when the ingestion query reads
  the external table. `roles/storage.admin` already includes this permission;
  separate ingestion identities can use `roles/storage.objectViewer`.

Depending on the shared VPC and worker-pool setup, the build identity may also
need `roles/compute.networkUser` on the selected network or subnetwork.

**Benchmark VM service account:**

- `roles/storage.admin` to create and delete case buckets, read/write their
  objects, and upload run artifacts.
- `roles/monitoring.viewer` to query the bucket-level GCS metrics used for read
  amplification.

## Run pipeline flow

`subsystembenchmarks-cloudbuild.yaml` performs these steps:

| Step | What it does |
| :--- | :--- |
| `generate-ssh-key` | Creates a build-scoped SSH key and registers it with OS Login. |
| `init-variables` | Validates required substitutions and the bucket profile, derives region/resource names, and writes the remote environment file. |
| `cleanup-leaked-resources` | Best-effort deletion of VMs older than ten hours whose names match the infrastructure prefix. |
| `create-buckets` | Ensures the persistent HNS results bucket exists in the run region. |
| `create-vm` | Creates the Ubuntu benchmark VM with the selected machine type, gVNIC, and TIER_1 networking. |
| `run-subsystembenchmarks` | Waits for SSH, copies the source, creates a virtual environment, installs dependencies and overrides, runs the group, and uploads available artifacts. |
| `cleanup-ssh-key` | Removes the temporary OS Login key. |
| `cleanup-vm` | Deletes the benchmark VM. |
| `delete-buckets` | Sweeps case buckets matching this run's unique prefix, disabling their caches first. |
| `check-failure` | Fails the build after cleanup if an earlier step recorded a failure. |

The setup script installs the copied checkout in editable mode, then
`requirements-cpu.txt` (the CPU torch pin) with the selected group's pinned
`requirements.txt`, then `_REQUIREMENTS`. Installing the override last makes it
possible to test an exact pip-installable `gcsfs` build instead of the copied
checkout's version. The resolved environment
and the normalized override are published with every result row.

## Run substitutions

### Required

| Substitution | Description |
| :--- | :--- |
| `_INFRA_PREFIX` | Lowercase resource prefix used for the VM, temporary case-bucket prefix, and persistent `gs://<_INFRA_PREFIX>-run-results` bucket. |
| `_ZONE` | Compute Engine zone for the VM and zonal/RAPID case buckets, for example `us-central1-a`. The bucket region is derived from it. |
| `_VM_SERVICE_ACCOUNT` | Email of the service account attached to the benchmark VM. |

### Optional

| Substitution | Default | Description |
| :--- | :--- | :--- |
| `_GROUP` | `dataloading/huggingface_datasets` | Runnable `<subsystem>/<implementation>` group. Group discovery requires a `requirements.txt` in that directory. |
| `_BUCKET_TYPE` | `regional` | Case-bucket profile: `regional`, `zonal`, `hns`, `rapid_cache_cold`, `rapid_cache_warm`, `standard_rcu_{z,warm,cold}`, or `hns_rcu_{z,warm,cold}`. `zonal` creates RAPID/HNS buckets in `_ZONE`; `hns` creates regional HNS buckets; `rapid_cache_*` add an Anywhere Cache in `_ZONE` to each case bucket, and the RCU types add a Rapid Cache Ultra cache in `_ZONE` to each case bucket (HNS buckets for `hns_rcu_*`). |
| `_MACHINE_TYPE` | `c4-standard-192` | Compute Engine machine type used for the benchmark VM. |
| `_REQUIREMENTS` | empty | Whitespace-separated pip requirement specs installed last. Use this to select the `gcsfs` build under test. |
| `_SWEEP_AXES` | empty | Whitespace-separated configuration-axis names. Empty runs all configured cases; any selection still includes the implicit baseline case. |
| `_MODE` | `nightly` | `nightly` runs `_GROUP` as configured. `ci` runs the fixed per-PR suite in `scripts/run-ci.sh` and ignores `_GROUP`, `_BUCKET_TYPE`, `_FILTER`, `_SWEEP_AXES`, `_MODEL_ID`, and `_REQUIREMENTS`. |
| `_CI_MODEL_ID` | empty | `_MODE=ci` only: `gs://` copy of `gpt2` that `_VM_SERVICE_ACCOUNT` can read. Empty uses `gs://huggingface-model-weights/gpt2`. |
| `_RUN_SOURCE` | `manual` | `manual` or `scheduled` (`_MODE=nightly` only; `_MODE=ci` always uploads under `subsystembenchmarks-ci/`). Only `scheduled` runs upload under `subsystembenchmarks/` for BigQuery ingestion; manual runs upload under `subsystembenchmarks-manual/` so ad-hoc runs on `main` stay off the dashboard. |

`PROJECT_ID`, `LOCATION`, `BUILD_ID`, `BRANCH_NAME`, and `COMMIT_SHA` are Cloud
Build built-ins rather than custom substitutions.

The "baseline" above is only the reference configuration for one-factor
experiments within this run. The pipeline does not download prior results,
perform historical comparisons, or fail because current performance is slower
than an earlier run.

## Creating the run trigger

Create a manual trigger and adjust the placeholders for your project and source
connection:

```bash
gcloud builds triggers create manual \
  --name=gcsfs-subsystembench-run \
  --region=<LOCATION> \
  --repo=<YOUR_REPO> \
  --repo-type=<GITHUB|CLOUD_SOURCE_REPOSITORIES> \
  --branch=main \
  --build-config=cloudbuild/subsystembenchmarks/subsystembenchmarks-cloudbuild.yaml \
  --substitutions=_INFRA_PREFIX=gcsfs-subsystembench,_ZONE=us-central1-a,_VM_SERVICE_ACCOUNT=<SA_EMAIL>
```

Trigger overrides can select a different bucket profile, machine, requirement,
or subset of configuration axes. Because `_SWEEP_AXES` contains spaces when
selecting more than one axis, quote the complete `--substitutions` argument in
shell invocations.

Leave `_RUN_SOURCE` unset on the trigger definition itself (so ad-hoc Cloud
Build UI and `gcloud builds triggers run` runs default to `manual` and stay out
of BigQuery). For scheduled runs, pass `_RUN_SOURCE=scheduled` per invocation in
the Cloud Scheduler regional `:run` request with `Content-Type: application/json`
and body `{"source":{"substitutions":{"_RUN_SOURCE":"scheduled"}}}` (or pass
`--substitutions=_RUN_SOURCE=scheduled` for an intentional one-off publish).
Note that Cloud Build UI **Retry** on a scheduled build and Cloud Scheduler
**Force run** both inherit `_RUN_SOURCE=scheduled`; use Triggers → Run or
`gcloud builds triggers run` for ad-hoc debugging.

## Results and failure behavior

The remote upload script copies the complete local `__run__` directory to:

```text
gs://<_INFRA_PREFIX>-run-results/subsystembenchmarks/        # _MODE=nightly, _RUN_SOURCE=scheduled (ingested)
gs://<_INFRA_PREFIX>-run-results/subsystembenchmarks-manual/ # _MODE=nightly, _RUN_SOURCE=manual (default, not ingested)
gs://<_INFRA_PREFIX>-run-results/subsystembenchmarks-ci/     # _MODE=ci (not ingested, regardless of _RUN_SOURCE)
└── branch=<branch>/
    └── <YYYYMMDD>/
        └── <build_id>/
            └── <YYYYMMDD-HHMMSS>/
                ├── results.json
                └── results.csv
```

If benchmark execution returns nonzero but produced artifacts, the pipeline
records the failure and still attempts the upload before propagating the
original status. Cleanup steps run afterward. Upload or infrastructure failures
are also recorded and reported by `check-failure`.

The Cloud Build execution path passes `--require-amplification`, so the run
fails when the GCS read-metric scrape errors for any bucket, or when no eligible
row gets metrics after the wait and retry. Rows whose Cloud Monitoring points
were dropped stay blank and are logged without failing the run. A
nonzero build therefore indicates execution, correctness, infrastructure,
upload, or required-metric failure. A historical performance change by itself
never fails the build.

## Per-PR CI mode

`_MODE=ci` runs a lightweight suite meant for pull requests: 11 small cases
(data loading on Rapid, HNS, and Standard buckets; PyTorch Lightning and Ray
checkpoint save/load on Rapid and Standard buckets) run concurrently on one VM.
The case table lives in [`scripts/run-ci.sh`](scripts/run-ci.sh). Every case uses
its group's `configs.ci.yaml`; checkpoint cases save and load `gpt2` (from
`_CI_MODEL_ID`, default `gs://huggingface-model-weights/gpt2`) with `ddp` on 2
ranks, twice each.

The `gcsfs` under test is the checkout. `fsspec` (`master`) and
`google-cloud-storage` (`main` of `googleapis/google-cloud-python`) are installed
from their upstream default branches, after the framework requirements, so
unreleased upstream changes are caught too. The commits and per-venv versions
used are recorded in `__run__/ci/versions.txt`.

Each case has a 540-second limit. On timeout the case's processes are frozen and
then aborted one at a time, so each Python process writes its own thread-stack
dump to `__run__/ci/<case>/run.log` without interleaving, and the build log
prints that log from the timeout on. The build fails if any case fails or times
out; throughput and read amplification are never gated.

Case buckets are named `<_INFRA_PREFIX>-ci-<build>-<case>-<suffix>` (each case
picks its own bucket type), and artifacts go to
`gs://<_INFRA_PREFIX>-run-results/subsystembenchmarks-ci/`, a prefix BigQuery
ingestion never reads. Still give the CI trigger its own `_INFRA_PREFIX` (for
example `gcsfs-ci-ssb`) so its VMs and buckets stay separate from nightly runs.

### Securing the pull request trigger

A pull request trigger builds from the pull request's branch, so the pull
request supplies the scripts the VM runs and, when the trigger reads its build
config from the repository (`--build-config`), this YAML too. The scripts run as
`_VM_SERVICE_ACCOUNT`; the YAML's steps run as the Cloud Build service account,
which holds the broader roles listed under
[Service accounts and IAM](#service-accounts-and-iam). Checks inside the
repository cannot limit what that code does; only the trigger and IAM can:

- **Gate external pull requests.** Set the trigger's comment control to
  `COMMENTS_ENABLED_FOR_EXTERNAL_CONTRIBUTORS_ONLY`, so a maintainer must comment
  `/gcbrun` before a contributor outside the repository can run the build.
  Before commenting, review the pull request's changes to
  `subsystembenchmarks-cloudbuild.yaml` as well as to the scripts.
- **Bound the Cloud Build service account.** Scoping the VM's account does not
  limit a pull request that changes the YAML. Run pull request triggers in a
  dedicated CI project that holds nothing a build must not reach, such as
  nightly results, or create the trigger with `--inline-config` so that the
  trigger, not the pull request, supplies the build steps (update the trigger
  whenever this YAML changes). Grant the Cloud Build service account
  `roles/iam.serviceAccountUser` on the VM service account only, never
  project-wide, so a build cannot attach any other account to a VM.
- **Give the VM a dedicated, narrowly scoped service account.** Do not reuse a
  VM service account that other pipelines rely on, and do not grant it
  project-wide `roles/storage.admin`. The VM needs that role only on the
  per-case buckets, which in `_MODE=ci` are always named
  `<_INFRA_PREFIX>-ci-...`, so limit it to that prefix with an IAM condition.
  On the two shared buckets, grant bucket-level object roles instead: read on
  the `_CI_MODEL_ID` bucket and read/write on the results bucket. Create the
  results bucket first; the build otherwise creates it only on its first run.
  With `_INFRA_PREFIX=gcsfs-ci-ssb` and
  `_CI_MODEL_ID=gs://gcsfs-ci-ssb-models/gpt2`:

  ```bash
  gcloud iam service-accounts create ssb-ci-vm --project=<PROJECT_ID>
  gcloud iam service-accounts add-iam-policy-binding \
    ssb-ci-vm@<PROJECT_ID>.iam.gserviceaccount.com \
    --project=<PROJECT_ID> \
    --member=serviceAccount:<CLOUD_BUILD_SA_EMAIL> \
    --role=roles/iam.serviceAccountUser
  gcloud projects add-iam-policy-binding <PROJECT_ID> \
    --member=serviceAccount:ssb-ci-vm@<PROJECT_ID>.iam.gserviceaccount.com \
    --role=roles/storage.admin \
    --condition='expression=resource.name.startsWith("projects/_/buckets/gcsfs-ci-ssb-ci-"),title=only-gcsfs-ci-ssb-ci-buckets'
  gcloud projects add-iam-policy-binding <PROJECT_ID> \
    --member=serviceAccount:ssb-ci-vm@<PROJECT_ID>.iam.gserviceaccount.com \
    --role=roles/serviceusage.serviceUsageConsumer --condition=None
  gcloud storage buckets add-iam-policy-binding gs://gcsfs-ci-ssb-models \
    --member=serviceAccount:ssb-ci-vm@<PROJECT_ID>.iam.gserviceaccount.com \
    --role=roles/storage.objectViewer
  gcloud storage buckets create gs://gcsfs-ci-ssb-run-results \
    --project=<PROJECT_ID> --location=<REGION> \
    --enable-hierarchical-namespace --uniform-bucket-level-access
  gcloud storage buckets add-iam-policy-binding gs://gcsfs-ci-ssb-run-results \
    --member=serviceAccount:ssb-ci-vm@<PROJECT_ID>.iam.gserviceaccount.com \
    --role=roles/storage.objectUser
  ```

  Pass that account as the trigger's `_VM_SERVICE_ACCOUNT`. The VM never lists
  the project's buckets, which a bucket-name condition cannot allow; the
  leaked-bucket sweeps run as the Cloud Build service account.

## BigQuery ingestion

The ingestion pipeline requires both substitutions:

| Substitution | Description |
| :--- | :--- |
| `_DATASET_NAME` | BigQuery dataset to create or update in the build `LOCATION`. |
| `_INFRA_PREFIX` | Prefix of the run pipeline's results bucket. It must match the run trigger. |

Create its trigger separately:

```bash
gcloud builds triggers create manual \
  --name=gcsfs-subsystembench-ingest \
  --region=<LOCATION> \
  --repo=<YOUR_REPO> \
  --repo-type=<GITHUB|CLOUD_SOURCE_REPOSITORIES> \
  --branch=main \
  --build-config=cloudbuild/subsystembenchmarks/subsystembenchmarks-ingestion-cloudbuild.yaml \
  --substitutions=_INFRA_PREFIX=gcsfs-subsystembench,_DATASET_NAME=gcsfs_subsystembenchmarks
```

`subsystembenchmarks_schema.json` is the authoritative external-table schema and
artifact URI pattern. On every ingestion run, the pipeline:

1. Ensures `_DATASET_NAME` exists in `LOCATION`.
2. Recreates `staging_subsystem` as an external CSV table over
   `subsystembenchmarks/*.csv` (so only `_MODE=nightly`, `_RUN_SOURCE=scheduled`
   artifacts are ingested, and checked-in schema changes take effect).
3. Adds new staging columns to `history_subsystem` when necessary.
4. Inserts rows from previously unseen artifacts, deriving `run_date`,
   `build_id`, `run_timestamp`, `source_uri`, and `branch_name` from each object
   path.

`history_subsystem` is partitioned by `run_date` and deduplicated by
`source_uri`, so rerunning ingestion does not append the same artifact twice.
The complete evolving metric-column inventory lives in
[`subsystembenchmarks_schema.json`](subsystembenchmarks_schema.json).

## Running on GKE GPU and TPU clusters

Every benchmark group can also run on two fixed GKE targets using the Helm
chart in [`helm_chart/`](helm_chart/) and the launcher script
[`scripts/run-gke.sh`](scripts/run-gke.sh):

- **GPU:** A3 Ultra nodes (`a3-ultragpu-8g`, 8 NVIDIA H200 per node).
- **TPU:** `tpu7x` node pools (4 chips x 2 TensorCores = 8 devices per node,
  topology `2x2x1` for one node and `2x2x2` for two).

All cluster-specific values (context, project, region, zone, namespace, queue,
service account, placement policy) are passed as flags rather than hard-coded
in the repository.

### Prerequisites

1. **Tools:** `gcloud`, `kubectl`, `helm` (v3 or v4), and a local Python
   environment that can list the group's cases
   (`python3 -m gcsfs.tests.perf.subsystembenchmarks.run --list-cases`).
2. **Cluster credentials:**

   ```bash
   gcloud container clusters get-credentials <cluster> \
     --location <cluster-location> --project <cluster-project>
   ```

   Add `--dns-endpoint` only for clusters reached through their DNS endpoint
   (some shared clusters disable external DNS traffic, and developer-workstation
   credentials can hit HTTP 431 on DNS endpoints that accept service accounts).

3. **IAM & bucket access.** Pods authenticate through GKE Workload Identity
   as the Kubernetes service account passed with `--service-account`
   (required on TPU; on GPU it defaults to the namespace's `default` service
   account). Grant that principal (for example
   `principal://iam.googleapis.com/projects/<project-number>/locations/global/workloadIdentityPools/<project>.svc.id.goog/subject/ns/<namespace>/sa/<ksa>`)
   bucket create/delete access in `<bucket-project>`, write access to
   `--results-uri`, `roles/monitoring.viewer` in `<bucket-project>` (for
   `--require-amplification`), and `roles/storage.objectViewer` on the model
   weight buckets. Pods run `run.py --preflight` before executing any
   benchmark case, failing fast with the exact resource if bucket create/delete
   or model read access is missing.
4. **GPU RDMA:** the namespace needs a DRA `ResourceClaimTemplate` for the
   node's RDMA NICs (GKE creates `default-rdma` for node pools with
   accelerator network profile `auto`; override with the
   `gpu.rdmaClaimTemplate` chart value).

5. **Source revision:** push the commit you want the pods to clone and pass it
   (a SHA or a branch) with `--commit` (defaults to local `HEAD`).
   `run-gke.sh` expands an abbreviated SHA and checks that pods can fetch the
   commit from `--repo` before queueing anything.

### Pod setup

- **GPU:** pods use pod networking (Workload Identity) and get the node's
  RDMA NICs through the DRA claim, without privilege. NCCL comes from the node
  (`/usr/local/nvidia/lib64`, installed by GKE's `nccl-rdma-installer`) and
  its gIB net and tuner plugins from the image (`/opt/gcp/nccl-plugins`), so
  2-node collectives run over GPUDirect-RDMA (`NET/gIB/GDRDMA`). Pods tolerate
  `nvidia.com/gpu` and `cloud.google.com/impending-node-termination` and use a
  250Gi `/dev/shm`.
- **TPU:** JobSet labels set `kueue.x-k8s.io/priority-class` (`medium`, `low`,
  or `very-low`), pods set the matching `priorityClassName` (the cluster needs
  a `PriorityClass` of that name) and `declared-duration-minutes` (`1` to
  `180`, default `180`). Release names are at most 20 characters. A placement policy
  for 2-node slices is optional (`--tpu-placement-policy`); clusters that
  inject one need none. Lightning cases are rejected on TPU.
- **Images** are pinned by digest in `helm_chart/values.yaml`; each pod exports
  its image in `SSB_IMAGE`, and node 0 publishes the resolved packages
  (including `torch`, `torch_tpu` and `libtpu`) with every result row.
- The JobSet controller creates the headless Service used for the leader's DNS
  name. Every Job has an `activeDeadlineSeconds` equal to the remaining
  `--deadline-seconds`, so pods do not outlive an interrupted run.
- On pod termination (uninstall, Kueue preemption, deadline) the launcher
  sends SIGINT to the benchmark so it deletes its case bucket within the 120 s
  grace period; partial results are not uploaded.

### Launching with `run-gke.sh`

`run-gke.sh` lists the group's cases with `--list-cases`, then installs every
Helm release (a JobSet) up front so Kueue queues them together and admits each
as capacity frees; long queue waits are expected on the shared clusters. It
then waits for all of them until `--deadline-seconds`:

- **GPU:** one release per node count (for example, 1-node for
  `world_size <= 8` cases and 2-node for the 16-rank DCP cases). No Ready nodes
  are needed up front; set `--queue-name` so Kueue manages the wait. Use
  `--max-cases-per-release` to split a group when the namespace limits how
  long a workload may run.
- **TPU:** exact case IDs in batches sized so each release finishes within its
  declared duration (`--duration`, the `declared-duration-minutes` label; the
  queue suspends a workload that runs longer). Set `--duration` no higher than
  your namespace's own time limit. A batch holds
  `(--duration - 30) / budget` cases, where the per-case budget is 25 minutes
  for `checkpointing/pytorch_load`, 30 for `checkpointing/pytorch_reshard`, and
  15 otherwise (from measured tpu7x case times); override with
  `--max-cases-per-release`.
- An empty or unparsable case list fails the run. A release counts as failed
  when its JobSet fails, its Kueue workload is deactivated, or the JobSet
  disappears; the other releases continue. A queued (suspended) JobSet, and a
  workload Kueue evicts and requeues (preemption, pods-ready timeout), are
  waited on, never resubmitted.
- **Bucket prefixes:** when `--bucket-prefix` is omitted, each release defaults
  to `ssb-<gpu|tpu>-<8hex>`.

```bash
# Dry-run: print rendered helm install commands without scheduling pods
cloudbuild/subsystembenchmarks/scripts/run-gke.sh \
  --accelerator gpu \
  --kube-context <gpu-kube-context> \
  --project <bucket-project> \
  --location <gpu-region> \
  --zone <gpu-zone> \
  --group checkpointing/pytorch_save \
  --results-uri gs://<your-results-bucket>/subsystembenchmarks-manual \
  --dry-run

# Run a group on the GPU cluster through a Kueue LocalQueue
cloudbuild/subsystembenchmarks/scripts/run-gke.sh \
  --accelerator gpu \
  --kube-context <gpu-kube-context> \
  --queue-name <local-queue> \
  --project <bucket-project> \
  --location <gpu-region> \
  --zone <gpu-zone> \
  --group checkpointing/pytorch_save \
  --bucket-type regional \
  --results-uri gs://<your-results-bucket>/subsystembenchmarks-manual

# Run a TPU checkpoint group
cloudbuild/subsystembenchmarks/scripts/run-gke.sh \
  --accelerator tpu \
  --kube-context <tpu-kube-context> \
  --service-account <kubernetes-service-account> \
  --project <bucket-project> \
  --location <tpu-region> \
  --zone <tpu-zone> \
  --group checkpointing/pytorch_reshard \
  --bucket-type regional \
  --results-uri gs://<your-results-bucket>/subsystembenchmarks-manual
```

Node 0 uploads `/results` (`results.json` and `results.csv`) whenever
`results.csv` exists, using the BigQuery ingestion layout. Manual runs should
upload under `subsystembenchmarks-manual/` (as above); only scheduled runs
belong under the `subsystembenchmarks/` prefix that ingestion reads:

```text
<results-uri>/branch=<branch>/<YYYYMMDD>/<run-id>/<release>/<YYYYMMDD-HHMMSS>/
```

### Scheduled GPU and TPU runs via Cloud Build

GPU and TPU groups run from their own pipeline,
`subsystembenchmarks-gke-cloudbuild.yaml`, so the CPU pipeline above stays
unchanged. Point GPU/TPU triggers (for example Terraform triggers plus Cloud
Scheduler jobs) at it. On the shared clusters a run may wait in Kueue for many
hours, so its build timeout is Cloud Build's maximum (24 h):

- Steps, all on the `cloud-sdk` image:
  - `init-gke-variables` validates the substitutions and fails fast before any
    setup.
  - `cleanup-leaked-gke` installs `python3` and reaps releases older than 26 h,
    longer than any build lives; failures are recorded in
    `/workspace/FAILED_CLEANUP` so the run still proceeds, then reported by
    `check-failure`.
  - `create-buckets` ensures the persistent HNS results bucket exists.
  - `run-subsystembenchmarks-gke` installs `python3-venv`, builds a CPU-wheel
    venv, installs the SHA-pinned Helm shared with macrobenchmarks, fetches
    cluster credentials (`--dns-endpoint` only when `_GKE_DNS_ENDPOINT=true`),
    and runs `scripts/run-gke.sh`.
  - `cleanup-gke` installs `python3` and uninstalls the build's releases by
    build ID; failures are recorded in `/workspace/FAILED` and reported by
    `check-failure`.
  - `delete-buckets` and `check-failure` finish the run.
- `init-gke-variables` rejects:
  - an `_ACCELERATOR` other than `gpu` or `tpu`;
  - a missing `BUILD_ID`, `BRANCH_NAME`, `_GROUP`, `_INFRA_PREFIX`, `_ZONE`,
    `COMMIT_SHA`, `_GKE_CLUSTER`, `_GKE_CLUSTER_PROJECT`, or
    `_GKE_CLUSTER_LOCATION`;
  - a `_GKE_DNS_ENDPOINT` other than `true` or `false`;
  - an unknown `_RUN_SOURCE` or `_BUCKET_TYPE`;
  - a missing `_GKE_QUEUE` for `gpu`, or `_GKE_SERVICE_ACCOUNT` for `tpu`;
  - an invalid `_TPU_PRIORITY`, a `_TPU_DURATION` outside 1–180, or a
    non-positive-integer `_MAX_CASES_PER_RELEASE`;
  - the Lightning group on `tpu`;
  - a `_ZONE` outside the cluster's region, or (for zonal and cache bucket
    types) not in a matching accelerator node pool's zones (or
    `autoscaling.autoprovisioningLocations` when node autoprovisioning is
    enabled).
- The run deadline is the 24 h build timeout minus the time already spent
  minus 30 minutes reserved for cleanup. Every release is queued at once and
  waited on until then (see `run-gke.sh` above).
- Case buckets use the CPU pipeline's prefix naming
  (`<_INFRA_PREFIX>-<_BUCKET_TYPE>-<build8>-...`). **The GKE pipeline has no
  leaked-bucket reaper of its own:** Rapid Cache / RCU buckets retained during
  the post-disable grace period and buckets left by cancelled or timed-out
  builds are only reaped by the CPU pipeline's `cleanup-leaked-resources` step
  when a CPU trigger shares the same `_INFRA_PREFIX`. A GKE trigger with a
  dedicated `_INFRA_PREFIX` leaks those buckets indefinitely.
- Artifacts upload to `gs://<_INFRA_PREFIX>-run-results/<root>/branch=<branch>/<YYYYMMDD>/<BUILD_ID>/<release>/<YYYYMMDD-HHMMSS>/`.
  As in the CPU pipeline, `<root>` is `subsystembenchmarks` only for
  `_RUN_SOURCE=scheduled`, which the unchanged
  `subsystembenchmarks-ingestion-cloudbuild.yaml` pipeline loads into
  `history_subsystem`; manual runs use `subsystembenchmarks-manual`. Accelerator
  rows carry `compute_accelerator_type`, `accelerator_model` and `ssb_image`.
- No secrets are forwarded to pods: the pipeline has no `_HF_TOKEN`.

| Substitution | Default | Meaning |
| :-- | :-- | :-- |
| `_ACCELERATOR` | empty | `gpu` or `tpu` (required). |
| `_ZONE`, `_INFRA_PREFIX`, `_GROUP`, `_BUCKET_TYPE`, `_REQUIREMENTS`, `_SWEEP_AXES` | as in the CPU pipeline | Same meaning as above; `_ZONE` must be in the cluster's region. |
| `_FILTER` | empty | Optional `pytest -k` expression to select a subset of cases. |
| `_MODEL_ID` | empty | Optional model ID override (for example a `gs://` weight path). |
| `_GKE_CLUSTER` | empty | Target GKE cluster name (required). |
| `_GKE_CLUSTER_PROJECT` | empty | Project owning `_GKE_CLUSTER` (required). |
| `_GKE_CLUSTER_LOCATION` | empty | Region or zone of `_GKE_CLUSTER` for `get-credentials` (required). |
| `_GKE_DNS_ENDPOINT` | `false` | `true` or `false`; pass `--dns-endpoint` to `get-credentials` only when `true` (keep `false` for clusters that disable external DNS traffic). |
| `_GKE_NAMESPACE` | `default` | Target Kubernetes namespace for Helm releases and pods. |
| `_GKE_QUEUE` | empty | Kueue LocalQueue label (`kueue.x-k8s.io/queue-name`); required for `gpu`, optional for `tpu`. |
| `_GKE_SERVICE_ACCOUNT` | empty | Kubernetes service account the pods run as (Workload Identity); required for `tpu`. Empty on `gpu` uses the namespace's `default` service account. |
| `_TPU_PRIORITY` | `low` | TPU Kueue priority class and pod priority class (`medium`, `low`, or `very-low`). |
| `_TPU_DURATION` | `180` | TPU `declared-duration-minutes` (1-180); set it no higher than the namespace's own time limit. |
| `_TPU_PLACEMENT_POLICY` | empty | Optional `cloud.google.com/placement-policy-name` for multi-node TPU releases (leave empty when the cluster injects one). |
| `_MAX_CASES_PER_RELEASE` | empty | Cap cases per release on both GPU (otherwise every case for a node count runs in one release; set this on shared queues with a runtime cap) and TPU (overrides the batch size derived from `_TPU_DURATION` and per-group case budgets). |
| `_GCSFS_REPO` | `https://github.com/fsspec/gcsfs.git` | Git repository cloned by GKE pods at `COMMIT_SHA`. |
| `_RUN_SOURCE` | `manual` | `manual` or `scheduled`, as in the CPU pipeline: leave it unset on the trigger and pass `_RUN_SOURCE=scheduled` from the scheduler, so only scheduled runs reach BigQuery. |

- **Additional one-time access for Cloud Build GKE triggers:**
  - Trigger service account: in `_GKE_CLUSTER_PROJECT`, grant
    `container.clusters.get` (for `get-credentials` and autoprovisioning
    checks), `container.nodePools.list` (for zonal/cache zone validation), and
    `container.clusters.connect` (when `_GKE_DNS_ENDPOINT=true`). In
    `_GKE_NAMESPACE`, grant `get`, `list`, `watch`, `create`, `update`,
    `patch`, and `delete` on `jobsets` (`jobset.x-k8s.io`) and `configmaps`
    (launcher ConfigMap and Helm's default `configmap` driver), `get` and
    `list` on `workloads` (`kueue.x-k8s.io`), `pods`, and `events`, and `get`
    on `pods/log`. Access to `secrets` is not needed unless overriding
    `HELM_DRIVER=secret`.
  - Pod identity (the Workload Identity principal of `_GKE_SERVICE_ACCOUNT`):
    use a dedicated Kubernetes service account on GPU as well instead of
    granting IAM roles to the namespace's `default` service account, which
    would expose those roles to every other pod in a shared namespace that
    omits `serviceAccountName`. Grant `roles/storage.admin` conditioned on
    `<build-project>` buckets starting with `<_INFRA_PREFIX>-` **excluding**
    the persistent results bucket
    (`resource.name.startsWith("projects/_/buckets/<_INFRA_PREFIX>-") && resource.name != "projects/_/buckets/<_INFRA_PREFIX>-run-results" && !resource.name.startsWith("projects/_/buckets/<_INFRA_PREFIX>-run-results/")`),
    `roles/storage.objectUser` on `gs://<_INFRA_PREFIX>-run-results`,
    unconditional `roles/serviceusage.serviceUsageConsumer` and
    `roles/monitoring.viewer` in `<build-project>`, and
    `roles/storage.objectViewer` on the model weight buckets.
  - **Trusted triggers only:** this pipeline is intended for trusted manual and
    scheduled triggers. A pull request trigger pointing at this YAML would run
    PR-controlled code against shared GPU/TPU clusters for up to 24 h; if ever
    used on pull requests, follow
    [Securing the pull request trigger](#securing-the-pull-request-trigger)
    (`--inline-config` and `COMMENTS_ENABLED_FOR_EXTERNAL_CONTRIBUTORS_ONLY`).

```bash
gcloud builds triggers create manual \
  --name=gcsfs-subsystembench-tpu-save \
  --region=<LOCATION> \
  --repo=<YOUR_REPO> \
  --repo-type=<GITHUB|CLOUD_SOURCE_REPOSITORIES> \
  --branch=main \
  --build-config=cloudbuild/subsystembenchmarks/subsystembenchmarks-gke-cloudbuild.yaml \
  --substitutions=_ACCELERATOR=tpu,_INFRA_PREFIX=gcsfs-subsystembench,_ZONE=<tpu-zone>,_GROUP=checkpointing/pytorch_save,_GKE_CLUSTER=<tpu-cluster>,_GKE_CLUSTER_PROJECT=<tpu-cluster-project>,_GKE_CLUSTER_LOCATION=<tpu-region>,_GKE_SERVICE_ACCOUNT=<kubernetes-service-account>
```

### Cleanup

`run-gke.sh` uninstalls each release with `helm uninstall --cascade foreground
--wait --timeout 10m`, so its JobSet, Jobs and pods are gone when the uninstall
returns. It does so as each release completes or fails, and for every remaining
release (concurrently) when `--deadline-seconds` passes (default `84600` s =
23.5 h) or on `SIGINT`/`SIGTERM` (exit codes 130/143), printing the pod logs
first; further signals do not interrupt that cleanup. Uninstall errors are
logged, not hidden. Release records live in ConfigMaps (`HELM_DRIVER` defaults
to `configmap`). After a hard kill, verify that no releases, JobSets, or
temporary `ssb-<gpu|tpu>-*` buckets remain:

```bash
HELM_DRIVER=configmap helm list --kube-context <context> -n <namespace>
kubectl --context <context> -n <namespace> get jobsets
gcloud storage buckets list --project <bucket-project> --filter='name:ssb-*'
```
