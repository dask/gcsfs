#!/usr/bin/env bash
set -euo pipefail

# Store Helm release metadata in ConfigMaps by default so namespaces whose RBAC
# withholds Secrets work out of the box.
export HELM_DRIVER="${HELM_DRIVER:-configmap}"

usage() {
  cat <<'EOF'
Usage: run-gke.sh --accelerator gpu|tpu --kube-context CTX --project PROJECT \
  --location LOCATION --zone ZONE --group GROUP --results-uri URI [options]

Required:
  --accelerator gpu|tpu     Target accelerator type
  --kube-context CTX        kubectl context for the target GKE cluster
  --project PROJECT         GCP project for temporary per-case buckets
  --location LOCATION       GCS region for temporary buckets (e.g. us-central1)
  --zone ZONE               GCE zone for zonal/cache buckets and zone pinning
  --group GROUP             Subsystem benchmark group, e.g. checkpointing/pytorch_save
  --results-uri URI         GCS URI prefix for uploaded results
  --service-account KSA     Kubernetes service account for the pods (Workload Identity);
                            required on TPU, GPU defaults to the namespace's default

Optional:
  --namespace NS            Kubernetes namespace (default: default)
  --branch BRANCH           Branch label in upload path (default: local git branch)
  --run-id UUID             Run/build UUID in upload path (default: random uuid4)
  --filter EXPR             pytest -k filter expression
  --sweep-axes AXES         Whitespace-separated sweep axes
  --bucket-type TYPE        Storage tier (default: regional)
  --model-id ID             Override model ID
  --parallel-upload BOOL    Turn gcsfs parallel upload on (true) or off (false) for the run
  --bucket-prefix PREFIX    Override temporary per-case bucket prefix
  --repo URL                Git repo URL cloned by pods (default: origin HTTPS URL)
  --commit SHA              Commit SHA or branch cloned by pods (default: HEAD); must be
                            fetchable from --repo (checked before queueing)
  --requirements SPECS      Whitespace-separated pip requirements installed last
  --require-amplification   Require Cloud Monitoring read-amplification metrics
  --priority PRIO           TPU Kueue priority class (default: low)
  --duration MINUTES        TPU declared-duration-minutes (default: 180)
  --tpu-placement-policy P  Optional placement policy for multi-node TPU releases
  --queue-name NAME         Optional Kueue LocalQueue label (kueue.x-k8s.io/queue-name)
  --max-cases-per-release N Override the TPU release batch size (exact case IDs)
  --deadline-seconds S      Overall queueing + execution deadline in seconds (default: 84600)
  --build-id ID             Label value for gcsfs-ssb/build-id (default: run ID)
  --infra-prefix PREFIX     Label value for gcsfs-ssb/infra-prefix
  --dry-run                 Print helm install commands without executing
  -h, --help                Show this help
EOF
}

# Hardware constant of the two supported targets (see helm_chart/values.yaml).
DEVICES_PER_NODE=8
# TPU releases are batched so each finishes within its declared duration
# (--duration, declared-duration-minutes): the shared queue suspends a workload
# whose runtime exceeds it. Set --duration no higher than the namespace's own
# limit. The setup reserve covers image pull, pip installs and model staging.
TPU_SETUP_RESERVE_MINUTES=30

ACCELERATOR=""
KUBE_CONTEXT=""
PROJECT=""
LOCATION=""
ZONE=""
GROUP=""
RESULTS_URI=""
SERVICE_ACCOUNT=""
NAMESPACE="default"
BRANCH=""
RUN_ID=""
FILTER=""
SWEEP_AXES=""
BUCKET_TYPE="regional"
MODEL_ID=""
PARALLEL_UPLOAD=""
BUCKET_PREFIX=""
GCSFS_REPO=""
GCSFS_COMMIT=""
REQUIREMENTS=""
REQUIRE_AMPLIFICATION="false"
TPU_PRIORITY="low"
TPU_DURATION="180"
TPU_PLACEMENT_POLICY=""
QUEUE_NAME=""
MAX_CASES_PER_RELEASE=""
DEADLINE_SECONDS="84600"
BUILD_ID_LABEL=""
INFRA_PREFIX_LABEL=""
DRY_RUN=0

require_arg() {
  if [[ "$2" -lt 2 ]]; then
    echo "ERROR: $1 requires a value" >&2
    usage >&2
    exit 2
  fi
}

helm_escape() {
  local s="$1"
  s="${s//\\/\\\\}"
  s="${s//,/\\,}"
  s="${s//\{/\\\{}"
  s="${s//\}/\\\}}"
  printf '%s' "$s"
}

validate_positive_int() {
  local flag="$1"
  local val="$2"
  if ! [[ "$val" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: ${flag} must be a positive integer, got '${val}'" >&2
    exit 2
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --accelerator) require_arg "$1" "$#"; ACCELERATOR="$2"; shift 2 ;;
    --kube-context) require_arg "$1" "$#"; KUBE_CONTEXT="$2"; shift 2 ;;
    --project) require_arg "$1" "$#"; PROJECT="$2"; shift 2 ;;
    --location) require_arg "$1" "$#"; LOCATION="$2"; shift 2 ;;
    --zone) require_arg "$1" "$#"; ZONE="$2"; shift 2 ;;
    --group) require_arg "$1" "$#"; GROUP="$2"; shift 2 ;;
    --results-uri) require_arg "$1" "$#"; RESULTS_URI="$2"; shift 2 ;;
    --service-account) require_arg "$1" "$#"; SERVICE_ACCOUNT="$2"; shift 2 ;;
    --namespace) require_arg "$1" "$#"; NAMESPACE="$2"; shift 2 ;;
    --branch) require_arg "$1" "$#"; BRANCH="$2"; shift 2 ;;
    --run-id) require_arg "$1" "$#"; RUN_ID="$2"; shift 2 ;;
    --filter) require_arg "$1" "$#"; FILTER="$2"; shift 2 ;;
    --sweep-axes) require_arg "$1" "$#"; SWEEP_AXES="$2"; shift 2 ;;
    --bucket-type) require_arg "$1" "$#"; BUCKET_TYPE="$2"; shift 2 ;;
    --model-id) require_arg "$1" "$#"; MODEL_ID="$2"; shift 2 ;;
    --parallel-upload) require_arg "$1" "$#"; PARALLEL_UPLOAD="$2"; shift 2 ;;
    --bucket-prefix) require_arg "$1" "$#"; BUCKET_PREFIX="$2"; shift 2 ;;
    --repo) require_arg "$1" "$#"; GCSFS_REPO="$2"; shift 2 ;;
    --commit) require_arg "$1" "$#"; GCSFS_COMMIT="$2"; shift 2 ;;
    --requirements) require_arg "$1" "$#"; REQUIREMENTS="$2"; shift 2 ;;
    --require-amplification) REQUIRE_AMPLIFICATION="true"; shift ;;
    --priority) require_arg "$1" "$#"; TPU_PRIORITY="$2"; shift 2 ;;
    --duration) require_arg "$1" "$#"; TPU_DURATION="$2"; shift 2 ;;
    --tpu-placement-policy) require_arg "$1" "$#"; TPU_PLACEMENT_POLICY="$2"; shift 2 ;;
    --queue-name) require_arg "$1" "$#"; QUEUE_NAME="$2"; shift 2 ;;
    --max-cases-per-release) require_arg "$1" "$#"; MAX_CASES_PER_RELEASE="$2"; shift 2 ;;
    --deadline-seconds) require_arg "$1" "$#"; DEADLINE_SECONDS="$2"; shift 2 ;;
    --build-id) require_arg "$1" "$#"; BUILD_ID_LABEL="$2"; shift 2 ;;
    --infra-prefix) require_arg "$1" "$#"; INFRA_PREFIX_LABEL="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

check_required() {
  local flag="$1"
  local val="$2"
  if [[ -z "$val" ]]; then
    echo "ERROR: ${flag} is required" >&2
    usage >&2
    exit 2
  fi
}

check_required "--accelerator" "$ACCELERATOR"
check_required "--kube-context" "$KUBE_CONTEXT"
check_required "--project" "$PROJECT"
check_required "--location" "$LOCATION"
check_required "--zone" "$ZONE"
check_required "--group" "$GROUP"
check_required "--results-uri" "$RESULTS_URI"

case "$ACCELERATOR" in
  gpu) DEVICE_FLAG="cuda" ;;
  tpu)
    DEVICE_FLAG="tpu"
    check_required "--service-account" "$SERVICE_ACCOUNT"
    if [[ "$GROUP" == "checkpointing/pytorch_lightning" ]]; then
      echo "ERROR: ${GROUP} is not supported on TPU (Lightning has no TorchTPU strategy)" >&2
      exit 2
    fi
    ;;
  *)
    echo "ERROR: --accelerator must be 'gpu' or 'tpu', got '$ACCELERATOR'" >&2
    exit 2
    ;;
esac

# These feed the arithmetic below; the chart validates the remaining values.
validate_positive_int "--duration" "$TPU_DURATION"
validate_positive_int "--deadline-seconds" "$DEADLINE_SECONDS"
if [[ -n "$MAX_CASES_PER_RELEASE" ]]; then
  validate_positive_int "--max-cases-per-release" "$MAX_CASES_PER_RELEASE"
fi

abbreviate_group() {
  local grp="$1"
  local n="$2"
  case "$grp" in
    dataloading/huggingface_datasets) printf 'hf' ;;
    dataloading/ray_data) printf 'raydata' ;;
    dataloading/webdataset) printf 'wds' ;;
    checkpointing/pytorch_save) printf 'save' ;;
    checkpointing/pytorch_load) printf 'load' ;;
    checkpointing/pytorch_reshard) printf 'rshd' ;;
    checkpointing/pytorch_lightning) printf 'pl' ;;
    checkpointing/ray_pytorch) printf 'raypt' ;;
    *)
      # Cap slug so ssb-<abbr>-<n>n- leaves >= 4 suffix chars within 20 (TPU limit).
      local max_len=$((9 - ${#n}))
      (( max_len < 1 )) && max_len=1
      local slug
      slug=$(printf '%s' "${grp##*/}" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9')
      slug="${slug:0:$max_len}"
      printf '%s' "${slug:-grp}"
      ;;
  esac
}

# Per-case TPU time budget in minutes, from measured single-host tpu7x case
# times (pytorch_load ws8 about 16 min, pytorch_reshard about 20 min, others
# under 10 min) plus headroom.
case_budget_minutes() {
  case "$1" in
    checkpointing/pytorch_load) printf '25' ;;
    checkpointing/pytorch_reshard) printf '30' ;;
    *) printf '15' ;;
  esac
}

rand_hex() {
  od -An -N16 -tx1 /dev/urandom | tr -d ' \n'
}

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)
CHART_DIR="${REPO_ROOT}/cloudbuild/subsystembenchmarks/helm_chart"

if [[ -z "$GCSFS_REPO" ]]; then
  raw_url=$(git -C "$REPO_ROOT" remote get-url origin 2>/dev/null || echo "https://github.com/fsspec/gcsfs.git")
  if [[ "$raw_url" == git@github.com:* ]]; then
    GCSFS_REPO="https://github.com/${raw_url#git@github.com:}"
  else
    GCSFS_REPO="$raw_url"
  fi
fi
if [[ -z "$GCSFS_COMMIT" ]]; then
  GCSFS_COMMIT=$(git -C "$REPO_ROOT" rev-parse HEAD)
fi
# Pods fetch GCSFS_COMMIT by exact ref; GitHub rejects abbreviated SHAs and
# unpushed commits, which would only fail inside the pod after the Kueue
# wait. Expand an abbreviated SHA locally, then prove the fetch works.
if [[ "$GCSFS_COMMIT" =~ ^[0-9a-fA-F]{7,39}$ ]]; then
  if full_sha=$(git -C "$REPO_ROOT" rev-parse --verify --quiet "${GCSFS_COMMIT}^{commit}"); then
    GCSFS_COMMIT="$full_sha"
  fi
fi
commit_is_fetchable() {
  local probe rc=0
  probe=$(mktemp -d)
  git -C "$probe" init -q \
    && timeout 300 git -C "$probe" fetch -q --depth 1 --filter=tree:0 -- \
      "$GCSFS_REPO" "$GCSFS_COMMIT" >/dev/null 2>&1 || rc=$?
  rm -rf "$probe"
  return "$rc"
}
# Unit tests have no network.
if [[ "${SSB_TEST_MODE:-0}" != "1" ]] && ! commit_is_fetchable; then
  echo "ERROR: pods cannot fetch --commit ${GCSFS_COMMIT} from --repo ${GCSFS_REPO};" \
    "push it and pass a full SHA or a branch" >&2
  exit 2
fi
if [[ -z "$BRANCH" ]]; then
  BRANCH=$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD 2>/dev/null || echo "detached")
fi
BRANCH=$(printf '%s' "$BRANCH" | tr -c 'a-zA-Z0-9_.-' '-')
if [[ -z "$RUN_ID" ]]; then
  RUN_ID=$(python3 -c 'import uuid; print(uuid.uuid4())')
fi
BUILD_ID="${BUILD_ID_LABEL:-${RUN_ID}}"

# One release per node count on GPU; on TPU, batches sized for the queue limit.
BATCH_SIZE=0
if [[ -n "$MAX_CASES_PER_RELEASE" ]]; then
  BATCH_SIZE="$MAX_CASES_PER_RELEASE"
elif [[ "$ACCELERATOR" == "tpu" ]]; then
  BATCH_SIZE=$(( (TPU_DURATION - TPU_SETUP_RESERVE_MINUTES) / $(case_budget_minutes "$GROUP") ))
  (( BATCH_SIZE < 1 )) && BATCH_SIZE=1
fi

PY="${SSB_PYTHON:-python3}"
LIST_ARGS=(
  -m gcsfs.tests.perf.subsystembenchmarks.run
  --list-cases
  --group "$GROUP"
  --devices-per-node "$DEVICES_PER_NODE"
  --device "$DEVICE_FLAG"
  --bucket-type "$BUCKET_TYPE"
)
if [[ -n "$FILTER" ]]; then
  LIST_ARGS+=(--filter "$FILTER")
fi
if [[ -n "$SWEEP_AXES" ]]; then
  LIST_ARGS+=(--sweep-axes "$SWEEP_AXES")
fi
if [[ -n "$MODEL_ID" ]]; then
  LIST_ARGS+=(--model-id "$MODEL_ID")
fi
# The switch changes which cases a run builds, so the plan needs it too.
if [[ -n "$PARALLEL_UPLOAD" ]]; then
  LIST_ARGS+=(--parallel-upload "$PARALLEL_UPLOAD")
fi

CASES_JSON=$(cd "$REPO_ROOT" && PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}" "$PY" "${LIST_ARGS[@]}") || {
  echo "ERROR: listing cases for group=${GROUP} failed" >&2
  exit 1
}

# One "<nodes>\t<space-separated exact case IDs, or empty for all>" line per release.
PLAN_TSV=$(python3 - "$CASES_JSON" "$BATCH_SIZE" <<'PY'
import json
import sys
from collections import defaultdict

by_nodes = defaultdict(list)
for entry in json.loads(sys.argv[1]):
    by_nodes[int(entry["nodes"])].append(str(entry["id"]))
batch = int(sys.argv[2])
for n in sorted(by_nodes):
    ids = by_nodes[n]
    if batch == 0:
        print(f"{n}\t")
        continue
    for i in range(0, len(ids), batch):
        print(f"{n}\t{' '.join(ids[i : i + batch])}")
PY
) || {
  echo "ERROR: could not build the release plan from --list-cases output" >&2
  exit 1
}
if [[ -z "$PLAN_TSV" ]]; then
  echo "ERROR: no runnable cases for group=${GROUP} on accelerator=${ACCELERATOR}" >&2
  exit 1
fi
PLAN_NODES=()
PLAN_CASES=()
while IFS=$'\t' read -r p_nodes p_cases; do
  PLAN_NODES+=("$p_nodes")
  PLAN_CASES+=("$p_cases")
done <<< "$PLAN_TSV"

build_helm_cmd() {
  local release="$1"
  local n="$2"
  local cases_str="$3"
  local bprefix="$4"
  local deadline="$5"
  HELM_CMD=(
    helm install "$release" "$CHART_DIR"
    --kube-context "$KUBE_CONTEXT"
    --namespace "$NAMESPACE"
    --set-string "accelerator=$(helm_escape "${ACCELERATOR}")"
    --set "nodes=${n}"
    --set "activeDeadlineSeconds=${deadline}"
    --set-string "group=$(helm_escape "${GROUP}")"
    --set-string "filter=$(helm_escape "${FILTER}")"
    --set-string "cases=$(helm_escape "${cases_str}")"
    --set-string "sweepAxes=$(helm_escape "${SWEEP_AXES}")"
    --set-string "requirements=$(helm_escape "${REQUIREMENTS}")"
    --set-string "bucketPrefix=$(helm_escape "${bprefix}")"
    --set-string "project=$(helm_escape "${PROJECT}")"
    --set-string "location=$(helm_escape "${LOCATION}")"
    --set-string "bucketType=$(helm_escape "${BUCKET_TYPE}")"
    --set-string "zone=$(helm_escape "${ZONE}")"
    --set-string "modelId=$(helm_escape "${MODEL_ID}")"
    --set-string "parallelUpload=$(helm_escape "${PARALLEL_UPLOAD}")"
    --set-string "resultsUri=$(helm_escape "${RESULTS_URI}")"
    --set-string "resultsBranch=$(helm_escape "${BRANCH}")"
    --set-string "runId=$(helm_escape "${RUN_ID}")"
    --set "requireAmplification=${REQUIRE_AMPLIFICATION}"
    --set-string "buildId=$(helm_escape "${BUILD_ID}")"
    --set-string "infraPrefix=$(helm_escape "${INFRA_PREFIX_LABEL}")"
    --set-string "gcsfsRepo=$(helm_escape "${GCSFS_REPO}")"
    --set-string "gcsfsCommit=$(helm_escape "${GCSFS_COMMIT}")"
  )
  if [[ -n "$SERVICE_ACCOUNT" ]]; then
    HELM_CMD+=(--set-string "serviceAccount=$(helm_escape "${SERVICE_ACCOUNT}")")
  fi
  if [[ "$ACCELERATOR" == "tpu" ]]; then
    HELM_CMD+=(
      --set-string "tpu.priority=$(helm_escape "${TPU_PRIORITY}")"
      --set "tpu.durationMinutes=${TPU_DURATION}"
    )
    if [[ "$n" -gt 1 && -n "$TPU_PLACEMENT_POLICY" ]]; then
      HELM_CMD+=(--set-string "tpu.multiNodePlacementPolicy=$(helm_escape "${TPU_PLACEMENT_POLICY}")")
    fi
  fi
  if [[ -n "$QUEUE_NAME" ]]; then
    HELM_CMD+=(--set-string "kueueQueue=$(helm_escape "${QUEUE_NAME}")")
  fi
}

# Sets RELEASE (ssb-<abbr>-<n>n-<hex>, exactly 20 chars when the slug allows) and
# BPREFIX. The random suffix uses the whole TPU name budget to avoid collisions.
name_release() {
  local n="$1" prefix hex
  prefix="ssb-$(abbreviate_group "$GROUP" "$n")-${n}n-"
  hex=$(rand_hex)
  RELEASE="${prefix}${hex:0:$((20 - ${#prefix}))}"
  BPREFIX="${BUCKET_PREFIX:-ssb-${ACCELERATOR}-${hex:0:8}}"
}


if [[ "$DRY_RUN" -eq 1 ]]; then
  for idx in "${!PLAN_NODES[@]}"; do
    name_release "${PLAN_NODES[$idx]}"
    build_helm_cmd "$RELEASE" "${PLAN_NODES[$idx]}" "${PLAN_CASES[$idx]}" "$BPREFIX" "$DEADLINE_SECONDS"
    printf '%q ' "${HELM_CMD[@]}"
    printf '\n'
  done
  exit 0
fi

kube() {
  kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" "$@"
}

print_release_logs() {
  local rel="$1"
  local n="$2"
  local all_pods="$3"
  local max_idx=0
  if [[ "$all_pods" -eq 1 ]]; then
    max_idx=$((n - 1))
  fi
  local pod_idx
  for ((pod_idx = 0; pod_idx <= max_idx; pod_idx++)); do
    echo "=== Logs from ${rel} pod ${pod_idx} ==="
    kube logs \
      -l "jobset.sigs.k8s.io/jobset-name=${rel},batch.kubernetes.io/job-completion-index=${pod_idx}" \
      --tail=-1 || echo "WARNING: could not fetch logs for ${rel} pod ${pod_idx}" >&2
  done
}

# Foreground cascade + --wait: the JobSet, its Jobs and pods are gone before the
# uninstall returns (TPU clusters require zero pods before resubmitting).
uninstall_release() {
  local rel="$1"
  echo "Uninstalling Helm release ${rel}..."
  helm uninstall "$rel" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" \
    --cascade foreground --wait --timeout 10m \
    || echo "WARNING: helm uninstall ${rel} failed (see above); delete it manually" >&2
}

# A failed install may be a name collision with another build's release, so only
# uninstall a release whose recorded buildId is ours.
release_is_ours() {
  local rel="$1" owner
  owner=$(helm get values "$rel" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" -o json \
    | python3 -c 'import json, sys; print((json.loads(sys.stdin.read() or "{}") or {}).get("buildId", ""))') \
    || return 1
  [[ "$owner" == "$BUILD_ID" ]]
}

# Releases installed by this run and not yet uninstalled, with their node counts.
ACTIVE=()
declare -A NODES_OF=()
declare -A SEEN=()
declare -A REQUEUED=()

remove_active() {
  local rel="$1" kept=() r
  for r in "${ACTIVE[@]}"; do
    [[ "$r" == "$rel" ]] || kept+=("$r")
  done
  ACTIVE=("${kept[@]}")
}

# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup_active() {
  local rel
  # A second Ctrl-C or SIGTERM must not abort cleanup and leak the releases;
  # the helm uninstalls started below inherit the ignored signals too.
  trap '' INT TERM
  if (( ${#ACTIVE[@]} == 0 )); then
    return
  fi
  for rel in "${ACTIVE[@]}"; do
    print_release_logs "$rel" "${NODES_OF[$rel]}" 1
  done
  # Concurrent foreground uninstalls keep cleanup within one --timeout.
  for rel in "${ACTIVE[@]}"; do
    uninstall_release "$rel" &
  done
  wait
  ACTIVE=()
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup_active EXIT

# Polls one release once and sets RELEASE_STATE to pending, completed or failed.
# Suspended (queued) and Kueue requeues after preemption or the pods-ready
# timeout are pending. A deactivated Kueue Workload (retries exhausted or the
# queue time limit) or a JobSet deleted after it was seen is failed.
poll_release() {
  local rel="$1" out uid cond workloads
  RELEASE_STATE=pending
  if ! out=$(kube get jobset "$rel" --ignore-not-found \
    -o jsonpath='{.metadata.uid}{"\t"}{range .status.conditions[*]}{.type}={.status} {end}'); then
    echo "WARNING: could not read JobSet ${rel} (see above); retrying" >&2
    return
  fi
  if [[ -z "$out" ]]; then
    if [[ -n "${SEEN[$rel]:-}" ]]; then
      echo "ERROR: JobSet ${rel} was deleted before it finished" >&2
      RELEASE_STATE=failed
    fi
    return
  fi
  SEEN[$rel]=1
  uid="${out%%$'\t'*}"
  cond="${out#*$'\t'}"
  if [[ "$cond" == *"Completed=True"* ]]; then
    RELEASE_STATE=completed
    return
  elif [[ "$cond" == *"Failed=True"* ]]; then
    RELEASE_STATE=failed
    return
  fi
  if [[ "$ACCELERATOR" == "tpu" || -n "$QUEUE_NAME" ]]; then
    if workloads=$(kube get workloads -l "kueue.x-k8s.io/job-uid=${uid}" \
      -o jsonpath='{range .items[*]}active={.spec.active} {range .status.conditions[*]}{.type}={.status} {end}{"\n"}{end}'); then
      if [[ "$workloads" == *"active=false"* ]]; then
        echo "ERROR: Kueue deactivated the workload of ${rel}: ${workloads}" >&2
        RELEASE_STATE=failed
      elif [[ "$workloads" == *"Evicted=True"* && -z "${REQUEUED[$rel]:-}" ]]; then
        REQUEUED[$rel]=1
        echo "Kueue evicted ${rel} and requeued it; waiting for readmission: ${workloads}"
      fi
    else
      echo "WARNING: could not read the Kueue workload of ${rel} (see above)" >&2
    fi
  fi
}

OVERALL_RC=0
DEADLINE_EPOCH=$(( $(date +%s) + DEADLINE_SECONDS ))
# Install every release up front: Kueue queues them together and admits each as
# capacity frees, so the run's deadline bounds the slowest one rather than the
# sum of serial queue waits. The pool does not need Ready nodes beforehand.
for idx in "${!PLAN_NODES[@]}"; do
  n="${PLAN_NODES[$idx]}"
  remaining=$(( DEADLINE_EPOCH - $(date +%s) ))
  # activeDeadlineSeconds must be positive; the EXIT trap reaps what is installed.
  if (( remaining <= 0 )); then
    echo "ERROR: Deadline (${DEADLINE_SECONDS}s) exceeded before launching remaining releases (${idx}/${#PLAN_NODES[@]} installed)." >&2
    exit 1
  fi
  name_release "$n"
  build_helm_cmd "$RELEASE" "$n" "${PLAN_CASES[$idx]}" "$BPREFIX" "$remaining"
  ACTIVE+=("$RELEASE")
  NODES_OF[$RELEASE]="$n"
  if ! "${HELM_CMD[@]}"; then
    echo "ERROR: helm install failed for ${RELEASE}" >&2
    remove_active "$RELEASE"
    if release_is_ours "$RELEASE"; then
      uninstall_release "$RELEASE"
    fi
    OVERALL_RC=1
  fi
done

if (( ${#ACTIVE[@]} > 0 )); then
  echo "Waiting for JobSet(s) ${ACTIVE[*]} (${KUBE_CONTEXT}, ns=${NAMESPACE})..."
fi
poll="${SSB_POLL_SECONDS:-10}"
# Never poll shared API servers in a tight loop; sub-second polls are for tests.
if [[ "${SSB_TEST_MODE:-0}" != "1" ]] && ! [[ "$poll" =~ ^[1-9][0-9]*$ ]]; then
  poll=1
fi
while (( ${#ACTIVE[@]} > 0 )); do
  for rel in "${ACTIVE[@]}"; do
    poll_release "$rel"
    case "$RELEASE_STATE" in
      completed)
        echo "JobSet ${rel} completed."
        print_release_logs "$rel" "${NODES_OF[$rel]}" 0
        ;;
      failed)
        echo "JobSet ${rel} failed." >&2
        print_release_logs "$rel" "${NODES_OF[$rel]}" 1
        OVERALL_RC=1
        ;;
      *) continue ;;
    esac
    # Stay in ACTIVE until uninstalled, so an interrupted uninstall is retried
    # by the EXIT trap.
    uninstall_release "$rel"
    remove_active "$rel"
  done
  (( ${#ACTIVE[@]} > 0 )) || break
  if (( $(date +%s) >= DEADLINE_EPOCH )); then
    echo "ERROR: Deadline (${DEADLINE_SECONDS}s) exceeded with release(s) still active: ${ACTIVE[*]}" >&2
    kube get workloads || true
    kube get pods,events || true
    exit 1
  fi
  if [[ "$poll" == "0" ]]; then
    sleep 0.05
  else
    sleep "$poll"
  fi
done

exit "$OVERALL_RC"
