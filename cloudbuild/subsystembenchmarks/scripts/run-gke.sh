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
  --service-account KSA     Kubernetes service account for TPU pods (TPU only)

Optional:
  --namespace NS            Kubernetes namespace (default: default)
  --branch BRANCH           Branch label in upload path (default: local git branch)
  --run-id UUID             Run/build UUID in upload path (default: random uuid4)
  --filter EXPR             pytest -k filter expression
  --sweep-axes AXES         Whitespace-separated sweep axes
  --bucket-type TYPE        Storage tier (default: regional)
  --model-id ID             Override model ID
  --bucket-prefix PREFIX    Override temporary per-case bucket prefix
  --repo URL                Git repo URL cloned by pods (default: origin HTTPS URL)
  --commit SHA              Full commit SHA or branch cloned by pods (default: HEAD)
  --requirements SPECS      Whitespace-separated pip requirements installed last
  --require-amplification   Require Cloud Monitoring read-amplification metrics
  --priority PRIO           TPU Kueue priority class (default: low)
  --duration MINUTES        TPU declared-duration-minutes (default: 180)
  --tpu-placement-policy P  Optional placement policy for multi-node TPU releases
  --queue-name NAME         Optional Kueue LocalQueue label (kueue.x-k8s.io/queue-name)
  --max-cases-per-release N Override the TPU release batch size (exact case IDs)
  --deadline-seconds S      Overall queueing + execution deadline in seconds (default: 16200)
  --build-id ID             Label value for gcsfs-ssb/build-id (default: run ID)
  --infra-prefix PREFIX     Label value for gcsfs-ssb/infra-prefix
  --dry-run                 Print helm install commands without executing
  -h, --help                Show this help
EOF
}

# Hardware constants of the two supported targets (see helm_chart/values.yaml).
DEVICES_PER_NODE=8
GPU_MACHINE_TYPE="a3-ultragpu-8g"
# TPU releases are batched so each stays under the queue's time limit,
# min(180, 1.5 x declared duration) minutes counted from admission. The setup
# reserve covers node provisioning, image pull and pip installs; the per-case
# budget is a conservative estimate for one benchmark case.
TPU_QUEUE_LIMIT_MINUTES=180
TPU_SETUP_RESERVE_MINUTES=30
TPU_CASE_BUDGET_MINUTES=15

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
DEADLINE_SECONDS="16200"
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
  limit=$((TPU_DURATION * 3 / 2))
  (( limit > TPU_QUEUE_LIMIT_MINUTES )) && limit=$TPU_QUEUE_LIMIT_MINUTES
  BATCH_SIZE=$(( (limit - TPU_SETUP_RESERVE_MINUTES) / TPU_CASE_BUDGET_MINUTES ))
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
    --set-string "resultsUri=$(helm_escape "${RESULTS_URI}")"
    --set-string "resultsBranch=$(helm_escape "${BRANCH}")"
    --set-string "runId=$(helm_escape "${RUN_ID}")"
    --set "requireAmplification=${REQUIRE_AMPLIFICATION}"
    --set-string "buildId=$(helm_escape "${BUILD_ID}")"
    --set-string "infraPrefix=$(helm_escape "${INFRA_PREFIX_LABEL}")"
    --set-string "gcsfsRepo=$(helm_escape "${GCSFS_REPO}")"
    --set-string "gcsfsCommit=$(helm_escape "${GCSFS_COMMIT}")"
  )
  if [[ "$ACCELERATOR" == "tpu" ]]; then
    HELM_CMD+=(
      --set-string "tpu.serviceAccount=$(helm_escape "${SERVICE_ACCOUNT}")"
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

DEADLINE_EPOCH=$(( $(date +%s) + DEADLINE_SECONDS ))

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
# next release is installed (TPU clusters require zero pods before resubmitting).
uninstall_release() {
  local rel="$1"
  echo "Uninstalling Helm release ${rel}..."
  helm uninstall "$rel" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" \
    --cascade foreground --wait --timeout 15m \
    || echo "WARNING: helm uninstall ${rel} failed (see above); delete it manually" >&2
}

# A failed install may be a name collision with another build's release, so only
# uninstall a release whose recorded buildId is ours.
release_is_ours() {
  local rel="$1" owner
  owner=$(helm get values "$rel" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" -o json \
    | python3 -c 'import json, sys; print((json.load(sys.stdin) or {}).get("buildId", ""))') || return 1
  [[ "$owner" == "$BUILD_ID" ]]
}

ACTIVE_RELEASE=""
ACTIVE_NODES=0
# shellcheck disable=SC2329  # invoked by the EXIT trap
cleanup_active() {
  if [[ -n "$ACTIVE_RELEASE" ]]; then
    print_release_logs "$ACTIVE_RELEASE" "$ACTIVE_NODES" 1
    uninstall_release "$ACTIVE_RELEASE"
    ACTIVE_RELEASE=""
  fi
}
trap 'exit 130' INT
trap 'exit 143' TERM
trap cleanup_active EXIT

# Fails when fewer Ready A3 Ultra nodes exist than the release needs; the GPU
# pool does not autoscale, so the release would stay Pending until the deadline.
check_gpu_capacity() {
  local n="$1" ready
  ready=$(kubectl --context "$KUBE_CONTEXT" get nodes \
    -l "node.kubernetes.io/instance-type=${GPU_MACHINE_TYPE}" \
    -o jsonpath='{range .items[*]}{range .status.conditions[?(@.type=="Ready")]}{.status}{"\n"}{end}{end}') || return 1
  ready=$(grep -c '^True$' <<< "$ready" || true)
  if (( ready < n )); then
    echo "ERROR: ${ready} Ready ${GPU_MACHINE_TYPE} node(s), but the release needs ${n}" >&2
    return 1
  fi
}

# Polls the active release and sets RELEASE_STATE to completed, failed or
# deadline. A Kueue Workload that was deactivated or evicted (e.g. by a queue
# time limit), or a JobSet deleted after it was seen, counts as failed.
# Suspended alone is the normal queued state.
wait_for_release() {
  local rel="$1" seen=0 out uid cond workloads
  local poll="${SSB_POLL_SECONDS:-10}"
  RELEASE_STATE=""
  while :; do
    if out=$(kube get jobset "$rel" --ignore-not-found \
      -o jsonpath='{.metadata.uid}{"\t"}{range .status.conditions[*]}{.type}={.status} {end}'); then
      if [[ -z "$out" ]]; then
        if (( seen )); then
          echo "ERROR: JobSet ${rel} was deleted before it finished" >&2
          RELEASE_STATE=failed
          return
        fi
      else
        seen=1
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
            if [[ "$workloads" == *"active=false"* || "$workloads" == *"Evicted=True"* ]]; then
              echo "ERROR: Kueue deactivated or evicted the workload of ${rel}: ${workloads}" >&2
              RELEASE_STATE=failed
              return
            fi
          else
            echo "WARNING: could not read the Kueue workload of ${rel} (see above)" >&2
          fi
        fi
      fi
    else
      echo "WARNING: could not read JobSet ${rel} (see above); retrying" >&2
    fi
    if (( $(date +%s) >= DEADLINE_EPOCH )); then
      RELEASE_STATE=deadline
      return
    fi
    if [[ "$poll" == "0" ]]; then
      sleep 0.05
    else
      sleep "$poll"
    fi
  done
}

OVERALL_RC=0
for idx in "${!PLAN_NODES[@]}"; do
  n="${PLAN_NODES[$idx]}"
  remaining=$(( DEADLINE_EPOCH - $(date +%s) ))
  if (( remaining <= 0 )); then
    echo "ERROR: Deadline (${DEADLINE_SECONDS}s) exceeded before launching remaining releases (${idx}/${#PLAN_NODES[@]} launched)." >&2
    exit 1
  fi
  if [[ "$ACCELERATOR" == "gpu" ]] && ! check_gpu_capacity "$n"; then
    OVERALL_RC=1
    continue
  fi
  name_release "$n"
  build_helm_cmd "$RELEASE" "$n" "${PLAN_CASES[$idx]}" "$BPREFIX" "$remaining"
  ACTIVE_RELEASE="$RELEASE"
  ACTIVE_NODES="$n"
  if ! "${HELM_CMD[@]}"; then
    echo "ERROR: helm install failed for ${RELEASE}" >&2
    ACTIVE_RELEASE=""
    if release_is_ours "$RELEASE"; then
      uninstall_release "$RELEASE"
    fi
    OVERALL_RC=1
    continue
  fi
  echo "Waiting for JobSet ${RELEASE} (${KUBE_CONTEXT}, ns=${NAMESPACE})..."
  wait_for_release "$RELEASE"
  case "$RELEASE_STATE" in
    completed)
      echo "JobSet ${RELEASE} completed."
      print_release_logs "$RELEASE" "$n" 0
      ;;
    failed)
      echo "JobSet ${RELEASE} failed." >&2
      print_release_logs "$RELEASE" "$n" 1
      OVERALL_RC=1
      ;;
    deadline)
      echo "ERROR: Deadline (${DEADLINE_SECONDS}s) exceeded while ${RELEASE} was active" >&2
      kube get workloads || true
      kube get pods,events || true
      exit 1
      ;;
  esac
  ACTIVE_RELEASE=""
  uninstall_release "$RELEASE"
done

exit "$OVERALL_RC"
