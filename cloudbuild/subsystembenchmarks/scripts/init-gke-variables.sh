#!/usr/bin/env bash
# Validates the GKE pipeline's substitutions and writes the two env files the
# later steps source (subsystembenchmarks-gke-cloudbuild.yaml).
set -euo pipefail

BUILD_VARS_FILE="${1:-/workspace/build_vars.env}"
GKE_VARS_FILE="${2:-/workspace/gke_vars.env}"
# Recorded first: gke-run.sh derives the run deadline from the build start.
BUILD_START_EPOCH=$(date +%s)

ACC="${_ACCELERATOR:-}"
DNS_ENDPOINT="${_GKE_DNS_ENDPOINT:-false}"
NAMESPACE="${_GKE_NAMESPACE:-default}"
TPU_PRIO="${_TPU_PRIORITY:-low}"
TPU_DUR="${_TPU_DURATION:-180}"
REPO="${_GCSFS_REPO:-https://github.com/fsspec/gcsfs.git}"
MAX_CASES="${_MAX_CASES_PER_RELEASE:-}"
BUCKET_TYPE="${_BUCKET_TYPE:-regional}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

validate_pos_int() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "$1 must be a positive integer, got '$2'"
}

case "$ACC" in
  gpu|tpu) ;;
  *) fail "_ACCELERATOR must be gpu or tpu, got '${ACC}' (CPU runs use subsystembenchmarks-cloudbuild.yaml)" ;;
esac

SAFE_BRANCH=$(printf '%s' "${BRANCH_NAME:-}" | tr -c 'a-zA-Z0-9_.-' '-')
[[ -n "$SAFE_BRANCH" ]] || fail "BRANCH_NAME is not set"
[[ -n "${BUILD_ID:-}" ]] || fail "BUILD_ID is required"
[[ -n "${_INFRA_PREFIX:-}" ]] || fail "_INFRA_PREFIX is required"
[[ -n "${_GROUP:-}" ]] || fail "_GROUP is required"
[[ -n "${_ZONE:-}" ]] || fail "_ZONE is required"
[[ -n "${COMMIT_SHA:-}" ]] || fail "COMMIT_SHA must be non-empty so pods know what revision to clone"
RUN_SOURCE="${_RUN_SOURCE:-manual}"
case "$RUN_SOURCE" in
  manual|scheduled) ;;
  *) fail "unknown _RUN_SOURCE '${RUN_SOURCE}' (expected manual or scheduled)" ;;
esac
case "$BUCKET_TYPE" in
  regional|zonal|hns|rapid_cache_cold|rapid_cache_warm) ;;
  standard_rcu_z|standard_rcu_warm|standard_rcu_cold|hns_rcu_z|hns_rcu_warm|hns_rcu_cold) ;;
  *) fail "unknown _BUCKET_TYPE '${BUCKET_TYPE}'" ;;
esac
for req_var in _GKE_CLUSTER _GKE_CLUSTER_PROJECT _GKE_CLUSTER_LOCATION; do
  [[ -n "${!req_var:-}" ]] || fail "${req_var} is required"
done
case "$DNS_ENDPOINT" in
  true|false) ;;
  *) fail "_GKE_DNS_ENDPOINT must be true or false, got '${DNS_ENDPOINT}'" ;;
esac

if [[ "$ACC" == "gpu" ]]; then
  # Kueue manages the (long) wait for capacity; unqueued pods on a shared
  # cluster would take nodes Kueue counts as free.
  [[ -n "${_GKE_QUEUE:-}" ]] || fail "_GKE_QUEUE is required when _ACCELERATOR=gpu"
else
  [[ -n "${_GKE_SERVICE_ACCOUNT:-}" ]] || fail "_GKE_SERVICE_ACCOUNT is required when _ACCELERATOR=tpu"
  case "$TPU_PRIO" in
    medium|low|very-low) ;;
    *) fail "_TPU_PRIORITY must be medium, low, or very-low (got '${TPU_PRIO}')" ;;
  esac
  validate_pos_int "_TPU_DURATION" "$TPU_DUR"
  (( TPU_DUR <= 180 )) || fail "_TPU_DURATION must be at most 180 minutes, got '${TPU_DUR}'"
  if [[ "${_GROUP:-}" == "checkpointing/pytorch_lightning" ]]; then
    fail "_GROUP=${_GROUP} is not supported on TPU (Lightning has no TorchTPU strategy)"
  fi
fi
if [[ -n "$MAX_CASES" ]]; then
  validate_pos_int "_MAX_CASES_PER_RELEASE" "$MAX_CASES"
fi

ZONE="$_ZONE"
REGION="${ZONE%-*}"
loc="${_GKE_CLUSTER_LOCATION}"
if [[ "$loc" =~ ^[a-z]+-[a-z0-9]+-[a-z]$ ]]; then
  cluster_region="${loc%-*}"
else
  cluster_region="$loc"
fi
if [[ "$REGION" != "$cluster_region" ]]; then
  fail "_ZONE '${ZONE}' (region '${REGION}') does not match _GKE_CLUSTER_LOCATION '${loc}' (region '${cluster_region}')"
fi
# Zonal and cache bucket types pin pods to _ZONE, so the cluster must have
# matching accelerator node pools (or autoprovisioning) in _ZONE; cluster-level
# locations also include system-only zones where accelerator pods cannot land.
if [[ "$BUCKET_TYPE" == "zonal" || "$BUCKET_TYPE" == rapid_cache_* || "$BUCKET_TYPE" == *_rcu_* ]]; then
  if [[ "$ACC" == "gpu" ]]; then
    pool_filter='config.accelerators:*'
  else
    pool_filter='config.machineType:tpu*'
  fi
  pool_out=$(gcloud container node-pools list \
    --cluster "$_GKE_CLUSTER" \
    --project "$_GKE_CLUSTER_PROJECT" \
    --location "$_GKE_CLUSTER_LOCATION" \
    --filter "$pool_filter" \
    --format='value(locations.list(separator=";"))')
  nap_out=$(gcloud container clusters describe "$_GKE_CLUSTER" \
    --project "$_GKE_CLUSTER_PROJECT" \
    --location "$_GKE_CLUSTER_LOCATION" \
    --format='value(autoscaling.enableNodeAutoprovisioning,autoscaling.autoprovisioningLocations.list(separator=";"))')
  nap_enabled=""
  nap_locs=""
  IFS=$'\t' read -r nap_enabled nap_locs <<< "$nap_out" || true
  allowed_zones=";${pool_out//$'\n'/;};"
  if [[ "${nap_enabled,,}" == "true" && -n "$nap_locs" ]]; then
    allowed_zones+="${nap_locs};"
  fi
  if [[ "$allowed_zones" != *";${ZONE};"* ]]; then
    summary=$(printf '%s' "$allowed_zones" | tr ';' '\n' | awk 'NF && !seen[$0]++' | paste -sd ',' - | sed 's/,/, /g')
    fail "_ZONE '${ZONE}' is not a zone with ${ACC} nodes in ${_GKE_CLUSTER} (${summary:-none})"
  fi
fi

# Same bucket naming as the CPU pipeline, so its leaked-bucket reaper covers
# GKE runs that share the _INFRA_PREFIX.
BUCKET_PREFIX="${_INFRA_PREFIX}-${BUCKET_TYPE}-${BUILD_ID:0:8}"
RESULTS_BUCKET="${_INFRA_PREFIX}-run-results"

mkdir -p "$(dirname "$BUILD_VARS_FILE")" "$(dirname "$GKE_VARS_FILE")"
{
  printf 'export BRANCH_NAME=%q\n' "$SAFE_BRANCH"
  printf 'export RUN_ID=%q\n' "${BUILD_ID:-}"
  printf 'export COMMIT_SHA=%q\n' "$COMMIT_SHA"
  printf 'export GROUP=%q\n' "${_GROUP:-}"
  printf 'export BUCKET_TYPE=%q\n' "$BUCKET_TYPE"
  printf 'export PROJECT_ID=%q\n' "${PROJECT_ID:-}"
  printf 'export REGION=%q\n' "$REGION"
  printf 'export ZONE=%q\n' "$ZONE"
  printf 'export BUCKET_PREFIX=%q\n' "$BUCKET_PREFIX"
  printf 'export RESULTS_BUCKET=%q\n' "$RESULTS_BUCKET"
  printf 'export REQUIREMENTS_OVERRIDE=%q\n' "${_REQUIREMENTS:-}"
  printf 'export SWEEP_AXES=%q\n' "${_SWEEP_AXES:-}"
  printf 'export FILTER=%q\n' "${_FILTER:-}"
  printf 'export MODEL_ID=%q\n' "${_MODEL_ID:-}"
  printf 'export RUN_SOURCE=%q\n' "$RUN_SOURCE"
} > "$BUILD_VARS_FILE"
{
  printf 'export ACCELERATOR=%q\n' "$ACC"
  printf 'export BUILD_START_EPOCH=%q\n' "$BUILD_START_EPOCH"
  printf 'export GKE_CLUSTER=%q\n' "$_GKE_CLUSTER"
  printf 'export GKE_CLUSTER_PROJECT=%q\n' "$_GKE_CLUSTER_PROJECT"
  printf 'export GKE_CLUSTER_LOCATION=%q\n' "$_GKE_CLUSTER_LOCATION"
  printf 'export GKE_DNS_ENDPOINT=%q\n' "$DNS_ENDPOINT"
  printf 'export GKE_NAMESPACE=%q\n' "$NAMESPACE"
  printf 'export GKE_QUEUE=%q\n' "${_GKE_QUEUE:-}"
  printf 'export GKE_SERVICE_ACCOUNT=%q\n' "${_GKE_SERVICE_ACCOUNT:-}"
  printf 'export TPU_PRIORITY=%q\n' "$TPU_PRIO"
  printf 'export TPU_DURATION=%q\n' "$TPU_DUR"
  printf 'export TPU_PLACEMENT_POLICY=%q\n' "${_TPU_PLACEMENT_POLICY:-}"
  printf 'export MAX_CASES_PER_RELEASE=%q\n' "$MAX_CASES"
  printf 'export GCSFS_REPO=%q\n' "$REPO"
  printf 'export INFRA_PREFIX=%q\n' "$_INFRA_PREFIX"
} > "$GKE_VARS_FILE"
