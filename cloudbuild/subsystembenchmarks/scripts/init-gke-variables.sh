#!/usr/bin/env bash
set -euo pipefail

OUT_FILE="${1:-/workspace/gke_vars.env}"
# Recorded first: gke-run.sh derives the run deadline from the build start.
BUILD_START_EPOCH=$(date +%s)

ACC="${_ACCELERATOR-cpu}"
MODE="${_MODE-nightly}"
NAMESPACE="${_GKE_NAMESPACE:-default}"
TPU_PRIO="${_TPU_PRIORITY:-low}"
TPU_DUR="${_TPU_DURATION:-180}"
REPO="${_GCSFS_REPO:-https://github.com/fsspec/gcsfs.git}"
MAX_CASES="${_MAX_CASES_PER_RELEASE:-}"

fail() {
  echo "ERROR: $*" >&2
  exit 1
}

validate_pos_int() {
  [[ "$2" =~ ^[1-9][0-9]*$ ]] || fail "$1 must be a positive integer, got '$2'"
}

case "$ACC" in
  cpu|gpu|tpu) ;;
  *) fail "unknown _ACCELERATOR '${ACC}' (expected cpu, gpu, or tpu)" ;;
esac

if [[ "$ACC" != "cpu" ]]; then
  [[ "$MODE" == "nightly" ]] || fail "_ACCELERATOR=${ACC} only supports _MODE=nightly (got '${MODE}')"
  [[ -z "${_HF_TOKEN:-}" ]] || fail "_HF_TOKEN must be empty for _ACCELERATOR=${ACC} (secrets are never forwarded to pods)"
  [[ -n "${COMMIT_SHA:-}" ]] || fail "COMMIT_SHA must be non-empty for _ACCELERATOR=${ACC} so pods know what revision to clone"
  for req_var in _GKE_CLUSTER _GKE_CLUSTER_PROJECT _GKE_CLUSTER_LOCATION; do
    [[ -n "${!req_var:-}" ]] || fail "${req_var} is required when _ACCELERATOR=${ACC}"
  done
  if [[ "$ACC" == "tpu" ]]; then
    [[ -n "${_GKE_SERVICE_ACCOUNT:-}" ]] || fail "_GKE_SERVICE_ACCOUNT is required when _ACCELERATOR=tpu"
    case "$TPU_PRIO" in
      medium|low|very-low) ;;
      *) fail "_TPU_PRIORITY must be medium, low, or very-low (got '${TPU_PRIO}')" ;;
    esac
    validate_pos_int "_TPU_DURATION" "$TPU_DUR"
    if [[ "${_GROUP:-}" == "checkpointing/pytorch_lightning" ]]; then
      fail "_GROUP=${_GROUP} is not supported on TPU (Lightning has no TorchTPU strategy)"
    fi
  fi
  if [[ -n "$MAX_CASES" ]]; then
    validate_pos_int "_MAX_CASES_PER_RELEASE" "$MAX_CASES"
  fi

  if [[ -n "${_ZONE:-}" ]]; then
    zone_region="${_ZONE%-*}"
    loc="${_GKE_CLUSTER_LOCATION}"
    if [[ "$loc" =~ ^[a-z]+-[a-z0-9]+-[a-z]$ ]]; then
      cluster_region="${loc%-*}"
    else
      cluster_region="$loc"
    fi
    if [[ "$zone_region" != "$cluster_region" ]]; then
      fail "_ZONE '${_ZONE}' (region '${zone_region}') does not match _GKE_CLUSTER_LOCATION '${loc}' (region '${cluster_region}')"
    fi
  fi
  # Zonal and cache bucket types pin pods to _ZONE, so the cluster must have
  # nodes there or the release would stay unschedulable until the deadline.
  bucket_type="${_BUCKET_TYPE:-regional}"
  if [[ "$bucket_type" == "zonal" || "$bucket_type" == rapid_cache_* || "$bucket_type" == *_rcu_* ]]; then
    [[ -n "${_ZONE:-}" ]] || fail "_ZONE is required for _BUCKET_TYPE=${bucket_type}"
    locations=$(gcloud container clusters describe "$_GKE_CLUSTER" \
      --project "$_GKE_CLUSTER_PROJECT" --location "$_GKE_CLUSTER_LOCATION" \
      --format='value(locations)')
    if [[ ";${locations};" != *";${_ZONE};"* ]]; then
      fail "_ZONE '${_ZONE}' is not a node location of ${_GKE_CLUSTER} (${locations//;/, })"
    fi
  fi
fi

mkdir -p "$(dirname "$OUT_FILE")"
{
  printf 'export ACCELERATOR=%q\n' "$ACC"
  printf 'export BUILD_START_EPOCH=%q\n' "$BUILD_START_EPOCH"
  printf 'export GKE_CLUSTER=%q\n' "${_GKE_CLUSTER:-}"
  printf 'export GKE_CLUSTER_PROJECT=%q\n' "${_GKE_CLUSTER_PROJECT:-}"
  printf 'export GKE_CLUSTER_LOCATION=%q\n' "${_GKE_CLUSTER_LOCATION:-}"
  printf 'export GKE_NAMESPACE=%q\n' "$NAMESPACE"
  printf 'export GKE_QUEUE=%q\n' "${_GKE_QUEUE:-}"
  printf 'export GKE_SERVICE_ACCOUNT=%q\n' "${_GKE_SERVICE_ACCOUNT:-}"
  printf 'export TPU_PRIORITY=%q\n' "$TPU_PRIO"
  printf 'export TPU_DURATION=%q\n' "$TPU_DUR"
  printf 'export TPU_PLACEMENT_POLICY=%q\n' "${_TPU_PLACEMENT_POLICY:-}"
  printf 'export MAX_CASES_PER_RELEASE=%q\n' "$MAX_CASES"
  printf 'export GCSFS_REPO=%q\n' "$REPO"
  printf 'export INFRA_PREFIX=%q\n' "${_INFRA_PREFIX:-}"
} > "$OUT_FILE"
