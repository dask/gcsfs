#!/usr/bin/env bash
# init-variables: validate the substitutions and operator-supplied buckets,
# derive the region and run identifiers, and write them to
# /workspace/build_vars.env for later steps. Everything here fails fast, before
# any GKE cluster or bucket is provisioned (and billed).
source "$(dirname "$0")/lib.sh"

SHORT_BUILD_ID=${BUILD_ID:0:8}
SAFE_BRANCH=$(echo -n "${BRANCH_NAME:-unknown}" | tr -c 'a-zA-Z0-9_.-' '-')
if [ "${SAFE_BRANCH}" = "unknown" ]; then
  echo "ERROR: BRANCH_NAME unset."; exit 1
fi
if [ -z "${_INFRA_PREFIX}" ] || [ -z "${_ZONE}" ] || [ -z "${_GKE_SERVICE_ACCOUNT}" ] || [ -z "${_REQUIREMENTS}" ]; then
  echo "ERROR: required substitution missing (_INFRA_PREFIX,_ZONE,_GKE_SERVICE_ACCOUNT,_REQUIREMENTS)."; exit 1
fi
# Reject an unknown workload before provisioning anything (lib.sh defaults
# _WORKLOAD and normalizes legacy hf-pytorch-lightning-cpu to
# hf-datasets-pytorch-lightning).
case "${_WORKLOAD}" in
  hf-datasets-pytorch-lightning|ray-data-ray-train-pytorch)
    if [ -z "${_DATASET_PATH}" ]; then
      echo "ERROR: _DATASET_PATH is required for ${_WORKLOAD}."; exit 1
    fi
    ;;
  adk-agent)
    # The ADK workload reads no dataset and restores no checkpoint: it writes
    # artifacts to the per-run checkpoint bucket and reads them back.
    case "${_SCENARIO}" in
      iterative-workspace|genmedia-pipeline|hitl-handoff) ;;
      *) echo "ERROR: _SCENARIO must be iterative-workspace, genmedia-pipeline or hitl-handoff (got '${_SCENARIO}')."; exit 1 ;;
    esac
    if [ "${_SEED_CHECKPOINT}" != "false" ] || [ -n "${_CHECKPOINT_LOAD_PATH}" ]; then
      echo "ERROR: _WORKLOAD=adk-agent needs _SEED_CHECKPOINT=false and an empty _CHECKPOINT_LOAD_PATH."; exit 1
    fi
    # One pod: every pod would run the same scenario on the same paths.
    if [ "${_NODES}" != "1" ]; then
      echo "ERROR: _WORKLOAD=adk-agent needs _NODES=1 (got '${_NODES}')."; exit 1
    fi
    if ! [[ "${_BUCKET_TYPE}" =~ ^(regional|zonal|hns)$ ]]; then
      echo "ERROR: _WORKLOAD=adk-agent supports _BUCKET_TYPE regional, zonal or hns (got '${_BUCKET_TYPE}')."; exit 1
    fi
    ;;
  *) echo "ERROR: _WORKLOAD must be hf-datasets-pytorch-lightning, ray-data-ray-train-pytorch or adk-agent (got '${_WORKLOAD}')."; exit 1 ;;
esac
# Validate config before provisioning anything: an unsupported _BUCKET_TYPE
# silently skips checkpoint-bucket creation, and a non-positive _CHECKPOINT_INTERVAL
# divides-by-zero in scrape-metrics. Fail fast here so misconfig never reaches
# (and bills) GKE.
if ! [[ "${_BUCKET_TYPE}" =~ ^(regional|zonal|hns|(standard|hns)_rcu_(z|warm|cold))$ ]]; then
  echo "ERROR: _BUCKET_TYPE must be regional|zonal|hns or {standard,hns}_rcu_{z,warm,cold} (got '${_BUCKET_TYPE}')."; exit 1
fi
# The RCU types control the storage state of every object the run reads, which
# an external checkpoint would bypass.
if [ -n "${RCU_STATE}" ] && [ -n "${_CHECKPOINT_LOAD_PATH}" ]; then
  echo "ERROR: _CHECKPOINT_LOAD_PATH is not supported with _BUCKET_TYPE=${_BUCKET_TYPE}; use _SEED_CHECKPOINT=true."; exit 1
fi
if ! [[ "${_RCU_WARMUP_SETTLE_SECONDS:-}" =~ ^[0-9]*$ ]]; then
  echo "ERROR: _RCU_WARMUP_SETTLE_SECONDS must be empty or a non-negative integer (got '${_RCU_WARMUP_SETTLE_SECONDS}')."; exit 1
fi
# Reject an unknown parallel strategy before provisioning anything.
case "${_TRAINING_STRATEGY:-ddp}" in
  ddp|fsdp_sharded|fsdp_full) ;;
  model_parallel_sharded|model_parallel_full) ;;
  *) echo "ERROR: _TRAINING_STRATEGY must be ddp, fsdp_sharded, fsdp_full, or a model_parallel_* value (got '${_TRAINING_STRATEGY}')."; exit 1 ;;
esac
case "${_PARALLEL_UPLOAD:-}" in
  "") ;;
  true|false)
    if [ "${_WORKLOAD}" != "hf-datasets-pytorch-lightning" ]; then
      echo "ERROR: _PARALLEL_UPLOAD needs _WORKLOAD=hf-datasets-pytorch-lightning (got '${_WORKLOAD}')."; exit 1
    fi
    if [ "${_PARALLEL_UPLOAD}" = "true" ]; then
      case "${_TRAINING_STRATEGY:-ddp}" in
        ddp|fsdp_full|model_parallel_full) ;;
        *) echo "ERROR: _PARALLEL_UPLOAD=true needs _TRAINING_STRATEGY ddp, fsdp_full or model_parallel_full (got '${_TRAINING_STRATEGY}')."; exit 1 ;;
      esac
    fi
    ;;
  *) echo "ERROR: _PARALLEL_UPLOAD must be true, false or empty (got '${_PARALLEL_UPLOAD}')."; exit 1 ;;
esac
# Reject an unknown seed-checkpoint toggle before provisioning anything.
case "${_SEED_CHECKPOINT:-true}" in
  true|false) ;;
  *) echo "ERROR: _SEED_CHECKPOINT must be true|false (got '${_SEED_CHECKPOINT}')."; exit 1 ;;
esac
# Reject an unknown TIER_1-networking toggle before provisioning anything.
case "${_ENABLE_TIER1_NETWORKING:-true}" in
  true|false) ;;
  *) echo "ERROR: _ENABLE_TIER1_NETWORKING must be true|false (got '${_ENABLE_TIER1_NETWORKING}')."; exit 1 ;;
esac
# Reject an unknown run source before provisioning anything; default to manual
# (fail-closed) so ad-hoc runs never land in the scheduled BigQuery dataset.
RUN_SOURCE="${_RUN_SOURCE:-manual}"
case "${RUN_SOURCE}" in
  manual|scheduled) ;;
  *) echo "ERROR: _RUN_SOURCE must be manual|scheduled (got '${_RUN_SOURCE}')."; exit 1 ;;
esac
# An external checkpoint, if supplied, takes precedence and the seed step
# no-ops; note it so a run that set both does not look mis-wired.
if [ "${_SEED_CHECKPOINT:-true}" = "true" ] && [ -n "${_CHECKPOINT_LOAD_PATH}" ]; then
  echo "NOTE: _CHECKPOINT_LOAD_PATH is set; it overrides _SEED_CHECKPOINT (seed step will be skipped)."
fi
# Reject a non-numeric / negative simulated compute time before provisioning.
if ! echo "${_SIMULATED_STEP_COMPUTE_SECONDS:-1.0}" | grep -Eq '^[0-9]+(\.[0-9]+)?$'; then
  echo "ERROR: _SIMULATED_STEP_COMPUTE_SECONDS must be a non-negative number (got '${_SIMULATED_STEP_COMPUTE_SECONDS}')."; exit 1
fi
# Reject malformed zones before anything keys off them.
if ! echo "${_ZONE}" | grep -Eq '^[a-z]+-[a-z]+[0-9]-[a-z]$'; then
  echo "ERROR: _ZONE must be a GCP zone like us-central1-a (got '${_ZONE}')."; exit 1
fi
# Derive the region from the zone so buckets and cluster co-locate; do NOT use
# the worker-pool LOCATION, which may differ from _ZONE.
ZONE="${_ZONE}"
REGION="${ZONE%-*}"
for pair in "_NODES=${_NODES}" "_RANKS_PER_NODE=${_RANKS_PER_NODE}" \
  "_CHECKPOINT_INTERVAL=${_CHECKPOINT_INTERVAL}" "_CKPT_TO_KEEP=${_CKPT_TO_KEEP}" \
  "_PER_DEVICE_BATCH=${_PER_DEVICE_BATCH}" "_GRAD_ACCUM=${_GRAD_ACCUM}" \
  "_TENSOR_PARALLEL_SIZE=${_TENSOR_PARALLEL_SIZE}" \
  "_DATA_PARALLEL_SIZE=${_DATA_PARALLEL_SIZE}" \
  "_DATALOADER_WORKERS=${_DATALOADER_WORKERS}" "_EPOCHS=${_EPOCHS}" \
  "_SHUFFLE_MAX_BUFFER_INPUT_SHARDS=${_SHUFFLE_MAX_BUFFER_INPUT_SHARDS}" \
  "_DATALOADER_PREFETCH_FACTOR=${_DATALOADER_PREFETCH_FACTOR}" \
  "_TORCH_DISTRIBUTED_TIMEOUT_SECONDS=${_TORCH_DISTRIBUTED_TIMEOUT_SECONDS:-900}" \
  "_WORKLOAD_TIMEOUT_SECONDS=${_WORKLOAD_TIMEOUT_SECONDS:-14400}"; do
  key=${pair%%=*}; val=${pair#*=}
  if ! echo "$val" | grep -Eq '^[1-9][0-9]*$'; then
    echo "ERROR: $key must be a positive integer (got '$val')."; exit 1
  fi
done
# model_parallel mesh must tile the world (TP * DP == nodes * ranks_per_node);
# fail fast before provisioning.
case "${_TRAINING_STRATEGY:-ddp}" in
  model_parallel_*)
    WORLD=$(( _NODES * _RANKS_PER_NODE ))
    MESH=$(( _TENSOR_PARALLEL_SIZE * _DATA_PARALLEL_SIZE ))
    if [ "${MESH}" -ne "${WORLD}" ]; then
      echo "ERROR: _TENSOR_PARALLEL_SIZE * _DATA_PARALLEL_SIZE (${_TENSOR_PARALLEL_SIZE} * ${_DATA_PARALLEL_SIZE} = ${MESH}) must equal _NODES * _RANKS_PER_NODE (${_NODES} * ${_RANKS_PER_NODE} = ${WORLD})."
      exit 1
    fi
    ;;
esac
# Validated non-negative (0 disables shuffling).
if ! echo "${_SHUFFLE_BUFFER_SIZE}" | grep -Eq '^(0|[1-9][0-9]*)$'; then
  echo "ERROR: _SHUFFLE_BUFFER_SIZE must be a non-negative integer (got '${_SHUFFLE_BUFFER_SIZE}')."; exit 1
fi
# Validate that operator-supplied buckets actually match _BUCKET_TYPE and the
# run's region/zone. Project-owned buckets are describable by the build SA
# (storage admin), so these are hard fail-fast (nothing is provisioned yet).
# Field-name-robust: one JSON describe, then grep the JSON for RAPID / the zone,
# and read location explicitly via gcloud's formatter (this step runs on the
# gcloud image, which has no python3).
validate_bucket() {
  BPATH="$1"; KIND="$2"
  BUCKET=$(echo "$BPATH" | sed -E 's#^gs://([^/]+).*#\1#')
  JSON=$(gcloud storage buckets describe "gs://$BUCKET" --project=${PROJECT_ID} --format=json 2>/dev/null) || {
    echo "ERROR: cannot describe $KIND bucket gs://$BUCKET (missing or no read access)."; exit 1; }
  LOC=$(gcloud storage buckets describe "gs://$BUCKET" --project=${PROJECT_ID} --format='value(location)' 2>/dev/null | tr '[:upper:]' '[:lower:]')
  IS_RAPID=no; echo "$JSON" | grep -qiF 'RAPID' && IS_RAPID=yes
  if [ "$KIND" = dataset ]; then
    echo "export DATASET_SRC_IS_RAPID=${IS_RAPID}" >> "${BUILD_VARS_FILE}"
    echo "OK: dataset source gs://$BUCKET ($LOC, rapid=$IS_RAPID) will be copied into a fresh ${_BUCKET_TYPE} bucket in ${REGION}."
    return 0
  fi
  case "$LOC" in
    $REGION|$REGION-*) : ;;
    *) echo "ERROR: $KIND bucket gs://$BUCKET is in '$LOC', not region '$REGION'."; exit 1 ;;
  esac
  case "${_BUCKET_TYPE}" in
    regional)
      if [ "$IS_RAPID" = yes ]; then echo "ERROR: regional run but $KIND bucket gs://$BUCKET is RAPID/zonal."; exit 1; fi ;;
    zonal)
      if [ "$IS_RAPID" != yes ]; then echo "ERROR: zonal run requires a RAPID $KIND bucket (gs://$BUCKET)."; exit 1; fi
      if ! echo "$JSON" | grep -qiF "${_ZONE}"; then echo "ERROR: zonal $KIND bucket gs://$BUCKET is not placed in zone ${_ZONE}."; exit 1; fi ;;
    hns)
      if [ "$IS_RAPID" = yes ]; then echo "ERROR: hns run but $KIND bucket gs://$BUCKET is RAPID/zonal."; exit 1; fi ;;
  esac
  echo "OK: $KIND bucket gs://$BUCKET matches ${_BUCKET_TYPE} in $LOC."
}
if [ "${_WORKLOAD}" != "adk-agent" ]; then
  validate_bucket "${_DATASET_PATH}" dataset
fi
if [ -n "${_CHECKPOINT_LOAD_PATH}" ]; then validate_bucket "${_CHECKPOINT_LOAD_PATH}" checkpoint-load; fi


# Machine-type availability is best-effort (container.admin lacks
# compute.machineTypes.get); the node-pool create fails fast if wrong.
gcloud compute machine-types describe "${_MACHINE_TYPE}" --zone=${_ZONE} --project=${PROJECT_ID} >/dev/null 2>&1 || \
  echo "WARNING: could not verify ${_MACHINE_TYPE} in ${_ZONE} (may be a permissions gap, not a real problem)."
echo "export BRANCH_NAME=${SAFE_BRANCH}" >> "${BUILD_VARS_FILE}"
# Prepend 'buildid-' to ensure RUN_ID starts with a letter, satisfying GKE/K8s
# DNS-1035 naming restrictions (since Cloud Build UUIDs can start with numbers).
echo "export RUN_ID=buildid-${SHORT_BUILD_ID}" >> "${BUILD_VARS_FILE}"
echo "export CLUSTER_NAME=${_INFRA_PREFIX}-gke-${SHORT_BUILD_ID}" >> "${BUILD_VARS_FILE}"
echo "export NETWORK_NAME=${_INFRA_PREFIX}-net-${SHORT_BUILD_ID}" >> "${BUILD_VARS_FILE}"
echo "export SUBNET_NAME=${_INFRA_PREFIX}-subnet-${SHORT_BUILD_ID}" >> "${BUILD_VARS_FILE}"
echo "export CHECKPOINT_BUCKET=${_INFRA_PREFIX}-macrobench-checkpoint-${SHORT_BUILD_ID}" >> "${BUILD_VARS_FILE}"
if [ -n "${_DATASET_PATH:-}" ]; then
  echo "export DATASET_BUCKET=${_INFRA_PREFIX}-macrobench-dataset-${SHORT_BUILD_ID}" >> "${BUILD_VARS_FILE}"
fi
echo "export RESULTS_BUCKET=${_INFRA_PREFIX}-macrobench-results" >> "${BUILD_VARS_FILE}"
echo "export REGION=${REGION}" >> "${BUILD_VARS_FILE}"
echo "export TORCH_DISTRIBUTED_TIMEOUT_SECONDS=${_TORCH_DISTRIBUTED_TIMEOUT_SECONDS:-900}" >> "${BUILD_VARS_FILE}"
echo "export WORKLOAD_TIMEOUT_SECONDS=${_WORKLOAD_TIMEOUT_SECONDS:-14400}" >> "${BUILD_VARS_FILE}"
echo "export RUN_SOURCE=${RUN_SOURCE}" >> "${BUILD_VARS_FILE}"
