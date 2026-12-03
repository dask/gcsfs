#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
REPO_ROOT=$(cd "${SCRIPT_DIR}/../../.." && pwd)

# Matches `timeout:` in subsystembenchmarks-gke-cloudbuild.yaml (Cloud Build's
# maximum: releases may queue for hours). The run stops early enough to leave
# CLEANUP_RESERVE_SECONDS for its own concurrent uninstalls (10 min), cleanup-gke
# (10 min) and delete-buckets.
BUILD_TIMEOUT_SECONDS=86400
CLEANUP_RESERVE_SECONDS=1800

BUILD_VARS="${SSB_BUILD_VARS:-/workspace/build_vars.env}"
GKE_VARS="${SSB_GKE_VARS:-/workspace/gke_vars.env}"
# shellcheck source=/dev/null
source "$BUILD_VARS"
# shellcheck source=/dev/null
source "$GKE_VARS"

# Shared, SHA-pinned Helm installer; it only updates PATH in this shell, which
# run-gke.sh inherits.
# shellcheck source=../../macrobenchmarks/scripts/lib.sh
source "${REPO_ROOT}/cloudbuild/macrobenchmarks/scripts/lib.sh"
install_helm

if [[ "${SSB_SKIP_VENV_SETUP:-0}" != "1" ]]; then
  VENV_DIR="${SSB_VENV_DIR:-/tmp/ssb-gke-venv}"
  rm -rf "$VENV_DIR"
  python3 -m venv "$VENV_DIR"
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
  pip install --upgrade pip >/dev/null

  cd "$REPO_ROOT"
  if [[ ! -d .git ]]; then
    export SETUPTOOLS_SCM_PRETEND_VERSION="0.0.0"
  fi

  # Install CPU PyTorch wheels + group requirements so `run.py --list-cases`
  # can import benchmark modules without downloading multi-GB CUDA wheels.
  PIP_INDEX_URL="https://download.pytorch.org/whl/cpu" \
    PIP_EXTRA_INDEX_URL="https://pypi.org/simple" \
    pip install \
      -r "gcsfs/tests/perf/subsystembenchmarks/requirements-cpu.txt" \
      -r "gcsfs/tests/perf/subsystembenchmarks/${GROUP}/requirements.txt" >/dev/null
  # Install local editable gcsfs after group requirements so its fsspec floor wins.
  pip install -e . >/dev/null

  export SSB_PYTHON="${VENV_DIR}/bin/python"
fi

DEADLINE_SECONDS=$(( BUILD_TIMEOUT_SECONDS - CLEANUP_RESERVE_SECONDS - ($(date +%s) - BUILD_START_EPOCH) ))
if (( DEADLINE_SECONDS <= 0 )); then
  echo "ERROR: no time left before the build timeout to run benchmarks" >&2
  exit 1
fi

KUBE_CONTEXT=$(bash "${SCRIPT_DIR}/gke-credentials.sh" \
  "$GKE_CLUSTER" "$GKE_CLUSTER_PROJECT" "$GKE_CLUSTER_LOCATION" "${GKE_DNS_ENDPOINT:-false}")

RUN_GKE="${SSB_RUN_GKE_SCRIPT:-${SCRIPT_DIR}/run-gke.sh}"
# BigQuery ingestion reads gs://<prefix>-run-results/subsystembenchmarks/*.csv, so only
# scheduled runs upload there (as in the CPU pipeline's upload-results.sh).
RESULTS_ROOT="subsystembenchmarks-manual"
if [[ "${RUN_SOURCE:-manual}" == "scheduled" ]]; then
  RESULTS_ROOT="subsystembenchmarks"
fi
ARGS=(
  --accelerator "$ACCELERATOR"
  --kube-context "$KUBE_CONTEXT"
  --namespace "$GKE_NAMESPACE"
  --project "$PROJECT_ID"
  --location "$REGION"
  --zone "$ZONE"
  --group "$GROUP"
  --bucket-type "$BUCKET_TYPE"
  --bucket-prefix "$BUCKET_PREFIX"
  --results-uri "gs://${RESULTS_BUCKET}/${RESULTS_ROOT}"
  --branch "$BRANCH_NAME"
  --run-id "$RUN_ID"
  --repo "$GCSFS_REPO"
  --commit "$COMMIT_SHA"
  --build-id "$RUN_ID"
  --infra-prefix "$INFRA_PREFIX"
  --require-amplification
  --priority "$TPU_PRIORITY"
  --duration "$TPU_DURATION"
  --deadline-seconds "$DEADLINE_SECONDS"
)

if [[ -n "${FILTER:-}" ]]; then
  ARGS+=(--filter "$FILTER")
fi
if [[ -n "${SWEEP_AXES:-}" ]]; then
  ARGS+=(--sweep-axes "$SWEEP_AXES")
fi
if [[ -n "${MODEL_ID:-}" ]]; then
  ARGS+=(--model-id "$MODEL_ID")
fi
if [[ -n "${REQUIREMENTS_OVERRIDE:-}" ]]; then
  ARGS+=(--requirements "$REQUIREMENTS_OVERRIDE")
fi
if [[ -n "${GKE_QUEUE:-}" ]]; then
  ARGS+=(--queue-name "$GKE_QUEUE")
fi
if [[ -n "${GKE_SERVICE_ACCOUNT:-}" ]]; then
  ARGS+=(--service-account "$GKE_SERVICE_ACCOUNT")
fi
if [[ -n "${TPU_PLACEMENT_POLICY:-}" ]]; then
  ARGS+=(--tpu-placement-policy "$TPU_PLACEMENT_POLICY")
fi
if [[ -n "${MAX_CASES_PER_RELEASE:-}" ]]; then
  ARGS+=(--max-cases-per-release "$MAX_CASES_PER_RELEASE")
fi

exec bash "$RUN_GKE" "${ARGS[@]}"
