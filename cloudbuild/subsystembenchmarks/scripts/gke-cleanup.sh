#!/usr/bin/env bash
set -euo pipefail

# Match run-gke.sh: read/delete Helm release records stored as ConfigMaps by default.
export HELM_DRIVER="${HELM_DRIVER:-configmap}"

KUBE_CONTEXT=""
NAMESPACE="default"
BUILD_ID=""
INFRA_PREFIX=""
OLDER_THAN_HOURS=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --kube-context|--namespace|--build-id|--infra-prefix|--older-than-hours)
      if [[ $# -lt 2 ]]; then
        echo "ERROR: gke-cleanup.sh $1 requires a value" >&2
        exit 2
      fi
      ;;&
    --kube-context) KUBE_CONTEXT="$2"; shift 2 ;;
    --namespace) NAMESPACE="$2"; shift 2 ;;
    --build-id) BUILD_ID="$2"; shift 2 ;;
    --infra-prefix) INFRA_PREFIX="$2"; shift 2 ;;
    --older-than-hours) OLDER_THAN_HOURS="$2"; shift 2 ;;
    *)
      echo "ERROR: gke-cleanup.sh unknown option: $1" >&2
      exit 2
      ;;
  esac
done

if [[ -z "$KUBE_CONTEXT" ]]; then
  echo "WARNING: gke-cleanup.sh missing --kube-context; skipping" >&2
  exit 0
fi

THRESHOLD_SECONDS=0
if [[ -n "$BUILD_ID" ]]; then
  SELECTOR="gcsfs-ssb/build-id=${BUILD_ID}"
elif [[ -n "$INFRA_PREFIX" ]]; then
  SELECTOR="gcsfs-ssb/infra-prefix=${INFRA_PREFIX}"
  # Releases younger than the threshold may belong to a running build.
  if ! [[ "$OLDER_THAN_HOURS" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: --infra-prefix needs --older-than-hours >= 1, got '${OLDER_THAN_HOURS}'" >&2
    exit 2
  fi
  THRESHOLD_SECONDS=$((OLDER_THAN_HOURS * 3600))
else
  echo "WARNING: gke-cleanup.sh requires --build-id or --infra-prefix; skipping" >&2
  exit 0
fi

# Shared, SHA-pinned Helm installer; it only updates PATH in this shell.
# shellcheck source=../../macrobenchmarks/scripts/lib.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../macrobenchmarks/scripts" && pwd)/lib.sh"
install_helm

NOW_EPOCH=$(date +%s)
ROWS=$(kubectl --context "$KUBE_CONTEXT" -n "$NAMESPACE" get jobsets \
  -l "$SELECTOR" \
  -o jsonpath='{range .items[*]}{.metadata.name}{"\t"}{.metadata.creationTimestamp}{"\n"}{end}')

RC=0
while IFS=$'\t' read -r name created; do
  [[ -n "$name" ]] || continue
  if (( THRESHOLD_SECONDS > 0 )); then
    age=$((NOW_EPOCH - $(date -d "$created" +%s)))
    if (( age <= THRESHOLD_SECONDS )); then
      echo "Skipping active GKE release ${name} (age=${age}s <= ${THRESHOLD_SECONDS}s)"
      continue
    fi
  fi
  echo "Uninstalling GKE release ${name} (ns=${NAMESPACE})..."
  # Foreground cascade + --wait: no TPU pod is left Terminating.
  if ! helm uninstall "$name" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" \
    --cascade foreground --wait --timeout 15m; then
    echo "WARNING: helm uninstall ${name} failed (see above)" >&2
    RC=1
  fi
done <<< "$ROWS"

exit "$RC"
