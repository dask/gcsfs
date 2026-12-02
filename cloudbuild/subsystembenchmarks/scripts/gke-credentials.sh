#!/usr/bin/env bash
set -euo pipefail

# Fetches GKE cluster credentials and prints the kubectl context. Pass "true" as
# the optional fourth argument to connect through the cluster's DNS endpoint
# (opt-in: some shared clusters disable external DNS traffic).
if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: gke-credentials.sh CLUSTER PROJECT LOCATION [true|false]" >&2
  exit 2
fi

CLUSTER="$1"
PROJECT="$2"
LOCATION="$3"
USE_DNS="${4:-false}"

EXTRA_ARGS=()
case "$USE_DNS" in
  true) EXTRA_ARGS+=(--dns-endpoint) ;;
  false) ;;
  *)
    echo "ERROR: fourth argument (use_dns_endpoint) must be true or false, got '${USE_DNS}'" >&2
    exit 2
    ;;
esac

gcloud container clusters get-credentials "$CLUSTER" \
  --project "$PROJECT" \
  --location "$LOCATION" \
  "${EXTRA_ARGS[@]}" >&2

printf 'gke_%s_%s_%s\n' "$PROJECT" "$LOCATION" "$CLUSTER"
