#!/usr/bin/env bash
set -euo pipefail

# Fetches credentials through the cluster's DNS endpoint (reachable from Cloud
# Build private pools; needs container.clusters.connect) and prints the context.
if [[ $# -ne 3 ]]; then
  echo "Usage: gke-credentials.sh CLUSTER PROJECT LOCATION" >&2
  exit 2
fi

CLUSTER="$1"
PROJECT="$2"
LOCATION="$3"

gcloud container clusters get-credentials "$CLUSTER" \
  --project "$PROJECT" \
  --location "$LOCATION" \
  --dns-endpoint >&2

printf 'gke_%s_%s_%s\n' "$PROJECT" "$LOCATION" "$CLUSTER"
