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
MATCH_KEY=""
MATCH_VALUE=""
if [[ -n "$BUILD_ID" ]]; then
  MATCH_KEY="buildId"
  MATCH_VALUE="$BUILD_ID"
elif [[ -n "$INFRA_PREFIX" ]]; then
  MATCH_KEY="infraPrefix"
  MATCH_VALUE="$INFRA_PREFIX"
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

# Discover releases through Helm's own records, not their JobSets: a JobSet may
# already be gone (finished JobSets are garbage-collected on shared clusters, a
# failed install never created one) while the release still holds ConfigMaps.
# --max 0: shared namespaces can hold more than Helm's default 256 releases.
# Helm 4 (pinned in lib.sh) lists every release status by default and removed --all.
LISTING=$(helm list --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" \
  --filter '^ssb-' --max 0 -o json)
CANDIDATES=$(python3 - "$LISTING" "$THRESHOLD_SECONDS" <<'PY'
import json
import re
import sys
from datetime import datetime, timezone

threshold = int(sys.argv[2])
now = datetime.now(timezone.utc)
for rel in json.loads(sys.argv[1] or "[]"):
    name = rel.get("name", "")
    if not name.startswith("ssb-"):
        continue
    if threshold:
        # Go time in helm's local zone, e.g. "2026-11-30 05:00:00.123456789 -0800 PST".
        m = re.match(
            r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)(?:\.\d+)?\s+([+-]\d{4})",
            rel.get("updated", ""),
        )
        if not m:
            continue
        updated = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M:%S %z")
        age = (now - updated).total_seconds()
        if age <= threshold:
            print(f"Skipping active GKE release {name} (age={int(age)}s)", file=sys.stderr)
            continue
    print(name)
PY
)

RC=0
RELEASES=()
HELM_ERR=$(mktemp)
trap 'rm -f "$HELM_ERR"' EXIT
while IFS= read -r name; do
  [[ -n "$name" ]] || continue
  # Builds sharing the namespace uninstall their own releases concurrently, so a
  # listed release may be gone by now; only other lookup errors fail cleanup.
  if ! values=$(helm get values "$name" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" -o json 2>"$HELM_ERR"); then
    if grep -q "release: not found" "$HELM_ERR"; then
      echo "Release ${name} (ns=${NAMESPACE}) is already gone; skipping"
      continue
    fi
    cat "$HELM_ERR" >&2
    echo "WARNING: could not read values of ${name} (ns=${NAMESPACE}); skipping" >&2
    RC=1
    continue
  fi
  if ! owner=$(python3 -c 'import json, sys; print((json.loads(sys.stdin.read() or "{}") or {}).get(sys.argv[1], ""))' \
    "$MATCH_KEY" <<<"$values"); then
    echo "WARNING: could not parse values of ${name} (ns=${NAMESPACE}); skipping" >&2
    RC=1
    continue
  fi
  if [[ "$owner" == "$MATCH_VALUE" ]]; then
    RELEASES+=("$name")
  fi
done <<< "$CANDIDATES"

# Concurrent foreground-cascade uninstalls (no TPU pod is left Terminating),
# so cleanup takes one --timeout however many releases leaked.
# --ignore-not-found: two scheduled builds may reap the same leaked release.
PIDS=()
for name in "${RELEASES[@]}"; do
  echo "Uninstalling GKE release ${name} (ns=${NAMESPACE})..."
  (
    helm uninstall "$name" --kube-context "$KUBE_CONTEXT" --namespace "$NAMESPACE" \
      --ignore-not-found --cascade foreground --wait --timeout 10m \
      || { echo "WARNING: helm uninstall ${name} failed (see above)" >&2; exit 1; }
  ) &
  PIDS+=("$!")
done
for pid in "${PIDS[@]}"; do
  wait "$pid" || RC=1
done

exit "$RC"
