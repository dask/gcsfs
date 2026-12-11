#!/usr/bin/env bash
set -euo pipefail

source "$HOME/ssb_cloudbuild.env"
cd "$HOME/gcsfs"
source env/bin/activate

DATE_DIR=$(date +%Y%m%d)
RESULTS_DIR="gcsfs/tests/perf/subsystembenchmarks/__run__"
# BigQuery ingestion reads gs://<prefix>-run-results/subsystembenchmarks/*.csv, so _MODE=ci
# artifacts go to a sibling prefix it never reads.
ARTIFACT_ROOT="subsystembenchmarks"
if [[ "${MODE:-nightly}" == "ci" ]]; then
  ARTIFACT_ROOT="subsystembenchmarks-ci"
fi
DEST="gs://$RESULTS_BUCKET/$ARTIFACT_ROOT/branch=$BRANCH_NAME/$DATE_DIR/$RUN_ID/"
if [[ -d "$RESULTS_DIR" ]]; then
  echo "Uploading subsystem benchmark result artifacts to $DEST"
  gcloud storage cp --recursive "$RESULTS_DIR"/* "$DEST"
fi
