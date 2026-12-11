#!/usr/bin/env bash
set -euo pipefail

source "$HOME/ssb_cloudbuild.env"
cd "$HOME/gcsfs"
source env/bin/activate

export PYTHONPATH="$HOME/gcsfs"

if [[ "${MODE:-nightly}" == "ci" ]]; then
  GCSFS_SUBSYSTEM_CONFIG="configs.ci.yaml" python gcsfs/tests/perf/subsystembenchmarks/run.py \
    "--group=$GROUP" \
    "--sweep-axes=baseline" \
    "--filter=$FILTER" \
    "--bucket-prefix=$BUCKET_PREFIX" \
    "--bucket-type=$BUCKET_TYPE" \
    "--project=$PROJECT_ID" \
    "--location=$REGION" \
    "--zone=$ZONE" \
    "--model-id=${CI_MODEL_ID:-${MODEL_ID:-}}" \
    "--amplification-wait=0" \
    "--amplification-retry-wait=0"
else
  python gcsfs/tests/perf/subsystembenchmarks/run.py \
    "--group=$GROUP" \
    "--sweep-axes=$SWEEP_AXES" \
    "--filter=$FILTER" \
    "--bucket-prefix=$BUCKET_PREFIX" \
    "--bucket-type=$BUCKET_TYPE" \
    "--project=$PROJECT_ID" \
    "--location=$REGION" \
    "--zone=$ZONE" \
    "--model-id=${MODEL_ID:-}" \
    --require-amplification
fi
