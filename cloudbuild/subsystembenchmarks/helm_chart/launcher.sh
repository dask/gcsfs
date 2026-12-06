#!/usr/bin/env bash
set -euo pipefail

collect_tpu_slice_env() {
  echo "Collecting multi-host TorchTPU slice configuration..."
  # Chip topology plus the TensorCores-per-chip dimension: 2x2x2 -> 2,2,2,2.
  local slice_topo_hint="${SSB_TPU_TOPOLOGY//x/,},2"
  local raw_tpu_env="" parsed="" slice_topo="" slice_addrs="" tpu_node_rank="" err_file
  err_file=$(mktemp)
  for _ in $(seq 1 60); do
    # TORCH_TPU_DEVICES_PER_HOST: one slicebuilder address per configured rank,
    # matching what child_env gives the ranks (not the visible device count).
    raw_tpu_env=$(env -u TORCH_DEVICE_BACKEND_AUTOLOAD TORCH_TPU_TOPOLOGY="$slice_topo_hint" TORCH_TPU_DEVICES_PER_HOST="${GCSFS_SUBSYSTEM_DEVICES_PER_NODE:-8}" NODE_RANK="${GCSFS_SUBSYSTEM_NODE_RANK:-0}" python3 -m torch.tpu.distributed 2>"$err_file") || { sleep 2; continue; }
    parsed=$(RAW_TPU_ENV="$raw_tpu_env" python3 - <<'PY'
import os, re, shlex

vals = {}
for line in os.environ["RAW_TPU_ENV"].splitlines():
    m = re.match(r"^(?:export\s+)?([A-Z0-9_]+)=(.*)$", line.strip())
    if not m:
        continue
    key, raw_val = m.group(1), m.group(2).strip()
    try:
        parts = shlex.split(raw_val)
        val = parts[0] if len(parts) == 1 else raw_val
    except ValueError:
        val = raw_val.strip("\"'")
    vals[key] = val

print(vals.get("TORCH_TPU_TOPOLOGY", ""))
print(vals.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", ""))
print(vals.get("NODE_RANK", ""))
PY
)
    IFS=$'\n' read -r -d '' slice_topo slice_addrs tpu_node_rank < <(printf '%s\0' "$parsed") || true
    if [[ -n "$slice_topo" ]] && [[ -n "$slice_addrs" ]]; then
      break
    fi
    sleep 2
  done
  if [[ -z "$slice_topo" ]] || [[ -z "$slice_addrs" ]]; then
    echo "ERROR: python3 -m torch.tpu.distributed failed to emit slice topology/addresses:" >&2
    printf '%s\n' "${raw_tpu_env:-}" >&2
    cat "$err_file" >&2 || true
    rm -f "$err_file"
    exit 1
  fi
  rm -f "$err_file"
  export GCSFS_SUBSYSTEM_TPU_SLICE_TOPOLOGY="$slice_topo"
  export GCSFS_SUBSYSTEM_TPU_SLICE_ADDRESSES="$slice_addrs"
  unset TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES
  echo "  slice_topology=${GCSFS_SUBSYSTEM_TPU_SLICE_TOPOLOGY} tpu_node_rank=${tpu_node_rank:-unknown}"
}

checkout_gcsfs_repo() {
  local repo="$1"
  local commit="$2"
  local dest="$3"
  rm -rf "$dest"
  mkdir -p "$(dirname "$dest")"
  git init "$dest" >/dev/null
  git -C "$dest" remote add origin "$repo"
  git -C "$dest" fetch --depth 1 origin "$commit"
  git -C "$dest" checkout --detach FETCH_HEAD
  echo "Checked out gcsfs commit $(git -C "$dest" rev-parse HEAD)"
}

results_dest_uri() {
  local root="$1"
  local branch="$2"
  local run_id="$3"
  local release="$4"
  local date_dir="$5"
  local ts="$6"
  printf '%s/branch=%s/%s/%s/%s/%s\n' "${root%/}" "$branch" "$date_dir" "$run_id" "$release" "$ts"
}

write_accelerator_constraints() {
  local out_path="$1"
  python3 - "$out_path" <<'PY'
import importlib.metadata
import sys

constraints = []
for pkg in ("torch", "torch-tpu", "libtpu"):
    try:
        dist = importlib.metadata.distribution(pkg)
    except importlib.metadata.PackageNotFoundError:
        continue
    name = dist.metadata.get("Name") or pkg
    if dist.version:
        constraints.append(f"{name}=={dist.version}")

with open(sys.argv[1], "w") as fh:
    fh.write(("\n".join(constraints) + "\n") if constraints else "")
PY
}

install_requirements_override() {
  local raw="${1:-}"
  local constraint_file="${2:-}"
  local -a specs=()
  read -r -a specs <<< "$raw"
  if ((${#specs[@]})); then
    # Resolve any dependencies needed by the override, then reinstall only the
    # requested packages in case an existing installation has the same version.
    if [[ -n "$constraint_file" && -s "$constraint_file" ]]; then
      PIP_CONSTRAINT="$constraint_file" pip install -- "${specs[@]}"
      PIP_CONSTRAINT="$constraint_file" pip install --no-deps --force-reinstall -- "${specs[@]}"
    else
      pip install -- "${specs[@]}"
      pip install --no-deps --force-reinstall -- "${specs[@]}"
    fi
  fi
  export GCSFS_SUBSYSTEM_REQUIREMENTS_OVERRIDE="${specs[*]}"
}

# Runs "$@" in its own process group and returns its exit code. The launcher
# is the pod's PID 1, which the kernel shields from SIGTERM unless it traps it,
# so pod deletion, Kueue preemption and activeDeadlineSeconds would otherwise
# SIGKILL the benchmark after the grace period without bucket cleanup. On
# SIGTERM or SIGINT this sends SIGINT to the whole group (run.py and its
# pytest child tear down their case buckets), waits, and exits 143 without
# uploading partial results. The caller's TERM/INT traps are restored after.
_ssb_child_pid=""
_ssb_forward_termination() {
  if [[ -n "$_ssb_child_pid" ]]; then
    kill -INT -- "-${_ssb_child_pid}" 2>/dev/null || true
    wait "$_ssb_child_pid" 2>/dev/null || true
  fi
  exit 143
}
run_forwarding_signals() {
  local rc=0 saved_traps
  saved_traps=$(trap -p TERM INT)
  _ssb_child_pid=""
  trap _ssb_forward_termination TERM INT
  # Monitor mode gives the job its own process group and keeps SIGINT at its
  # default disposition (non-interactive shells ignore it in background jobs).
  set -m
  "$@" &
  _ssb_child_pid=$!
  set +m
  wait "$_ssb_child_pid" || rc=$?
  _ssb_child_pid=""
  trap - TERM INT
  eval "$saved_traps"
  return "$rc"
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

# PID 1 ignores an untrapped SIGTERM. Exit at the next command boundary if the
# pod is deleted during setup, before the benchmark creates any bucket.
trap 'exit 143' TERM INT

export PYTHONUNBUFFERED=1
export GCSFS_SUBSYSTEM_NODE_RANK="${GCSFS_SUBSYSTEM_NODE_RANK:-${JOB_COMPLETION_INDEX:-0}}"

echo "=== GCSFS Subsystem Benchmark Pod ==="
echo "  release=${SSB_RELEASE_NAME:-}"
echo "  accelerator=${GCSFS_SUBSYSTEM_ACCELERATOR:-}"
echo "  group=${SSB_GROUP:-}"
echo "  nodes=${GCSFS_SUBSYSTEM_NODES:-1} node_rank=${GCSFS_SUBSYSTEM_NODE_RANK} devices_per_node=${GCSFS_SUBSYSTEM_DEVICES_PER_NODE:-8}"
echo "  leader=${GCSFS_SUBSYSTEM_LEADER_ADDR:-}"
echo "  image=${SSB_IMAGE:-}"

case "${GCSFS_SUBSYSTEM_ACCELERATOR:-}" in
  gpu) DEVICE_FLAG="cuda" ;;
  tpu) DEVICE_FLAG="tpu" ;;
  *)
    echo "ERROR: GCSFS_SUBSYSTEM_ACCELERATOR must be gpu or tpu, got '${GCSFS_SUBSYSTEM_ACCELERATOR:-}'" >&2
    exit 1
    ;;
esac

if [[ -n "${SSB_RESULTS_URI:-}" ]] && [[ -z "${SSB_RESULTS_BRANCH:-}" || -z "${SSB_RUN_ID:-}" ]]; then
  echo "ERROR: SSB_RESULTS_BRANCH and SSB_RUN_ID must be set when SSB_RESULTS_URI is set" >&2
  exit 1
fi

if ! command -v git >/dev/null 2>&1; then
  apt-get update -qq && apt-get install -y --no-install-recommends git ca-certificates >/dev/null
fi

if [[ "${GCSFS_SUBSYSTEM_NODES:-1}" -gt 1 ]] && [[ -n "${GCSFS_SUBSYSTEM_LEADER_ADDR:-}" ]]; then
  echo "Waiting for leader DNS (${GCSFS_SUBSYSTEM_LEADER_ADDR})..."
  attempts=0
  until getent hosts "${GCSFS_SUBSYSTEM_LEADER_ADDR}" >/dev/null 2>&1; do
    attempts=$((attempts + 1))
    if [[ "$attempts" -ge 150 ]]; then
      echo "ERROR: Timed out waiting for ${GCSFS_SUBSYSTEM_LEADER_ADDR}" >&2
      exit 1
    fi
    sleep 2
  done
  echo "Leader DNS resolved."
fi

export PIP_CONFIG_FILE=/dev/null
unset PIP_EXTRA_INDEX_URL PIP_CONSTRAINT

# Isolate pip installs in a system-site-packages venv so prebuilt container
# torch/torch_tpu/libtpu are inherited while Debian packages without RECORD
# files (e.g. PyYAML in NGC images) can be cleanly shadowed. The image's pip is
# used through the venv interpreter, so images without ensurepip work too.
rm -rf /tmp/ssb-venv
python3 -m venv --system-site-packages --without-pip /tmp/ssb-venv
cat > /tmp/ssb-venv/bin/pip <<'EOF'
#!/usr/bin/env bash
exec /tmp/ssb-venv/bin/python -m pip "$@"
EOF
chmod +x /tmp/ssb-venv/bin/pip
export VIRTUAL_ENV=/tmp/ssb-venv
export PATH="/tmp/ssb-venv/bin:${PATH}"

checkout_gcsfs_repo "${GCSFS_REPO}" "${GCSFS_COMMIT}" /workspace/gcsfs
cd /workspace/gcsfs

# Preserve pre-installed container torch/torch_tpu/libtpu while installing group deps + gcsfs.
TORCH_CONSTRAINT=/tmp/ssb_torch_constraint.txt
write_accelerator_constraints "$TORCH_CONSTRAINT"
REQ_FILE="gcsfs/tests/perf/subsystembenchmarks/${SSB_GROUP}/requirements.txt"
if [[ -s "$TORCH_CONSTRAINT" ]]; then
  PIP_CONSTRAINT="$TORCH_CONSTRAINT" pip install -r "$REQ_FILE" >/dev/null
  # Install local editable gcsfs after group requirements so its fsspec floor wins.
  PIP_CONSTRAINT="$TORCH_CONSTRAINT" pip install -e . >/dev/null
else
  pip install -r "$REQ_FILE" >/dev/null
  # Install local editable gcsfs after group requirements so its fsspec floor wins.
  pip install -e . >/dev/null
fi
install_requirements_override "${SSB_REQUIREMENTS:-}" "$TORCH_CONSTRAINT"

COMMIT_SHA=$(git -C /workspace/gcsfs rev-parse HEAD)
export COMMIT_SHA
if [[ "${GCSFS_SUBSYSTEM_NODE_RANK}" == "0" ]]; then
  GCSFS_SUBSYSTEM_REQUIREMENTS_RESOLVED=$(pip list --format=json)
  export GCSFS_SUBSYSTEM_REQUIREMENTS_RESOLVED
fi

if [[ "$DEVICE_FLAG" == "tpu" ]] && [[ "${GCSFS_SUBSYSTEM_NODES:-1}" -gt 1 ]]; then
  collect_tpu_slice_env
fi

RUN_ARGS=(
  --preflight
  --group "${SSB_GROUP}"
  --nodes "${GCSFS_SUBSYSTEM_NODES:-1}"
  --devices-per-node "${GCSFS_SUBSYSTEM_DEVICES_PER_NODE:-8}"
  --device "${DEVICE_FLAG}"
  --bucket-prefix "${SSB_BUCKET_PREFIX}"
  --project "${SSB_PROJECT}"
  --location "${SSB_LOCATION}"
  --bucket-type "${SSB_BUCKET_TYPE:-regional}"
  --results-dir /results
)
if [[ -n "${SSB_ZONE:-}" ]]; then
  RUN_ARGS+=(--zone "${SSB_ZONE}")
fi
if [[ -n "${SSB_FILTER:-}" ]]; then
  RUN_ARGS+=(--filter "${SSB_FILTER}")
fi
if [[ -n "${SSB_CASES:-}" ]]; then
  RUN_ARGS+=(--cases "${SSB_CASES}")
fi
if [[ -n "${SSB_SWEEP_AXES:-}" ]]; then
  RUN_ARGS+=(--sweep-axes "${SSB_SWEEP_AXES}")
fi
if [[ -n "${SSB_MODEL_ID:-}" ]]; then
  RUN_ARGS+=(--model-id "${SSB_MODEL_ID}")
fi
if [[ -n "${SSB_PARALLEL_UPLOAD:-}" ]]; then
  RUN_ARGS+=(--parallel-upload "${SSB_PARALLEL_UPLOAD}")
fi
if [[ "${SSB_REQUIRE_AMPLIFICATION:-0}" == "1" ]]; then
  RUN_ARGS+=(--require-amplification)
fi

RUN_RC=0
run_forwarding_signals python3 -m gcsfs.tests.perf.subsystembenchmarks.run "${RUN_ARGS[@]}" || RUN_RC=$?

if [[ "${GCSFS_SUBSYSTEM_NODE_RANK}" == "0" ]] && [[ -n "${SSB_RESULTS_URI:-}" ]] && [[ -f /results/results.csv ]]; then
  RUN_DATE=$(date -u +%Y%m%d)
  RUN_TS=$(date -u +%Y%m%d-%H%M%S)
  DEST_URI=$(results_dest_uri "${SSB_RESULTS_URI}" "${SSB_RESULTS_BRANCH}" "${SSB_RUN_ID}" "${SSB_RELEASE_NAME}" "${RUN_DATE}" "${RUN_TS}")
  echo "Uploading /results to ${DEST_URI}/ ..."
  python3 - "$DEST_URI" <<'PY'
import os
import sys

import gcsfs

dest = sys.argv[1].rstrip("/")
fs = gcsfs.GCSFileSystem()
for name in sorted(os.listdir("/results")):
    local_path = os.path.join("/results", name)
    if os.path.isfile(local_path):
        fs.put(local_path, f"{dest}/{name}")
print(f"Uploaded results to {dest}/")
PY
fi

exit "$RUN_RC"
