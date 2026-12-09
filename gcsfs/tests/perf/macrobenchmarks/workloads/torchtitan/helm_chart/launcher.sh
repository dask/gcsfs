#!/usr/bin/env bash
set -euo pipefail

# Usage: write_pip_inputs CONSTRAINTS_OUT [SRC_REQS DST_REQS]...
# Pins the image's accelerator stack (PIN_PACKAGES) in CONSTRAINTS_OUT, then
# copies each requirements file without those packages or gcsfs, so framework
# pins cannot replace the image's builds and gcsfs is installed last.
write_pip_inputs() {
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - "$@" <<'PY'
import importlib.metadata
import os
import re
import sys


def normalize(name):
    return re.sub(r"[-_.]+", "-", name).lower()


constraints_path, *pairs = sys.argv[1:]
pins = {}
for pkg in os.environ.get("PIN_PACKAGES", "torch torch-tpu libtpu").split():
    try:
        pins[normalize(pkg)] = f"{pkg}=={importlib.metadata.version(pkg)}"
    except importlib.metadata.PackageNotFoundError:
        pass
with open(constraints_path, "w", encoding="utf-8") as out:
    out.writelines(f"{pin}\n" for pin in pins.values())

skip = set(pins) | {"gcsfs"}
for src, dst in zip(pairs[::2], pairs[1::2]):
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as out:
        for line in fin:
            name = re.split(r"[=<>!~;@\s\[]", line.strip(), maxsplit=1)[0]
            if name.startswith(("#", "-")) or normalize(name) not in skip:
                out.write(line)
PY
}

scrub_gke_multihost_tpu_env() {
  unset TPU_WORKER_HOSTNAMES TPU_WORKER_ID TPU_PROCESS_ADDRESSES TPU_PROCESS_PORT JOB_COMPLETION_INDEX
}

# Prints TORCH_TPU_TOPOLOGY, TORCH_TPU_SLICEBUILDER_ADDRESSES and NODE_RANK from
# `python3 -m torch.tpu.distributed` output, one per line (empty if missing).
parse_tpu_slice_env() {
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 RAW_TPU_ENV="$1" python3 - <<'PY'
import os, re, shlex

vals = {}
for line in os.environ["RAW_TPU_ENV"].splitlines():
    match = re.match(r"^(?:export\s+)?([A-Z0-9_]+)=(.*)$", line.strip())
    if not match:
        continue
    key, raw_val = match.group(1), match.group(2).strip()
    try:
        parts = shlex.split(raw_val)
        parsed_val = parts[0] if len(parts) == 1 else raw_val
    except ValueError:
        parsed_val = raw_val.strip("\"'")
    vals[key] = parsed_val

print(vals.get("TORCH_TPU_TOPOLOGY", ""))
print(vals.get("TORCH_TPU_SLICEBUILDER_ADDRESSES", ""))
print(vals.get("NODE_RANK", ""))
PY
}

collect_tpu_slice_env() {
  echo "Collecting multi-host TorchTPU slice configuration..."
  local raw_tpu_env="" slice_topo="" slice_addrs="" tpu_node_rank="" err_file
  local -a fields
  err_file=$(mktemp)
  for _ in $(seq 1 60); do
    raw_tpu_env=$(env -u TORCH_DEVICE_BACKEND_AUTOLOAD \
      TORCH_TPU_TOPOLOGY="${TPU_TOPOLOGY_HINT}" \
      TORCH_TPU_DEVICES_PER_HOST="${RANKS_PER_NODE}" \
      NODE_RANK="${NODE_RANK:-0}" \
      python3 -m torch.tpu.distributed 2>"$err_file") || { sleep 2; continue; }
    # mapfile keeps empty lines, so a missing value cannot shift the others.
    mapfile -t fields < <(parse_tpu_slice_env "$raw_tpu_env")
    slice_topo="${fields[0]:-}"
    slice_addrs="${fields[1]:-}"
    tpu_node_rank="${fields[2]:-}"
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
  if [[ -n "$tpu_node_rank" ]] && [[ "$tpu_node_rank" != "${NODE_RANK:-0}" ]]; then
    echo "ERROR: TorchTPU assigned node rank ${tpu_node_rank}, but this pod is NODE_RANK=${NODE_RANK:-0}." >&2
    exit 1
  fi
  export TORCH_TPU_TOPOLOGY="$slice_topo"
  export TORCH_TPU_SLICEBUILDER_ADDRESSES="$slice_addrs"
  export TORCH_TPU_DEVICES_PER_HOST="${RANKS_PER_NODE}"
  echo "  slice_topology=${TORCH_TPU_TOPOLOGY} tpu_node_rank=${tpu_node_rank:-unknown}"
}

checkout_git_repo() {
  local repo="$1"
  local ref="$2"
  local dest="$3"
  rm -rf "$dest"
  mkdir -p "$(dirname "$dest")"
  git init "$dest" >/dev/null
  git -C "$dest" remote add origin "$repo"
  git -C "$dest" fetch --depth 1 origin "$ref"
  git -C "$dest" checkout --detach FETCH_HEAD
  echo "Checked out ${repo} at $(git -C "$dest" rev-parse HEAD)"
}

# PID 1 ignores an untrapped SIGTERM, and torchrun installs its own handler only
# after rendezvous. Keep bash as PID 1, forward TERM/INT to the child (torchrun
# then stops its ranks), and return the child's exit status.
run_forwarding_signals() {
  "$@" &
  local _tt_child_pid=$!
  trap 'kill -TERM "$_tt_child_pid" 2>/dev/null || true' TERM INT
  local rc
  while :; do
    rc=0
    wait "$_tt_child_pid" || rc=$?
    # wait also returns when a trapped signal arrives; keep waiting for exit.
    kill -0 "$_tt_child_pid" 2>/dev/null || break
  done
  trap - TERM INT
  return "$rc"
}

default_torchtitan_config() {
  local accelerator="$1"
  local model="$2"
  case "${accelerator}:${model}" in
    gpu:llama3_70b) echo "llama3_70b_gcsfs" ;;
    gpu:qwen3_5_397b) echo "qwen3_5_397b_gcsfs" ;;
    gpu:deepseek_v3_671b) echo "deepseek_v3_671b_gcsfs" ;;
    tpu:llama3_70b) echo "llama3_70b_tpu_gcsfs" ;;
    tpu:qwen3_5_397b) echo "qwen3_5_397b_tpu_gcsfs" ;;
    tpu:deepseek_v3_671b)
      echo "ERROR: TORCHTITAN_MODEL=deepseek_v3_671b is only supported when ACCELERATOR=gpu." >&2
      return 1
      ;;
    *)
      echo "ERROR: TORCHTITAN_MODEL must be one of llama3_70b, qwen3_5_397b, deepseek_v3_671b (got '${model}')." >&2
      return 1
      ;;
  esac
}

# Prints the FlashAttention wheel that TorchTitan's varlen attention requires for a
# CUDA compute-capability major version (FA4 on SM100+, FA3 on SM90), matching
# upstream scripts/install_rl_env.sh. Prints nothing when FA2 is enough.
flash_attn_requirement() {
  if [[ "$1" -ge 10 ]]; then
    echo "flash-attn-4[cu13]>=4.0.0b38"
  elif [[ "$1" -eq 9 ]]; then
    echo "flash-attn-3"
  fi
}

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  return 0
fi

# Exit at the next command boundary if the pod is stopped during setup.
trap 'exit 143' TERM INT

export PYTHONUNBUFFERED=1
ACCELERATOR="${ACCELERATOR:-gpu}"
TORCHTITAN_MODEL="${TORCHTITAN_MODEL:-llama3_70b}"
RANKS_PER_NODE="${RANKS_PER_NODE:-${GPUS_PER_NODE:-8}}"
NNODES="${NNODES:-1}"
NODE_RANK="${NODE_RANK:-${JOB_COMPLETION_INDEX:-0}}"

echo "Starting TorchTitan (${ACCELERATOR}) workload launcher script..."

# Validate required inputs before any apt, git, or pip work.
case "${ACCELERATOR}" in
  gpu|tpu) ;;
  *)
    echo "ERROR: ACCELERATOR must be 'gpu' or 'tpu' (got '${ACCELERATOR}')." >&2
    exit 1
    ;;
esac
# Also validates TORCHTITAN_MODEL (exits on unknown models or TPU DeepSeek-V3).
DEFAULT_TORCHTITAN_CONFIG="$(default_torchtitan_config "${ACCELERATOR}" "${TORCHTITAN_MODEL}")"
if [[ -z "${DATASET_PATH:-}" ]]; then
  echo "ERROR: gcsfs.datasetPath (DATASET_PATH) is required." >&2
  exit 1
fi
if [[ -z "${CKPT_WRITE_PATH:-}" && -z "${CKPT_LOAD_PATH:-}" ]]; then
  echo "ERROR: gcsfs.ckptWritePath (CKPT_WRITE_PATH) is required." >&2
  exit 1
fi
# Only gs:// tokenizer sources are staged below. Anything else would leave
# TorchTitan's hf_assets_path at its upstream default and fail to load.
if [[ "${MODEL_ID:-}" != gs://* ]]; then
  echo "ERROR: workload.modelId (MODEL_ID) must be a gs:// path (got '${MODEL_ID:-}')." >&2
  exit 1
fi
if [[ "${ACCELERATOR}" == "tpu" && "${NNODES}" -gt 1 && -z "${TPU_TOPOLOGY_HINT:-}" ]]; then
  echo "ERROR: TPU_TOPOLOGY_HINT is required for multi-node TPU runs." >&2
  exit 1
fi

if [[ "${ACCELERATOR}" == "gpu" ]]; then
  # Configure legacy GPUDirect-RDMA (gIB) when nccl-plugin-installer mounted /usr/local/gib.
  if [[ -f /usr/local/gib/scripts/set_nccl_env.sh ]]; then
    echo "Sourcing /usr/local/gib/scripts/set_nccl_env.sh..."
    set +u
    # shellcheck disable=SC1091
    source /usr/local/gib/scripts/set_nccl_env.sh
    set -u
    export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME_OVERRIDE:-eth0,eth1}"
    if [[ -f /usr/local/gib/configs/tuner_config_a3u.txtpb ]]; then
      export NCCL_TUNER_CONFIG_PATH="/usr/local/gib/configs/tuner_config_a3u.txtpb"
    fi
  fi
  if [[ -f "/usr/local/gib/configs/guest_config.txtpb" ]]; then
    export NCCL_SHIMNET_GUEST_CONFIG_CHECKER_CONFIG_FILE="/usr/local/gib/configs/guest_config.txtpb"
  fi
  if [[ -n "${NCCL_PLUGIN_PATH:-}" ]]; then
    export LD_LIBRARY_PATH="${NCCL_PLUGIN_PATH}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    echo "LD_LIBRARY_PATH is set to: $LD_LIBRARY_PATH"
  fi
  export TORCH_NCCL_AVOID_RECORD_STREAMS="${TORCH_NCCL_AVOID_RECORD_STREAMS:-1}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
fi

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"

# Wait for head node DNS resolution when running multi-node JobSet (up to 5 minutes).
if [[ "${NNODES}" -gt 1 ]] && [[ -n "${MASTER_ADDR:-}" ]]; then
  echo "Waiting for head node (${MASTER_ADDR}) to resolve..."
  DNS_ATTEMPTS=0
  until getent hosts "${MASTER_ADDR}"; do
    DNS_ATTEMPTS=$((DNS_ATTEMPTS + 1))
    if [[ "${DNS_ATTEMPTS}" -ge 150 ]]; then
      echo "ERROR: Timed out waiting for head node (${MASTER_ADDR}) DNS resolution." >&2
      exit 1
    fi
    echo "Still waiting for ${MASTER_ADDR} (attempt ${DNS_ATTEMPTS}/150)..."
    sleep 2
  done
  echo "Head node (${MASTER_ADDR}) resolved successfully."
fi

export PIP_CONFIG_FILE=/dev/null
unset PIP_EXTRA_INDEX_URL PIP_CONSTRAINT
if [[ -n "${HOST_CACHE_PATH:-}" ]]; then
  export PIP_CACHE_DIR="${HOST_CACHE_PATH}/pip"
fi

TORCH_CONSTRAINT=/tmp/torchtitan_torch_constraint.txt
TORCHTITAN_CLONE_DIR=""

if [[ "${ACCELERATOR}" == "gpu" ]]; then
  # Upstream pytorch/torchtitan `main` tracks PyTorch nightly, and the NGC image's
  # pre-release torch lacks APIs it imports (e.g. torch.distributed.pipelining
  # .analyze_pipeline_activation_liveness), so replace torch and torchao with
  # matching nightlies, then install TorchTitan `main` pinned to that torch.
  TORCH_NIGHTLY_INDEX="${TORCH_NIGHTLY_INDEX:-https://download.pytorch.org/whl/nightly/cu132}"
  echo "Installing PyTorch + torchao nightlies from ${TORCH_NIGHTLY_INDEX}..."
  pip uninstall -y torchtitan || true  # NGC ships an unreleased TorchTitan snapshot.
  pip install --pre --force-reinstall --no-deps torch --index-url "${TORCH_NIGHTLY_INDEX}"
  pip install --pre torch --index-url "${TORCH_NIGHTLY_INDEX}"
  USE_CPP=0 pip install --pre --upgrade torchao --index-url "${TORCH_NIGHTLY_INDEX}"

  write_pip_inputs "${TORCH_CONSTRAINT}"
  export PIP_CONSTRAINT="${TORCH_CONSTRAINT}"

  echo "Installing upstream TorchTitan main..."
  pip install -r /etc/workload-config/requirements.txt
  if [[ "${TORCHTITAN_MODEL}" == "qwen3_5_397b" ]]; then
    echo "Installing multimodal VLM dependencies (nightly torchvision, av, FlashAttention)..."
    pip install --pre --force-reinstall --no-deps torchvision --index-url "${TORCH_NIGHTLY_INDEX}"
    pip install av
    # Qwen3.5's vision encoder uses varlen attention, which needs FA4 (SM100+) or
    # FA3 (SM90). The image's FA2 build does not match the nightly torch ABI and
    # shadows the flash_attn namespace, so remove it first.
    pip uninstall -y flash-attn || true
    CUDA_MAJOR="$(python3 -c 'import torch; print(torch.cuda.get_device_capability()[0])')"
    FLASH_ATTN_REQ="$(flash_attn_requirement "${CUDA_MAJOR}")"
    if [[ "${CUDA_MAJOR}" -ge 10 ]]; then
      # FA4 is published only on PyPI.
      pip install "${FLASH_ATTN_REQ}"
    elif [[ -n "${FLASH_ATTN_REQ}" ]]; then
      # FA3 comes only from the PyTorch index. PyPI has an unrelated flash-attn-3.
      pip install "${FLASH_ATTN_REQ}" --index-url "${TORCH_NIGHTLY_INDEX}"
    fi
  fi
else
  # Isolate pip installs in a system-site-packages venv so prebuilt container
  # torch/torch_tpu/libtpu stay untouched while shadowing system packages cleanly.
  rm -rf /tmp/tt-venv
  python3 -m venv --system-site-packages --without-pip /tmp/tt-venv
  cat > /tmp/tt-venv/bin/pip <<'EOF'
#!/usr/bin/env bash
exec /tmp/tt-venv/bin/python -m pip "$@"
EOF
  chmod +x /tmp/tt-venv/bin/pip
  export VIRTUAL_ENV=/tmp/tt-venv
  export PATH="/tmp/tt-venv/bin:${PATH}"

  write_pip_inputs "${TORCH_CONSTRAINT}"
  export PIP_CONSTRAINT="${TORCH_CONSTRAINT}"

  if [[ -d /torchtitan/torchtitan/experiments/tpu ]]; then
    export PYTHONPATH="/torchtitan${PYTHONPATH:+:${PYTHONPATH}}"
  fi

  if TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 - <<'PY'
import importlib.util
import sys

try:
    found = importlib.util.find_spec("torchtitan.experiments.tpu") is not None
except ModuleNotFoundError:
    found = False
sys.exit(0 if found else 1)
PY
  then
    echo "Using pre-installed torchtitan.experiments.tpu from container image."
  else
    if ! command -v git >/dev/null 2>&1; then
      apt-get update -qq && apt-get install -y --no-install-recommends git ca-certificates >/dev/null
    fi
    TPU_TORCHTITAN_REPO="${TPU_TORCHTITAN_REPO:-https://github.com/google-pytorch/torchtitan.git}"
    TPU_TORCHTITAN_REF="${TPU_TORCHTITAN_REF:-main}"
    TORCHTITAN_CLONE_DIR="/workspace/torchtitan"
    checkout_git_repo "${TPU_TORCHTITAN_REPO}" "${TPU_TORCHTITAN_REF}" "${TORCHTITAN_CLONE_DIR}"

    # google-pytorch/torchtitan has no pyproject.toml; install TPU and base deps
    # in separate pip calls because tokamax and tyro declare conflicting typeguard pins.
    TPU_REQS_FILTERED=/tmp/torchtitan_tpu_requirements.txt
    BASE_REQS_FILTERED=/tmp/torchtitan_base_requirements.txt
    write_pip_inputs "${TORCH_CONSTRAINT}" \
      "${TORCHTITAN_CLONE_DIR}/torchtitan/experiments/tpu/requirements.txt" "${TPU_REQS_FILTERED}" \
      "${TORCHTITAN_CLONE_DIR}/requirements.txt" "${BASE_REQS_FILTERED}"

    echo "Installing google-pytorch/torchtitan TPU dependencies..."
    # jax and jaxlib come from these requirements (tokamax needs jax>=0.12), while
    # torch, torch_tpu and libtpu stay at the image's builds. The image's flax
    # 0.12.9 nnx module fails under tokamax->qwix on the removed
    # jax.experimental.hijax.HiPrimitive, so require a newer flax.
    pip install -r "${TPU_REQS_FILTERED}" "flax>=0.12.10"
    echo "Installing google-pytorch/torchtitan base dependencies..."
    pip install -r "${BASE_REQS_FILTERED}"
    export PYTHONPATH="${TORCHTITAN_CLONE_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
  fi
fi

# Install the gcsfs build under test in its own pip call.
# google-pytorch/torchtitan caps datasets<4.8 (which caps fsspec<=2026.2.0).
# Installing gcsfs separately keeps its fsspec floor over framework caps.
if [[ -n "${REQUIREMENTS:-}" ]]; then
  echo "Installing custom requirements: ${REQUIREMENTS}"
  # Helm values may hold one spec per line, so treat newlines as separators.
  read -r -a REQ_SPECS <<< "${REQUIREMENTS//$'\n'/ }"
  pip install --no-cache-dir -- "${REQ_SPECS[@]}"
  pip install --no-cache-dir --no-deps --force-reinstall -- "${REQ_SPECS[@]}"
else
  pip install --upgrade gcsfs
fi

# Record the exact TorchTitan commit and runtime versions this run used.
TORCH_DEVICE_BACKEND_AUTOLOAD=0 TORCHTITAN_CLONE_DIR="${TORCHTITAN_CLONE_DIR}" python3 - <<'PY'
import importlib.metadata
import json
import os
import subprocess
import torch

def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None

commit = None
tt_version = _pkg_version("torchtitan") or "source"
clone_dir = os.environ.get("TORCHTITAN_CLONE_DIR", "")
if clone_dir and os.path.isdir(os.path.join(clone_dir, ".git")):
    # The commit is logged metadata only, so a git failure must not stop the run.
    try:
        commit = subprocess.check_output(
            ["git", "-C", clone_dir, "rev-parse", "HEAD"], text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError) as err:
        print(f"WARNING: could not read the TorchTitan commit: {err}", flush=True)
else:
    try:
        direct = importlib.metadata.distribution("torchtitan").read_text("direct_url.json")
        if direct:
            commit = json.loads(direct).get("vcs_info", {}).get("commit_id")
    except importlib.metadata.PackageNotFoundError:
        pass

parts = [f"torch {torch.__version__}"]
for extra in ("torch-tpu", "libtpu"):
    ver = _pkg_version(extra)
    if ver:
        parts.append(f"{extra.replace('-', '_')} {ver}")
parts.extend([
    f"torchtitan {tt_version}",
    f"torchtitan_commit {commit}",
    f"gcsfs {importlib.metadata.version('gcsfs')}",
])
print("Workload Versions : " + " : ".join(parts), flush=True)
PY

# Stage lightweight tokenizer files once per node before torchrun.
if [[ "${MODEL_ID:-}" == gs://* ]]; then
  MODEL_SLUG="$(echo "${MODEL_ID}" | tr '/:' '__')"
  CACHE_ROOT="${HOST_CACHE_PATH:-/dev/shm}/torchtitan_tokenizer"
  mkdir -p "${CACHE_ROOT}"
  export LOCAL_TOKENIZER_PATH="${CACHE_ROOT}/${MODEL_SLUG}"
  READY_FILE="${LOCAL_TOKENIZER_PATH}/.ready"
  LOCK_FILE="${CACHE_ROOT}/.${MODEL_SLUG}.lock"
  (
    if command -v flock >/dev/null 2>&1; then
      flock -x 9
    fi
    if [[ ! -f "${READY_FILE}" ]]; then
      STAGE_TMP="$(mktemp -d "${CACHE_ROOT}/.${MODEL_SLUG}.tmp.XXXXXX")"
      TORCH_DEVICE_BACKEND_AUTOLOAD=0 STAGE_TMP_DIR="${STAGE_TMP}" python3 - <<'PY'
import os
import fsspec

model_id = os.environ["MODEL_ID"].rstrip("/")
stage_dir = os.environ["STAGE_TMP_DIR"]
fs, _ = fsspec.core.url_to_fs(model_id)
downloaded = 0
for remote_path in fs.ls(model_id, detail=False):
    fname = os.path.basename(remote_path.rstrip("/"))
    if any(pat in fname.lower() for pat in ("tokenizer", "special_tokens", "config.json")):
        fs.get(remote_path, os.path.join(stage_dir, fname))
        downloaded += 1
if downloaded == 0:
    raise RuntimeError(f"No tokenizer/config files found under {model_id}")
PY
      rm -rf "${LOCAL_TOKENIZER_PATH}"
      mv "${STAGE_TMP}" "${LOCAL_TOKENIZER_PATH}"
      touch "${READY_FILE}"
    fi
  ) 9>"${LOCK_FILE}"
fi

# Mount the recipe modules from the chart's ConfigMap on PYTHONPATH.
export PYTHONPATH="/etc/workload-config${PYTHONPATH:+:${PYTHONPATH}}"

if [[ "${ACCELERATOR}" == "tpu" ]]; then
  TORCHTITAN_MODULE="${TORCHTITAN_MODULE:-torchtitan_tpu_train}"
  TORCHTITAN_CONFIG="${TORCHTITAN_CONFIG:-${DEFAULT_TORCHTITAN_CONFIG}}"
  TRAIN_ARGS=(-m torchtitan_tpu_train --module "${TORCHTITAN_MODULE}" --config "${TORCHTITAN_CONFIG}" "$@")
  if [[ "${NNODES}" -gt 1 ]]; then
    collect_tpu_slice_env
  else
    scrub_gke_multihost_tpu_env
    export GLOO_SOCKET_IFNAME="lo"
  fi
else
  TORCHTITAN_MODULE="${TORCHTITAN_MODULE:-torchtitan_train}"
  TORCHTITAN_CONFIG="${TORCHTITAN_CONFIG:-${DEFAULT_TORCHTITAN_CONFIG}}"
  TRAIN_ARGS=(-m torchtitan.train --module "${TORCHTITAN_MODULE}" --config "${TORCHTITAN_CONFIG}" "$@")
fi

# Static rendezvous preserves --node_rank so global rank 0 always runs on node 0
# (c10d orders nodes by hostname, which breaks TorchTPU slice alignment).
if [[ "${NNODES}" -eq 1 ]]; then
  TORCHRUN_ARGS=(
    --standalone
    --nproc_per_node="${RANKS_PER_NODE}"
  )
else
  TORCHRUN_ARGS=(
    --nnodes="${NNODES}"
    --nproc_per_node="${RANKS_PER_NODE}"
    --node_rank="${NODE_RANK}"
    --rdzv_id="${JOB_UUID:-torchtitan-job}"
    --rdzv_backend=static
    --rdzv_endpoint="${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT:-29500}"
    --rdzv_conf="timeout=${TORCH_DISTRIBUTED_TIMEOUT_SECONDS:-3600}"
  )
fi

echo "Launching TorchTitan (${ACCELERATOR}) distributed training via torchrun..."
echo "  NNODES=${NNODES}"
echo "  RANKS_PER_NODE=${RANKS_PER_NODE}"
echo "  NODE_RANK=${NODE_RANK}"
echo "  RDZV_ENDPOINT=${MASTER_ADDR:-127.0.0.1}:${MASTER_PORT:-29500}"
echo "  TORCHTITAN_MODEL=${TORCHTITAN_MODEL}"
echo "  TORCHTITAN_FLAVOR=${TORCHTITAN_FLAVOR:-<recipe default>}"
echo "  RECIPE=${TORCHTITAN_MODULE}.${TORCHTITAN_CONFIG}"

if [[ "${ACCELERATOR}" == "tpu" && "${NNODES}" -eq 1 && "${RANKS_PER_NODE}" -gt 1 ]]; then
  TPU_EXEC_HELPER=/tmp/torchtitan_tpu_single_host_exec.py
  cat > "${TPU_EXEC_HELPER}" <<'PY'
import os
import sys
import torch.tpu.distributed

nproc_per_node = int(sys.argv[1])
rest = sys.argv[2:]
torch.tpu.distributed.set_tpu_launch_env(nnodes=1, nproc_per_node=nproc_per_node)
os.execv(sys.executable, [sys.executable, "-m", "torch.distributed.run", *rest])
PY
  run_forwarding_signals python3 "${TPU_EXEC_HELPER}" "${RANKS_PER_NODE}" "${TORCHRUN_ARGS[@]}" "${TRAIN_ARGS[@]}"
else
  run_forwarding_signals python3 -m torch.distributed.run "${TORCHRUN_ARGS[@]}" "${TRAIN_ARGS[@]}"
fi
