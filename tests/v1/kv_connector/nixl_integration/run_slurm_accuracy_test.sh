#!/bin/bash
# NIXL prefill/decode accuracy test with the two roles on two Slurm nodes, KV
# moving over EFA (NIXL's LIBFABRIC backend). Run it from a Slurm login node: it
# submits itself with sbatch and waits, so a CI step passes or fails with the job.
#
# Needs docker on the nodes, a checkout on a filesystem the nodes share, and
# python3 with venv on the first node (it runs the proxy and the eval client).
# Knobs: IMAGE, MODEL, TP, HF_CACHE (the servers' model cache), PD_VENV. SBATCH_PARTITION selects a partition.
set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  script=$(realpath "$0")
  name="nixl-pd-efa-${BUILDKITE_JOB_ID:-$$}"
  log="${PWD}/${name}.log"
  : > "$log"
  tail -F "$log" 2>/dev/null &
  tail_pid=$!
  # sbatch --wait keeps a cancelled step's job alive, so cancel it on any exit.
  trap 'scancel --name="$name" 2>/dev/null || true; kill "$tail_pid" 2>/dev/null || true' EXIT
  trap 'exit 143' TERM INT
  sbatch --wait --nodes=2 --exclusive --job-name="$name" --output="$log" \
    --export=ALL,GIT_ROOT="$(cd "$(dirname "$script")/../../../.." && pwd -P)" "$script" &
  wait $!
  exit
fi

# Inside the job, on the first node.
export MODEL=${MODEL:-Qwen/Qwen3-0.6B} TP=${TP:-8}
export IMAGE=${IMAGE:-vllm/vllm-openai:efa-nightly}
export HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
VENV=${PD_VENV:-$HOME/.cache/vllm-pd-venv}
TEST_DIR="${GIT_ROOT}/tests/v1/kv_connector/nixl_integration"

mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
ip_of() { getent ahostsv4 "$1" | awk 'NR == 1 { print $1 }'; }
PREFILL_IP=$(ip_of "${NODES[0]}")
DECODE_IP=$(ip_of "${NODES[1]}")
on() { local node=$1; shift; srun --nodes=1 --ntasks=1 --nodelist="$node" --overlap "$@" < /dev/null; }

cleanup() {
  kill "$(jobs -pr)" 2>/dev/null || true
  for node in "${NODES[@]}"; do on "$node" docker rm -f pd-server >/dev/null 2>&1 || true; done
}
trap cleanup EXIT

# serve <node> <ip> <port> <kv_role>: one vLLM server in a container, with the
# EFA devices mapped and NIXL pinned to LIBFABRIC.
serve() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$4"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  # The script is single-quoted to expand on the node, with ip, port and config
  # as $0, $1 and $2.
  # shellcheck disable=SC2016
  on "$1" bash -c '
    devs=(); for d in /dev/infiniband/*; do [[ -c $d ]] && devs+=(--device "$d"); done
    docker rm -f pd-server >/dev/null 2>&1 || true
    docker pull -q "$IMAGE" > /dev/null
    exec docker run --rm --name pd-server --network host --gpus all --ipc=host \
      --ulimit memlock=-1 "${devs[@]}" -v "$HF_CACHE:/root/.cache/huggingface" \
      -e FI_PROVIDER=efa -e VLLM_NIXL_SIDE_CHANNEL_HOST="$0" -e VLLM_KV_CACHE_LAYOUT=HND \
      --entrypoint vllm "$IMAGE" serve "$MODEL" --host "$0" --port "$1" \
      --tensor-parallel-size "$TP" --block-size 128 --gpu-memory-utilization 0.2 \
      --enforce-eager --kv-transfer-config "$2"' "$2" "$3" "$kv"
}
serve "${NODES[0]}" "$PREFILL_IP" 8100 kv_producer &
serve "${NODES[1]}" "$DECODE_IP" 8200 kv_consumer &

for url in "http://${PREFILL_IP}:8100" "http://${DECODE_IP}:8200"; do
  timeout 1800 bash -c "until curl -sf $url/health > /dev/null; do sleep 5; done"
done

if [[ ! -x "$VENV/bin/python" ]]; then
  python3 -m venv "$VENV"
  "$VENV/bin/pip" -q install "lm-eval[api]" transformers pytest openai requests \
    prometheus_client httpx fastapi uvicorn
fi
"$VENV/bin/python" "$TEST_DIR/toy_proxy_server.py" --port 8192 \
  --prefiller-hosts "$PREFILL_IP" --prefiller-ports 8100 \
  --decoder-hosts "$DECODE_IP" --decoder-ports 8200 &
sleep 5
TEST_MODEL=$MODEL DECODE_URLS="http://${DECODE_IP}:8200" \
  "$VENV/bin/python" -m pytest -s -x "$TEST_DIR/test_accuracy.py"
