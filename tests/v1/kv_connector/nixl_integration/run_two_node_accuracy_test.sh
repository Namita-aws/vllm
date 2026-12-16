#!/bin/bash
# NIXL prefill/decode accuracy test with the two servers on two different nodes,
# moving KV over EFA (NIXL's LIBFABRIC backend).
#
# Run it on a host that can ssh to both nodes and has python3 with venv. The nodes
# need docker (with sudo if the user is not in the docker group) and their EFA
# devices; the servers run in IMAGE. Settings, all from the environment:
#   PREFILL_NODE, DECODE_NODE  the two nodes (required)
#   IMAGE     vLLM image, pulled on both nodes (default vllm/vllm-openai:efa-nightly)
#   MODEL, TP model and tensor-parallel size of each server (default Qwen/Qwen3-0.6B, 8)
#   HF_CACHE  the servers' model cache on the nodes (default ~/.cache/huggingface)
#   PD_VENV   virtualenv of the proxy and the eval client (default ~/.cache/vllm-pd-venv)
#   SSH_OPTS  options for ssh (default -o BatchMode=yes)
set -euo pipefail

: "${PREFILL_NODE:?set PREFILL_NODE}" "${DECODE_NODE:?set DECODE_NODE}"
export MODEL=${MODEL:-Qwen/Qwen3-0.6B} TP=${TP:-8}
IMAGE=${IMAGE:-vllm/vllm-openai:efa-nightly}
HF_CACHE=${HF_CACHE:-$HOME/.cache/huggingface}
VENV=${PD_VENV:-$HOME/.cache/vllm-pd-venv}
SSH_OPTS=${SSH_OPTS:--o BatchMode=yes}
TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

ip_of() { getent ahostsv4 "$1" | awk 'NR == 1 { print $1 }'; }
PREFILL_IP=$(ip_of "$PREFILL_NODE")
DECODE_IP=$(ip_of "$DECODE_NODE")
# shellcheck disable=SC2086
on() { local node=$1; shift; ssh -n $SSH_OPTS "$node" "$(printf '%q ' "$@")"; }

cleanup() {
  jobs -pr | xargs -r kill 2>/dev/null || true
  for node in "$PREFILL_NODE" "$DECODE_NODE"; do
    on "$node" bash -c 'docker rm -f pd-server || sudo docker rm -f pd-server' >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT

# serve <node> <ip> <port> <kv_role>: one vLLM server in a container, with the EFA
# devices mapped and NIXL pinned to LIBFABRIC.
serve() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$4"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  # The script is single-quoted to expand on the node, with ip, port and config
  # as $0, $1 and $2.
  # shellcheck disable=SC2016
  on "$1" env IMAGE="$IMAGE" MODEL="$MODEL" TP="$TP" HF_CACHE="$HF_CACHE" bash -c '
    devs=(); for d in /dev/infiniband/*; do [[ -c $d ]] && devs+=(--device "$d"); done
    docker info > /dev/null 2>&1 || docker() { sudo docker "$@"; }
    docker rm -f pd-server >/dev/null 2>&1 || true
    docker pull -q "$IMAGE" > /dev/null
    docker run --rm --name pd-server --network host --gpus all --ipc=host \
      --ulimit memlock=-1 "${devs[@]}" -v "$HF_CACHE:/root/.cache/huggingface" \
      -e FI_PROVIDER=efa -e VLLM_NIXL_SIDE_CHANNEL_HOST="$0" -e VLLM_KV_CACHE_LAYOUT=HND \
      --entrypoint vllm "$IMAGE" serve "$MODEL" --host "$0" --port "$1" \
      --tensor-parallel-size "$TP" --block-size 128 --gpu-memory-utilization 0.2 \
      --enforce-eager --kv-transfer-config "$2"' "$2" "$3" "$kv"
}
serve "$PREFILL_NODE" "$PREFILL_IP" 8100 kv_producer &
serve "$DECODE_NODE" "$DECODE_IP" 8200 kv_consumer &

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
