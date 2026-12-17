#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# NIXL prefill/decode accuracy test across two nodes, moving KV over EFA
# (NIXL's LIBFABRIC backend). Like .buildkite/amd-disagg/vllm_disagg.sh, the
# same command runs on every node, each in the vLLM image, and the node's rank
# picks its part:
#
#   rank 0  prefill server, then the toy proxy and test_accuracy.py against
#           both servers. Its exit code is the test result.
#   rank 1  decode server, until it is stopped.
#
# Whatever starts the nodes stops rank 1 once rank 0 has exited. Settings, all
# from the environment:
#   NODE_RANK  0 or 1 (required)
#   IPADDRS    "<prefill ip>,<decode ip>", the same on both nodes (required)
#   MODEL, TP  model and tensor-parallel size of each server
#              (default Qwen/Qwen3-0.6B, 8)
#
# Example, one shell per node:
#   IPADDRS=10.0.0.1,10.0.0.2 NODE_RANK=1 bash run_two_node_accuracy_test.sh
#   IPADDRS=10.0.0.1,10.0.0.2 NODE_RANK=0 bash run_two_node_accuracy_test.sh
set -euo pipefail

: "${NODE_RANK:?set NODE_RANK to 0 (prefill) or 1 (decode)}"
IFS=',' read -r PREFILL_IP DECODE_IP EXTRA <<< "${IPADDRS:?set IPADDRS}"
if [[ -z "${DECODE_IP}" || -n "${EXTRA}" ]]; then
  echo "IPADDRS must be '<prefill ip>,<decode ip>', got '${IPADDRS}'" >&2
  exit 2
fi
export MODEL=${MODEL:-Qwen/Qwen3-0.6B}
TP=${TP:-8}
PREFILL_PORT=8100
DECODE_PORT=8200
PROXY_PORT=8192
TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

# serve <ip> <port> <kv_role>: one vLLM server, with NIXL pinned to LIBFABRIC
# on the EFA provider. exec, so a signal to this process reaches vLLM.
serve() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$3"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  export FI_PROVIDER=efa NIXL_LOG_LEVEL=INFO VLLM_NIXL_SIDE_CHANNEL_HOST="$1" \
    VLLM_KV_CACHE_LAYOUT=HND
  exec vllm serve "$MODEL" --host "$1" --port "$2" --tensor-parallel-size "$TP" \
    --block-size 128 --gpu-memory-utilization 0.2 --enforce-eager \
    --kv-transfer-config "$kv"
}

# wait_for <url> <seconds>: fail early if this node's server has exited.
wait_for() {
  local end=$((SECONDS + $2))
  until curl -sf "$1" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
      echo "The prefill server exited before $1 was up" >&2
      return 1
    fi
    if ((SECONDS >= end)); then
      echo "Timed out waiting for $1" >&2
      return 1
    fi
    sleep 5
  done
}

case "$NODE_RANK" in
1)
  serve "$DECODE_IP" "$DECODE_PORT" kv_consumer
  ;;
0)
  serve "$PREFILL_IP" "$PREFILL_PORT" kv_producer &
  SERVER_PID=$!
  PROXY_PID=
  cleanup() {
    local pid
    for pid in $PROXY_PID $SERVER_PID; do kill -TERM "$pid" 2>/dev/null || true; done
    wait 2>/dev/null || true
  }
  trap cleanup EXIT
  wait_for "http://${PREFILL_IP}:${PREFILL_PORT}/health" 1800
  wait_for "http://${DECODE_IP}:${DECODE_PORT}/health" 1800

  python "$TEST_DIR/toy_proxy_server.py" --port "$PROXY_PORT" \
    --prefiller-hosts "$PREFILL_IP" --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$DECODE_IP" --decoder-ports "$DECODE_PORT" &
  PROXY_PID=$!
  wait_for "http://localhost:${PROXY_PORT}/healthcheck" 120

  # --noconftest: tests/conftest.py imports test-only packages the release
  # image does not ship. no:cacheprovider: the image may be read-only.
  TEST_MODEL=$MODEL DECODE_URLS="http://${DECODE_IP}:${DECODE_PORT}" \
    python -m pytest -s -x --noconftest -p no:cacheprovider \
    "$TEST_DIR/test_accuracy.py"
  ;;
*)
  echo "NODE_RANK must be 0 or 1, got '${NODE_RANK}'" >&2
  exit 2
  ;;
esac
