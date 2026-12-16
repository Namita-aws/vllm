#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# NIXL prefill/decode accuracy test with the prefill and decode servers on two
# different nodes, moving KV over EFA (NIXL's LIBFABRIC backend).
#
# Run it on a Slurm head node with pyxis/enroot. Each server runs in VLLM_IMAGE as
# a Slurm step on its node, so the test uses the image's own vLLM, NIXL and
# libfabric. The proxy and the eval run here: they need python with pytest,
# lm-eval, openai, requests, prometheus_client, fastapi and httpx, after
# PD_SETUP runs. Settings, all from the environment:
#   VLLM_IMAGE  the vLLM image to serve from, as a docker reference, e.g.
#               public.ecr.aws/q9t5s3a7/vllm-release-repo:<commit>-x86_64-efa
#               (required)
#   PREFILL_NODE, DECODE_NODE  the two Slurm nodes (required)
#   SRUN_ARGS  extra srun options, e.g. "--jobid=<id> --overlap" to run as
#              steps of the allocation that holds the nodes (default: none)
#   PD_SETUP   shell command run here before the proxy and the eval,
#              e.g. "source /shared/venv/bin/activate" (default: none)
#   MODEL, TP  model and tensor-parallel size of each server
#              (default Qwen/Qwen3-0.6B, 8)
set -euo pipefail

IMAGE=${VLLM_IMAGE:?set VLLM_IMAGE}
: "${PREFILL_NODE:?set PREFILL_NODE}" "${DECODE_NODE:?set DECODE_NODE}"
export MODEL=${MODEL:-Qwen/Qwen3-0.6B}
TP=${TP:-8}
SRUN_ARGS=${SRUN_ARGS:-}
PD_SETUP=${PD_SETUP:-}
TEST_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"

# pyxis names the registry with '#': public.ecr.aws#q9t5s3a7/vllm-release-repo:tag
PYXIS_IMAGE=${IMAGE/\//#}
# One named container per run, so a later run never reuses this image.
CONTAINER=vllm-pd-$$-$(date +%s)

# zmq binds an address, not a host name.
ip_of() { getent ahostsv4 "$1" | awk 'NR == 1 { print $1 }'; }
PREFILL_IP=$(ip_of "$PREFILL_NODE")
DECODE_IP=$(ip_of "$DECODE_NODE")

# step <node> <command...>: run a command as a Slurm step in this run's
# container on the node.
# shellcheck disable=SC2086
step() {
  local node=$1
  shift
  srun $SRUN_ARGS -N1 -n1 -w "$node" --container-image="$PYXIS_IMAGE" \
    --container-name="$CONTAINER" --no-container-mount-home "$@"
}

PIDS=()
cleanup() {
  local pid node
  for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done
  for _ in $(seq 60); do
    [ -n "$(jobs -pr)" ] || break
    sleep 1
  done
  jobs -pr | xargs -r kill -KILL 2>/dev/null || true
  # pyxis stores --container-name=X as pyxis_X (or pyxis_<job>_X).
  for node in "$PREFILL_NODE" "$DECODE_NODE"; do
    # shellcheck disable=SC2086
    srun $SRUN_ARGS -N1 -n1 -w "$node" bash -c \
      "enroot list 2>/dev/null | grep -F '$CONTAINER' | xargs -r -n1 enroot remove -f" || true
  done
}
trap cleanup EXIT

# Import the image on one node at a time: concurrent squashfs extraction of a
# large image can fail. Log the image's EFA userspace while there.
for node in "$PREFILL_NODE" "$DECODE_NODE"; do
  step "$node" bash -c 'echo "$(hostname): $(/opt/amazon/efa/bin/fi_info --version | head -1)"'
done

# serve <node> <ip> <port> <kv_role>: one vLLM server, with NIXL pinned to
# LIBFABRIC on the EFA provider.
serve() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$4"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  step "$1" env FI_PROVIDER=efa VLLM_NIXL_SIDE_CHANNEL_HOST="$2" \
    VLLM_KV_CACHE_LAYOUT=HND vllm serve "$MODEL" --host "$2" --port "$3" \
    --tensor-parallel-size "$TP" --block-size 128 --gpu-memory-utilization 0.2 \
    --enforce-eager --kv-transfer-config "$kv"
}

serve "$PREFILL_NODE" "$PREFILL_IP" 8100 kv_producer &
PIDS+=($!)
serve "$DECODE_NODE" "$DECODE_IP" 8200 kv_consumer &
PIDS+=($!)

# wait_for <url> <seconds>: fail early if a server has already exited.
wait_for() {
  local end=$((SECONDS + $2)) pid
  until curl -sf "$1" > /dev/null; do
    for pid in "${PIDS[@]}"; do
      kill -0 "$pid" 2>/dev/null || { echo "A server exited before $1 was up" >&2; return 1; }
    done
    (( SECONDS < end )) || { echo "Timed out waiting for $1" >&2; return 1; }
    sleep 5
  done
}
wait_for "http://${PREFILL_IP}:8100/health" 1800
wait_for "http://${DECODE_IP}:8200/health" 1800

eval "${PD_SETUP:+$PD_SETUP && }true"
python "$TEST_DIR/toy_proxy_server.py" --port 8192 \
  --prefiller-hosts "$PREFILL_IP" --prefiller-ports 8100 \
  --decoder-hosts "$DECODE_IP" --decoder-ports 8200 &
PIDS+=($!)
wait_for "http://localhost:8192/healthcheck" 120

TEST_MODEL=$MODEL DECODE_URLS="http://${DECODE_IP}:8200" \
  python -m pytest -s -x --noconftest "$TEST_DIR/test_accuracy.py"
