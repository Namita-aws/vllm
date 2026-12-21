#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# NIXL prefill/decode accuracy test across two nodes, moving KV over EFA
# (NIXL's LIBFABRIC backend), once per prefill:decode TP pair, on a Slurm
# cluster that runs containers with Pyxis/enroot.
#
# The step runs this script on the cluster's login node. It submits itself as
# a two-node batch job and waits; the job's exit code is the step result, as in
# .buildkite/amd-disagg/run-slurm-disagg-test.sh with WAIT=1. Inside the job,
# Slurm starts and stops every process: for each pair, one job step serves
# decode on the second node, one serves prefill on the first, and one runs the
# toy proxy and test_accuracy.py. Stopping a step's srun ends all of its
# processes, so the next pair starts on free GPUs, and the nodes never have to
# tell each other anything.
#
# The cluster, not this script, keeps the job away from the internet and the
# instance metadata service. The checkout, the Hugging Face cache and HOME must
# be on a filesystem both nodes see; the checkout may be read-only. The image
# needs no EFA userspace: the host's /opt/amazon/efa is mounted into it.
#
# Settings, all from the environment:
#   VLLM_IMAGE   image to run the servers and the test in (required)
#   MODEL        model to serve (default Qwen/Qwen3-0.6B)
#   HF_HOME      Hugging Face cache holding the model and openai/gsm8k
#                (default ~/.cache/huggingface)
#   SBATCH_ARGS  extra sbatch options, such as a partition or a reservation
#
# Example, on the login node:
#   VLLM_IMAGE=<image> bash .buildkite/aws/run_two_node_accuracy_test.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
REPO_DIR="$(cd "$SCRIPT_DIR/../.." && pwd -P)"
: "${VLLM_IMAGE:?set VLLM_IMAGE}"
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

# On the login node: submit the job, wait for it, and pass on its log and exit
# code. The log is in HOME, on the shared filesystem.
if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  log=$(mktemp "$HOME/nixl-two-node.XXXXXX.log")
  rc=0
  # shellcheck disable=SC2086 # SBATCH_ARGS is a list of options
  sbatch --wait --nodes=2 --exclusive --gpus-per-node=8 --time=80 \
    --job-name=nixl-pd-two-node --output="$log" ${SBATCH_ARGS:-} "$SELF" || rc=$?
  cat "$log"
  exit "$rc"
fi

export MODEL=${MODEL:-Qwen/Qwen3-0.6B}
# prefill_tp:decode_tp pairs, tested in this order; 4:8 is heterogeneous TP.
PAIRS=(1:1 8:8 4:8)
PREFILL_PORT=8100
DECODE_PORT=8200
PROXY_PORT=8192
SERVER_UP_SECONDS=900
mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
PREFILL_NODE=${NODES[0]}
DECODE_NODE=${NODES[1]}
PREFILL_IP=$(getent ahostsv4 "$PREFILL_NODE" | awk 'NR == 1 {print $1}')
DECODE_IP=$(getent ahostsv4 "$DECODE_NODE" | awk 'NR == 1 {print $1}')
# Where the checkout is inside the container. The proxy and the accuracy test
# are the single-node NIXL tests' own.
WORKSPACE=/vllm-workspace
TEST_DIR=$WORKSPACE/tests/v1/kv_connector/nixl_integration
# This batch script runs on the prefill node; the servers' logs are kept here.
LOG_DIR=$(mktemp -d /tmp/nixl-two-node.XXXXXX)

# step <node> <gpus> <command>: one job step on <node>, in the image, with the
# checkout, the Hugging Face cache and the host's EFA userspace mounted
# read-only. Python puts the
# working directory first on sys.path: started in tests/, tests/kernels/ would
# shadow the installed kernels package, so steps start in this directory.
# exec, so the caller's subshell becomes srun and stopping it ends the step:
# call it as `step ... &` or `(step ...)`.
step() {
  local args=(--nodes=1 --ntasks=1 --nodelist="$1" --overlap)
  if (($2 > 0)); then args+=(--gpus="$2"); fi
  exec srun "${args[@]}" \
    --container-image="$VLLM_IMAGE" \
    --container-mounts="$REPO_DIR:$WORKSPACE:ro,$HF_HOME:/hf:ro,/opt/amazon/efa:/opt/amazon/efa:ro" \
    --container-workdir="$WORKSPACE/.buildkite/aws" \
    --export="ALL,HF_HOME=/hf,HF_HUB_OFFLINE=1,HF_DATASETS_CACHE=/tmp/hf-datasets,VLLM_CACHE_ROOT=/tmp/vllm-cache" \
    bash -c "export LD_LIBRARY_PATH=/opt/amazon/efa/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}; $3"
}

# serve_command <ip> <port> <kv_role> <tp>: one vLLM server, with NIXL pinned
# to LIBFABRIC on the EFA provider, so it cannot quietly move KV over another
# transport.
serve_command() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$3"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  printf 'FI_PROVIDER=efa NIXL_LOG_LEVEL=INFO VLLM_NIXL_SIDE_CHANNEL_HOST=%q VLLM_KV_CACHE_LAYOUT=HND exec vllm serve %q --host %q --port %q --tensor-parallel-size %q --kv-transfer-config %q' \
    "$1" "$MODEL" "$1" "$2" "$4" "$kv"
}

# wait_for <url> <seconds> <pid>: fail early if the step serving <url> ended.
wait_for() {
  local end=$((SECONDS + $2))
  until curl -sf "$1" > /dev/null; do
    if ! kill -0 "$3" 2> /dev/null; then
      echo "The step serving $1 ended before it was up" >&2
      return 1
    fi
    if ((SECONDS >= end)); then
      echo "Timed out after $2 s waiting for $1" >&2
      return 1
    fi
    sleep 5
  done
}

# stop <pid>: end a job step. Slurm then ends every process the step started.
stop() {
  kill -TERM "$1" 2> /dev/null || return 0
  local end=$((SECONDS + 60))
  while kill -0 "$1" 2> /dev/null && ((SECONDS < end)); do sleep 1; done
  kill -KILL "$1" 2> /dev/null || true
  wait "$1" 2> /dev/null || true
}

# check_backends <log> <tp>: one LIBFABRIC backend per TP worker, and no UCX.
check_backends() {
  local libfabric ucx
  libfabric=$(grep -c "Backend LIBFABRIC was instantiated" "$1" || true)
  ucx=$(grep -c "Backend UCX was instantiated" "$1" || true)
  if [[ "$libfabric" != "$2" || "$ucx" != 0 ]]; then
    echo "$(basename "$1"): expected $2 LIBFABRIC and 0 UCX backends, got $libfabric and $ucx" >&2
    return 1
  fi
}

# test_pair <prefill tp> <decode tp>: the checks of one pair, once its servers
# are starting.
test_pair() {
  wait_for "http://${PREFILL_IP}:${PREFILL_PORT}/health" "$SERVER_UP_SECONDS" "$PREFILL_PID" || return 1
  wait_for "http://${DECODE_IP}:${DECODE_PORT}/health" "$SERVER_UP_SECONDS" "$DECODE_PID" || return 1
  check_backends "$LOG_DIR/prefill.log" "$1" || return 1
  check_backends "$LOG_DIR/decode.log" "$2" || return 1

  step "$PREFILL_NODE" 0 "exec python3 $TEST_DIR/toy_proxy_server.py --port $PROXY_PORT \
    --prefiller-hosts $PREFILL_IP --prefiller-ports $PREFILL_PORT \
    --decoder-hosts $DECODE_IP --decoder-ports $DECODE_PORT" > "$LOG_DIR/proxy.log" 2>&1 &
  PROXY_PID=$!
  wait_for "http://localhost:${PROXY_PORT}/healthcheck" 120 "$PROXY_PID" || return 1

  # DECODE_URLS makes the test also check that the decoder pulled KV over NIXL
  # with no failed transfers. no:cacheprovider: the checkout is read-only.
  (step "$PREFILL_NODE" 0 "TEST_MODEL=$MODEL DECODE_URLS=http://${DECODE_IP}:${DECODE_PORT} \
    python3 -m pytest -v -s -x -p no:cacheprovider $TEST_DIR/test_accuracy.py")
}

# run_pair <prefill_tp:decode_tp>: start the pair's servers, test it, and stop
# everything it started, whatever the result.
run_pair() {
  local prefill_tp=${1%:*} decode_tp=${1#*:} rc=0 pid
  step "$DECODE_NODE" "$decode_tp" "$(serve_command "$DECODE_IP" "$DECODE_PORT" kv_consumer "$decode_tp")" \
    > "$LOG_DIR/decode.log" 2>&1 &
  DECODE_PID=$!
  step "$PREFILL_NODE" "$prefill_tp" "$(serve_command "$PREFILL_IP" "$PREFILL_PORT" kv_producer "$prefill_tp")" \
    > "$LOG_DIR/prefill.log" 2>&1 &
  PREFILL_PID=$!
  PROXY_PID=
  test_pair "$prefill_tp" "$decode_tp" || rc=$?
  for pid in $PROXY_PID $PREFILL_PID $DECODE_PID; do stop "$pid"; done
  if ((rc != 0)); then
    for log in prefill decode proxy; do
      echo "--- $log log (last 200 lines) ---"
      tail -n 200 "$LOG_DIR/$log.log" 2> /dev/null || true
    done
  fi
  return "$rc"
}

results=()
failed=0
for pair in "${PAIRS[@]}"; do
  label="prefill TP ${pair%:*}, decode TP ${pair#*:}"
  echo "=== $label: prefill on $PREFILL_NODE, decode on $DECODE_NODE ==="
  if run_pair "$pair"; then
    results+=("PASSED  $label")
  else
    results+=("FAILED  $label")
    failed=1
  fi
done

echo "=== summary ==="
printf '%s\n' "${results[@]}"
exit "$failed"
