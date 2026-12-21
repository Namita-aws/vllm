#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# NIXL prefill/decode accuracy test across two nodes, moving KV over EFA
# (NIXL's LIBFABRIC backend), once per prefill:decode TP pair. The same command
# runs on both nodes, each in its own container of the vLLM image, and the
# node's rank picks its part (as in .buildkite/amd-disagg/vllm_disagg.sh):
#
#   rank 0  for each pair: the prefill server, then the toy proxy and
#           test_accuracy.py against both servers. It runs every pair, prints
#           a summary, and exits non-zero if any pair failed.
#   rank 1  for each pair: the decode server, started and stopped as rank 0
#           moves through the pairs.
#
# Rank 0 leads: it serves the index of the pair it is on, or "idle" between
# pairs, as http://<prefill ip>:STATUS_PORT/phase, and rank 1 follows it.
# Before a pair starts, rank 0 waits for the previous decode server to stop,
# so no pair is tested against another pair's decoder.
#
# Whatever starts the nodes starts rank 1 first, takes rank 0's exit code and
# then stops rank 1. The script needs nothing but the image, the two nodes'
# GPUs and EFA devices, and a network between the nodes: it does not ssh, pull,
# download or write outside /tmp, so it runs in a read-only container, as any
# user, with no internet.
#
# Settings, all from the environment:
#   NODE_RANK  0 or 1 (required)
#   IPADDRS    "<prefill ip>,<decode ip>": the nodes' addresses on the network
#              between them, the same on both nodes (required)
#   MODEL      model to serve (default Qwen/Qwen3-0.6B)
#   TP_PAIRS   space-separated prefill:decode TP sizes, the same on both
#              nodes (default "1:1 8:8 4:8")
# Offline, the model and the openai/gsm8k dataset must be in HF_HOME already.
#
# Example, one shell per node, rank 1 first:
#   IPADDRS=10.0.0.1,10.0.0.2 NODE_RANK=1 bash .buildkite/aws/run_two_node_accuracy_test.sh
#   IPADDRS=10.0.0.1,10.0.0.2 NODE_RANK=0 bash .buildkite/aws/run_two_node_accuracy_test.sh
set -euo pipefail

: "${NODE_RANK:?set NODE_RANK to 0 (prefill) or 1 (decode)}"
IFS=',' read -r PREFILL_IP DECODE_IP EXTRA <<< "${IPADDRS:?set IPADDRS}"
if [[ -z "${DECODE_IP}" || -n "${EXTRA}" ]]; then
  echo "IPADDRS must be '<prefill ip>,<decode ip>', got '${IPADDRS}'" >&2
  exit 2
fi
export MODEL=${MODEL:-Qwen/Qwen3-0.6B}
read -r -a PAIRS <<< "${TP_PAIRS:-1:1 8:8 4:8}"
for pair in "${PAIRS[@]}"; do
  if [[ ! "$pair" =~ ^[1-9][0-9]*:[1-9][0-9]*$ ]]; then
    echo "TP_PAIRS must be space-separated prefill:decode TP sizes, got '$pair'" >&2
    exit 2
  fi
done
PREFILL_PORT=8100
DECODE_PORT=8200
PROXY_PORT=8192
STATUS_PORT=8300
SERVER_UP_SECONDS=900
SERVER_DOWN_SECONDS=300
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
SELF="$SCRIPT_DIR/$(basename "${BASH_SOURCE[0]}")"
STATUS_URL="http://${PREFILL_IP}:${STATUS_PORT}/phase"
# The proxy and the accuracy test are the single-node NIXL tests' own.
TEST_DIR="$(cd "$SCRIPT_DIR/../../tests/v1/kv_connector/nixl_integration" && pwd -P)"
# Python puts the working directory first on sys.path: started in tests/,
# tests/kernels/ would shadow the installed kernels package that transformers
# imports and vLLM's model inspection fails. Run from here instead.
cd "$SCRIPT_DIR"
LOG_DIR=$(mktemp -d /tmp/nixl-two-node.XXXXXX)

# HF_HOME may be read-only; datasets writes its Arrow cache next to it.
export HF_DATASETS_CACHE=${HF_DATASETS_CACHE:-/tmp/hf-datasets}
# HOME may be read-only too; vLLM writes its torch.compile cache here.
export VLLM_CACHE_ROOT=${VLLM_CACHE_ROOT:-/tmp/vllm-cache}
# The EFA installer puts libfabric and hwloc here, in images that have them.
if [[ -d /opt/amazon/efa/lib ]]; then
  export LD_LIBRARY_PATH="/opt/amazon/efa/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# NIXL's LIBFABRIC plugin links libfabric.so.1 and libhwloc.so.15. Without them
# the server dies later with a less obvious error, so stop here.
python3 - << 'EOF'
import ctypes, sys
for lib in ("libfabric.so.1", "libhwloc.so.15"):
    try:
        ctypes.CDLL(lib)
    except OSError as err:
        sys.exit(f"{lib} not found ({err}): run in an image with the EFA userspace "
                 "(INSTALL_KV_CONNECTORS=true) or mount it at /opt/amazon/efa")
EOF

# Lines starting with [verify] are evidence for a reader of the log: what ran,
# where, and what moved over EFA. They never change the result.

# report_env: what this node runs, so a reader can match it to a commit.
report_env() {
  echo "[verify] rank $NODE_RANK on $(hostname), IPADDRS=$IPADDRS, model $MODEL, TP pairs ${PAIRS[*]}"
  python3 - << 'EOF' || true
import importlib.metadata as md
for name in ("vllm", "nixl", "nixl-cu12", "nixl-cu13", "torch", "lm_eval"):
    try:
        print(f"[verify] package {name} {md.version(name)}")
    except md.PackageNotFoundError:
        pass
EOF
  (cd "$SCRIPT_DIR/../.." && sha256sum .buildkite/aws/run_two_node_accuracy_test.sh \
    tests/v1/kv_connector/nixl_integration/test_accuracy.py \
    tests/v1/kv_connector/nixl_integration/toy_proxy_server.py) | sed 's/^/[verify] sha256 /' || true
  nvidia-smi --query-gpu=name --format=csv,noheader 2> /dev/null | sort | uniq -c |
    sed 's/^ */[verify] GPUs: /' || true
  echo "[verify] EFA devices visible: $(find /sys/class/infiniband -mindepth 1 -maxdepth 1 2> /dev/null | wc -l)"
}

# efa_counters: this node's EFA byte counters, summed over its devices.
efa_counters() {
  local file
  for file in /sys/class/infiniband/*/ports/*/hw_counters/*_bytes; do
    [[ -r "$file" ]] || continue
    echo "$(basename "$file") $(< "$file")"
  done | awk '{sum[$1] += $2} END {for (name in sum) print name, sum[name]}' | sort
}

# efa_delta <before> <after>: the counters that grew, and by how much.
efa_delta() {
  awk 'NR == FNR {before[$1] = $2; next}
       $2 > before[$1] {printf "[verify]   %s +%d\n", $1, $2 - before[$1]; grew = 1}
       END {if (!grew) print "[verify]   (no EFA byte counter grew, or none readable)"}' "$1" "$2"
}

# serve <ip> <port> <kv_role> <tp>: one vLLM server, with NIXL pinned to LIBFABRIC
# on the EFA provider, so it cannot quietly move KV over another transport.
# exec, so stopping the server stops vLLM and not only this subshell.
serve() {
  local kv='{"kv_connector":"NixlConnector","kv_role":"'"$3"'","kv_connector_extra_config":{"backends":["LIBFABRIC"]}}'
  FI_PROVIDER=efa NIXL_LOG_LEVEL=INFO VLLM_NIXL_SIDE_CHANNEL_HOST="$1" \
    VLLM_KV_CACHE_LAYOUT=HND \
    exec vllm serve "$MODEL" --host "$1" --port "$2" --tensor-parallel-size "$4" \
    --kv-transfer-config "$kv"
}

# wait_for <url> <seconds>: fail early if this node's server has exited.
wait_for() {
  local end=$((SECONDS + $2))
  until curl -sf "$1" > /dev/null; do
    if ! kill -0 "$SERVER_PID" 2> /dev/null; then
      echo "This node's server exited before $1 was up" >&2
      return 1
    fi
    if ((SECONDS >= end)); then
      echo "Timed out after $2 s waiting for $1" >&2
      return 1
    fi
    sleep 5
  done
}

# stop <pid>: stop a server and wait until it has exited and freed its GPUs.
stop() {
  kill -TERM "$1" 2> /dev/null || return 0
  local end=$((SECONDS + 60))
  while kill -0 "$1" 2> /dev/null && ((SECONDS < end)); do sleep 1; done
  kill -KILL "$1" 2> /dev/null || true
  wait "$1" 2> /dev/null || true
}

# run_pair <prefill tp>: rank 0's part of one pair, in its own process so that
# set -e and the EXIT trap apply to the pair alone.
run_pair() {
  local prefill_tp=$1
  serve "$PREFILL_IP" "$PREFILL_PORT" kv_producer "$prefill_tp" > "$LOG_DIR/prefill.log" 2>&1 &
  SERVER_PID=$!
  PROXY_PID=
  # shellcheck disable=SC2329 # run by the EXIT trap
  cleanup() {
    local pid
    for pid in $PROXY_PID $SERVER_PID; do stop "$pid"; done
    echo "--- prefill server log (last 200 lines) ---"
    tail -n 200 "$LOG_DIR/prefill.log" || true
  }
  trap cleanup EXIT
  wait_for "http://${PREFILL_IP}:${PREFILL_PORT}/health" "$SERVER_UP_SECONDS"
  wait_for "http://${DECODE_IP}:${DECODE_PORT}/health" "$SERVER_UP_SECONDS"

  # One LIBFABRIC backend per prefill TP worker, and no UCX.
  libfabric=$(grep -c "Backend LIBFABRIC was instantiated" "$LOG_DIR/prefill.log" || true)
  ucx=$(grep -c "Backend UCX was instantiated" "$LOG_DIR/prefill.log" || true)
  if [[ "$libfabric" != "$prefill_tp" || "$ucx" != 0 ]]; then
    echo "Expected $prefill_tp LIBFABRIC and 0 UCX backends, got $libfabric and $ucx" >&2
    exit 1
  fi

  python3 "$TEST_DIR/toy_proxy_server.py" --port "$PROXY_PORT" \
    --prefiller-hosts "$PREFILL_IP" --prefiller-ports "$PREFILL_PORT" \
    --decoder-hosts "$DECODE_IP" --decoder-ports "$DECODE_PORT" \
    > "$LOG_DIR/proxy.log" 2>&1 &
  PROXY_PID=$!
  wait_for "http://localhost:${PROXY_PORT}/healthcheck" 120

  # DECODE_URLS makes the test also check that the decoder pulled KV over NIXL
  # with no failed transfers. no:cacheprovider: the checkout may be read-only.
  efa_counters > "$LOG_DIR/efa-before"
  local rc=0
  TEST_MODEL=$MODEL DECODE_URLS="http://${DECODE_IP}:${DECODE_PORT}" \
    python3 -m pytest -v -s -x -p no:cacheprovider "$TEST_DIR/test_accuracy.py" 2>&1 |
    tee "$LOG_DIR/pytest.log" || rc=$?
  efa_counters > "$LOG_DIR/efa-after"

  local accuracy metrics kv_count kv_bytes kv_failed
  accuracy=$(sed -n 's/.*Measured accuracy value: \([0-9.]*\).*/\1/p' "$LOG_DIR/pytest.log" | tail -n 1)
  metrics=$(curl -sf "http://${DECODE_IP}:${DECODE_PORT}/metrics" | grep '^vllm:nixl_' | grep -v '_bucket' || true)
  kv_count=$(awk '$1 ~ /^vllm:nixl_bytes_transferred_count/ {s += $NF} END {printf "%d", s}' <<< "$metrics")
  kv_bytes=$(awk '$1 ~ /^vllm:nixl_bytes_transferred_sum/ {s += $NF} END {printf "%d", s}' <<< "$metrics")
  kv_failed=$(awk '$1 ~ /^vllm:nixl_num_failed_transfers/ {s += $NF} END {printf "%d", s}' <<< "$metrics")
  echo "[verify] --- pair report: prefill TP $prefill_tp (this node), decode at $DECODE_IP ---"
  echo "[verify] prefill NIXL backends: LIBFABRIC $libfabric, UCX $ucx"
  echo "[verify] gsm8k exact_match,strict-match: ${accuracy:-not reported} (Qwen/Qwen3-0.6B needs >= 0.36)"
  echo "[verify] decode server NIXL metrics after the test:"
  while IFS= read -r line; do echo "[verify]   $line"; done <<< "${metrics:-(none)}"
  echo "[verify] prefill-node EFA byte counters during the test:"
  efa_delta "$LOG_DIR/efa-before" "$LOG_DIR/efa-after"
  echo "gsm8k ${accuracy:-?} | KV over NIXL: $kv_count transfers, $kv_bytes bytes, $kv_failed failed" > "$detail_file"
  return "$rc"
}

if [[ "${1:-}" == run-pair ]]; then
  detail_file=$3
  run_pair "$2"
  exit
fi

report_env

# stop_decode: rank 1's end of a pair: stop the decode server, then report
# its NIXL backends and this node's EFA byte counters while it ran.
stop_decode() {
  stop "$DECODE_PID"
  DECODE_PID=
  efa_counters > "$LOG_DIR/efa-after"
  echo "[verify] --- decode pair $((current + 1)) report: decode TP ${PAIRS[current]#*:} (this node) ---"
  echo "[verify] decode NIXL backends: LIBFABRIC $(grep -c "Backend LIBFABRIC was instantiated" "$LOG_DIR/decode.log" || true)," \
    "UCX $(grep -c "Backend UCX was instantiated" "$LOG_DIR/decode.log" || true)"
  echo "[verify] decode-node EFA byte counters while it ran:"
  efa_delta "$LOG_DIR/efa-before" "$LOG_DIR/efa-after"
}

case "$NODE_RANK" in
1)
  # Follow rank 0's phase: a pair index starts that pair's decode server, any
  # other change stops it. An unreachable status keeps the current state; when
  # rank 0 ends, whatever started the nodes stops this container.
  current=idle
  DECODE_PID=
  while true; do
    phase=$(curl -sf "$STATUS_URL" || true)
    if [[ -n "$phase" && "$phase" != "$current" ]]; then
      if [[ -n "$DECODE_PID" ]]; then
        stop_decode
      fi
      current=$phase
      case "$phase" in
      "done") exit 0 ;;
      idle) ;;
      *)
        echo "=== decode server, TP ${PAIRS[phase]#*:} (pair $((phase + 1))/${#PAIRS[@]}) ==="
        efa_counters > "$LOG_DIR/efa-before"
        serve "$DECODE_IP" "$DECODE_PORT" kv_consumer "${PAIRS[phase]#*:}" \
          > >(tee "$LOG_DIR/decode.log") 2>&1 &
        DECODE_PID=$!
        ;;
      esac
    fi
    sleep 2
  done
  ;;
0)
  STATUS_DIR=$(mktemp -d /tmp/nixl-two-node-status.XXXXXX)
  set_phase() {
    echo "$1" > "$STATUS_DIR/.phase" && mv "$STATUS_DIR/.phase" "$STATUS_DIR/phase"
  }
  set_phase idle
  # Bound to the inter-node address, serving only the phase file.
  python3 -m http.server "$STATUS_PORT" --bind "$PREFILL_IP" \
    --directory "$STATUS_DIR" > "$LOG_DIR/status.log" 2>&1 &
  STATUS_PID=$!
  trap 'stop "$STATUS_PID"' EXIT
  until curl -sf "$STATUS_URL" > /dev/null; do sleep 1; done

  results=()
  failed=0
  for i in "${!PAIRS[@]}"; do
    prefill_tp=${PAIRS[i]%:*}
    decode_tp=${PAIRS[i]#*:}
    label="prefill TP $prefill_tp, decode TP $decode_tp"
    echo "=== pair $((i + 1))/${#PAIRS[@]}: $label ==="
    set_phase "$i"
    detail="$LOG_DIR/pair-$i"
    if bash "$SELF" run-pair "$prefill_tp" "$detail"; then
      results+=("PASSED  $label | $(cat "$detail" 2> /dev/null || true)")
    else
      results+=("FAILED  $label | $(cat "$detail" 2> /dev/null || true)")
      failed=1
    fi
    set_phase idle
    # The next pair must not reach this pair's decoder.
    end=$((SECONDS + SERVER_DOWN_SECONDS))
    while curl -sf "http://${DECODE_IP}:${DECODE_PORT}/health" > /dev/null; do
      if ((SECONDS >= end)); then
        echo "The decode server was still up ${SERVER_DOWN_SECONDS} s after $label" >&2
        exit 1
      fi
      sleep 2
    done
  done
  set_phase "done"
  # Give rank 1 time to read "done" before the status server stops.
  sleep 5

  echo "=== summary ==="
  printf '%s\n' "${results[@]}"
  exit "$failed"
  ;;
*)
  echo "NODE_RANK must be 0 or 1, got '${NODE_RANK}'" >&2
  exit 2
  ;;
esac
