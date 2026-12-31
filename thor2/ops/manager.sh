#!/bin/bash
set -eu
cd /work
source ops/env.sh
case ${2:-ll} in
 ht) export ROCSHMEM_GDA_RAIL_ONLY=0 DEEPEP_ENABLE_LL_LAYERED_OPT=0 ;;
 ll) export ROCSHMEM_GDA_RAIL_ONLY=1 DEEPEP_ENABLE_LL_LAYERED_OPT=1 ;;
 *) exit 2 ;;
esac
export MASTER_ADDR=${MASTER_ADDR:?set MASTER_ADDR in /work/cluster.env} MASTER_PORT=${MASTER_PORT:-29677}
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME} OMP_NUM_THREADS=1
export VLLM_HOST_IP=${VLLM_HOST_IP:?set VLLM_HOST_IP in /work/cluster.env}
export HF_HUB_OFFLINE=1
exec python3 -u tests/test_vllm_manager.py "$1" "${2:-ll}"
