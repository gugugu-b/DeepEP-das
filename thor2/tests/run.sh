#!/bin/bash
set -euo pipefail
ulimit -c 0
cd /work/tests
source ../ops/env.sh
export NCCL_IB_DISABLE=1 HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export ROCSHMEM_HEAP_SIZE=2246964096 ROCSHMEM_PRINT_TOPO=1
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export MASTER_PORT=${MASTER_PORT:-29631}
export ROCSHMEM_GDA_RAIL_ONLY=0 DEEPEP_ENABLE_LL_LAYERED_OPT=0
nodes=$1 rank=$2 mode=$3
case "$mode" in
 intranode|lowl-intra|lowl-sync-intra) [[ $nodes == 1 && $rank == 0 ]]; export MASTER_ADDR=127.0.0.1 ;;
 norm|norm-bench|norm-default|norm-wrap|layout-check|lowl|norm-pressure|lowl-pressure|lowl-sync) [[ $nodes == 2 && $rank =~ ^[01]$ ]]
        export MASTER_ADDR=${MASTER_ADDR:?set MASTER_ADDR in /work/cluster.env} ;;
 *) exit 2 ;;
esac
case "$mode" in
 intranode) args=(test_intranode.py);;
 lowl*) export ROCSHMEM_GDA_RAIL_ONLY=1
        if [[ $nodes == 2 ]]; then export DEEPEP_ENABLE_LL_LAYERED_OPT=1; fi
        args=(test_low_latency.py)
        if [[ $mode == lowl-sync* ]]; then args=(test_sync.py); fi
        if [[ $mode == lowl-pressure ]]; then args+=(--pressure-test); fi;;
 layout-check) args=(test_layout.py);;
 norm) args=(test_internode.py --pressure-test-mode=0);;
 norm-bench) args=(bench_ep16.py --samples 40);;
 norm-wrap) args=(bench_ep16.py --wrap --samples 5);;
 norm-default) args=(test_internode.py --use-default-config --pressure-test-mode=1);;
 norm-pressure) args=(test_internode.py --pressure-test-mode="${NORM_PRESSURE_MODE:-1}");;
esac
if [[ -n ${EP_CANDIDATE:-} ]]; then
    [[ $EP_CANDIDATE =~ ^[[:alnum:]_-]+$ ]]
    export PYTHONPATH="/work/candidates/$EP_CANDIDATE:${PYTHONPATH:-}"
    export EP_EXPECTED_SHA="/work/candidates/$EP_CANDIDATE/ext.sha"
fi
printf 'Topology\n'
cat "$ROCSHMEM_TOPO_FILE_FORCE"
printf 'Command python3 %s\n' "${args[*]}"
sha256sum "${args[0]}" utils.py
python3 - <<'PY'
import deep_ep, pathlib, hashlib, os
p=pathlib.Path(deep_ep.deep_ep_cpp.__file__)
if hashlib.sha256(p.read_bytes()).hexdigest() != pathlib.Path(os.getenv('EP_EXPECTED_SHA', '../ext.sha')).read_text().strip():
    raise SystemExit('Loaded extension differs from installed wheel')
print('Extension check OK',p, hashlib.sha256(p.read_bytes()).hexdigest())
print('DEEPEP options', {k:v for k,v in os.environ.items() if k.startswith('DEEPEP_')})
PY
# Each test spawns eight workers and computes global rank from the node
# index. A second torchrun agent is optional on a fixed two-node cluster.
if [[ ${USE_TORCHRUN:-0} == 0 ]]; then
    export WORLD_SIZE=$nodes RANK=$rank
    exec python3 "${args[@]}"
fi
exec torchrun --nproc-per-node=1 --nnodes="$nodes" --node-rank="$rank" --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" "${args[@]}"
