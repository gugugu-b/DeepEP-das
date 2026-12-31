#!/bin/bash
# Start concurrently on the two hosts with rank 0 and 1 respectively.
set -euo pipefail
cd /work
rank=${1:?node rank}
[[ $rank =~ ^[01]$ ]]
mkdir -p logs
export DEEPEP_LOWL_HASH_TRACE=1 NORM_PRESSURE_MODE=1 NORM_PRESSURE_SEEDS=2
run_case() {
    local name=$1 port=$2 mode=$3
    date -Iseconds
    echo "Starting $name"
    local code=0
    MASTER_PORT=$port bash tests/run.sh 2 "$rank" "$mode" > "logs/$name.log" 2>&1 || code=$?
    echo "$code" >"logs/$name.exit"
    echo "$name exit $code"
    return "$code"
}
case "${2:-all}" in
  all|history)
    DEEPEP_LOWL_SEEDS=35,71 run_case history 29682 lowl-pressure
    [[ ${2:-all} == all ]] || exit 0 ;;
  norm|full) ;;
  *) exit 2 ;;
esac
if [[ ${2:-all} != full ]]; then
    run_case norm-pressure 29683 norm-pressure
    [[ ${2:-all} == all ]] || exit 0
fi
unset DEEPEP_LOWL_SEEDS
export DEEPEP_LOWL_START_SEED=0 DEEPEP_LOWL_END_SEED=99
run_case full 29684 lowl-pressure
