#!/bin/bash
# Invoke from the SSH client. Standard ssh authentication or an existing ControlMaster suffices.
set -eu
mode=${1:?intranode|lowl-intra|norm|norm-bench|norm-default|norm-wrap|layout-check|lowl|lowl-pressure|norm-pressure|lowl-sync|lowl-sync-intra}
case "$mode" in
 intranode|lowl-intra|lowl-sync-intra) nodes=1 ;;
 norm|norm-bench|norm-default|norm-wrap|layout-check|lowl|norm-pressure|lowl-pressure|lowl-sync) nodes=2 ;;
 *) exit 2 ;;
esac
start=${DEEPEP_LOWL_START_SEED:-0}
end=${DEEPEP_LOWL_END_SEED:-99}
port=${MASTER_PORT:-29631}
seeds=${DEEPEP_LOWL_SEEDS:-}
norm_seeds=${NORM_PRESSURE_SEEDS:-2}
bnxt_ep16=${DEEPEP_BNXT_EP16:-1}
[[ $bnxt_ep16 =~ ^[01]$ ]] || exit 2
[[ -z $seeds || $seeds =~ ^[0-9]{1,2}(,[0-9]{1,2})*$ ]] || exit 2
[[ $norm_seeds =~ ^[1-9][0-9]*$ ]] || exit 2
for i in "$start" "$end" "$port"; do [[ $i =~ ^[0-9]+$ ]] || exit 2; done
dir="logs/$(date +%Y%m%d-%H%M%S)-$mode"
mkdir -p "$dir"
echo "$dir"
pids=()
for n in 1 2; do
  rank=$(( (n-1) % nodes ))
  ssh -o BatchMode=yes -o ServerAliveInterval=25 "thor2-$n" \
    "docker exec -e DEEPEP_BNXT_EP16=$bnxt_ep16 -e MASTER_PORT=$port -e DEEPEP_LOWL_START_SEED=$start -e DEEPEP_LOWL_END_SEED=$end -e DEEPEP_LOWL_HASH_TRACE=1 -e DEEPEP_LOWL_SEEDS=$seeds -e NORM_PRESSURE_SEEDS=$norm_seeds ep-thor2-vl bash tests/run.sh $nodes $rank $mode" \
    >"$dir/node$n.log" 2>&1 &
  pids+=("$!")
done
rc=0
for n in 1 2; do
  code=0
  wait "${pids[n-1]}" || code=$?
  echo "$code" >"$dir/node$n.exit"
  echo "node$n exit $code"
  if ((code)); then rc=1; fi
done
exit "$rc"
