#!/bin/bash
# Run from the local checkout against the installed wheel on both nodes.
set -euo pipefail
prefix=${1:?usage: bash thor2/ops/benchmark.sh PREFIX [performance|pressure|sync]}
[[ $prefix =~ ^[[:alnum:]_-]+$ ]]
case "${2:-performance}" in
  performance) modes=(intranode lowl-intra norm lowl); report=accept ;;
  pressure) modes=(lowl-pressure norm-pressure); report=check_pressure
            export DEEPEP_LOWL_SEEDS=35,71,99 NORM_PRESSURE_SEEDS=1 ;;
  sync) modes=(lowl-sync lowl-sync-intra); report=check_sync ;;
  *) exit 2 ;;
esac
cd "$(dirname "$0")/../.."
for mode in "${modes[@]}"; do
  for n in 1 2; do
    stem="logs/node$n/logs/$prefix-${mode/lowl-pressure/history}"
    mkdir -p "$(dirname "$stem")"
    [[ ! -e $stem.log && ! -e $stem.exit ]] || { echo "Already recorded $stem" >&2; exit 2; }
  done
done
for mode in "${modes[@]}"; do
  manifest=$(mktemp)
  code=0
  bash thor2/ops/run-pair.sh "$mode" | tee "$manifest" || code=$?
  folder=$(head -n 1 "$manifest")
  rm -f "$manifest"
  for n in 1 2; do
    for ext in log exit; do
      cp "$folder/node$n.$ext" "logs/node$n/logs/$prefix-${mode/lowl-pressure/history}.$ext"
    done
  done
  if ((code)); then exit "$code"; fi
done
python3 "thor2/ops/$report.py" "$prefix"
