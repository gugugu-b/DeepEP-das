#!/bin/bash
# Collect logs only. Tensor dumps can be large and remain on the server.
set -euo pipefail
for n in 1 2; do
    dir="logs/node$n"
    mkdir -p "$dir"
    ssh -o BatchMode=yes "thor2-$n" '
      cd /home/ep-thor2/vl || exit 1
      dmesg --since "$(cat started)" | grep -Ei "bnxt|FW STALL|WQE|GPU fault" > kernel.log
      find logs/mismatches -type f -name "*.pt" 2>/dev/null > mismatch-files.txt
      tar cf - api.orig api.new ext.sha bnxt.topo ibv.log kernel.log mismatch-files.txt logs/*.log logs/*.exit
    ' | tar xf - -C "$dir"
done
python3 thor2/ops/report.py >logs/summary.json
cat logs/summary.json
