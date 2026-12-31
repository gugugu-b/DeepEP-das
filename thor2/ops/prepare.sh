#!/bin/bash
# Run on each server after extracting the git archive at /home/ep-thor2/vl/src.
set -euo pipefail
cd /home/ep-thor2/vl
cp -r src/thor2/{ops,tests} .
date "+%Y-%m-%d %H:%M:%S" >started
if ! docker container inspect ep-thor2-vl >/dev/null 2>&1; then
    bash ops/create.sh
fi
test "$(docker inspect -f '{{.Config.Image}}' ep-thor2-vl)" = harbor.sourcefind.cn:5443/hcu/admin/base/vllm:0.28.1-ubuntu22.04-dtk2610-py3.12
test "$(cat /sys/module/bnxt_re/version)" = 235.2.117.0
if [[ ! -d libbnxt_re-235.2.117.0 ]]; then
    tar xzf "${1:?pass path to libbnxt_re-235.2.117.0.tar.gz}"
fi
docker exec ep-thor2-vl bash ops/driver.sh
if [[ ! -s api.orig ]]; then docker exec ep-thor2-vl python3 ops/api.py >api.orig; fi
