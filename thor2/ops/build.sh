#!/bin/bash
set -euo pipefail
cd /work/src
cmp third-party/rocshmem/src/gda/bnxt/bnxt_re_dv.h /usr/include/infiniband/bnxt_re_dv.h
export ROCM_PATH=/opt/dtk DEEPEP_GPU_TARGET=gfx936
bash build.sh rocshmem BUILD_BNXT=ON
