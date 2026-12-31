#!/bin/bash
set -eu
base=harbor.sourcefind.cn:5443/hcu/admin/base
tag=vllm:0.28.1-ubuntu22.04-dtk2610-py3.12
w=/home/ep-thor2/vl
mkdir -p "$w"
docker run -d --name "ep-thor2-vl" --network host --shm-size=96g --ulimit memlock=-1:-1 --ulimit core=0 --cap-add IPC_LOCK --security-opt seccomp=unconfined --device /dev/kfd --device /dev/mkfd --device /dev/dri --device /dev/infiniband -v /opt/hyhal:/opt/hyhal:ro -v "$w:/work" -w /work --entrypoint /bin/bash "$base/$tag" -c 'exec sleep infinity'
docker exec "ep-thor2-vl" bash -c 'cat /opt/dtk/.info/rocm_version; which python python3 hipcc cmake ibv_devices mpicc; ls /opt; ls /opt/mpi/include/mpi.h /usr/include/infiniband/verbs.h; rocminfo |grep -m1 gfx936; python3 -c "import torch; print(torch.__version__,torch.cuda.device_count(),torch.cuda.get_device_properties(0))"'
