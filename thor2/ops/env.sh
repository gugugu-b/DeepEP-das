# Source this file in the vLLM container before creating the process group.
export IBV_DRIVERS=bnxt_re ROCSHMEM_BACKEND=gda ROCSHMEM_GDA_PROVIDER=bnxt
export ROCSHMEM_GDA_BNXT_DB_ORDER=3 ROCSHMEM_GDA_BNXT_SQ_IN_HOST=2
export ROCSHMEM_GDA_BNXT_RDMA_ATOMIC=0 ROCSHMEM_DISABLE_HDP_FLUSH=0
export DEEPEP_STORE_ONLY_BARRIER=1 HSA_FORCE_FINE_GRAIN_PCIE=1
export ROCSHMEM_SQ_SIZE=1024 ROCSHMEM_IB_GID_INDEX=3
export ROCSHMEM_ALLOWED_IBV_DEVICES=bnxt_re0,bnxt_re1,bnxt_re2,bnxt_re3,bnxt_re4,bnxt_re5,bnxt_re6,bnxt_re7
# Optional deployment-local settings mounted into the container.
if [[ -f /work/cluster.env ]]; then
    source /work/cluster.env
fi
export ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME=${ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME:-eth0}
export NCCL_SOCKET_IFNAME=${NCCL_SOCKET_IFNAME:-$ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME}
export DEEP_EP_NORMAL_MNVL=0 ROCSHMEM_IPC_MNVL=0
export HIP_BUFFER_EXTRA_SIZE=0
export DEEPEP_ENABLE_LL_LAYERED_DEVELOP=0 DEEPEP_LL_LAYERED_OPT_TOKEN_NUMS_THRESHOLD=0
export ROCSHMEM_TOPO_FILE_FORCE=/work/bnxt.topo
export NCCL_IB_DISABLE=0 NCCL_IB_GID_INDEX=3 NCCL_IB_HCA="=$ROCSHMEM_ALLOWED_IBV_DEVICES"
export NCCL_IB_TC=160 NCCL_IB_QPS_PER_CONNECTION=4
# Default to layered decoding on the two-node EP group. Tests select
# normal mode explicitly when it uses one PE per node.
export ROCSHMEM_GDA_RAIL_ONLY=1 DEEPEP_ENABLE_LL_LAYERED_OPT=1

# BW1000 synchronous inference. Consume each async event before reusing
# its Buffer. Set DEEPEP_SYNC_ON_CALLER=0 for concurrent compute streams.
export DEEPEP_BNXT_EP16=${DEEPEP_BNXT_EP16:-1}
export DEEPEP_SYNC_ON_CALLER=${DEEPEP_SYNC_ON_CALLER:-1}
export DEEPEP_INTRA_SPECIALIZE=${DEEPEP_INTRA_SPECIALIZE:-1}
export DEEPEP_LL_SPECIALIZE=${DEEPEP_LL_SPECIALIZE:-1}
export DEEPEP_REUSE_GRID=${DEEPEP_REUSE_GRID:-1}
