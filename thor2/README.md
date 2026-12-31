# BW1000 与 Broadcom Thor2 上的 DeepEP 适配（SGLang / vLLM）

本分支以 DeepEP-das `bf4846d143` 为基础，把 rocSHMEM-das `fff826d1f7` 的源码直接放在 `third-party/rocshmem`。从本仓库创建工作副本后可直接构建，无需初始化子模块。

[实现与复验](OPTIMIZATION.md)

## 已验证的镜像

DeepEP r19 在以下两个镜像中分别编译，均使用镜像自带的 PyTorch 2.11.0。镜像仓库前缀为 `harbor.sourcefind.cn:5443/hcu/admin/base/`。

| 框架 | 镜像标签 | DTK | Python / wheel ABI | 双机 16 卡通信验证 |
|---|---|---|---|---|
| SGLang 0.5.18 | `sglang:0.5.18-ubuntu22.04-dtk26041-py3.10` | 26.04.1 | 3.10 / `cp310` | `DeepEPBuffer` 的 `DeepEPMode.AUTO`，覆盖普通收发、BF16 低延迟回环和 FP8 低延迟分发 |
| vLLM 0.28.1 | `vllm:0.28.1-ubuntu22.04-dtk2610-py3.12` | 26.10 | 3.12 / `cp312` | `DeepEPHTAll2AllManager` 与 `DeepEPLLAll2AllManager` 的 Buffer 复用、收发和数值回环 |

**两套镜像的 wheel 不能混用。** 请在对应镜像中构建，并在同一专家并行组的所有节点上安装同一份 wheel。两套环境均已通过单机 8 卡和双机 16 卡算子验证。框架验证覆盖通信接口，未测量完整模型的推理性能。

## 硬件与通信配置

- 两台主机各 8 张 BW1000、8 个 bnxt_re 端口，驱动 235.2.117.0，xdp_size=15。每台机按本地卡号映射 bnxt_re0 到 bnxt_re7，GID 3。按实际环境设置引导网口和节点地址。
- 用驱动源码核对 DV 头文件。上游结构体缺少末尾的 wqe_mode 字段，本分支使用同版本完整头文件。SQ 和 MSN 共用一块 host coherent 内存，CPU 地址注册 umem，GPU 使用映射地址。门铃写之前等待 HDP 写后回读。多队列路径补齐 put、signal、quiet 和 HDP lkey 选择。
- Thor2 仅允许 `RDMA_ATOMIC=0`、`SQ_IN_HOST=2`、`DB_ORDER=3`，完整环境变量见 [env.sh](ops/env.sh)。不安全的取值会中止初始化。正常吞吐路径发布累计值，低延迟路径用单写者 8 字节 inline write。该分支内的 rocSHMEM 限 DeepEP 使用，不提供通用的远端原子累加或 CAS 语义。
- 分层合并发送端反向跳过无效行，标志高 16 位存行号加一，低 48 位存该行 XOR 折叠值。无有效行时发 1。接收端以 64 位轮询并重新读尾行，直到哈希匹配。该校验只覆盖最后一个有效行，完整结果仍依赖独立数值回归。

## vLLM 0.28.1 构建与部署

下列脚本使用 `ep-thor2-vl` 容器。`prepare.sh` 会检查 vLLM 镜像标签，`install.sh` 会导入 vLLM 及其插件。SGLang 环境应在对应镜像内单独构建 `cp310` wheel，并使用 SGLang 的接口验证安装结果。

在 SSH 配置中为两台测试机分别设置别名 `thor2-1` 和 `thor2-2`，使用可管理 Docker 的账户。将与内核驱动同版的用户态驱动源码包放在两台测试机的 `/tmp/libbnxt_re-235.2.117.0.tar.gz`。

在两台主机创建 `/home/ep-thor2/vl/cluster.env`，该文件仅在本地部署中使用。以下为文档示例地址。请替换成实际可达的网络地址和接口名，两个节点的 MASTER_ADDR 一致，VLLM_HOST_IP 使用各自地址。

```bash
MASTER_ADDR=192.0.2.1
VLLM_HOST_IP=192.0.2.1
ROCSHMEM_BOOTSTRAP_SOCKET_IFNAME=eth0
```

以下命令在本地仓库根目录执行。

```bash
for node in thor2-1 thor2-2; do
  git archive HEAD | ssh "$node" \
    'mkdir -p /home/ep-thor2/vl/src && cd /home/ep-thor2/vl/src &&
     tar xf - && bash thor2/ops/prepare.sh /tmp/libbnxt_re-235.2.117.0.tar.gz'
done
ssh thor2-1 'docker exec ep-thor2-vl bash ops/build.sh'
mkdir -p wheels/r19
ssh thor2-1 'cd /home/ep-thor2/vl/src/dist && tar cf - deep_ep-*.r19-*.whl' | tar xf - -C wheels/r19
shasum -a 256 wheels/r19/*.whl > wheels/r19/SHA256SUMS
for node in thor2-1 thor2-2; do
  tar cf - wheels/r19 | ssh "$node" \
    'cd /home/ep-thor2/vl && tar xf - && docker exec ep-thor2-vl bash ops/install.sh wheels/r19'
done
```

每个版本目录只保留一个目标 wheel。安装脚本先核对校验清单，再使用 `pip install --no-index --no-deps --force-reinstall`，检查六个 Buffer 签名、扩展摘要和框架导入。安装操作限于本次创建的 ep-thor2-vl 容器。主机目录 `/home/ep-thor2/vl` 在容器内为 `/work`。

实际使用时，每台机器的每个进程都应在启动前执行 `source /work/ops/env.sh`，再启动 vLLM 或 DeepEP 程序。仅安装 wheel 不会自动开启所有优化。请勿在同一并行组中混用不同版本或配置。

### EP16 缓冲区

r19 在使用 BNXT GDA、24 SM、关闭普通 MNVL 的双机 16 卡环境默认启用新的高吞吐分块。创建 Buffer 时分别读取 `get_dispatch_config(16)` 和 `get_combine_config(16)` 的容量提示，NVL 和 RDMA 各取两者的最大值。以 7168 维 BF16 为例，NVL 仍需 496.25 MiB，每卡 RDMA 需要 139.71 MiB。若应用固定使用旧容量，请在所有 rank 初始化前设置 `DEEPEP_BNXT_EP16=0`。切换配置后要重建 Buffer。详见[分块与实测结果](OPTIMIZATION.md)。

## vLLM 容器内的验证

```bash
for mode in intranode norm lowl-intra lowl; do
  bash thor2/ops/run-pair.sh "$mode" || break
done
bash thor2/ops/run-pair.sh norm-bench
bash thor2/ops/run-pair.sh norm-default
bash thor2/ops/run-pair.sh norm-wrap
bash thor2/ops/run-pair.sh layout-check
bash thor2/ops/run-pair.sh lowl-sync-intra
bash thor2/ops/run-pair.sh lowl-sync
DEEPEP_LOWL_START_SEED=35 DEEPEP_LOWL_END_SEED=35 bash thor2/ops/run-pair.sh lowl-pressure
```

两台主机同时执行下列命令，server1 设 `rank=0`，server2 设 `rank=1`。一次只运行一个测试，避免争用 16 张卡。测试脚本直接为每台机器拉起 8 个子进程，也可设置 `USE_TORCHRUN=1` 使用原先的启动器。

```bash
docker exec ep-thor2-vl bash ops/manager.sh "$rank" ht
docker exec ep-thor2-vl bash ops/manager.sh "$rank" ll
docker exec ep-thor2-vl bash ops/stress.sh "$rank" all
```

压测按顺序运行历史种子 35、71，两个 norm seed 和 0–99 全部 lowl seed。每个 seed 执行 1 次参考和 20 次复验。也可把 `all` 换成 `history`、`norm` 或 `full`。每项退出码与原始日志写入 `/work/logs`，压测失败时停止后续项。重新运行同名任务前先归档旧日志。把每台主机的 logs 目录分别复制至本地 `logs/node1/logs`、`logs/node2/logs` 后运行 `python3 thor2/ops/report.py`。

[框架测试](tests/test_vllm_manager.py) 的 `ht` 使用 vLLM 的高吞吐管理器分配 Buffer，测试各 rank 不等长的 7168 维输入和路由复用。`ll` 使用低延迟管理器，测试 5120 维、384 个专家、top-k 6 的合成输入。算子单测隔离 RCCL，框架测试保留 RCCL RoCE。若容器中已有模型目录，可用 `python3 ops/probe_model.py MODEL_DIRECTORY` 检查模型支持。

## SGLang 0.5.18 通信验证

在 SGLang 容器中准备对应 wheel、拓扑文件、`ops/env.sh` 和 [test_sglang_buffer.py](tests/test_sglang_buffer.py)。每台容器配置相同的 `MASTER_ADDR`、`MASTER_PORT`，分别设 `rank=0` 和 `rank=1`，同时运行以下命令。

```bash
cd /work
source ops/env.sh
export OMP_NUM_THREADS=1 ROCSHMEM_GDA_RAIL_ONLY=0
python3 -u tests/test_sglang_buffer.py "$rank"
```

测试用 `DeepEPMode.AUTO` 分配一份 Buffer，先检查普通收发，再检查 BF16 低延迟回环和 FP8 低延迟分发。SGLang 管理这份 Buffer 的生命周期。独立测试进程通过 `reset_context()` 释放测试上下文，不手动调用 `buf.destroy()`。验收时两台进程都要返回 0，合计需要 16 个不同 rank 的 `SGLANG_DEEPEP_BUFFER_PASS`。
