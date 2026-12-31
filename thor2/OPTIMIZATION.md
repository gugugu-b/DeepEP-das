# BW1000 上的 DeepEP 优化与复验

## 使用条件

使用本仓库的 gfx936 / BNXT wheel，所有进程在启动前执行 `source /work/ops/env.sh`。同一个专家并行组应加载同一份扩展，采用相同的环境配置、最大 token 数、量化和通信布局。分层 FP8 的节点内临时行距有变化，混用新旧进程可能造成数据错误。

| 开关 | env.sh 默认 | 适用范围 |
|---|---|---|
| DEEPEP_BNXT_EP16 | 1 | BNXT GDA、16 卡、24 SM 且关闭普通 MNVL 时使用 r19 分块。设为 0 可恢复 r16 分块，保留内核修复。|
| DEEPEP_SYNC_ON_CALLER | 1 | 同步操作使用调用者当前计算流。单机高吞吐仅在无 previous_event、未指定通信流分配时启用。双机高吞吐在 16 卡、256 专家、top-k 8 的同步布局中启用融合统计，收发维持原有调度。|
| DEEPEP_REUSE_GRID | 1 | 同步低延迟调用复用 Buffer 的网格计数器，避免每次申请并清零一个标量。异步、延迟接收和自适应后端使用独立计数器。|
| DEEPEP_INTRA_SPECIALIZE | 1 | 8 卡、无 TopK 输出和融合 scatter 的特定行宽，或无偏置、无权重的 7168 维 Combine。仅在通道足以容纳最多行数时跳过队首等待。|
| DEEPEP_LL_SPECIALIZE | 1 | hidden 7168、256 专家、top-k 8、4 × 4 波前分组。Dispatch 使用每 128 元素一组的 E4M3。单机要求 8 个 IPC 地址有效。双机使用 16 卡、每机 8 卡的分层路径，快速 Dispatch 要求每 rank 预留至少 16 个 token。|

这些开关由启动脚本设置。单独安装 wheel 时默认关闭。每个 Buffer 在一个计算流上串行复用，异步调用返回后需先等待事件，使用接收回调时应执行回调后再消费数据。若调用端跨计算流复用 Buffer，可在加载脚本前设置 `DEEPEP_SYNC_ON_CALLER=0`，恢复通信流调度。所有开关在进程启动前设置，变更后重启整个专家并行组。

## r19 双机高吞吐

旧版 Dispatch 和 Combine 每次都发送 16 个 RDMA token。新配置减少了跨机提交次数，节点内发送的批量则分别调优。配置由进程组规模、SM 数和环境决定，不随本地 token 数变化。手工传入的 `Config` 仍然优先。

| 操作 | 节点内发送 / 接收 | RDMA 发送 / 接收 | 7168 维 BF16 的 RDMA 容量提示 |
|---|---:|---:|---:|
| r16 两种操作 | 8 / 512 | 16 / 128 | 62.10 MiB |
| r19 Dispatch | 32 / 512 | 48 / 144 | 69.86 MiB |
| r19 Combine | 4 / 512 | 96 / 288 | 139.71 MiB |

创建 Buffer 时需要分别取两套配置中较大的 NVL 和 RDMA 容量。上表场景每卡需要 520357632 字节 NVL、146500096 字节 RDMA。自动切换高吞吐和低延迟的框架还要考虑低延迟的容量提示。固定容量的应用如需沿用旧分块，应在初始化前给所有 rank 设置相同的 `DEEPEP_BNXT_EP16=0`。首次和复用 handle 的 Dispatch 都在发起通信前校验 RDMA 容量。

Combine 按递增的块号选择 64 个同步槽。原先用 token 起始位置取模，64 的倍数会反复使用同一槽。FP8 Dispatch 按张量的两个实际步长读取缩放因子。测试在每 128 个元素上使用不同的二次幂作为缩放因子，同时检查连续与转置布局，避免统一缩放因子掩盖错读。

### 测量方法

[bench_ep16.py](tests/bench_ep16.py) 使用双机 16 卡、每卡 4096 个 token、隐藏维度 7168、256 个专家、top-k 8。每项预热 5 次，测量 40 次。每次先取 16 个 rank 的最大事件耗时，再对 40 次取中位数。首次 Dispatch 包含生成 handle 的开销，路由布局预先算好。复用 handle 的 Dispatch、独立 Combine 和首次 Dispatch 分开计时。表中单位为毫秒，数值越小越好。

| 镜像与版本 | 缓存 FP8 Dispatch | 缓存 BF16 Dispatch | Combine | 首次 FP8 Dispatch | 首次 BF16 Dispatch |
|---|---:|---:|---:|---:|---:|
| vLLM r16 | 7.4331 | 8.7816 | 11.2435 | 7.6052 | 8.9317 |
| vLLM r19 | 4.3825 | 5.3610 | 7.2752 | 4.5041 | 5.4606 |
| vLLM 耗时下降 | 41.0% | 39.0% | 35.3% | 40.8% | 38.9% |
| SGLang r16 | 7.1392 | 8.2315 | 11.2308 | 7.5151 | 8.4472 |
| SGLang r19 | 4.0810 | 5.0154 | 7.6986 | 4.8228 | 5.9070 |
| SGLang 耗时下降 | 42.8% | 39.1% | 31.5% | 35.8% | 30.1% |

两套环境分别对比同机、同路由种子的 r16 和 r19 wheel。结果只覆盖通信算子，不代表完整模型的吞吐或首字延迟。

另用已安装的 vLLM r19 在同一 Buffer 内对照新默认分块和旧分块（`--tokens 128 --samples 40 --chunks 8/16/128`）。普通高吞吐模式下，缓存 FP8 Dispatch 从 0.8357 降至 0.8237 毫秒，Combine 从 0.9702 降至 0.9311 毫秒。缓存 BF16 Dispatch 从 0.8897 增至 0.9036 毫秒，首次 BF16 Dispatch 从 1.0343 增至 1.0568 毫秒。小批量的 BF16 场景建议按实际负载比较两套配置。

从仓库根目录执行下列命令。前两次在相同 r19 内核上切换配置，方便单独评估分块。直接运行脚本对比旧 wheel 时，给旧版加上 `--samples 40 --skip-strides`。旧版的转置布局校验会失败。两版实际计时都使用连续的 FP8 缩放因子。

```bash
DEEPEP_BNXT_EP16=0 bash thor2/ops/run-pair.sh norm-bench
bash thor2/ops/run-pair.sh norm-bench
bash thor2/ops/run-pair.sh norm-wrap
NORM_PRESSURE_SEEDS=2 bash thor2/ops/run-pair.sh norm-default
```

`norm-wrap` 使用 6 SM、两个通道和 12289 个 token，让 96 行分块的第 65 块只剩 1 行，同时验证 64 行分块。`norm-default` 覆盖带权重、异步、前置事件、缓存和首次调用，每个种子与参考哈希对比 20 次。原有 `norm` 仍显式遍历旧版的分块集合，保留历史基线的比较口径。

### 历史基线复验

在 vLLM 镜像上用原有 `accept.py` 跑了一轮 r19 验收。与保存的 PyTorch 2.9.0 原始日志相比，两端同时超过基线的指标有 23/23 项，固定基线最优分块的对照有 12/12 项。下表为两台机器的平均值。带宽来自显式分块调优，不能用来替代上面的默认配置延迟。

| 双机项目 | PyTorch 2.9.0 | r16 | r19 |
|---|---:|---:|---:|
| FP8 Dispatch RDMA，GB/s | 5.55 | 13.46 | 13.48 |
| BF16 Dispatch RDMA，GB/s | 9.55 | 20.75 | 20.84 |
| Combine RDMA，GB/s | 10.24 | 16.66 | 16.99 |
| Layout，微秒 | 104.50 | 53.50 | 71.50 |
| 128 token 低延迟 Dispatch + Combine，微秒 | 623.77 | 455.39 | 459.47 |

本轮 Layout 和低延迟合计耗时高于 r16。两者的算法保持不变，单轮数据无法判断差异是否稳定。新版主要收益来自普通跨机收发的默认分块。

## 实现

- 同步 Dispatch 和 Combine 省去计算流与通信流之间的来回事件等待。网格同步使用计数器的最高位区分代次，最后一个线程块发布新代次。异步临时张量记录通信流，回调保留需要的临时张量。
- 单机高吞吐快路径根据 `ceil(tokens / channels) <= slots` 判断每通道是否无需环回。一个源 token 对同一目标 rank 至多发送一行。无需环回时，接收端仍检查队尾，发送端不会复用尚未消费的槽位。有偏置、带权重、融合 scatter 和较小队列等场景保留通用逻辑。
- 双机同步布局用一个 16 位掩码记录 token 的目标卡。按专家计数时保留重复选择，按卡和节点统计时去重。波前投票累加各目标计数，跨块计数器只在当前调用内使用。异步、带前置事件或通信流分配的调用继续走原实现。可在创建 Buffer 前设置 `DEEP_EP_DISABLE_LAYOUT_OPT=1` 关闭。
- 双机分层 Combine 按位扫描实际命中的专家，按卡号递增顺序归约。每批先读四个卡的部分和，再按原序做 FP32 累加。最后由八个线程读取 top-k 路由，通过波前投票确定要读的节点，跳过所有无效行。
- 单机低延迟在进程组初始化时验证本地地址表。按对端基址加本端偏移定位 IPC 行，消除每条路由的传输后端查询。
- 双机低延迟仍按同卡号网卡转发。FP8 数据 7168 字节、56 个浮点比例因子和 16 字节头合计 7408 字节。仅节点内暂存行按 256 字节对齐至 7424 字节，沿用原 BF16 空间。跨机包和用户输出保持紧凑，带宽统计继续使用原始有效字节数。
- 每个波前处理一条路由。量化行分批预读到寄存器，写入前在寄存器内更新权重，避免头部重复写。计数直接取自分配过的槽位。专家掩码第一次从零变为非零的线程登记唯一 token，原去重表可作为本地计数器。硬件 RDMA 原子操作仍禁用，门铃前回读、发送顺序和分层 Combine 的尾行校验保留。

## 复验

在仓库根目录执行以下命令。性能验收需要自行在 `logs/torch29/` 下准备 PyTorch 2.9.0 基线文件，文件名为 `server{1,2}_intranode.log`、`server{1,2}_lowl-intra.log`、`node{0,1}_dual8_norm.log` 和 `node{0,1}_dual8_lowl.log`。压测复验还需要 `node{0,1}_dual8_lowl_pressure_seed99.log`。没有基线时可按 [README](README.md) 单独运行算子测试。运行新测试需要配置两台主机的 SSH 登录。每轮使用新前缀，避免覆盖原始数据。

```bash
bash thor2/ops/benchmark.sh repeat1
bash thor2/ops/benchmark.sh repeat2
bash thor2/ops/benchmark.sh repeat3
python3 thor2/ops/accept.py repeat1 repeat2 repeat3
bash thor2/ops/run-pair.sh layout-check
bash thor2/ops/benchmark.sh verify sync
bash thor2/ops/benchmark.sh replay pressure
```

验收脚本检查退出码、调优数量、正确性标记、8 个网卡映射、各端的 rank 样本数和实际加载的扩展摘要。布局、吞吐和延迟共 23 项，另有 12 组基线最优分块复查。任一项未严格超过基线时返回非零。两台机器各自的单机结果和双机各自负责的 8 个 rank 分开计分。同步回环另测 128、17、1 个 token 下的整数可精确表示输入，检查专家计数、随机路由、集中到本机或对端、部分屏蔽和全空路由，输出要求逐元素相等。
