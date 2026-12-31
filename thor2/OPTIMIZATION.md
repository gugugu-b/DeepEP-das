# BW1000 上的 DeepEP 优化与复验

## 使用条件

使用本仓库的 gfx936 / BNXT wheel，所有进程在启动前执行 `source /work/ops/env.sh`。同一个专家并行组应加载同一份扩展，采用相同的环境配置、最大 token 数、量化和通信布局。分层 FP8 的节点内临时行距有变化，混用新旧进程可能造成数据错误。

| 开关 | env.sh 默认 | 适用范围 |
|---|---|---|
| DEEPEP_SYNC_ON_CALLER | 1 | 同步操作使用调用者当前计算流。单机高吞吐仅在无 previous_event、未指定通信流分配时启用。双机高吞吐在 16 卡、256 专家、top-k 8 的同步布局中启用融合统计，收发维持原有调度。|
| DEEPEP_REUSE_GRID | 1 | 同步低延迟调用复用 Buffer 的网格计数器，避免每次申请并清零一个标量。异步、延迟接收和自适应后端使用独立计数器。|
| DEEPEP_INTRA_SPECIALIZE | 1 | 8 卡、无 TopK 输出和融合 scatter 的特定行宽，或无偏置、无权重的 7168 维 Combine。仅在通道足以容纳最多行数时跳过队首等待。|
| DEEPEP_LL_SPECIALIZE | 1 | hidden 7168、256 专家、top-k 8、4 × 4 波前分组。Dispatch 使用每 128 元素一组的 E4M3。单机要求 8 个 IPC 地址有效。双机使用 16 卡、每机 8 卡的分层路径，快速 Dispatch 要求每 rank 预留至少 16 个 token。|

这些开关由启动脚本设置。单独安装 wheel 时默认关闭。每个 Buffer 在一个计算流上串行复用，异步调用返回后需先等待事件，使用接收回调时应执行回调后再消费数据。若调用端跨计算流复用 Buffer，可在加载脚本前设置 `DEEPEP_SYNC_ON_CALLER=0`，恢复通信流调度。所有开关在进程启动前设置，变更后重启整个专家并行组。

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
