# MLU590 存储层次与同步

对象是 MLU590-M9DG。数字来自该卡上的 `cnDeviceGetAttribute`，语义来自 mlu-ops 的 [BANG C 开发指南](https://github.com/Cambricon/mlu-ops/blob/master/docs/BANG-C-OPS-Develop-Guide.md) 和仓库里实际调用的 builtin。指南里的 MLU Core 在这里写成 IPU，Memory Core 写成 MPU。

## 芯片怎么切

一张卡 8 个 cluster。每个 cluster 是 4 个 IPU 加 1 个 MPU。

IPU 是计算核，有自己的 NRAM 和 WRAM。MPU 是这个 cluster 的 DMA 和控制核，没有 NRAM / WRAM。4 个 IPU 和这 1 个 MPU 共用本 cluster 的 SRAM。IPU 读不到另一个 IPU 的 NRAM。cluster 之间不共用 SRAM，跨 cluster 只经过 GDRAM。

CNRT 负责把任务放到空闲的物理 cluster 上。设备侧的 `clusterId` 是这次 Union 任务内部的槽位。Union1 下这个槽位恒为 0，它不是物理 cluster 编号，也不是 host 上的 launch 索引。

## 存储

| 存储 | MLU590-M9DG | 谁能访问 | 放什么 |
| --- | --- | --- | --- |
| GPR | 每核一组标量寄存器 | 该 IPU 或该 MPU | 地址、循环变量、标量运算 |
| NRAM | 每 IPU 512KiB，可用 384KiB | 该 IPU | 向量和张量的输入、输出、临时数据 |
| WRAM | 每 IPU 512KiB | 该 IPU | 卷积 / matmul 的 filter，布局由硬件规定 |
| SRAM | 每 cluster 2MiB（可用 1920KiB） | 本 cluster 的 4 IPU + MPU | 本 cluster 内共享的 tile |
| GDRAM | 设备全局内存 | 全部 IPU 和 MPU | kernel 输入输出，以及跨 cluster 交换 |
| LDRAM | 每核一块片外私有空间，容量由软件配置 | 该核 | 片上放不下的私有数据 |
| L2 Cache | 芯片共享 | 硬件管理 | 指令、kernel 参数、只读数据 |

NRAM 的 512KiB 与 SRAM 的 2MiB 里，cncc 栈各保留 128KiB（mlu-ops 的 `REM_FOR_STACK`，对应 `MAX_NRAM_SIZE=384KiB`、`MAX_SRAM_SIZE=1920KiB`）。

NRAM 是计算的工作集。向量与卷积指令通常要求输入 128 字节对齐、元素个数是 64 的倍数；**但 `GDRAM ↔ NRAM / SRAM` 的 `__memcpy*` 与 `ld.nopred.stride.sram.gdram` 并不强制字节对齐，只要求传输字节数 `> 0`**（因此可搬运任意动态长度的尾部 tile）。**WRAM 是强对齐存储**：`NRAM/SRAM/GDRAM ↔ WRAM` 的 `__memcpy` 要求 `size % 16 == 0`（2D/3D 要求 `dst_stride % 8 == 0`），`__bang_reshape_filter` 在 `mtp_592` 要求 `n % 64 == 0` 且 16B 对齐；此外在 MLU590 上 `conv` filter 的 WRAM 基址必须 `< 32KiB`（`{0, 16K, 24K}` 合法，`>= 32K` 触发 `632015` fault）。matmul 的 A 在 NRAM，filter 在 WRAM，WRAM 不拿来当普通缓冲。

SRAM 只在 Union 任务里可用。Block 任务没有 SRAM，也不能做 cluster 间通信。一块 tile 要给本 cluster 的 4 个 IPU 一起读时才进 SRAM，例如 GEMM 的 B、或者 IPU 之间的归约槽。归约的做法是各 IPU 把部分结果写到 `sram[coreId]`，IPU 之间同步，再把 4 个槽读回自己的 NRAM。被归约的那一维没有拆到多个 IPU 上时，结果留在 NRAM。

GDRAM 是唯一有原子操作的一层。mlu-ops 里看到的是 `__bang_atomic_reduce_add` / `max` / `min`：源在 NRAM，目的在 GDRAM，走 IO 队列，浮点累加不保证顺序。调用它们的 context 必须是 `MLUOP_ATOMICS_ALLOWED`；默认是 `MLUOP_ATOMICS_NOT_ALLOWED`。mlu-ops 的设备 kernel 里没有 SRAM 原子，也没有 cas / exch / and / or / xor。

LDRAM 和 L2 在编程模型里存在。TileLang 的 kernel 使用 GDRAM、SRAM、NRAM、WRAM 这四层。

## 一个 IPU 上的队列

指令先按顺序译码，再进不同队列。MLUv03 上片外 DMA 和片上算子可并发执行，GPR 上的标量依赖由硬件寄存器重命名处理，用户通常不需要等待纯 GPR 计算。

用户要自己等的是三条队列（下表按 MLU590 实测与 TileLang 实际同步契约校准）：

| 队列 / 同步原语 | 指令落在哪 / 等待对象 | 典型操作 |
| --- | --- | --- |
| IO（`__sync_io`） | DMA 队列（且在 MLU590 上使 NFU `conv` 结果可读） | IPU 的 `GDRAM↔NRAM`、`SRAM→NRAM`、`NRAM→GDRAM`（`__memcpy`/`__memcpy_async`）；MPU 的 `GDRAM2SRAM` DMA；等待 `T.conv.matmul` 输出 |
| Move（`__sync_move`） | Move / 向量 / 整理队列 | `__bang_*` 向量算术、`T.fill`（`__bang_write_value`）、`T.Parallel`（`__tl_mlu_ew_*`）、`__bang_move`、`__bang_transpose`、`__bang_reshape_filter`（`NRAM→WRAM`）、类型转换、`pool.*` |
| Compute（`__sync_compute`） | 张量 / NFU 队列 | `T.gemm` 内部保留（`T.conv.matmul` 输出在当前内核中由 `__sync_io` 等待读回） |

> 常见误区纠正：在 BANG C 文档抽象里常把“向量运算”统称 Compute，但**在 MLU590 实测与 TileLang 运行中，`T.Parallel` / `__bang_*` 向量算子、`T.fill`、`transpose`、`reshape_filter`、`pool.*` 都落在 Move 队列，写后读必须用 `__sync_move()`（即 `T.sync("move")`）排空**。标量除法、索引运算等若未进入向量单元，则留在按程序序执行的标量流水上（但标量写 fragment → 向量读之前、或 `pool.*`/向量写 → 标量读之前，仍须 `__sync_move()`）。

这三条同步都是排空整条队列，不是等某一个 tile。`__sync_io()` 会等掉该核上还没完成的全部 IO；同步形式的 `__memcpy` 也会隐式等待同方向的先序 DMA。同一条队列上连续发射的操作天然保序，无需插 `sync`；**跨队列写后读 / 读后写必须 sync**（例如 `T.fill` 清零 NRAM 后再走 `SRAM2NRAM` `T.copy`，必须先 `T.sync("move")`，否则 Move 与 IO 并发竞态）。要让 DMA 与计算重叠，需给被重叠的缓冲准备两个槽并用 `__memcpy_async` + `__sync_io()`。

无参 `__sync_io_move_compute()` 让这条调用之后的 IO、Move、Compute 指令，等到调用之前这三条队列里的指令全部完成。六参数形式是 `(ioproducer, moveproducer, computeproducer, ioconsumer, moveconsumer, computeconsumer)`，默认全为 `true`。消费者队列里、调用之后的指令，等到生产者队列里、调用之前的指令完成。生产者和消费者都不能全是 `false`。mlu-ops 的 MSDA 用过 `(true, false, false, false, true, false)`，即 Move 等之前的 IO（TileLang 中对应 `T.sync_queue_pair(consumer, producer)`）。

## Cluster 和 Union 的屏障

| Builtin | 谁必须到达 | 范围 |
| --- | --- | --- |
| `__sync_cluster()` | 本 cluster 的 MPU 和 4 个 IPU | 一个物理 cluster。指令是 `barrier.sync.local`，计数 `(%coreDim + 1)`。Union2 及以上也仍然只罩这一个物理 cluster |
| `barrier.sync.local.pio.pmv.cio.cmv`（`T.bang.sync_cluster_cmv(id)`） | 本 cluster 的 MPU 和 4 个 IPU | 带局部 PIO/PMV/CIO/CMV 访存序保证的簇内屏障，用于 MPU 写 SRAM 后通知 4 个 IPU 消费，或消费完释放 SRAM 给下一轮写入 |
| `__sync_all_ipu()`、`__sync_all_ipu_within_cluster()` | 本 cluster 的 IPU | 不含 MPU。把 MPU 算进这个屏障会死锁 |
| `__sync_all()` | 这次 UnionN 任务里的全部 cluster | `barrier.sync.global`，计数 `(%coreDim + 1) * %clusterDim` |

`__sync_cluster` / `sync_cluster_cmv` 必须写在所有参与者都能**等频到达**的位置。放在只有 MPU 或只有部分 IPU 会走进去的 `if` 里（例如动态序列下只有部分 IPU 满足 `row0 < seq_q`），其余核到不了，屏障会死锁（mlu-ops 的 `samples/mlu-ops/fault_sample/fault_kernel.mlu` 即为反例）；同时簇屏障本身不隐式等待各核片上异步计算/IO 队列，跨核写读前仍须配合 `T.sync("io")` / `T.sync("move")`。

## 任务类型决定能用哪层同步

任务类型决定一个 kernel 一次占用多少 cluster。MLU590 有 8 个 cluster，能发 Union1 / 2 / 4 / 8。`cnrtFuncTypeUnion16` 是接口里的任务类，这张卡排不下。

| 类型 | `dim.x` | SRAM | cluster 之间 |
| --- | --- | --- | --- |
| Block | 任务数即 IPU 数 | 不可用 | 不能通信。`blockIdx.x` 就是 `taskIdX` |
| Union1 | 4 的倍数 | 这一个 cluster 的 4 IPU + MPU 共享 | 不能通信。一个任务占 1 个 cluster |
| Union2 / 4 / 8 | 8 / 16 / 32 的倍数 | 每个 cluster 仍是自己的 2MiB | 可以通信，走 GDRAM 加 `__sync_all` |

Union 后面的数字是这次任务占用的 cluster 个数，不是“芯片上只用一个 cluster”。Union1 任务可以被调度到 8 个物理 cluster 上排队。整机任务类型一致时，调度器看到的粒度统一。Union2 要等两个 cluster 同时空闲。

UnionN 的额外能力是把 N 个 cluster 一起调度，并用 `__sync_all` 在它们之间做 GDRAM 交换。它不把这 N 个 cluster 的 SRAM 拼成一块。

## 数据怎么走

常见路径不经过 SRAM：IPU 用 IO 队列做 GDRAM→NRAM，在 NRAM 上计算，再 NRAM→GDRAM。三级流水把 NRAM 分成两槽，让下一块的 Load 叠在当前块的 Compute 上。Load 和 Store 都在 IO 队列里，按发射顺序执行，所以两槽要错开，避免同一槽被还没写完的 Store 和下一次 Load 同时使用。

四级流水只把 Load 拆开：MPU 做 GDRAM→SRAM，IPU 做 SRAM→NRAM，结果仍由 IPU 从 NRAM 写回 GDRAM。五级流水把 Store 也拆开，结果先 NRAM→SRAM，再由 MPU 写回 GDRAM。SRAM 上要做这种重叠时同样是两槽。一槽的话，IPU 还在读时 MPU 不能覆盖，每个 tile 需要两次 cluster 屏障。

IPU 发往 GDRAM 的 DMA 目的地是 NRAM。GDRAM→SRAM 由 MPU 发出（TileLang 中由 `LowerClusterStaging` 自动投影到 `__is_mpu()`：`bfloat16` 走 LSU `ld.nopred.stride.sram.gdram`，其余 dtype 走 `GDRAM2SRAM` DMA）。SRAM→WRAM 可经 LSU（`ld.3d.w16.wram.sram` / `trans.tiling.wram.sram`）直接完成，SRAM→NRAM 则走 `__memcpy(..., SRAM2NRAM)` 或 `ld.stride.nram.sram`。有的 unary kernel 在公共指令流上发 GDRAM→SRAM 拷贝，严格的写法是 `__is_mpu()` 里发。

## TileLang 里用户看得到的部分

`T.Kernel(...)` 的网格是逻辑 tile。物理 cluster 由 CNRT 分配；TileLang C++ 启动器直接复用调用者当前的 PyTorch MLU 流（`g_caller_stream`）。

- **片上缓冲分配**：`T.alloc_fragment` 在 NRAM，`T.alloc_shared` 在 SRAM，`T.alloc_wram`（`scope="local.wram"`）已暴露给用户，可配合 `T.conv.reshape_filter`、`T.conv.matmul`、`T.copy`（`128×64 bfloat16` `SRAM→WRAM` 降为 `__tl_mlu_ld3d_k`）与 `T.bang.trans_tiling_v` 使用（注意 WRAM filter 基址 `< 32KiB` 限制）；`T.gemm` 仍自行管理内部 WRAM 与同步。
- **同步原语**：`T.sync` 支持 `"io"`、`"move"`、`"compute"`、`"cluster"`，另有 `T.sync_queue_pair(consumer, producer)`（六参 `__sync_io_move_compute`）、`T.sync_io_move_compute()` 与 `T.bang.sync_cluster_cmv(id)`。注意 `T.Parallel`、`T.fill`、`T.bang.*` 向量/整理操作属于 Move 队列，需用 `T.sync("move")`；`T.conv.matmul` 在 MLU590 上由 `T.sync("io")` 等待结果可读；`"compute"` 留给 `T.gemm` 内部。
- **动态长度 `T.copy`**：`T.copy(..., check_bounds=False)` 支持 `GDRAM ↔ NRAM`、`GDRAM → SRAM`（含内维连续的 2D row-strided `bfloat16` 切片）及 `SRAM → NRAM` 的运行时动态元素/行数（编译器自动插 `if (0 < extent)` 保护，但 buffer 分配形状仍须编译期常量）；需要列截断且外维跨步的 `NRAM → GDRAM` 写回则直接使用 7 参 `__memcpy(..., count - 1)`。
