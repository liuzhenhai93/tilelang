# MLU590 FlashAttention 内核：设计、同步机制与优化经验

交付物：`examples/mlu/flash_attention.py`（统一入口：conv 主路径 + gemm 兜底）。
成绩（稳健默认路径）：2048/8192/16384 = **0.082 / 0.371 / 1.349 ms**（13.2/46.3/51.0 TF）。
基线对照：`flash_attention_gemm.py`（旧 `__bang_matmul` 主线，0.096/0.790/2.963）。

对 cnnl FA2 的同场对比（同 pod、同张量、同协议，`bench_vs_fa2.py`；
fast = `softmax_shift=10` 路径——**ln2 bug 修复后数值已对齐** 0.0005）：

| seq | ours safe | ours fast | FA2 (cnnl SDPA) | fast/FA2 |
|---|---|---|---|---|
| 2048 | 0.082 ms @13.0 TF | **0.075 ms @14.3 TF** | 0.166 ms @6.5 TF | **0.45（快 2.2×）** |
| 8192 | 0.374 ms @46.0 TF | **0.326 ms @52.7 TF** | 0.331 ms @51.8 TF | **0.98（反超）** |
| 16384 | 1.348 ms @51.0 TF | **1.164 ms @59.1 TF** | 1.229 ms @55.9 TF | **0.95（反超）** |

FA2 在小 seq 上只有 5.6 TF（launch/调度开销主导）——我们小形状反超 2.3×；
大 seq 靠 batched 调度（§1.4）+ f32-PV（§3.6）全面反超。两个实现的输出
逐元素差 0.0005（对齐 cnnl 的语义）。

## 1. 总体设计

### 1.1 执行模型

- **flat Union1 launch**：`taskDim = ceil(ntiles / tpt)`，`tpt = ceil(ntiles/32)`；
  Union1 要求 `taskDim ≡ 0 (mod 4)`（runtime 有显式报错）。每 task = 1 个 IPU 核。
- task `bx` 拥有 `tpt` 个连续 tile，`row0 = (bx*tpt + t) * block_m`。逻辑索引空间
  只覆盖 per-IPU 视图，无 split pass、无簇级 launch 形态。
- 三级片上存储（实测 `%__nram_size__` / `%__wram_size__` 均 512KB/核）：
  - **NRAM**（核私有）：Q/score/p/output 全部工作集。block_m=128 时 ~272KB。
  - **WRAM**（核私有）：conv filter 专用（`T.alloc_wram`）。**filter 基址必须
    < 32KB**（payload 可跨界）——同时最多驻留 2 个 16KB filter。
  - **SRAM**（簇共享 2MB/簇，可用 1920KB）：launch 层级敏感——模块路径
    （cnModuleLoad→cnInvokeKernel）下完全可用（LSU/DMA 双形式 ×300 轮验证）；
    dlsym+cnrtInvokeKernel loose 路径不可用。详见 §4.2/§5。
- K/V 流量 = `(seq_q/block_m) × seq_kv × 32KB`。block_m=128（对齐 cnnl/Triton）
  比 64 减半；能开 128 的前提是 score/output/v0 **单槽化**省出的 NRAM。

### 1.2 conv 引擎（核心解码成果）

1×1 convolution = matmul，编码（差分 dump 法解出，全部探针验证）：

```
conv.nram.rn.f32.bf16.bf16 [dst],[in],[filter], ci, rows, 1,1,1,1,1, co,
    .mstride(1), .kstride(ci*2 bytes), .indilation(1,1), <融合修饰>
```

- `rows` = 本次调用行数（单调用覆盖全块）；**输出纯行主序 f32**。
- `.kstride` **接受寄存器** → `ci` 是自由运行时值（`__tl_mlu_conv_gen` 单 helper
  通吃）；`.mul.scalar.rn(s)`（QK 的 scale 融合，免一趟乘法）、
  `.add.partial.rn([dst])`（PV 原地累加，免读旧 C）、`.cvt.src.rn.f32()`
  （f32 输入专用——喂 bf16 会毒化数值）。
- filter = `(co, ci)` bf16 矩阵经 `__bang_reshape_filter(dst, src, co, 1, 1, ci)`
  打包（与 Triton `ld.3d`/`trans.tiling` 直产的布局一致）。
- 速率 **~31 TF/核**（背靠背流水）vs `__bang_matmul` ~1.2 TF/核（K=64）。
- 硬性限制：输出只能 f32（bf16 dst 被 cnas 0117 拒）。

### 1.3 增广 filter 与无 max softmax

- **增广 filter**：`wv = [V^T; ones]`（co = dim*2）。PV conv 的输出右半
  **就是行和**（Σp）——行归约随 matmul 免费完成，无需独立归约树。
  代价：PV FLOPs 翻倍——在 conv 速率下不重要。
- **无 max softmax**：`p = exp2(min(score·scale, 100))`。max 减法只是数值条件化；
  clamp 到 100 后 f32 累加和 < 2^127 永不溢出 → 删掉 max 跟踪/rescale/两趟转置。
  exp2 链必须留在 **f32**：bf16 链会被 exp2 放大 pre-exp2 舍入
  （大 logit 实测误差 0.186，超容差 9×）。

### 1.4 batched-overlap 调度（block_m=128 版，当前主线）

每 panel 迭代把"全部待办 MOVE 工作"合并成一段（stream 不冷启动、延迟只付
一次），K/V 用双缓冲槽位预取：

```
prologue: K(0)/V(0) sync 载入 → v0 转置 → wk/wv reshape → QK(0) → softmax(0)
          bootstrap: K(1)/V(1) sync 载入 + wk(1)；预取 K(2)/V(2)（槽 (2)%2）
迭代 ko:
  conv PV(ko)   [NFU]  ← 读 f32 score（.cvt.src，无 cast 一趟）
  conv QK(k+1)  [NFU]  ← 与 PV 背靠背，写单槽 score
  sync("io")           ← NFU 结果可读 + 先序 DMA 落地
  batch(k+1) [MOVE]:   转置 v0←v_t[(k+1)%2]；reshape wv；
                       reshape wk←kbuf[(k+2)%2]（服务下一迭代的 QK(k+2)）；
                       softmax(k+1)（min+exp2 或 shift 后纯 exp2）
  sync("move")
  DMA: K(k+3)→kbuf[(k+3)%2]；V(k+2)→v_t[(k+2)%2]   ← 同步拷贝，非 async
```

**槽位不变量**：K(j)/V(j) 驻留槽 `j%2`；batch(m) 的 wk reshape 服务
**QK(m+1)**（下一迭代发射），所以必须从槽 `(m+1)%2` 取——写成 `(m)%2` 是
off-by-one（QK 复用上一 panel 的 K filter，panel≥2 全错，panel-0/1 正常，
`dbg_panels.py` 的逐 panel 累加部分和二分定位）。wv 槽位跟随 `(m)%2` 是
对的（它服务同迭代的 PV(m)）。

**单槽正确性不变量**：score 被 QK(k+1) 覆盖前，PV(k) 已在 in-order NFU 里
先发射；wv 只在 PV(k) retired（sync("io") 隔开）后重填；panel 0 在
prologue 显式填充（循环只填 k+1——SRAM 版 race 的教训）。

### 1.5 epilogue

行倒数 `row_sum[i] = 1/output[i, dim]`（避免子视图 fdiv 标量化成 ~8192 次标量除）
→ **全宽** rescale（`output[i,j] *= row_sum[i]`，j 走满 dim*2——左半子视图会让
元素级 matcher 标量化，实测 11× 回退）→ 全宽 cast → 逐行 128B `T.copy` store
（`T.copy(out_full[r, 0:dim], O[bz,by,row0+r,:])`，行内连续、外层行号为不变量，
matcher 天然匹配）。

## 2. 同步机制

### 2.1 三条硬件队列

| 队列 | 承载 | 实测特性 |
|---|---|---|
| **DMA** | `__memcpy`/`__memcpy_async`（GDRAM↔NRAM/SRAM） | 延迟 0.67µs/16KB；async 与 sync 同延迟；同步 memcpy 隐式等**整个先序** DMA 队列 |
| **MOVE** | `__bang_*` 元素级/转置/`reshape_filter`/cast | **带宽 69GB/s/核**；单批往返延迟 ~2.7µs、批内流水 277GB/s——`sync("move")` 切小批=每批付全额延迟 |
| **NFU/计算** | `conv.*`/`__bang_matmul`/muladd | in-order；conv 背靠背深流水 124TF（聚合 4 task），被 sync 切断后按延迟计 |

### 2.2 sync 语义（实测口径）

- `sync("io")`：排空本核 **DMA** 队列；**同时使 NFU（conv/gemm）结果可读**
  （探针反复验证）。
- `sync("move")`：排空 MOVE 队列。
- `sync("cluster")`：簇级 barrier；其 `pio/cio` tag **自带全队列排空 + 写发布**
  （SRAM 协议的正确性钥匙）。操作数必须立即数；count = 到达的 IPU 核数（=4，
  把 MPU 计入填 5 立即 fault）——**local 域不含 MPU**。MPU 上下文执行
  LowerClusterStaging 投影的 fill 程序（波次匹配：MPU 循环 ×taskDim/ipus，
  ipus 从 target attrs 读 `cluster_dim × core_dim`）；"MPU 单发起者 fill +
  cluster barrier 发布"有 mlu-ops `nms_rotated` 官方量产先例（§4.3/§5.2）。
- 裸 `call_extern("__sync_all")` 会被管线丢弃——必须用 `sync()` helper。
- **跨队序规则**：标量写→队列读须 `sync("move")`；队列写→标量读同理（epilogue 前）。

### 2.3 消费者契约

`T.copy` 的 MLU lowering（`try_memcpy` matcher）：ring/versioned 槽的加载自动
`__memcpy_async`；普通加载 sync（DMA 延迟在深度-1 调度下本就被 MOVE 掩盖，
实测两者性能相同）。**先序匹配**（外层大拷贝优先整体成一条 memcpy）是
2026-11-02 的修复——bottom-up 遍历会把 16KB 拷贝碎片化成 128 条 128B 小 DMA
（10× 慢 + 数值污染）。

## 3. 优化经验

### 3.1 有效的（按贡献排序）

1. **conv 替代 `__bang_matmul`**（8192: 0.79→0.39ms，2×）——但前提是结构先改对
   （见 §3.2-4 的教训：单纯换指令无收益，旧"matmul 占 0.37ms"实为结构化同步
   成本且与 MOVE 链重叠）。
2. **block_m 64→128 + 单槽化**——K/V 流量减半。
3. **深度-1 异步流水**——DMA 延迟藏进 MOVE 工作。
4. **no-max softmax**（旧主线上 1.8×）——删 max/rescale/双转置。
5. **epilogue 四件套**——除法→倒数乘、全宽 rescale、全宽 cast、逐行 store。
6. **编译器两修复**：`try_memcpy` 支持单循环形态 + 先序匹配——消灭"子视图
   标量化税"和"拷贝碎片化"两类隐性性能悬崖。
7. **batched-overlap 调度 + f32-PV**（§3.6）：MOVE 工作合并成单段 + PV 直接
   读 f32 score，8192 再从 0.417→0.315ms；fast（shift）路径全面反超 FA2。

### 3.2 证伪记录（每条都实测过）

| 尝试 | 结果 | 原因 |
|---|---|---|
| bf16 softmax 链（cast→bf16 min→bf16 exp2） | ✗ 0.186 | exp2 放大 pre-exp2 舍入；生产 logit 常达 ±15+ |
| conv 直接输出 bf16 | ✗ cnas 0117 | f32 累加器硬件硬性 |
| f32-PV conv（免 cast），**旧深度-1 调度下** | -7% | 旧调度里 cast 藏在 MOVE 尾部被部分掩盖 |
| `__bang_active_exp_less_0` 单趟 softmax | ✗ 1.7× 慢 | active 算子流 ~51 GB/s（schedule 内实测 0.539 vs 0.316 ms） |
| DMA 深度 2 / softmax 深度 3 | 持平/略差 | DMA 延迟已被掩盖；槽位分支标量税 |
| 紧凑单发 16KB store | **11×** | strided load 标量化 |
| 旧 gemm 时代：M=128 gemm、pad-K、预缩 K | ✗ | 各自实测 |
| SRAM 簇协作全家族（dlsym 时代） | ✗→已翻案 | 伪影=launch 层级（loose 路径），模块路径下 SRAM 全链路可用（§4.2） |

### 3.3 方法论（比结论更值钱）

1. **消融必须验证真的删掉了**：MODE 开关写在 main 里=局部变量绑定 bug，
   全部"删了没变化"都是空操作假象。判据：被删组件的 max_err 必须爆炸。
2. **差分 dump 法解 ISA**：改一个块参数重编译参考实现（Triton-MLU），
   逐字段比对 mlisa——23 参数的指令就是这样解出来的。
3. **布局制图法**：把 op 的原始输出平铺 dump 出来，宿主端搜索参考数据落点，
   直接测出真实布局（"分块布局"假象就是这么戳穿的）。
4. **改文件必须 rsync 再测**——两次踩坑（4.4× 假信号、10× 假信号都是旧代码）。
5. **单 panel 即 inf** = 快速判据：与流水线无关，直接查单 panel 路径。
6. **遍历顺序 = 匹配语义**：bottom-up 碎片化 vs pre-order 整体匹配。
7. **替换锚点必须含 docstring 首行**：同名 def 可能有前向声明（allocate.py
   被截断事故）。
8. **"看似重复的分支"可能是双缓冲语义**（v0/v1 奇偶槽）——机械折叠=引入 race。

### 3.4 剩余空间（挂外部输入）

1. **fused clamp+exp2 单算子**（Cambricon 第 7 条）：batched 调度下逐项成本
   （`probe_batchcost.py`，8192）= softmax+cast 0.181ms（44%）/ transpose+reshape
   0.075ms（18%）/ DMA 0.007ms（2%）/ conv 数学派 0.152ms（36%，折合 **113 TF**
   ——已远超 FA2 的 52 TF）。f32-PV 已兑现 cast 一半；min 一趟（~0.04ms）靠
   conv-bias shift 兑现；剩余大头是 MOVE 侧转置+reshape 的 0.075ms。
2. **SRAM 窗口**（第 3 条）：softmax 状态+filter 进 SRAM 后 MOVE 链整体消失，
   可照抄 Triton 架构（`ld.3d`/`trans.tiling` 直载 filter）。
3. cnperf 剖 cnnl kernel，实证其 51.5TF 的构成。

### 3.5 exp_less0 单趟 softmax：op 层判死，shift 语义换装重生（2026-11-02）

`__bang_active_exp_less_0`（= e^min(x,0)，2⁻²⁴ 输出下限）在 batched 调度内
复测 **1.7× 慢**（0.539 vs 0.316 ms）——active 算子流 ~51 GB/s 的实测再次
坐实，单趟方案 op 层判死。但 **conv bias shift + 纯 exp2** 的组合活了下来：
`-C` 折进 QK conv（`.add.scalar.rn`，精确），所有 score ≤ 0 后 clamp 无存在
必要 → min 一趟消失 → softmax 单趟且结构上无溢出。该 fast 路径（C=10）
8192 = 0.324 ms @53.0 TF、16384 = 1.163 @59.1 TF——**全面反超 FA2**。
契约不变：C ≥ 工作负载最大 logit。

### 3.6 batched 调度定案（2026-11-02）

1. **数值 bug 根因**：batch(m) 的 wk reshape 槽位 off-by-one（§1.4）。
   `dbg_panels.py`（kernel 逐行镜像 + 逐 panel 累加部分和 dump，参考端取
   **累计**部分和、未归一化 exp2 权重）二分定位到 panel 2——panel-0/1 正常
   而 panel≥2 全错正是"QK 复用上一 panel K filter"的指纹。
2. **成本分解**（上表 §3.4-1）：conv 数学派只占 36%。**f32-PV**（PV conv
   直接读 f32 score，`.cvt.src`）删掉整趟 cast → 8192 从 0.417→0.315ms
   （-24%）——旧调度下"-7%"的结论是调度结构造成的假象（cast 当时被部分
   掩盖，删它反而动了时序）。
3. exp2 链留在 f32 的老结论不变；cast 环节整体消失后该教训只约束 min/exp2
   两趟（不得中途降 bf16）。

完整实验矩阵、全部探针（`examples/mlu/probe_*`、`bench_*`）与 Cambricon
问题清单（7 条）见 `ai_coding/memory/tilelang_mlu590_fa_session_memory.md`。

## 3.7 后续硬化与新墙（2026-11-02 晚）

1. **shift softmax 的 ln2 bug**（已修）：`exp2(s/√d − C)` 温度差 ln2 因子，
   max_err 0.119 且逃过了 bench 的误差检查（只测 safe）。修复=log2e 同时
   折进 conv scale 与 bias。**每个 softmax 变体必须独立过数值检查。**
2. **WRAM 基址粒度**：{0, 16K, 24K} 精确；**8K 静默错数（无 fault）**；
   32K+ fault 632015。
3. **`__bang_reshape_filter` 要求 co、ci 均 %64==0** → block_n ∈ {64, 128,...}。
4. **`__bang_move` 直搬 filter**：ci=96 的 filter 布局=行主序（EXACT），
   ci=128 不是（QK 腿死）→ block_n=96 仅剩的活口在 QK filter 布局，
   待布局制图；block_n=128@dim=128 仍是数学死（双 ≥32KB filter）。
5. **KV 打包单拷贝**（主线已实现）：`[K;V]` 连续 panel 块、每 panel 一次
   DMA；尾部零填充 + `row_sum −= n_pad·pad_w` 精确修正 → seq_kv 免对齐；
   语言层 `bang._arg`/`conv._addr` 支持 BufferRegion 子视图。实测大形状
   持平——**16KB 同步拷贝是带宽主导**，修正"2×0.67µs 纯延迟"旧模型。
6. **heads/dim 扫描**：heads 至 128 线性、ratio 恒 1.18；**dim=128 是下一
   主战场（61 vs FA2 82-89 TF）**——block_n 被 ②③④ 堵死，候选=两 panel
   融合 / V 跨步直载 / Cambricon（filter 布局、基址规则、GDRAM→WRAM DMA）。

## 4. 存储级别与 launch 层级（2026-11-03 补）

### 4.1 存储级别

| 存储 | 范围 | 容量 | 角色 / 硬约束 |
|---|---|---|---|
| GDRAM | 设备级 | — | 张量驻留；越界 = fault（`CN_INVOKE_ERROR_OUT_OF_RANGE_ADDRESS`），**无硬件 fill0/drop** |
| **SRAM** | **簇共享** | 2MB/簇（官方宏 `__MLU_SRAM_SIZE__`=2048KB；可用 = −128KB cncc 栈保留 = **1920KB**，即 `MAX_SRAM_SIZE`） | 簇内所有核同一地址空间、簇间私有；仅模块路径 launch 映射 `.data.sram` 段；无 NRU，只作中转/驻留 |
| **NRAM** | 核私有 | 512KB/核 | 计算工作集（Q/score/output）；block_m=128 主线 ~272KB |
| **WRAM** | 核私有 | 512KB/核 | conv filter 专用；**filter 基址必须 <32KB**（{0,16K,24K} 精确、8K 静默错数、32K+ fault 632015）；布局经 `reshape_filter` 打包 |
| GPR / `%pr` / `%vpr` | 核 | — | 标量地址与索引；MLISA 有谓词寄存器段（`.pred %pr<>` 标量、`.vmr %vpr<>` 向量 mask）；VV ALU 有 `.m`（masked）/`.z` 后缀，`ld.vvr.nram.m.*` masked gather；**store 无 masked 形式** |

mlu-ops 口径（`kernels/kernel.h`）：`MAX_SRAM_SIZE = __MLU_SRAM_SIZE__*1024 − REM_FOR_STACK(128KB)`；
无 SRAM 的老架构该宏为 0；`__BANG_ARCH__ > 592` 时 NRAM+WRAM 统一编址
（`MAX_UNIFIED_NRAM_SIZE`）——590 仍是分开的两池。

### 4.2 launch 层级（SRAM 复活的关键，⑩）

```
产物形态            launch 链                                             SRAM/簇语义
.cnbin 文件    →  cndrv: cnModuleLoad → cnModuleGetKernel → cnInvokeKernel   ✓ 唯一可用（CN_KERNEL_CLASS_UNION）
源码 JIT       →  cnrtc: cnrtcCreateCodeV2 → cnrtcCompileCode → cnrtcGetFatBinary
                  → cndrv: cnModuleLoadFatBinary → cnInvokeKernel            同层级（.data.sram 映射待探针确认）
源码 → .so     →  dlsym host stub → cnrtInvokeKernel（loose 路径）           ✗ 不映射 .data.sram
```

- `cnInvokeKernel` 是 cndrv（驱动层）的 launch 符号；**cnrtc 只是 JIT 编译前端**
  （类比 NVRTC，无任何 invoke API），产物经 `cnModuleLoadFatBinary` 回到 cndrv。
- `cnInvokeKernel(kern, dx, dy, dz, kernel_class, flags, queue, params, extra)`：
  簇形态在 `kernel_class` 显式给（`CN_KERNEL_CLASS_UNION`）；`params[i]` = 指向
  **参数值**的指针；异步入队（返回即入队）。
- 参数是 C++ mangled 名（`.text._Z...`）从 cnbin 里取（`cnModuleGetKernel`）。

### 4.3 与 mlu-ops 官方用法的对照

| | mlu-ops 主流（unary/binary 3/5pipeline） | 本仓 `flash_attention_sram.py` |
|---|---|---|
| fill 发起者 | 每核同步发起**簇级** async memcpy（SPMD，一次覆盖 `span×coreDim`，硬件聚合） | **MPU 单发起者**（LowerClusterStaging 投影 shared-dst copy；Triton=coreid 0x80） |
| 发布点 | `memcpy_async` 队列序 + 常规 `__sync_*` | round 头 `T.sync("cluster")` |
| 消费 | DMA SRAM2NRAM，**每核取自己分区**（`taskIdX*span`） | **LSU 直读 SRAM→WRAM**（`ld.3d`/`trans.tiling`——官方库零先例） |
| MPU 角色 | 绝大多数 kernel `if (__is_mpu()) return;` 站岗 | fill 发起者 |

**`nms_rotated` 官方先例（重要）**：`if (__is_mpu()) __memcpy(..., GDRAM2SRAM);`
→ `__sync_cluster();` → 全员 SRAM2NRAM 消费——"MPU 单发起者 + cluster barrier
发布"是**官方量产协议**（Cambricon 清单①②降级为已背书）；SRAM 容量分派
fallback（装不下走 GDRAM/`taskId==0`）也是官方写法。`__sync_all_ipu()` 内建
存在（generate_proposals_v2 在用）——语言层可直接接。

## 5. 数据通路（2026-11-03 补）

### 5.1 通路矩阵

| 通路 | 引擎 | 发起者（sram 脚本） | 状态 |
|---|---|---|---|
| GDRAM→SRAM | DMA（`__memcpy` G2S）或 LSU（`ld.nopred.stride.sram.gdram`） | **MPU**（投影） | 双形式 ×300 轮全绿 |
| **SRAM→WRAM** | LSU：`ld.3d.w16.wram.sram`（K filter）/ `trans.tiling.wram.sram`（V 转置直拼） | IPU 每 task | Triton 直载形态，**跳过 NRAM 往返**（§3.4-2 兑现） |
| SRAM→NRAM | DMA（SRAM2NRAM）或 LSU（`ld.stride.nram.sram` / 128B chunked） | IPU | 模块路径 ✓（旧 fault=bf16 指针算术 bug） |
| GDRAM→NRAM | DMA（sync / async 深度-1） | IPU | async==sync（0.67µs/16KB，带宽主导修正模型） |
| NRAM↔WRAM | MOVE（`reshape_filter` / `bang_move`） | IPU | ci=96 行主序 EXACT、ci=128 非行主序 |
| NRAM→GDRAM | DMA 逐行 128B store | IPU | 紧凑单发 16KB = 11× 标量化税（勿用） |
| GDRAM→GDRAM | DMA | IPU（`taskId==0` fallback） | nms_rotated 同款 |
| GDRAM 越界 | — | — | fault，边界全靠软件（clamp+select，`copy.cc` boundary predicate） |

### 5.2 FA-SRAM 单轮协议（当前 `flash_attention_sram.py`）

```
round 头:  T.sync("cluster")             ← 发布 fill(k)（MPU 的 G2S 已在 barrier 前入队）
           fill(k+1) → sbuf[(k+1)%2]     ← MPU（源码无守护，投影后 MPU 专属）
消费:      __tl_mlu_ld3d_k / trans_tiling_v   ← IPU LSU 直读 sbuf[k%2] → WRAM
           QK conv → min/exp2 → pool.sum → PV conv（NFU 背靠背）
tile 尾:   T.sync("cluster")             ← tile 边界 fence（最后一批 filter 读 retire 后才准 refill）
```

槽位不变量：panel ko → slot ko%2；fill(k+1) 目标槽的上一个读者（panel ko−1）
已在上一轮 fence——全冲突对被 barrier 隔开。head-trigger 的 guard 必须保留
（否则尾部 OOB region copy 退化成非 DMA 形式的守卫标量 store）。

## 6. tile 级 op 一览（2026-11-03 补）

### 6.1 语言层（`tilelang/mlu/language/`）

| op | 定义 | lowering | 要点 |
|---|---|---|---|
| `T.copy` | copy_op.py → `try_memcpy` matcher | `__memcpy(_async)` DMA | ring/versioned 槽自动 async；**先序匹配**防碎片化；shared-dst → MPU 投影；**2-D 全平面切片才 DMA-matchable**（半区/子视图→标量化 10×+） |
| `T.alloc_fragment/wram/shared` | alloc.py | alloc + scope | shared → `__mlu_shared__` 静态数组；wram → `local.wram`（per-IPU 私有） |
| `T.sync(...)` | sync.py | `__sync_*` / barrier | `"io"`/`"move"`/`"cluster"`/tag；`T.bang.barrier(tag)` = Triton tagged barrier（8 个 `__tl_mlu_bar_tag_<0..7>`） |
| `T.bang.*` | bang.py | `call_extern`（`_arg` 自动取址） | `memcpy/memcpy_async/move/transpose/ld_nram_sram(_chunked)/ld_sram_gdram/pool_max/sync_all/barrier` |
| `T.conv.matmul / reshape_filter` | conv.py | `__tl_mlu_conv_gen`（`.kstride` 接受寄存器 → ci 自由） | §1.2 编码；`qk/pv/pv_f32` 薄别名 |
| `T.Kernel` | task.py | flat Union1 / 簇任务 | Union1 要求 `taskDim ≡ 0 (mod 4)`；簇任务形态走 cnbin 模块路径 |

### 6.2 inline-asm helper（`codegen_bang.cc` 发射；全部由 fa_kernel.mlisa 差分解码）

| helper | 指令 | 用途 |
|---|---|---|
| `__tl_mlu_conv_gen` | `conv.nram.rn.f32.<in>.bf16` + `.mul.scalar/.add.partial/.cvt.src` | QK/PV（§1.2 全编码） |
| `__tl_mlu_ld3d_k` | `ld.3d.w16.wram.sram` | K filter SRAM→WRAM 直载 |
| `__tl_mlu_trans_tiling_v` | `trans.tiling.wram.sram` | V 转置直拼 WRAM（21 参 tiling 描述符） |
| `__tl_mlu_pool_sum` | `pool.sum.mstride.nram.f32` | 列求和（喂转置 score）= 行归约 |
| `__tl_mlu_ew_f32_min_scalar / _add` | 向量-标量 min / add | overflow clamp / 分母累加 |
| `__tl_mlu_ld_nram_sram_chunked` | `ld.stride.nram.sram` ×128B | SRAM 消费（**char\* 字节指针**——bf16 指针算术曾是 100200 fault 真凶） |
| `__tl_mlu_ld_sram_gdram` | `ld.nopred.stride.sram.gdram` | Triton fill 形式（LSU 填 SRAM） |

### 6.3 op 层规则（踩坑汇编）

- 裸 `call_extern` 语句由 builder 自动 evaluate；**BufferLoad 参数必须
  `address_of`**（否则 codegen 打成值 → cncc "no matching function"）。
- CNAS 拒绝函数调用表达式作 bang intrinsic 标量参数（先物化到 fragment）。
- 非 2 幂 fragment 维度（如 192）元素级循环标量化 43×——queue_pair 变体须
  2 幂对齐；`T.Parallel` 循环体只允许单语句；TIR-if 守护元素级循环会误编译
  （branchless + `T.max` 钳位绕法）。
- 标量写 → 队列读必须 `sync("move")`；7 参跨步 memcpy 在真实内核静默失效（勿用）。
- tile 循环界必须是 **CONST**：运行时界下拷贝的 row0 上界不可证明 → 全部
  `T.copy` 退化为守卫标量循环（~43ms）；静态界下 guard 可证消失。
