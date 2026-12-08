# TileLang MLU 易用性改造与 API 变化说明

日期：2026-12-03  
适用范围：`tilelang/mlu`（`import tilelang.mlu.language as T`）、`src/mlu/codegen/codegen_bang.cc`、`tilelang/profiler` 及 `examples/mlu/`。

---

## 1. 改造目标

围绕 **“消除高频样板、下沉硬件细节、统一高层编程体验”**，对标 `tilelang/ascend` 高层方言完成了 **SRAM 填充 + P0 + P1 + P2** 全链路改造，在不改动底层专家接口（`T.conv.*` / `T.bang.*`）且不损失 MLU590 峰值性能的前提下，让常规算子（RMSNorm、VecAdd、GEMM、动态 FlashAttention 前向/反向）可以写成简洁、可维护的高层 TileLang 代码。

---

## 2. API 变化总览

| 分类 | API / 行为 | 变化类型 | 说明 | 实现文件 |
| --- | --- | --- | --- | --- |
| 片上分配 | `T.alloc_shared(shape, dtype, scope="shared")` | 默认值变更（向后兼容） | MLU 上默认即为 Cluster SRAM，无需再传 `scope="shared"` | `tilelang/mlu/language/alloc.py` |
| SRAM 填充 | `T.fill(s_buf, val)` / `T.clear(s_buf)` / `T.copy(..., s_buf, pad_value=...)` | 新增能力 | 连续 SRAM 切片自动生成 MPU-only `__sramset`（含 `elem_count > 0` 防护） | `tilelang/mlu/language/fill_op.py`, `copy_op.py`, `transform/cluster_staging.py` |
| 硬件拓扑 | `T.num_clusters()` / `T.cores_per_cluster()` / `T.num_ipus()` | 新增 API | 从 `Target.current().attrs` 读取 `cluster_dim`/`core_dim`（默认 MLU590 `8/4/32`） | `tilelang/mlu/language/task.py` |
| 硬件拓扑 | `T.cluster_id(cores_per_cluster=None)` / `T.ipu_id(cores_per_cluster=None)` | 默认值增强 | 不传参时自动读取当前 target 的 `core_dim` | `tilelang/mlu/language/task.py` |
| 波次调度 | `T.MluClusterWaveScheduler(batch, heads, num_tiles, num_clusters=None)` | 新增 API | `@meta_class` 无状态持久化 cluster-wave 调度器，MPU/IPU 屏障安全 | `tilelang/mlu/language/tile_schedule.py` |
| 全张量归约 | `T.reduce_{max,min,sum}(src, dst, dim=None, clear=True)` | 新增能力 | `dim=None` 直接下沉为单条硬件规约（`__tl_mlu_reduce_all_max` / `_min` / `_sum`） | `tilelang/mlu/language/reduce_op.py` |
| 向量化 | `LowerMLUElementwise` 混合行列广播 + 小向量超越函数 NFU 化 | 编译器增强 | 单 `T.Parallel` 支持 `x[i,j] * w[j] * rstd[i]` 及 LayerNorm 形式；`1 <= count < 64` 含 `rsqrt`/`exp` 等自动 64-lane NFU 化 | `tilelang/mlu/transform/__init__.py` |
| 设备调试 | `T.print(obj=None, msg="", task_id=0, max_elems=16)` | 新增 API（覆盖通用 `T.print`） | 封装 BANG `__bang_printf`，默认仅 `taskId == 0` 打印，支持标量 / NRAM / GDRAM Buffer 及切片 | `tilelang/mlu/language/print.py`, `src/mlu/codegen/codegen_bang.cc` |
| 设备断言 | `T.device_assert(condition, msg="")` | 新增 API | 通过 `tl.device_assert[_with_msg]` 下沉至 BANG `assert()` + 诊断 `__bang_printf`（按需发射 preamble） | `tilelang/mlu/language/print.py`, `src/mlu/codegen/codegen_bang.cc` |
| 测速分析 | `tilelang.profiler.do_bench` / `Profiler` | 补齐 MLU 支持 | 补齐 `_synchronize_tensor_devices` 与 `Profiler.do_bench` 的 `mlu` 设备上下文，使用 `torch.mlu.Event` 计时 | `tilelang/profiler/__init__.py` |
| 循环展开 | `T.unroll(..., unroll_factor=N)` | 新增 API | 下发 `pragma_unroll_factor` 并在 BANG C 中发射 `#pragma unroll N` / `#pragma unroll` | `tilelang/mlu/language/loop.py`, `src/mlu/codegen/codegen_bang.cc` |
| 队列同步 | `T.assume_no_conflict(*buffers)` | 新增 API | 声明分区复用片上缓冲区免于跨队列冲突同步（pass 始终清理标记） | `tilelang/mlu/language/sync.py`, `tilelang/mlu/transform/queue_sync.py` |
| 自动同步 | `TL_MLU_AUTO_SYNC` 默认值 | 行为变更 | 默认由 `off` 改为 **`on` (`"1"`)**，自动插入最小跨队列同步；可设为 `warn` 或 `0`/`off` | `tilelang/mlu/transform/queue_sync.py` |

---

## 3. 核心改造详述与前后对比

### 3.1 `T.alloc_shared` 默认 SRAM 与 MPU 原生 `__sramset`

- **问题**：MLU 只有 Cluster SRAM 这一种集群共享存储，过去每次分配都要手写 `scope="shared"`；且 `T.fill`/`T.clear` 和 `T.copy(..., pad_value=0.0)` 无法直接作用于 SRAM 切片，导致反向内核不得不手写额外 NRAM 中转或标量补零。
- **改造**：
  - `tilelang/mlu/language/alloc.py` 遮蔽通用 `alloc_shared`，默认 `scope="shared"`。
  - `tilelang/mlu/language/fill_op.py` 与 `copy_op.py` 为连续 Cluster SRAM 切片生成 `__sramset` 调用（自动加 `if elem_count > 0:` 防护，规避 MLU590 零长 `632015` 硬件异常），`LowerClusterStaging` 将其投影到 MPU 独占执行。非连续 SRAM 列切片会立即抛出明确的 `ValueError`。

```python
# Before
s_k = T.alloc_shared((tile_k, dim), torch.bfloat16, scope="shared")

# After
s_k = T.alloc_shared((tile_k, dim), torch.bfloat16)
T.copy(K[b, h, k_row0 : k_row0 + valid_k_rows, :], s_k[0:valid_k_rows, :], pad_value=0.0, check_bounds=False)
```

### 3.2 硬件拓扑查询与 `T.MluClusterWaveScheduler`

- **问题**：每个示例顶部都硬编码 `NUM_CLUSTERS = 8`、`IPUS_PER_CLUSTER = 4`、`NUM_IPUS = 32`，并重复 10 余行 `num_waves -> cluster_tile_idx -> (b, h, tile_idx)` 索引拆分代码。
- **改造**：
  - 新增 `T.num_clusters()`、`T.cores_per_cluster()`、`T.num_ipus()`，动态读取当前 `Target.current().attrs`（自动适配 MLU590 `mtp_592` 与后续芯片）。
  - 新增 `@meta_class` 调度器 `T.MluClusterWaveScheduler`：纯符号算术、零 NRAM 状态、天然兼容 `LowerClusterStaging` 的 MPU/IPU 屏障配对。

```python
# Before
NUM_CLUSTERS, IPUS_PER_CLUSTER, NUM_IPUS = 8, 4, 32
total_cluster_tiles = batch * heads * num_q_clusters
num_waves = (total_cluster_tiles + NUM_CLUSTERS - 1) // NUM_CLUSTERS
with T.Kernel(NUM_IPUS) as bx:
    cluster_id, ipu_id = T.cluster_id(), T.ipu_id()
    for wave_idx in T.serial(num_waves):
        cluster_tile_idx = wave_idx * NUM_CLUSTERS + cluster_id
        if cluster_tile_idx < total_cluster_tiles:
            bh = cluster_tile_idx // num_q_clusters
            b, h = bh // heads, bh % heads
            q_cluster_idx = cluster_tile_idx % num_q_clusters

# After
with T.Kernel(T.num_ipus()) as bx:
    ipu_id = T.ipu_id()
    sched = T.MluClusterWaveScheduler(batch=batch, heads=heads, num_tiles=num_q_clusters)
    for wave_idx in T.serial(sched.num_waves):
        if sched.has_tile(wave_idx):
            b, h, q_cluster_idx = sched.decode(wave_idx)
```

### 3.3 全张量归约 `T.reduce_{max,min,sum}(..., dim=None)`

- **问题**：FlashAttention 的块级最大值过去需要声明 `col_max`、`col_max2` 两个临时 NRAM buffer 并写 5 行两级 `T.reduce_max`，再靠后端 pass 折叠为 `__bang_argmax`。
- **改造**：`tilelang/mlu/language/reduce_op.py` 支持 `dim=None`（直接下沉为 `__tl_mlu_reduce_all_max` / `__tl_mlu_reduce_{min,sum}[_bf16|_f16]`），支持 `clear=True/False` 跨半块合并。

```python
# Before (4 个临时 NRAM buffer + 10 行)
T.reduce_max(score1, cur_max1, dim=0, clear=True)
for j in T.Parallel(tile_q):
    col_max1[0, j] = cur_max1[j]
T.reduce_max(col_max1, blk_max, dim=1, clear=True)
T.reduce_max(score2, cur_max2, dim=0, clear=True)
for j in T.Parallel(tile_q):
    col_max2[0, j] = cur_max2[j]
T.reduce_max(col_max2, blk_max, dim=1, clear=False)

# After (0 临时 buffer + 2 行)
T.reduce_max(score1, blk_max, dim=None, clear=True)
T.reduce_max(score2, blk_max, dim=None, clear=False)
```

### 3.4 `LowerMLUElementwise` 混合行列广播 + 小向量超越函数 NFU 化

- **问题**：`example_rmsnorm.py` 过去为了避开标量单元税（标量 `sqrtf` ~200 µs/轮、行列双广播标量化 ~160 µs/轮），被迫手写 5 条 `T.bang.*`、额外 64 KiB 转置缓冲 `sq_t` 与中间缓冲 `t1`。
- **改造**（`tilelang/mlu/transform/__init__.py`）：
  1. **混合行+列广播**：在同一 `T.Parallel(ROWS, d)` 中同时识别 `rstd[i]`（`FloorDiv` / `stmt.loop_var`）与 `w[j]`/`beta[j]`（`FloorMod` / `inner.loop_var`），自动下沉为逐行向量链，并在 `call_depends_on_row` 中禁止把固定偏移的列广播指针 hoist 越界；同时覆盖 RMSNorm 与 LayerNorm。
  2. **小向量（`1 <= count < 64`）昂贵一元数学算子自动 64-lane NFU 化**：当 1D 循环包含 `rsqrt`/`sqrt`/`exp`/`exp2`/`log`/`tanh`/`sigmoid`/`erf`/`sin`/`cos` 时，自动在 64-element NRAM staging 上执行向量指令并 `__bang_move` 写回，消除标量单元税；普通小标量算术循环保持原样，且支持 `SeqStmt` 内部分语句向量化。

```python
# After (examples/mlu/example_rmsnorm.py: 0 条 T.bang.*, 较原手写 T.bang.* 版反快 1.81x~2.27x)
for i, j in T.Parallel(ROWS, d):
    sq[i, j] = x[i, j] * x[i, j]
T.reduce_sum(sq, rstd, dim=1, clear=True)
for i in T.Parallel(ROWS):
    rstd[i] = T.rsqrt(rstd[i] * (1.0 / d) + eps)
for i, j in T.Parallel(ROWS, d):
    y[i, j] = x[i, j] * w[j] * rstd[i]
```

### 3.5 MLU 原生 `T.print`、`T.device_assert` 与 `do_bench`

- **`T.print(obj=None, msg="", task_id=0, max_elems=16)`**：
  - 支持消息字符串、标量 `PrimExpr`/Python 数值、`float32`/`bfloat16`/`float16`/`int32` 的 NRAM/GDRAM `Buffer` 及 `BufferRegion` 切片。
  - 默认 `task_id=0` 防多核刷屏（传 `task_id=None` 打印全部 task）；拒绝不可标量直读的 SRAM/WRAM buffer 并给出明确报错提示。
- **`T.device_assert(condition, msg="")`**：
  - 通过 `tl.device_assert` / `tl.device_assert_with_msg` 发射 `#include <assert.h>` 与 `__tl_mlu_device_assert[_with_msg]`；未使用的 kernel 零 preamble 污染。
- **`tilelang.profiler.do_bench` & `Profiler`**：
  - `tilelang/profiler/__init__.py` 补齐 `mlu` 设备同步与上下文管理；全部 MLU 示例统一使用 `do_bench(..., return_mode="median")`（硬件 `torch.mlu.Event` 计时）。

### 3.6 `T.unroll`、`T.assume_no_conflict` 与 `TL_MLU_AUTO_SYNC` 默认开启

- **`T.unroll(..., unroll_factor=N)`**：在 `src/mlu/codegen/codegen_bang.cc` 中直接输出 `#pragma unroll N`（或全展开 `#pragma unroll`）。
- **`T.assume_no_conflict(*buffers)`**：在 `InsertMLUQueueSync` 中首先剥离标记（即使关闭 `TL_MLU_AUTO_SYNC` 也不会残留），在 `warn`/`insert` 模式下将豁免 buffer 从跨队列冲突追踪集合中剔除，适配手动分区复用的 WRAM/NRAM arena。
- **`TL_MLU_AUTO_SYNC` 默认开启（`"1"`）**：
  - 扫描全部主内核（`rmsnorm` / `fa_highlevel` / `fa_kq` / `fa_bwd`）**0 误报**，且实际定位并修复了 `flash_attention_bwd_dyn_kq.py:358` 一处隐藏的 `compute -> io` WAR 竞态（`conv_gen_sb` 读 `kv_nram` 后仅同步了 `compute->move` 即异步覆写 `kv_nram`，现已合并为单条 `compute -> {io, move}`）。

---

## 4. `examples/mlu/` 目录与示例状态

已清理 7 个历史过渡脚本（`vector_add.py`、`elementwise.py`、`flash_attention.py`、`flash_attention_gemm.py`、`flash_attention_conv.py`、`flash_attention_sram.py`、`flash_attention_sram_dyn.py`）及临时探针目录，核心跟踪示例精简为 6 个：

| 示例文件 | 层级 | 特点 |
| --- | --- | --- |
| `examples/mlu/example_vecadd.py` | L1 | 向量加 + `do_bench` |
| `examples/mlu/example_rmsnorm.py` | L1 | 纯高层 RMSNorm（**0 条 `T.bang.*`**）+ `do_bench` |
| `examples/mlu/example_gemm.py` | L1 | Per-IPU `T.gemm` 示例 |
| `examples/mlu/flash_attention_dyn_highlevel.py` | L1/L2 | 纯高层动态 FA 前向（0 `T.bang.*`/0 `T.conv.*`/0 手写 `T.sync*`）+ `MluClusterWaveScheduler` + `reduce_max(dim=None)` + `do_bench` |
| `examples/mlu/flash_attention_dyn_kq.py` | L0/L1 | 转置 KQ 动态 FA 前向 + `MluClusterWaveScheduler` + `reduce_max(dim=None)` + `do_bench` |
| `examples/mlu/flash_attention_bwd_dyn_kq.py` | L0/L1 | 5-GEMM H4 动态 FA 反向 + MPU `__sramset` + `MluClusterWaveScheduler` + `do_bench` |

---

## 5. MLU590 实机与单元测试验证结果

全部验证在 **默认零环境变量**（`TL_MLU_AUTO_SYNC=1` 默认开启）下完成：

- **单元测试**：`testing/python/mlu/test_mlu_codegen.py` **48/48 passed**（覆盖 P0/P1/P2 全部新特性与回退边界）。
- **基础示例**：
  - `example_gemm.py`：**PASS**（`M=256 N=128 K=128`）
  - `example_vecadd.py`：**PASS**（`970.71 us | 207.40 GB/s`）
  - `example_rmsnorm.py`：**PASS**（`32.84 us | 128.21 GB/s`，Event median；同口径 wall median `41.33 us | 101.9 GB/s` vs 改造前手写 `T.bang.*` 版 `74.82 us | 56.28 GB/s`，提速 **1.81×~2.27×**）
- **FlashAttention 全量实机回归（30/30 shapes PASS，`do_bench` 硬件 Event 计时）**：
  - `flash_attention_dyn_highlevel.py`：**13/13 PASS**，`8192 D=64` **53.3 TF**，`16384 D=64` **54.6 TF**，`H=56 7168 D=128` **79.7 TF**（CNNL SDPA `78.7 TF`）
  - `flash_attention_dyn_kq.py`：**9/9 PASS**（9/9 全部快于 Cambricon FA2，`ratio 0.775–0.994`），`H=32 4096 D=128` **96.4 TF**，`H=56 7168 D=128` **94.1 TF**
  - `flash_attention_bwd_dyn_kq.py`：**8/8 PASS**，`H=32 16384 D=128` **77.39 ms / 142.1 TF**（FA2 bwd `80.08 ms / 137.3 TF`，`ratio 0.966`）

---

## 6. 兼容性与环境变量速查

- 所有原有调用方式保持向后兼容：`T.alloc_shared(..., scope="shared")`、`T.reduce_max(..., dim=0/1)`、`T.cluster_id(4)` 等旧写法继续可用。
- 若需关闭默认自动队列同步或仅查看诊断：
  - `TL_MLU_AUTO_SYNC=0` / `off`：关闭自动插同步（仍自动清理 `T.assume_no_conflict` 标记）。
  - `TL_MLU_AUTO_SYNC=warn`：仅告警不插同步。
  - `TL_MLU_AUTO_SYNC=1`（默认）：自动插入最小跨队列同步。
