# TileLang MLU590 Backend

MLU590 is a TileLang target backend. BANG C and CNRT are the device language
and the launch API. [mlu-ops](https://github.com/Cambricon/mlu-ops) is the
reference for instructions, alignment, and launch classes. It is not linked
into the compiler.

The ownership model is
[`tilelang/backend/README.md`](../backend/README.md). New work follows
[`.agents/skills/tilelang-backend/SKILL.md`](../../.agents/skills/tilelang-backend/SKILL.md)
and its integration checklist. This page is the capability contract for that
checklist. The closest pipeline reference is CPU: the launch is a grid of
programs, and there is no `threadIdx`.

## Preflight

| Choice | Value |
| --- | --- |
| Package | `tilelang/mlu` |
| Native tree | `src/mlu` |
| Target kind | `mlu`, device type `kDLExtDev`. TileLang registers it. TVM does not. |
| Aliases | `mlu`, `mlu590`, `mtp_592`; also `mlu692`, `mtp_617` (attrs registered; many `#if __BANG_ARCH__ == 592` paths still need 617 HW soak) |
| Attributes | Per-arch via `_MLU_ARCH_SPECS`: `nram/wram/sram_bytes`, `compute_count_align` (592→64, 617→256), `core_dim`, `cluster_dim`, … |
| Flags | `supports_kernel_status_return=false`, `launch_grid_only=true` |
| Auto-detect | `torch.mlu.is_available()` only. A CNToolkit install does not claim the host. The package is imported before CUDA. |
| Variant predicate | none. One manifest owns `mlu`. |
| Dialect | `tilelang.mlu.language` (common TileLang + MLU `Kernel`/`cluster_copy`/`cluster_id`/`ipu_id`/`MluTileScheduler`/bang/conv/staging/sync). `threads` and `cluster_dims` are rejected at Python trace time. |
| Tile ops | Fragment `T.copy` (incl. `pad_value=`, `sync=`, `check_bounds=`), `T.cluster_copy` (4-IPU SRAM↔NRAM split), `T.fill`/`T.reduce_{max,min,sum}` (f32/bf16/f16 row vectorize + non-64 peel + opt-in 2D panel), `T.transpose` (sync + async b16 MOVE), `T.atomic_add` (sync + async f32 IO), `T.gemm` (fragment f32/bf16/f16 → f32 accum, lean/full, `transpose_A`/`transpose_B`), `T.bang.*`, `T.conv.*`, `T.alloc_shared` / `T.alloc_wram` |
| Launch | Scalar Block: `blockIdx.x` is `taskIdX`. Flat Union1 / cluster modes for SRAM+GEMM. `taskDim` is a BANG builtin (host-published geometry, not a `.so` symbol). |
| Device output | BANG C, then `cncc -c` object bytes via `tilelang_callback_mlu_compile` |
| Host | `STANDARD_HOST_CODEGENS` (`c` / `llvm`) |
| Execution | `tvm_ffi`, host codegen on, eager device compile on |
| Hardware-free checks | target normalization, pipeline IR, generated BANG C, `cncc -c` where `cncc` exists |
| Hardware checks | CNRT launch on MLU590-M9DG |

`max_cluster_dim=16` is the `cnrtFuncTypeUnion16` job class. MLU590-M9DG has 8
clusters and 4 IPUs per cluster. Usable NRAM is `nram_bytes - nram_stack_reserve`
(384KiB), matching mlu-ops `MAX_NRAM_SIZE`.

## Memory and launch

Measured on MLU590-M9DG with `cnDeviceGetAttribute`: isa 592, 8 clusters, 4
IPUs, NRAM 512KiB, WRAM 512KiB, SRAM 2MiB. mlu-ops reserves 128KiB of NRAM for
the cncc stack (`REM_FOR_STACK`). `__bang_*` counts are multiples of 64
elements. NFU chunks are 128 bytes. WRAM alignment is 64 bytes.

| TileLang | BANG | Owner | v1 |
| --- | --- | --- | --- |
| Global buffer | GDRAM pointer argument | device | direct indexing |
| `T.Kernel` program index | `blockIdx.x` | one logical cluster, or one Block task | yes |
| `threads=` | none. `coreId` is not a host-chosen thread id | — | reject |
| Fragment / vector tile | NRAM, `__nram__` | one IPU | 64-aligned vector loop |
| `alloc_shared` / `shared.dyn` | SRAM, `__mlu_shared__` | one cluster | cluster GEMM helper |
| GEMM weight tile | WRAM, `__wram__` | one IPU | inside the cluster tile helper |

## Cluster program

One `T.Kernel` iteration is one logical cluster: 4 IPUs and 1 MPU. The
argument is the grid of those programs, the same role as a CUDA grid. It is
not the physical cluster count (8 on MLU590-M9DG) and not a task count.

```python
with T.Kernel(T.ceildiv(M, TILE_M)) as bx:
    m0 = bx * TILE_M
    T.gemm(A[m0 : m0 + TILE_M, :], B, C[m0 : m0 + TILE_M, :], clear_accum=True)
```

`bx` is the only index the kernel sees. `examples/mlu/example_gemm.py` is
this launch. `TILE_M` is a multiple of 16 and at most 256. N and K must be
multiples of `compute_count_align` from the target (64 on `mtp_592`).
Both manual ring (`alloc_shared`/`alloc_fragment` + `T.sync("io")`) and native
`T.Pipelined(..., num_stages>=2)` (`LowerMLUPipelined`, on by default; disable
via `TL_MLU_PIPELINED=0`) are supported. CUDA-style `InjectSoftwarePipeline`
stays **opt-in only** (`TL_MLU_SOFTWARE_PIPELINE=1`).

CNRT assigns the physical cluster. The host passes `dim` and
`cnrtFuncTypeUnion1`, not a cluster id. The device builtin `clusterId` is
the slot inside the union. Under Union1 that slot is 0 on every running
cluster, so it is not `bx`.

The launch expands one logical cluster into four IPU tasks:

```text
dim.x  = grid.x * 4
bx     = taskIdX / 4
core   = taskIdX % 4
```

`taskId` stays in the runtime and in those two expressions. Codegen prints
`blockIdx.x` as `(taskIdX / 4)`. `blockIdx.y` and `blockIdx.z` print as
`taskIdY` and `taskIdZ`. The tile helper splits the tile's rows with
`row_begin = (taskIdX % 4) * (M / 4)`. The MPU takes the `__is_mpu()` branch
and copies the shared B panel GDRAM to SRAM. The four IPUs compute.

Union1 is the job class for this grouping: `dim.x` is a multiple of 4, and
`__sync_cluster` covers one cluster. Union2/4/8 need `dim.x` to be a multiple
of 8/16/32 when a later kernel must sync across clusters. This card's full
co-scheduled launch is Union8. Union16 stays unused.

Scalar v1 stays `cnrtFuncTypeBlock`. There `dim` equals the TileLang grid and
`blockIdx.x` is `taskIdX`. Block does not share SRAM, so that grid need not
be a multiple of 4. `examples/mlu/example_vecadd.py` is this launch.

## What already runs

- `src/mlu/target.cc` registers the kind. `src/mlu/CMakeLists.txt` compiles it
  in every build. The top-level `CMakeLists.txt` includes that file.
- `tilelang/mlu/__init__.py` normalizes the three aliases.
- `tilelang/mlu/backend.py` registers the manifest. The compile callback runs
  `cncc -c -fPIC -O3 -std=c++11 --bang-mlu-arch=<mtp_N>`. The pipeline and
  device codegen are wired. Cluster GEMM lowers one row tile per logical
  cluster.
- `examples/mlu/vector_add.mlu` copies GDRAM to NRAM, adds one with
  `__bang_add_scalar`, and copies back. On MLU590-M9DG it printed
  `PASS mismatches=0`.
- A pod build at `/tmp/tilelang-build` produced `libtilelang.so`.
  `determine_target("mlu")` returns the attributes above, and the callback
  emitted a 5664-byte object. The checkout's `build` entry is a symlink to
  that directory.

The lsyncd mirror does not delete files. A removed source that is still
present on the pod will be compiled again. `src/target_mlu.cc` did this once
and registered `mlu` twice (`Duplicate config option key: 'kind'`). Delete the
remote copy by hand.

## Env knobs

| Variable | Default | Effect |
| --- | --- | --- |
| `TL_MLU_SCALAR_WARN` | off | Warn when `LowerMLUElementwise` falls back to scalar loops |
| `TL_MLU_REDUCE2D` | auto (`f32` `max`/`sum` on 64×64..128 panels default ON) | Fast 2D pool-based reduce helpers (`__tl_mlu_reduce2d_*` / `__tl_mlu_pool_*`, zero scalar NRAM reads); `0`/`false`/`off` disables; `1` opts in all dtypes/ops |
| `TL_MLU_ROWBCAST` | on (`1`) | Fold 1-op `f32` `T.Parallel` row-broadcast loops (`x[i,j] op v[i]`) into transposed vector `__tl_mlu_ew_f32_rowbcast_{sub,add,mul}` (zero scalar NRAM reads); `0` disables |
| `TL_MLU_GEMM_OPT` | on (`1`) | Coalesce sequential `T.gemm` WRAM scratches into one base-0 `__wram__` buffer (keeps all `T.gemm` calls on `conv.nram` `<32 KiB`), fuse BF16 `T.gemm` + scalar `mul`/`add`/`sub` into `__tl_mlu_conv_gen_b`, and fold 2-stage full-panel `T.reduce_max` into `__tl_mlu_reduce_all_max` (`__bang_argmax`); `0` disables |
| `TL_MLU_AUTO_SYNC` | on (`1`) | Queue-aware sync pass (`InsertMLUQueueSync`): `1`/`auto`/`insert` (default) inserts minimal `__sync_io_move_compute` pairs or queue drains (honoring `T.assume_no_conflict`); `warn` reports missing cross-queue syncs; `0`/`false`/`off` disables |
| `TL_MLU_PIPELINED` | on (`1`) | Native MLU double-buffering pass (`LowerMLUPipelined`) for `T.Pipelined(..., num_stages>=2)`: 1-hop 2× NRAM + `__memcpy_async` + `__sync_io_move_compute`, and 2-hop `GDRAM→SRAM→NRAM` cluster-SRAM broadcast (`__mlu_shared__` 2× + MPU/IPU projection + `__sync_cluster_cmv0/1`) |
| `TL_MLU_SOFTWARE_PIPELINE` | off | Run CUDA-style `PipelinePlanning` / `InjectSoftwarePipeline` (legacy opt-in, not the MLU async path) |
| `TL_MLU_MEM_REPORT` | off | Print per-pool (`NRAM`/`WRAM`/`SRAM`) peak usage and per-buffer breakdown in `VerifyMLUMemoryCapacity` (usable SRAM on MLU590 is `1984 KiB` after the 64 KiB CNCC reserve) |
| `TL_MLU_ARCH` | from target | Override BANG arch string for `cncc --bang-mlu-arch=` |

## API layers (L0 / L1 / L2)

MLU has no warp/SIMT execution model; scheduling targets the IPU's three
asynchronous queues (`io`, `move`, `compute`) plus the in-order scalar unit
(hardware-verified on MLU590 under `__sync_io_move_compute`: `io` =
`__memcpy_async` DMA, `move` = `__bang_reshape_filter(..., NRAM2WRAM)` /
`__tl_mlu_move*`, `compute` = `__bang_*` vector/transpose/pool/reduce/matmul
and `T.conv.*`).

| Layer | User writes | Compiler does |
| --- | --- | --- |
| L0 expert | `T.bang.*`, `T.conv.*`, explicit `T.sync` / `T.sync_queue_pair`, `T.assume_no_conflict(*bufs)` | Thin BANG C emission; `assume_no_conflict` hints stripped by `InsertMLUQueueSync` and exempt buffers from cross-queue sync insertion |
| L1 tile | `T.alloc_shared(shape, dtype)` (SRAM default), `T.num_clusters()` / `T.cores_per_cluster()` / `T.num_ipus()`, `T.MluClusterWaveScheduler`, `T.unroll(..., unroll_factor=N)` (`#pragma unroll [N]`), `T.print` / `T.device_assert`, `tilelang.profiler.do_bench`, `T.copy` (incl. SRAM `pad_value` via MPU `__sramset`), `T.gemm` (`f32`/`bf16`/`f16`/`f32×bf16`, `transpose_A`/`B`), `T.transpose` (whole + leading row-slice), `T.reduce_*` (2D pool + direct `dim=None` full-tensor reduction + `__bang_argmax` block-max fusion + peel + lowp), `T.Parallel` (vector + row-broadcast + mixed row+col broadcast + small-vector NFU `rsqrt`/transcendentals + strided row-slice) | Auto `conv.nram` 1×1 TFU fast path (incl. mixed `f32×bf16` `.cvt.src.rn.f32()` and fused `scale`/`bias` `.mul.scalar`/`.add.scalar`), shared base-0 WRAM coalescing, shared 32 KiB NRAM helper scratch, fast 2D pool `reduce2d` & `rowbcast`, NRAM `transpose_A` rewrite, `#pragma unroll [N]` emission, on-demand `__bang_printf`/`assert` helpers |
| L2 auto | `T.Pipelined(..., num_stages>=2)` (`TL_MLU_PIPELINED=1`), `T.alloc_shared(...)` + `T.copy`, default-on `TL_MLU_AUTO_SYNC=1` (`warn`\|`0` configurable) | 1-hop NRAM double-buffering (3.25× on 32-IPU BF16 GEMM) and Cluster-SRAM MPU/IPU double-buffered broadcast (`pipelined.py` + `cluster_staging.py`, single-slot shared NRAM staging + alternating `cmv` barriers, zero user barriers; e.g., `examples/mlu/flash_attention_dyn_highlevel.py` hits **79.9 TF** on `H=56 7168`, `flash_attention_dyn_kq.py` hits **94.1 TF**, `flash_attention_bwd_dyn_kq.py` hits **139.7 TF** on `H=32 16384`), cross-queue sync inference (`queue_sync.py`) |

## Compiler flow

`BackendModule` already requires one pipeline per kind, one device codegen,
one execution backend, and host codegen because `tvm_ffi` enables it. The
manifest has that shape. The function bodies are the remaining work.

```text
common frontend IR
        |
        v
PassPipeline("mlu")          tilelang/mlu/pipeline.py
        |
        v
host / device split
        |
        +--> STANDARD_HOST_CODEGENS
        |
        +--> DeviceCodegen               tilelang/mlu/codegen.py
                 |
                 v
             BANG C                       src/mlu/codegen/codegen_bang.cc
                 |
                 v
             tilelang_callback_mlu_compile    cncc -c -> .o
                 |
                 v
             MLU runtime module           src/mlu/runtime/mlu_module.cc
                 |
                 v
             tvm_ffi PackedFunc
```

The `.o` from `cncc -c` is not a CNRT-loadable module. The runtime slice reads
`cnrt.h` on the pod first, then picks one loader: link the object with a small
host stub into a `.so` and `dlopen` it, or call a CNRT API that accepts a BANG
object. Launch dimensions stay in that runtime module. Host C only packs
arguments and calls the device function.

`TVM_FFI_BUILD_PYTHON_MODULE` returns early when tvm-ffi is a subdirectory, so
the Python package is `apache-tvm-ffi>=0.1.11,<0.1.13`, not a CMake option.

## Pipeline

`tilelang/mlu/pipeline.py` follows the CPU pass order and omits
`LowerCPUKernelLaunch`, `MarkCPUAtomics`, `LowerCPUAtomics`, and
`MaterializeCPUParallelGrid`.

The MLU-specific launch step is:

```text
MaterializeKernelLaunch(lower_grid_binding=True, lower_thread_binding=False)
```

`threads` and `cluster_dims` fail there with an actionable error. The rest of
the order is the shared legalization: let-inline, negative indices, assumes,
Simplify, reducers, `VerifyBufferInit`, `LayoutInference`, `LowerTileOp`,
pointer and dtype legalization, allocation and `StorageRewrite`,
`SplitHostDevice`, `MakePackedAPI`. If the codegen has no BF16 type, keep
`BF16ComputeLegalize` after `FlattenBuffer`, as the CPU pipeline does.

`LowerTileOp` lowers `T.gemm` to `tl.mlu_bang_gemm` on the cluster tile.
A specialized reduce does not become a silent scalar loop.

## Pipelining & Cluster patterns (measured)

Two complementary patterns are supported on MLU590:

1. **Declarative `T.Pipelined(..., num_stages=2)` (default ON via `LowerMLUPipelined`)**:
   - **1-hop GDRAM→NRAM**: auto-allocates 2× NRAM ring slots + `__memcpy_async` + pairwise `__sync_io_move_compute`.
   - **2-hop GDRAM→SRAM→NRAM Cluster broadcast**: auto-allocates 2× `__mlu_shared__` SRAM slots, projects GDRAM→SRAM onto the cluster MPU (`__is_mpu()`), and synchronizes with alternating `__sync_cluster_cmv0/1` barriers.
   - Used by both the forward (`examples/mlu/flash_attention_dyn_kq.py`, `99.2 TF` @ 32k, beating official FA2) and 4-IPU shared-KV backward (`examples/mlu/flash_attention_bwd_dyn_kq.py`, `146.1 TF` main kernel / `139.8 TF` end-to-end @ 16k).
2. **High-level MLU dialect ergonomics (aligned with Ascend 950)**:
   - `T.Kernel(*blocks)`: rejects `threads=` / `cluster_dims=` immediately at Python trace time.
   - `T.cluster_id()` / `T.ipu_id()`: cluster/IPU indices preserving TVM range bounds for symbolic proving.
   - `T.cluster_copy(src, dst, sync=...)`: 4:1 SRAM↔NRAM partitioned copy across the 4 IPUs in a cluster (MLU counterpart to Ascend's `T.dual_copy`).
   - `T.copy(src, dst, pad_value=...)` & SRAM `T.fill`/`T.clear`: automatic guarded NRAM (`__bang_write_value`) or MPU-native Cluster SRAM (`__sramset` / `memset.sram.*`) zero/value fill before partial-tile loads (zero overhead on full tiles).
   - `T.MluTileScheduler(...)`: `@meta_class` persistent 2D tile scheduler with L2 swizzle and automatic `T.assume` bounds.
   - `T.atomic_add(..., sync=False)` / `T.transpose(..., sync=False)`: non-blocking IO/MOVE queue primitives for compute overlap.

The lowering handles common patterns automatically:

| Form | Lowering |
| --- | --- |
| `T.Pipelined(..., num_stages=2)` + `T.alloc_shared(..., scope="shared")` | 2× SRAM double-buffering + MPU/IPU projection + `cmv0/1` |
| `T.copy(..., sync=False)` / ring slot load | `__memcpy_async` on IO/MOVE queue |
| `T.copy(..., pad_value=v)` on partial leading-row NRAM / SRAM region | Guarded `__bang_write_value` + `__sync_compute` (NRAM) or MPU-only tail `__sramset` (SRAM) + DMA |
| `T.gemm` (bf16/f16/f32×bf16) | Base-0 coalesced WRAM + `conv.nram` 1×1 TFU fast path + scalar scale/bias fusion |
| `T.reduce_{max,sum}` on 2D panels (`TL_MLU_REDUCE2D`) | Hardware pool reduction (`__tl_mlu_reduce2d_*`) & `__bang_argmax` block-max fusion |
| Whole-panel `mul_scalar` / `exp2` / row-broadcast (`TL_MLU_ROWBCAST`) | Vectorized NFU helpers (zero scalar NRAM loops) |

Hardware notes on `mtp_592`:
`__bang_expand_*` requires BANG arch >= 613 (unavailable on `mtp_592`);
`__bang_cycle_*` cycles along the contiguous inner axis (matches transposed
panels); CNCC reserves ~64 KiB of Cluster SRAM (`1984 KiB` usable out of
`2048 KiB`, enforced at compile time by `VerifyMLUMemoryCapacity`).

## Codegen

`CodeGenBANG` subclasses `CodeGenTileLangCBase`
(`src/backend/common/codegen/codegen_c_base.h`). It emits
`__mlu_global__ void` kernels. v1 accepts loops, branches, scalar arithmetic,
and global `BufferLoad` / `BufferStore`. A vector loop whose trip count is a
multiple of 64 becomes an `__nram__` buffer, `GDRAM2NRAM`, `__bang_add` or
`__bang_add_scalar`, and `NRAM2GDRAM`.

User-level `alloc_shared` (SRAM) is projected onto the cluster MPU/IPU split by
`LowerClusterStaging`, and `T.atomic_{add,max,min}` lower to BANG atomic
intrinsics. CUDA or Ascend intrinsics and `threadIdx` remain rejected.
Register both
`target.build.tilelang_mlu` and `target.build.tilelang_mlu_without_compile`.
The source-only entry skips `cncc`.

## Work slices

One file per slice, at most three functions.

| Step | File | Done when |
| --- | --- | --- |
| 1 | `tilelang/mlu/pipeline.py` | A scalar primfunc lowers. The IR has a launch index and no `threadIdx`. |
| 2 | `tilelang/mlu/backend.py` | The manifest pipeline is step 1. Device codegen still refuses. |
| 3 | `src/mlu/codegen/codegen_bang.cc` | Scalar GDRAM source passes through the existing `cncc` callback and yields a non-empty object. Also add the source to `src/mlu/CMakeLists.txt` in that same native slice. |
| 4 | `tilelang/mlu/codegen.py` | `DeviceCodegen` calls `target.build.tilelang_mlu`. Point `backend.py` at it on the next edit if this slice is already one file. |
| 5 | `src/mlu/runtime/mlu_module.cc` | After reading `cnrt.h`, a Block launch of scalar "add one" matches the host. |
| 6 | one function in `codegen_bang.cc` | The 64-aligned NRAM loop matches `examples/mlu/vector_add.mlu` (`mismatches=0`). |
| 7 | SRAM lowering | `alloc_shared` uses SRAM and a Union1 or Union8 launch. Two IPUs exchange one tile. |

Dialect file `tilelang/mlu/language/__init__.py` is the common re-export from
the checklist. Add it when the first example imports `tilelang.mlu.language`.
Until then, examples use `tilelang.language` and the pipeline rejects CUDA-only
launch annotations.

## Build and check

On the MLU pod, build out of tree so objects stay off the sync mirror:

```bash
cmake -S <tilelang> -B /tmp/tilelang-build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DUSE_CUDA=OFF -DUSE_ROCM=OFF -DUSE_ASCEND=OFF
ninja -C /tmp/tilelang-build
```

The pod's system CMake is 3.24. TileLang requires 3.26 or newer (`pip install
'cmake>=3.26'`). Cython is required for the wrapper targets. Z3 comes from
`z3-solver`. There is no `nvcc` and no `llvm-config`.

```bash
cd <tilelang>
export NEUWARE_HOME=/usr/local/neuware
export LD_LIBRARY_PATH=/tmp/tilelang-build/lib:$NEUWARE_HOME/lib64:$LD_LIBRARY_PATH
export PYTHONPATH=$PWD
python -c "import tilelang; from tilelang.backend.target import determine_target; print(determine_target('mlu', return_object=True))"
```

After step 5, `tilelang.compile(..., target="mlu")` on a one-axis `T.Kernel`
that adds one to a global buffer matches the host. After step 6, the same
shape matches `examples/mlu/vector_add.mlu`.

## v1 boundary

v1 scalar kernels are `mtp_592`, Block launch, scalar GDRAM, and one NRAM
vector loop. Cluster GEMM is a Union1 launch of logical clusters; the helper
uses SRAM, WRAM, and `__bang_matmul` on one row tile. CUDA `threadIdx`
lowering and the Ascend UB pipeline are not used.
