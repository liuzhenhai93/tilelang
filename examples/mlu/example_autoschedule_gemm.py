"""MLU L2 AutoSchedule Demo: 3 scheduling levels on the same BF16 GEMM.

Computes ``C[M, N] = A[M, K] @ B[N, K].T`` (BF16 inputs, FP32 output) using
pure high-level TileLang primitives — **zero** ``T.bang.*``, **zero**
``T.conv.*``, **zero** ``T.alloc_wram``, **zero** manual ``T.sync*``,
**zero** manual ring buffers, and **zero** manual MPU/IPU branching.

Compare the 3 modes to see what the MLU compiler auto-schedules for you:

1. ``serial`` (L1 baseline):
   Plain single-buffer ``for ko in T.serial(K // TILE_K):`` loop.
   Compiler auto-selects BF16 ``conv.nram`` TFU path, WRAM hoisting, and
   minimal hardware queue syncs (``InsertMLUQueueSync``).

2. ``nram_pipe`` (L2 1-hop NRAM Auto-Double-Buffering):
   Only changes ``T.serial`` -> ``T.Pipelined(..., num_stages=2)``.
   ``LowerMLUPipelined`` automatically doubles ``a``/``b`` into 2-slot NRAM
   ring buffers, emits prologue + steady-state ``__memcpy_async`` prefetch,
   splits ``T.gemm`` into async ``reshape_filter + conv.nram``, and wires
   pairwise ``__sync_io_move_compute`` edges.

3. ``sram_pipe`` (L2 2-hop 2x2 Cluster-SRAM Broadcast + 3-Queue Auto-Overlap):
   Stages both ``A`` and ``B`` through Cluster SRAM (``s_a``, ``s_b`` via
   ``T.alloc_shared``) inside ``T.Pipelined(..., num_stages=2)`` across a 2x2
   IPU tile grid per cluster (512x512 output per cluster, 2x broadcast on both
   A and B). ``LowerMLUPipelined`` + ``LowerClusterStaging`` automatically:
   - double-buffer ``s_a`` and ``s_b`` in Cluster SRAM (``__mlu_shared__``)
   - project ``GDRAM -> SRAM`` fills onto the cluster **MPU** (``__is_mpu()``)
   - synthesize alternating ``__sync_cluster_cmv0/1/2`` barriers
   - reorder independent ``SRAM2NRAM(b)`` ahead of ``SRAM2NRAM(a)`` so ``B``
     overlaps the previous iteration's TFU ``conv.nram``
   - overlap ``SRAM2NRAM(a)`` (IO queue) with ``reshape_filter(b)`` (MOVE queue)
     and cluster barriers with TFU ``conv.nram`` (COMPUTE queue).

Usage:
    # Inspect AutoSchedule-generated BANG C locally (no MLU device needed):
    python examples/mlu/example_autoschedule_gemm.py --inspect-only --dump-bang

    # Verify accuracy & benchmark all 3 modes on MLU590:
    python examples/mlu/example_autoschedule_gemm.py
"""

import argparse

import torch

import tilelang
import tilelang.mlu.language as T
from tilelang.profiler import do_bench


def make_autoschedule_gemm(
    m: int = 4096,
    n: int = 4096,
    k: int = 4096,
    tile_m: int | None = None,
    tile_n: int | None = None,
    tile_k: int = 128,
    mode: str = "sram_pipe",
    out_dtype: str = "bfloat16",
):
    """Build one of 3 GEMM schedules: ``serial`` | ``nram_pipe`` | ``sram_pipe``."""
    if mode not in ("serial", "nram_pipe", "sram_pipe"):
        raise ValueError(f"Unsupported mode {mode!r}; expected serial/nram_pipe/sram_pipe")
    if out_dtype not in ("bfloat16", "float32"):
        raise ValueError(f"Unsupported out_dtype {out_dtype!r}; expected bfloat16/float32")

    cores_per_cluster = T.cores_per_cluster()
    num_ipus = T.num_ipus()
    num_k_tiles = k // tile_k

    if mode == "sram_pipe":
        tm = 256 if tile_m is None else tile_m
        tn = 256 if tile_n is None else tile_n
        cluster_m, cluster_n = tm * 2, tn * 2
        if m % cluster_m != 0 or n % cluster_n != 0 or k % tile_k != 0:
            raise ValueError(
                f"(M={m}, N={n}, K={k}) must be divisible by "
                f"(cluster_m={cluster_m}, cluster_n={cluster_n}, tile_k={tile_k})"
            )
        num_m_clusters = m // cluster_m
        num_n_clusters = n // cluster_n

        @T.prim_func
        def kernel_sram(
            A_packed: T.Tensor((num_k_tiles, m, tile_k), "bfloat16"),
            B_packed: T.Tensor((num_k_tiles, n, tile_k), "bfloat16"),
            C: T.Tensor((m, n), out_dtype),
        ):
            with T.Kernel(num_ipus) as bx:
                ipu_id = T.ipu_id()
                im = ipu_id // 2
                in_ = ipu_id % 2
                # Persistent cluster-wave scheduler: 2x2 IPUs per cluster share s_a & s_b.
                sched = T.MluClusterWaveScheduler(
                    batch=1, heads=num_m_clusters, num_tiles=num_n_clusters
                )
                s_a = T.alloc_shared((cluster_m, tile_k), "bfloat16")
                s_b = T.alloc_shared((cluster_n, tile_k), "bfloat16")
                a = T.alloc_fragment((tm, tile_k), "bfloat16")
                b = T.alloc_fragment((tn, tile_k), "bfloat16")
                c = T.alloc_fragment((tm, tn), "float32")

                for wave_idx in T.serial(sched.num_waves):
                    if sched.has_tile(wave_idx):
                        _, mc, nc = sched.decode(wave_idx)
                        m_base = mc * cluster_m
                        n_base = nc * cluster_n
                        T.clear(c)
                        for ko in T.Pipelined(num_k_tiles, num_stages=2):
                            T.copy(A_packed[ko, m_base : m_base + cluster_m, :], s_a)
                            T.copy(B_packed[ko, n_base : n_base + cluster_n, :], s_b)
                            T.copy(s_a[im * tm : (im + 1) * tm, :], a)
                            T.copy(s_b[in_ * tn : (in_ + 1) * tn, :], b)
                            T.gemm(a, b, c, transpose_B=True, clear_accum=False)
                        T.copy(
                            c,
                            C[
                                m_base + im * tm : m_base + (im + 1) * tm,
                                n_base + in_ * tn : n_base + (in_ + 1) * tn,
                            ],
                        )

        return kernel_sram

    tm = 256 if tile_m is None else tile_m
    tn = 128 if tile_n is None else tile_n
    cluster_m = tm * cores_per_cluster
    if m % cluster_m != 0 or n % tn != 0 or k % tile_k != 0:
        raise ValueError(
            f"(M={m}, N={n}, K={k}) must be divisible by "
            f"(cluster_m={cluster_m}, tile_n={tn}, tile_k={tile_k})"
        )
    num_m_clusters = m // cluster_m
    num_n_tiles = n // tn

    @T.prim_func
    def kernel(
        A: T.Tensor((m, k), "bfloat16"),
        B: T.Tensor((n, k), "bfloat16"),
        C: T.Tensor((m, n), out_dtype),
    ):
        with T.Kernel(num_ipus) as bx:
            ipu_id = T.ipu_id()
            sched = T.MluClusterWaveScheduler(
                batch=1, heads=num_m_clusters, num_tiles=num_n_tiles
            )
            a = T.alloc_fragment((tm, tile_k), "bfloat16")
            b = T.alloc_fragment((tn, tile_k), "bfloat16")
            c = T.alloc_fragment((tm, tn), "float32")

            for wave_idx in T.serial(sched.num_waves):
                if sched.has_tile(wave_idx):
                    _, m_cluster, n_tile = sched.decode(wave_idx)
                    m0 = (m_cluster * cores_per_cluster + ipu_id) * tm
                    n0 = n_tile * tn
                    T.clear(c)
                    if mode == "serial":
                        for ko in T.serial(num_k_tiles):
                            k0 = ko * tile_k
                            T.copy(A[m0 : m0 + tm, k0 : k0 + tile_k], a)
                            T.copy(B[n0 : n0 + tn, k0 : k0 + tile_k], b)
                            T.gemm(a, b, c, transpose_B=True, clear_accum=False)
                    else:
                        for ko in T.Pipelined(num_k_tiles, num_stages=2):
                            k0 = ko * tile_k
                            T.copy(A[m0 : m0 + tm, k0 : k0 + tile_k], a)
                            T.copy(B[n0 : n0 + tn, k0 : k0 + tile_k], b)
                            T.gemm(a, b, c, transpose_B=True, clear_accum=False)
                    T.copy(c, C[m0 : m0 + tm, n0 : n0 + tn])

    return kernel


def _extract_kernel_body(kernel_source: str) -> str:
    marker = "__mlu_global__ void "
    idx = kernel_source.find(marker)
    return kernel_source[idx:] if idx >= 0 else kernel_source


def inspect_modes(m: int, n: int, k: int, dump_bang: bool = False) -> None:
    """Lower all 3 modes (hardware-free) and summarize AutoSchedule artifacts."""
    print(f"=== MLU AutoSchedule Inspection (M={m}, N={n}, K={k}) ===")
    for mode in ("serial", "nram_pipe", "sram_pipe"):
        func = make_autoschedule_gemm(m=m, n=n, k=k, mode=mode)
        artifact = tilelang.lower(func, target="mlu590", enable_device_compile=False)
        body = _extract_kernel_body(artifact.kernel_source)
        features = {
            "__memcpy_async": body.count("__memcpy_async("),
            "__is_mpu": body.count("__is_mpu()"),
            "__sync_cluster_cmv": body.count("__sync_cluster_cmv"),
            "__sync_io_move_compute": body.count("__sync_io_move_compute("),
            "__tl_mlu_conv_gen": body.count("__tl_mlu_conv_gen("),
            "__bang_reshape_filter": body.count("__bang_reshape_filter("),
            "__mlu_shared__": body.count("__mlu_shared__"),
        }
        summary = ", ".join(f"{name}={cnt}" for name, cnt in features.items() if cnt > 0)
        print(f"  [{mode:9s}] {summary}")
        if dump_bang:
            print(f"\n--- Generated BANG C ({mode}) ---")
            print(body.strip())
            print()


def run_benchmark(m: int, n: int, k: int, tile_k: int = 128, out_dtype: str = "bfloat16") -> None:
    """Compile, verify correctness, and benchmark all 3 modes on MLU590."""
    a = torch.randn(m, k, device="mlu", dtype=torch.bfloat16)
    b = torch.randn(n, k, device="mlu", dtype=torch.bfloat16)
    a_packed = a.view(m, k // tile_k, tile_k).permute(1, 0, 2).contiguous()
    b_packed = b.view(n, k // tile_k, tile_k).permute(1, 0, 2).contiguous()
    torch_out_dtype = torch.bfloat16 if out_dtype == "bfloat16" else torch.float32
    ref = (a.float() @ b.float().T).to(torch_out_dtype)
    flops = 2.0 * m * n * k

    print(f"\n=== MLU590 Benchmark (M={m}, N={n}, K={k}, BF16 -> {out_dtype.upper()}) ===")
    torch_ms = do_bench(lambda: torch.nn.functional.linear(a, b), warmup=20, rep=100, return_mode="median")
    print(f"  {'torch.linear':12s}: {torch_ms:7.3f} ms | {flops / (torch_ms * 1e9):6.1f} TFLOPS")

    for mode in ("serial", "nram_pipe", "sram_pipe"):
        func = make_autoschedule_gemm(m=m, n=n, k=k, tile_k=tile_k, mode=mode, out_dtype=out_dtype)
        kernel = tilelang.compile(func, target="mlu")
        out = torch.empty(m, n, device="mlu", dtype=torch_out_dtype)
        args_in = (a_packed, b_packed, out) if mode == "sram_pipe" else (a, b, out)
        kernel(*args_in)
        rtol, atol = (2e-2, 2e-1) if out_dtype == "bfloat16" else (1e-2, 1e-1)
        torch.testing.assert_close(out.float(), ref.float(), rtol=rtol, atol=atol)
        ms = do_bench(lambda: kernel(*args_in), warmup=20, rep=100, return_mode="median")
        tflops = flops / (ms * 1e9)
        print(f"  {mode:12s}: {ms:7.3f} ms | {tflops:6.1f} TFLOPS  ({torch_ms / ms * 100:5.1f}% of torch.linear, PASS)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--m", type=int, default=4096)
    parser.add_argument("--n", type=int, default=4096)
    parser.add_argument("--k", type=int, default=4096)
    parser.add_argument("--out-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--inspect-only", action="store_true", help="Only lower and inspect BANG C (no MLU required)")
    parser.add_argument("--dump-bang", action="store_true", help="Print generated BANG C bodies")
    args = parser.parse_args()

    inspect_modes(args.m, args.n, args.k, dump_bang=args.dump_bang)
    if not args.inspect_only:
        if hasattr(torch, "mlu") and torch.mlu.is_available():
            run_benchmark(args.m, args.n, args.k, out_dtype=args.out_dtype)
        else:
            print("\nNo MLU device detected locally; pass --dump-bang to inspect generated BANG C.")


if __name__ == "__main__":
    main()
