"""High-level (L1/L2) dynamic-shape Flash Attention forward on MLU590.

A pure high-level TileLang counterpart to ``flash_attention_sram_dyn.py``:
one compiled kernel per ``(dim, block_m, block_n)`` serves arbitrary runtime
``(batch, heads, seq_q, seq_kv)`` without host padding, written purely with
TileLang's portable L1/L2 tile primitives:

- ``T.dynamic`` + ``T.Kernel(32)`` persistent cluster-wave scheduling across all 32 IPUs
- ``T.Pipelined(..., num_stages=2)`` + ``T.alloc_shared(...)``
  lowered by ``LowerMLUPipelined`` + ``LowerClusterStaging`` to automatic
  2-hop double-buffered Cluster-SRAM (MPU) + NRAM (IPU) broadcast
- ``T.copy(..., check_bounds=False)`` for runtime-length unpadded slices
- ``T.gemm`` with automatic compiler WRAM coalescing, fused ``scale + bias``
  epilogue (``conv.nram .mul.scalar .add.scalar``), and mixed ``f32 x bf16`` or
  ``bf16 x bf16`` PV
- Augmented-V filter (``v_t[dim, :] = 1.0`` + sub-region ``T.transpose(v, v_t[0:dim, :])``)
  so PV ``T.gemm`` accumulates ``row_sum`` in ``output[:, dim]`` on TFU for free
  (zero ``T.reduce_sum`` and zero 32 KiB scratch NRAM)
- Adaptive block-shift online softmax using ``T.reduce_max(..., dim=None)``
  which lowers directly to one hardware ``__bang_argmax`` (``__tl_mlu_reduce_all_max``)

Zero ``T.bang.*``, zero ``T.conv.*``, zero ``T.alloc_wram``, zero explicit
``T.sync*``, zero ``tirx.call_extern``, and zero user cluster barriers.
"""

from __future__ import annotations

import math
import sys

import torch
import torch.nn.functional as F
import tilelang
import tilelang.mlu.language as T
from tilelang.profiler import do_bench

LOG2E = math.log2(math.e)
SOFTMAX_MAX_THRESHOLD = 4.0  # log2-domain rescale threshold (exp2(4) = 16)
NEG_INF_SENTINEL = -1e30


@T.macro
def _adaptive_softmax_pv(
    q,
    k_tile,
    v_tile,
    v_t,
    score,
    output,
    blk_max,
    tile_shift,
    rescale_buf,
    block_m: int,
    block_n: int,
    dim: int,
    pv_co: int,
    scale: float,
    s_v=None,
    rem_kv=None,
    tail_v_src=None,
):
    """Run one adaptive block-shift QK -> softmax -> Augmented-V PV step in pure L1 TileLang."""
    # Compiler automatically fuses `* scale - tile_shift[0]` into QK conv.nram.
    T.gemm(q, k_tile, score, transpose_B=True, clear_accum=True)
    for i, j in T.Parallel(block_m, block_n):
        score[i, j] = score[i, j] * scale
    for i, j in T.Parallel(block_m, block_n):
        score[i, j] = score[i, j] - tile_shift[0]
    if rem_kv is not None:
        T.fill(score[:, rem_kv:block_n], NEG_INF_SENTINEL)

    # Full-panel max in one hardware __bang_argmax call.
    T.reduce_max(score, blk_max, dim=None, clear=True)

    # Rare rescale path: rescales both O[:, :dim] and row_sum at O[:, dim] in one op.
    if blk_max[0] > SOFTMAX_MAX_THRESHOLD:
        rescale_buf[0] = T.exp2(-blk_max[0])
        for i, j in T.Parallel(block_m, block_n):
            score[i, j] = score[i, j] - blk_max[0]
        for i, j in T.Parallel(block_m, pv_co):
            output[i, j] = output[i, j] * rescale_buf[0]
        tile_shift[0] = tile_shift[0] + blk_max[0]

    for i, j in T.Parallel(block_m, block_n):
        score[i, j] = T.exp2(score[i, j])

    # Load V after QK finishes with K so `kv` staging NRAM is shared (saves 64 KiB on D=128).
    if s_v is not None:
        T.copy(s_v, v_tile, check_bounds=False)
    elif tail_v_src is not None:
        T.copy(tail_v_src, v_tile[0:rem_kv, :], pad_value=0.0, check_bounds=False)
    T.transpose(v_tile, v_t[0:dim, :])
    T.gemm(score, v_t, output, transpose_B=True, clear_accum=False)


@tilelang.jit(target="mlu")
def flash_attention_dyn_highlevel(
    Q,
    K,
    V,
    O,
    dim: int = 64,
    block_m: int = 256,
    block_n: int = 128,
    use_sram: bool = True,
):
    """Dynamic-shape high-level Flash Attention forward on MLU590.

    When ``use_sram=True`` (default), K/V panels are staged through cluster
    SRAM (``T.alloc_shared(...)``) inside ``T.Pipelined``:
    ``LowerMLUPipelined`` + ``LowerClusterStaging`` automatically project the
    ``GDRAM -> SRAM`` fill onto the cluster MPU and synthesize double-buffered
    cluster barriers so 4 IPUs share one GDRAM fetch with zero manual syncs.
    """
    assert dim % 64 == 0 and block_m % 64 == 0 and block_n % 64 == 0

    batch = T.dynamic("batch")
    heads = T.dynamic("heads")
    seq_q = T.dynamic("seq_q")
    seq_kv = T.dynamic("seq_kv")
    T.assume(seq_q > 0)
    T.assume(seq_kv > 0)

    Q: T.Tensor[[batch, heads, seq_q, dim], torch.bfloat16]
    K: T.Tensor[[batch, heads, seq_kv, dim], torch.bfloat16]
    V: T.Tensor[[batch, heads, seq_kv, dim], torch.bfloat16]
    O: T.Tensor[[batch, heads, seq_q, dim], torch.bfloat16]

    ipus_per_cluster = T.cores_per_cluster()
    num_q_clusters = T.ceildiv(seq_q, ipus_per_cluster * block_m)
    full_panels = seq_kv // block_n
    rem_kv = seq_kv - full_panels * block_n
    scale = (1.0 / dim) ** 0.5 * LOG2E
    pv_co = dim + 64

    with T.Kernel(T.num_ipus()) as bx:
        # `q` is also reused as `out_bf` in the epilogue to save NRAM.
        q = T.alloc_fragment((block_m, dim), torch.bfloat16)
        if use_sram:
            s_k = T.alloc_shared((block_n, dim), torch.bfloat16)
            s_v = T.alloc_shared((block_n, dim), torch.bfloat16)
            # Single shared NRAM staging buffer reused across K, V, and tail panels
            # (saves 64 KiB on dim=128 so bm=256 fits with Augmented V).
            kv = T.alloc_fragment((block_n, dim), torch.bfloat16)
            k = v = kv_tail = kv
        else:
            s_k = s_v = None
            k = T.alloc_fragment((block_n, dim), torch.bfloat16)
            v = T.alloc_fragment((block_n, dim), torch.bfloat16)
            kv_tail = T.alloc_fragment((block_n, dim), torch.bfloat16)
        # Augmented V^T filter: rows [0:dim] hold V^T, row [dim] holds 1.0.
        v_t = T.alloc_fragment((pv_co, block_n), torch.bfloat16)

        score = T.alloc_fragment((block_m, block_n), "float32")
        # Output [bm, pv_co]: cols [0:dim] accumulate O; augmented V adds
        # the denominator in column `dim`.
        output = T.alloc_fragment((block_m, pv_co), "float32")

        blk_max = T.alloc_fragment((1,), "float32")
        tile_shift = T.alloc_fragment((1,), "float32")
        rescale_buf = T.alloc_fragment((1,), "float32")
        row_inv = T.alloc_fragment((block_m,), "float32")

        # Initialize constant row `dim` of augmented V^T once per kernel.
        T.clear(v_t)
        T.fill(v_t[dim : dim + 1, :], 1.0)

        ipu_id = T.ipu_id()
        sched = T.MluClusterWaveScheduler(
            batch=batch, heads=heads, num_tiles=num_q_clusters
        )

        for wave_idx in T.serial(sched.num_waves):
            if sched.has_tile(wave_idx):
                b, h, q_cluster_idx = sched.decode(wave_idx)
                row0 = (q_cluster_idx * ipus_per_cluster + ipu_id) * block_m

                if row0 < seq_q:
                    valid_q_rows = T.min(block_m, seq_q - row0)
                    T.copy(
                        Q[b, h, row0 : row0 + valid_q_rows, :],
                        q[0:valid_q_rows, :],
                        pad_value=0.0,
                        check_bounds=False,
                    )
                else:
                    T.clear(q)
                T.clear(output)
                tile_shift[0] = 0.0

                # Full K/V panels: L2 T.Pipelined handles 2-stage SRAM (or NRAM)
                # double-buffering, MPU projection, and cluster/queue syncs automatically.
                for ko in T.Pipelined(full_panels, num_stages=2):
                    if use_sram:
                        T.copy(
                            K[b, h, ko * block_n : (ko + 1) * block_n, :],
                            s_k,
                            check_bounds=False,
                        )
                        T.copy(
                            V[b, h, ko * block_n : (ko + 1) * block_n, :],
                            s_v,
                            check_bounds=False,
                        )
                        T.copy(s_k, k, check_bounds=False)
                    else:
                        T.copy(
                            K[b, h, ko * block_n : (ko + 1) * block_n, :],
                            k,
                            check_bounds=False,
                        )
                        T.copy(
                            V[b, h, ko * block_n : (ko + 1) * block_n, :],
                            v,
                            check_bounds=False,
                        )
                    _adaptive_softmax_pv(
                        q, k, v, v_t, score, output,
                        blk_max, tile_shift, rescale_buf,
                        block_m, block_n, dim, pv_co, scale,
                        s_v=s_v if use_sram else None,
                    )

                # Unaligned tail K/V panel (if seq_kv % block_n != 0)
                if rem_kv > 0:
                    tail_start = full_panels * block_n
                    T.copy(
                        K[b, h, tail_start : tail_start + rem_kv, :],
                        kv_tail[0:rem_kv, :],
                        pad_value=0.0,
                        check_bounds=False,
                    )
                    _adaptive_softmax_pv(
                        q, kv_tail, kv_tail, v_t, score, output,
                        blk_max, tile_shift, rescale_buf,
                        block_m, block_n, dim, pv_co, scale,
                        rem_kv=rem_kv,
                        tail_v_src=V[b, h, tail_start : tail_start + rem_kv, :],
                    )

                # Normalize & store valid Q rows back to GDRAM (reusing `q` as bf16 out)
                if row0 < seq_q:
                    valid_q_rows = T.min(block_m, seq_q - row0)
                    for i in T.Parallel(block_m):
                        row_inv[i] = T.float32(1.0) / output[i, dim]
                    for i in T.serial(block_m):
                        for j in T.Parallel(dim):
                            output[i, j] = output[i, j] * row_inv[i]
                    for i in T.serial(block_m):
                        for j in T.Parallel(dim):
                            q[i, j] = T.cast(output[i, j], torch.bfloat16)
                    T.copy(
                        q[0:valid_q_rows, :],
                        O[b, h, row0 : row0 + valid_q_rows, :],
                        check_bounds=False,
                    )


def main() -> None:
    """Verify & benchmark high-level dynamic Flash Attention on MLU590."""
    warmup_iters = 2
    bench_iters = 10

    default_cases = (
        (1, 1, 17, 33, 64),
        (1, 1, 300, 200, 128),
        (1, 1, 4096, 4096, 64),
        (1, 1, 8192, 8192, 64),
        (1, 1, 12288, 12288, 64),
        (1, 1, 16384, 16384, 64),
        (1, 1, 3000, 5000, 64),
        (1, 1, 2048, 2048, 64),
        (1, 1, 5000, 3000, 64),
        (1, 1, 256, 256, 128),
        (1, 1, 3000, 5000, 128),
        (2, 3, 1500, 1500, 128),
        (1, 56, 7168, 7168, 128),
    )
    if len(sys.argv) > 2:
        sq = int(sys.argv[1])
        skv = int(sys.argv[2])
        heads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        dim = int(sys.argv[4]) if len(sys.argv) > 4 else 64
        batch = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        cases = ((batch, heads, sq, skv, dim),)
    else:
        cases = default_cases

    for batch, heads, seq_q, seq_kv, dim in cases:
        # Match L0 tile selection: pick bm in {256, 128} minimizing padded cluster
        # waves, tie-breaking toward 256 for higher compute density.
        ipus_per_cluster = T.cores_per_cluster()
        num_clusters = T.num_clusters()
        block_m = min(
            (256, 128),
            key=lambda bm: (
                ((batch * heads * -(-seq_q // (ipus_per_cluster * bm)) + num_clusters - 1)
                 // num_clusters) * bm,
                -bm,
            ),
        )
        block_n = 128

        q = torch.randn(batch, heads, seq_q, dim, device="mlu",
                        dtype=torch.float32).to(torch.bfloat16)
        k = torch.randn(batch, heads, seq_kv, dim, device="mlu",
                        dtype=torch.float32).to(torch.bfloat16)
        v = torch.randn(batch, heads, seq_kv, dim, device="mlu",
                        dtype=torch.float32).to(torch.bfloat16)
        o = torch.zeros_like(q)

        flash_attention_dyn_highlevel(q, k, v, o, dim=dim, block_m=block_m, block_n=block_n)
        torch.mlu.synchronize()
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        err = (o.float() - ref.float()).abs().max().item()

        ms = do_bench(
            lambda: flash_attention_dyn_highlevel(
                q, k, v, o, dim=dim, block_m=block_m, block_n=block_n
            ),
            _n_warmup=warmup_iters,
            _n_repeat=bench_iters,
            return_mode="median",
        )
        tf = 4 * batch * heads * seq_q * seq_kv * dim / (ms * 1e-3) / 1e12

        ms_ref = do_bench(
            lambda: F.scaled_dot_product_attention(q, k, v, is_causal=False),
            _n_warmup=warmup_iters,
            _n_repeat=bench_iters,
            return_mode="median",
        )
        tf_ref = 4 * batch * heads * seq_q * seq_kv * dim / (ms_ref * 1e-3) / 1e12

        status = "PASS" if err < 2e-2 else "FAIL"
        print(
            f"{status} B={batch} H={heads} D={dim} seq_q={seq_q} seq_kv={seq_kv} "
            f"(bm={block_m}, bn={block_n}) "
            f"{ms:.3f} ms {tf:.1f} TF (sdpa {ms_ref:.3f} ms {tf_ref:.1f} TF) "
            f"max_err={err:.4f}"
        )


if __name__ == "__main__":
    main()
