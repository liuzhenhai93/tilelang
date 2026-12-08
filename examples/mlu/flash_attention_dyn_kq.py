"""Dynamic-shape transposed K@Q^T + V^T@P Flash Attention forward on MLU590.

Inspired by Cambricon's ``bangc_ops`` MLU590 ``no_dropout_h4`` architecture,
this kernel flips the GEMM orientation so ``Q`` lives permanently in WRAM and
eliminates Augmented-V's ``+64`` zero-padded PV columns completely:

- **Q-resident WRAM**: ``Q[tile_q=128, dim]`` is loaded into WRAM once per Q
  tile (only ``2 KiB`` per LT bank across the 16 map16 banks) and reused for
  every K/V panel — zero per-iteration ``reshape_filter(K)``.
- **Transposed QK (``K @ Q^T``)**: produces ``score[tile_k=256, tile_q=128]``
  directly in column-major Q orientation, so axis-0 ``reduce_max`` / ``reduce_sum``
  hit hardware ``pool.max`` / ``pool.sum`` with **zero transpose**.
- **No Augmented-V (``pv_co = dim``)**: ``V^T[dim, 256] @ P[256, 128] -> O^T[dim, 128]``
  eliminates the 64 extra zero-padded output columns (saving 25%–50% PV FLOPs).
- **Part1/Part2 MOVE-pipe overlap**: ``tile_k=256`` is split into two 128-row
  halves so async ``MOVE``-pipe ``trans.tiling`` (``SRAM->NRAM`` V transpose and
  ``NRAM f32 -> WRAM bf16`` fused cast + transpose + map16 filter layout) runs
  concurrently with ``NFU`` ``exp2`` / ``PV_part1`` / ``reduce_sum``.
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
SOFTMAX_MAX_THRESHOLD = 16.0
NEG_INF_SENTINEL = -1e30


@T.macro
def _kq_tail_half(
    K_src,
    V_src,
    k_buf,
    v_t,
    score,
    blk_max,
    tile_shift,
    rescale_buf,
    output,
    row_sum,
    ones_bf,
    w_mem,
    wp_off: int,
    rem,
    half_k: int,
    tile_q: int,
    dim: int,
    scale: float,
):
    """Run one unaligned tail half-panel (<= half_k rows) of transposed K@Q^T + V^T@P."""
    T.copy(K_src, k_buf[0:rem, :], pad_value=0.0, check_bounds=False)
    T.conv.matmul(
        score,
        k_buf,
        w_mem[0],
        dim,
        half_k,
        tile_q,
        scale=scale,
        bias=-tile_shift[0],
        accumulate=False,
    )
    T.sync("compute")
    if rem < half_k:
        T.fill(score[rem:half_k, :], NEG_INF_SENTINEL)
    T.reduce_max(score, blk_max, dim=None, clear=True)
    if blk_max[0] > SOFTMAX_MAX_THRESHOLD:
        rescale_buf[0] = T.exp2(-blk_max[0])
        for i, j in T.Parallel(half_k, tile_q):
            score[i, j] = score[i, j] - blk_max[0]
        for d, j in T.Parallel(dim, tile_q):
            output[d, j] = output[d, j] * rescale_buf[0]
        for j in T.Parallel(tile_q):
            row_sum[0, j] = row_sum[0, j] * rescale_buf[0]
        tile_shift[0] = tile_shift[0] + blk_max[0]
    for i, j in T.Parallel(half_k, tile_q):
        score[i, j] = T.exp2(score[i, j])
    T.sync("compute")
    T.conv.reshape_filter(w_mem[wp_off], score, tile_q, half_k, transpose=True)
    T.copy(V_src, k_buf[0:rem, :], pad_value=0.0, check_bounds=False)
    T.transpose(k_buf, v_t)
    T.sync("move")
    T.conv.matmul(output, v_t, w_mem[wp_off], half_k, dim, tile_q, accumulate=True)
    T.conv.matmul(row_sum, ones_bf, w_mem[wp_off], half_k, 1, tile_q, accumulate=True)
    T.sync("compute")


@tilelang.jit(target="mlu")
def flash_attention_dyn_kq(
    Q,
    K,
    V,
    O,
    dim: int = 128,
    tile_q: int = 128,
    tile_k: int = 256,
):
    """Dynamic-shape transposed K@Q^T + V^T@P Flash Attention forward on MLU590."""
    assert dim % 64 == 0 and tile_q % 64 == 0 and tile_k % 128 == 0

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
    num_q_clusters = T.ceildiv(seq_q, ipus_per_cluster * tile_q)
    full_panels = seq_kv // tile_k
    rem_kv = seq_kv - full_panels * tile_k
    half_k = tile_k // 2
    scale = (1.0 / dim) ** 0.5 * LOG2E

    # Map16 WRAM layout (16 LT banks x 32 KiB):
    # wq[128, dim] uses <= 2 KiB/bank (@0); wp1/wp2[128, 128] each use 2 KiB/bank.
    wp1_off = 1024  # 2 KiB per LT bank (bf16 elements)
    wp2_off = 2048  # 4 KiB per LT bank (bf16 elements)

    with T.Kernel(T.num_ipus()) as bx:
        q = T.alloc_fragment((tile_q, dim), torch.bfloat16)
        s_k = T.alloc_shared((tile_k, dim), torch.bfloat16)
        s_v = T.alloc_shared((tile_k, dim), torch.bfloat16)

        k1 = T.alloc_fragment((half_k, dim), torch.bfloat16)
        k2 = T.alloc_fragment((half_k, dim), torch.bfloat16)
        v_t1 = T.alloc_fragment((dim, half_k), torch.bfloat16)
        v_t2 = T.alloc_fragment((dim, half_k), torch.bfloat16)
        ones_bf = T.alloc_fragment((1, half_k), torch.bfloat16)

        score1 = T.alloc_fragment((half_k, tile_q), "float32")
        score2 = T.alloc_fragment((half_k, tile_q), "float32")
        output = T.alloc_fragment((dim, tile_q), "float32")
        out_t_bf = T.alloc_fragment((dim, tile_q), torch.bfloat16)

        row_sum = T.alloc_fragment((1, tile_q), "float32")
        row_inv = T.alloc_fragment((tile_q,), "float32")
        blk_max = T.alloc_fragment((1,), "float32")
        tile_shift = T.alloc_fragment((1,), "float32")
        rescale_buf = T.alloc_fragment((1,), "float32")

        # 512 KiB WRAM bank (16 LT banks x 32 KiB) holding wq, wp1, wp2 simultaneously.
        w_mem = T.alloc_wram((262144,), torch.bfloat16)
        T.fill(ones_bf, 1.0)

        ipu_id = T.ipu_id()
        sched = T.MluClusterWaveScheduler(
            batch=batch, heads=heads, num_tiles=num_q_clusters
        )

        for wave_idx in T.serial(sched.num_waves):
            if sched.has_tile(wave_idx):
                b, h, q_cluster_idx = sched.decode(wave_idx)
                row0 = (q_cluster_idx * ipus_per_cluster + ipu_id) * tile_q

                if row0 < seq_q:
                    valid_q_rows = T.min(tile_q, seq_q - row0)
                    T.copy(
                        Q[b, h, row0 : row0 + valid_q_rows, :],
                        q[0:valid_q_rows, :],
                        pad_value=0.0,
                        check_bounds=False,
                    )
                else:
                    T.clear(q)
                # Load Q into WRAM once per Q-tile for the entire K/V loop.
                T.conv.reshape_filter(w_mem[0], q, tile_q, dim)
                T.clear(output)
                T.clear(row_sum)
                tile_shift[0] = 0.0
                T.sync_io_move_compute(False, True, False, False, False, True)

                for ko in T.Pipelined(full_panels, num_stages=2):
                    T.copy(
                        K[b, h, ko * tile_k : (ko + 1) * tile_k, :],
                        s_k,
                        check_bounds=False,
                    )
                    T.copy(
                        V[b, h, ko * tile_k : (ko + 1) * tile_k, :],
                        s_v,
                        check_bounds=False,
                    )
                    # Split K1/K2 SRAM->NRAM load: overlap K2 + MOVE(V_part1) with QK_part1.
                    T.copy(
                        s_k[0:half_k, :], k1, sync=False, check_bounds=False
                    )
                    T.sync_io_move_compute(True, False, False, False, False, True)
                    T.copy(
                        s_k[half_k:tile_k, :], k2, sync=False, check_bounds=False
                    )
                    T.transpose(s_v[0:half_k, :], v_t1)

                    # Transposed QK: K[128, D] @ Q[128, D]^T -> score[128, 128] x 2
                    T.conv.matmul(
                        score1,
                        k1,
                        w_mem[0],
                        dim,
                        half_k,
                        tile_q,
                        scale=scale,
                        bias=-tile_shift[0],
                        accumulate=False,
                    )
                    T.sync_io_move_compute(True, False, False, False, False, True)
                    T.conv.matmul(
                        score2,
                        k2,
                        w_mem[0],
                        dim,
                        half_k,
                        tile_q,
                        scale=scale,
                        bias=-tile_shift[0],
                        accumulate=False,
                    )

                    # Full-panel hardware __bang_argmax per half.
                    T.reduce_max(score1, blk_max, dim=None, clear=True)
                    T.reduce_max(score2, blk_max, dim=None, clear=False)
                    if blk_max[0] > SOFTMAX_MAX_THRESHOLD:
                        rescale_buf[0] = T.exp2(-blk_max[0])
                        for i, j in T.Parallel(half_k, tile_q):
                            score1[i, j] = score1[i, j] - blk_max[0]
                        for i, j in T.Parallel(half_k, tile_q):
                            score2[i, j] = score2[i, j] - blk_max[0]
                        for d, j in T.Parallel(dim, tile_q):
                            output[d, j] = output[d, j] * rescale_buf[0]
                        for j in T.Parallel(tile_q):
                            row_sum[0, j] = row_sum[0, j] * rescale_buf[0]
                        tile_shift[0] = tile_shift[0] + blk_max[0]

                    # Part1 exp2 on NFU -> directional Compute->Move sync -> MOVE(P_part1->wp1)
                    # while NFU concurrently computes Part2 exp2.
                    for i, j in T.Parallel(half_k, tile_q):
                        score1[i, j] = T.exp2(score1[i, j])
                    T.sync_io_move_compute(False, False, True, False, True, False)
                    T.conv.reshape_filter(
                        w_mem[wp1_off], score1, tile_q, half_k, transpose=True
                    )
                    for i, j in T.Parallel(half_k, tile_q):
                        score2[i, j] = T.exp2(score2[i, j])
                    T.sync_io_move_compute(False, False, True, False, True, False)
                    T.sync_io_move_compute(False, True, False, False, False, True)

                    # Launch MOVE(P_part2->wp2 + V_part2->v_t2) while NFU runs PV_part1 + LT conv_sum1.
                    T.conv.reshape_filter(
                        w_mem[wp2_off], score2, tile_q, half_k, transpose=True
                    )
                    T.transpose(s_v[half_k:tile_k, :], v_t2)
                    T.conv.matmul(
                        output, v_t1, w_mem[wp1_off], half_k, dim, tile_q, accumulate=True
                    )
                    T.conv.matmul(
                        row_sum, ones_bf, w_mem[wp1_off], half_k, 1, tile_q, accumulate=True
                    )
                    # Ensure PV_part1 finishes reading v_t1 before next iter's MOVE(v_t1),
                    # and wait for MOVE(wp2 + v_t2) before PV_part2.
                    T.sync_io_move_compute(False, False, True, False, True, False)
                    T.sync_io_move_compute(False, True, False, False, False, True)
                    T.conv.matmul(
                        output, v_t2, w_mem[wp2_off], half_k, dim, tile_q, accumulate=True
                    )
                    T.conv.matmul(
                        row_sum, ones_bf, w_mem[wp2_off], half_k, 1, tile_q, accumulate=True
                    )

                # Unaligned tail K/V panels (1 or 2 halves of size `half_k`).
                if rem_kv > 0:
                    T.sync("compute")
                    tail_start = full_panels * tile_k
                    rem1 = T.min(rem_kv, half_k)
                    _kq_tail_half(
                        K[b, h, tail_start : tail_start + rem1, :],
                        V[b, h, tail_start : tail_start + rem1, :],
                        k1, v_t1, score1,
                        blk_max, tile_shift, rescale_buf, output, row_sum,
                        ones_bf, w_mem, wp1_off, rem1, half_k, tile_q, dim, scale,
                    )
                    if rem_kv > half_k:
                        rem2 = rem_kv - half_k
                        tail2_start = tail_start + half_k
                        _kq_tail_half(
                            K[b, h, tail2_start : tail2_start + rem2, :],
                            V[b, h, tail2_start : tail2_start + rem2, :],
                            k2, v_t2, score2,
                            blk_max, tile_shift, rescale_buf, output, row_sum,
                            ones_bf, w_mem, wp2_off, rem2, half_k, tile_q, dim, scale,
                        )

                # Epilogue: normalize O^T[dim, tile_q], cast & transpose once to [tile_q, dim].
                if row0 < seq_q:
                    valid_q_rows = T.min(tile_q, seq_q - row0)
                    for j in T.Parallel(tile_q):
                        row_inv[j] = T.float32(1.0) / row_sum[0, j]
                    for d, j in T.Parallel(dim, tile_q):
                        output[d, j] = output[d, j] * row_inv[j]
                    for d, j in T.Parallel(dim, tile_q):
                        out_t_bf[d, j] = T.cast(output[d, j], torch.bfloat16)
                    T.transpose(out_t_bf, q)
                    T.sync("compute")
                    T.copy(
                        q[0:valid_q_rows, :],
                        O[b, h, row0 : row0 + valid_q_rows, :],
                        check_bounds=False,
                    )


def main() -> None:
    """Verify & benchmark transposed K@Q^T + V^T@P Flash Attention on MLU590."""
    from flash_attn import flash_attn_func

    warmup_iters = 3
    bench_iters = 12
    cases = (
        (1, 1, 17, 33, 64),
        (1, 1, 300, 200, 128),
        (1, 1, 3000, 5000, 64),
        (1, 1, 3000, 5000, 128),
        (2, 3, 1500, 1500, 128),
        (1, 1, 8192, 8192, 64),
        (1, 32, 4096, 4096, 64),
        (1, 32, 4096, 4096, 128),
        (1, 56, 7168, 7168, 128),
    )
    if len(sys.argv) > 2:
        sq = int(sys.argv[1])
        skv = int(sys.argv[2])
        heads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
        dim = int(sys.argv[4]) if len(sys.argv) > 4 else 128
        batch = int(sys.argv[5]) if len(sys.argv) > 5 else 1
        cases = ((batch, heads, sq, skv, dim),)

    for batch, heads, seq_q, seq_kv, dim in cases:
        q = torch.randn(batch, heads, seq_q, dim, device="mlu", dtype=torch.float32).to(
            torch.bfloat16
        )
        k = torch.randn(batch, heads, seq_kv, dim, device="mlu", dtype=torch.float32).to(
            torch.bfloat16
        )
        v = torch.randn(batch, heads, seq_kv, dim, device="mlu", dtype=torch.float32).to(
            torch.bfloat16
        )
        o = torch.zeros_like(q)
        qf = q.transpose(1, 2).contiguous()
        kf = k.transpose(1, 2).contiguous()
        vf = v.transpose(1, 2).contiguous()

        flash_attention_dyn_kq(q, k, v, o, dim=dim, tile_q=128, tile_k=256)
        torch.mlu.synchronize()
        ref = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        err = (o.float() - ref.float()).abs().max().item()

        ms = do_bench(
            lambda: flash_attention_dyn_kq(q, k, v, o, dim=dim, tile_q=128, tile_k=256),
            _n_warmup=warmup_iters,
            _n_repeat=bench_iters,
            return_mode="median",
        )
        tf = 4 * batch * heads * seq_q * seq_kv * dim / (ms * 1e-3) / 1e12

        ms_fa2 = do_bench(
            lambda: flash_attn_func(qf, kf, vf, causal=False),
            _n_warmup=warmup_iters,
            _n_repeat=bench_iters,
            return_mode="median",
        )
        tf_fa2 = 4 * batch * heads * seq_q * seq_kv * dim / (ms_fa2 * 1e-3) / 1e12

        status = "PASS" if err < 2e-2 else "FAIL"
        print(
            f"{status} B={batch} H={heads} D={dim} {seq_q}x{seq_kv} "
            f"kq={ms:.3f}ms ({tf:.1f}TF) | fa2={ms_fa2:.3f}ms ({tf_fa2:.1f}TF) "
            f"ratio={ms/ms_fa2:.3f} max_err={err:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
