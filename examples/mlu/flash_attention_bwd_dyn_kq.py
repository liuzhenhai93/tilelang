"""Dynamic-shape 5-GEMM Flash Attention backward on MLU590 (100% high-level T.*).

Computes ``dQ``, ``dK``, ``dV`` from ``Q, K, V, O, dO, LSE`` in a single pass
over the ``(K, V)`` tiles using Cambricon's H4 4-IPU shared-KV architecture
expressed purely in high-level TileLang ``T.*`` APIs:

- **4-IPU shared ``tile_k = 256`` K/V + disjoint Q-tiles**: All 4 IPUs in a
  cluster share one ``[256, dim]`` ``K``/``V`` panel in cluster SRAM and each
  IPU processes a distinct ``tile_q = 128`` slice of double-buffered
  ``[512, dim]`` ``Q``/``dO`` (via ``T.Pipelined(..., num_stages=2)``). This
  halves ``dQ`` atomic traffic vs ``tile_k = 128`` and eliminates 4-way
  intra-cluster ``dQ`` atomic contention.
- **Direct SRAM->WRAM filter loads & fused NFU ops**: ``T.conv.reshape_filter``
  loads/transposes ``Q``/``dO`` straight from cluster SRAM into WRAM; fused
  ``T.conv.matmul(..., sub_bias=..., mul_partial=...)`` computes
  ``S = K@Q^T*scale - lse`` and ``dS_bf16 = bf16((V@dO^T - Delta) * P)`` in
  single NFU instructions.
- **Full MOVE / NFU / IO overlap**: Async ``T.transpose(..., sync=False)``
  overlaps ``dS^T`` with ``dV`` GEMM; async ``T.atomic_add(..., sync=False)``
  overlaps ``dQ`` GDRAM reduction with ``dK`` GEMM and the next iteration;
  ``K`` reload overlaps with ``dK`` GEMM.
"""

from __future__ import annotations

import math
import sys

import torch
import tilelang
import tilelang.mlu.language as T
from tilelang.profiler import do_bench

LOG2E = math.log2(math.e)
NEG_INF_SENTINEL = -1e30


@tilelang.jit(target="mlu")
def flash_attention_bwd_preprocess(
    O,
    dO,
    Delta,
    dQ_fp32,
    dim: int = 128,
    tile_q: int = 128,
):
    """Compute ``Delta = sum_d O * dO`` and zero-initialize ``dQ_fp32`` in one pass."""
    assert dim % 64 == 0 and tile_q % 64 == 0

    batch = T.dynamic("batch")
    heads = T.dynamic("heads")
    seq_q = T.dynamic("seq_q")
    T.assume(seq_q > 0)

    O: T.Tensor[[batch, heads, seq_q, dim], torch.bfloat16]
    dO: T.Tensor[[batch, heads, seq_q, dim], torch.bfloat16]
    Delta: T.Tensor[[batch, heads, seq_q], "float32"]
    dQ_fp32: T.Tensor[[batch, heads, seq_q, dim], "float32"]

    num_ipus = T.num_ipus()
    num_q_tiles = T.ceildiv(seq_q, tile_q)
    total_tiles = batch * heads * num_q_tiles
    num_waves = T.ceildiv(total_tiles, num_ipus)

    with T.Kernel(num_ipus) as bx:
        o_bf = T.alloc_fragment((tile_q, dim), torch.bfloat16)
        do_bf = T.alloc_fragment((tile_q, dim), torch.bfloat16)
        o_f = T.alloc_fragment((tile_q, dim), "float32")
        do_f = T.alloc_fragment((tile_q, dim), "float32")
        zero_f = T.alloc_fragment((tile_q, dim), "float32")
        delta_tile = T.alloc_fragment((tile_q,), "float32")

        T.clear(zero_f)
        T.sync("compute")

        for wave_idx in T.serial(num_waves):
            tile_idx = wave_idx * num_ipus + bx
            if tile_idx < total_tiles:
                bh = tile_idx // num_q_tiles
                b = bh // heads
                h = bh % heads
                qt = tile_idx % num_q_tiles
                row0 = qt * tile_q
                valid_rows = T.min(tile_q, seq_q - row0)

                T.copy(
                    O[b, h, row0 : row0 + valid_rows, :],
                    o_bf[0:valid_rows, :],
                    sync=False,
                    pad_value=0.0,
                    check_bounds=False,
                )
                T.copy(
                    dO[b, h, row0 : row0 + valid_rows, :],
                    do_bf[0:valid_rows, :],
                    sync=False,
                    pad_value=0.0,
                    check_bounds=False,
                )
                T.copy(
                    zero_f[0:valid_rows, :],
                    dQ_fp32[b, h, row0 : row0 + valid_rows, :],
                    sync=False,
                    check_bounds=False,
                )
                T.sync("io")
                for i, d in T.Parallel(tile_q, dim):
                    o_f[i, d] = T.cast(o_bf[i, d], "float32")
                for i, d in T.Parallel(tile_q, dim):
                    do_f[i, d] = T.cast(do_bf[i, d], "float32")
                for i, d in T.Parallel(tile_q, dim):
                    o_f[i, d] = o_f[i, d] * do_f[i, d]
                T.reduce_sum(o_f, delta_tile, dim=1, clear=True)
                T.sync("compute")
                T.copy(
                    delta_tile[0:valid_rows],
                    Delta[b, h, row0 : row0 + valid_rows],
                    check_bounds=False,
                )


@T.macro
def _stage_tail_to_wram(
    src,
    kv_nram,
    s_tail,
    w_mem,
    w_off: int,
    wt_off: int,
    srow,
    my_rem_q,
    tile_q: int,
    dim: int,
):
    """Pad-load a remainder [my_rem_q, dim] tile into SRAM and pack direct + transposed WRAM filters."""
    T.copy(src, kv_nram[0:my_rem_q, :], pad_value=0.0, check_bounds=False)
    T.cluster_copy(kv_nram[0:tile_q, :], s_tail)
    T.conv.reshape_filter(w_mem[w_off], s_tail[srow, 0], tile_q, dim)
    T.conv.reshape_filter(w_mem[wt_off], s_tail[srow, 0], dim, tile_q, transpose=True)
    T.sync("move")


@T.macro
def _reduce_sram_dkv(
    s_grad,
    out_grad,
    red_buf,
    dkv_acc,
    kv_nram,
    b,
    h,
    k_row0,
    my_r0,
    my_valid_k,
    red_rows: int,
    tile_k: int,
    dim: int,
    scale=None,
):
    """4-IPU parallel reduction of per-IPU SRAM partial dK/dV -> bf16 GDRAM output."""
    T.copy(
        s_grad[my_r0 : my_r0 + red_rows, :],
        red_buf[0:red_rows, :],
        check_bounds=False,
    )
    for p in T.serial(1, T.cores_per_cluster()):
        pr0 = p * tile_k + my_r0
        T.copy(
            s_grad[pr0 : pr0 + red_rows, :],
            dkv_acc[0:red_rows, :],
            check_bounds=False,
        )
        for i, d in T.Parallel(tile_k, dim):
            red_buf[i, d] = red_buf[i, d] + dkv_acc[i, d]
        T.sync("compute")
    if scale is not None:
        for i, d in T.Parallel(tile_k, dim):
            red_buf[i, d] = red_buf[i, d] * scale
    for i, d in T.Parallel(tile_k, dim):
        kv_nram[i, d] = T.cast(red_buf[i, d], torch.bfloat16)
    T.sync("compute")
    if my_valid_k > 0:
        T.copy(
            kv_nram[0:my_valid_k, :],
            out_grad[b, h, k_row0 + my_r0 : k_row0 + my_r0 + my_valid_k, :],
            check_bounds=False,
        )


@tilelang.jit(target="mlu")
def flash_attention_bwd_dyn_kq(
    Q,
    K,
    V,
    dO,
    LSE,
    Delta,
    dQ_fp32,
    dK,
    dV,
    dim: int = 128,
    tile_q: int = 128,
    tile_k: int = 256,
):
    """Dynamic-shape H4 5-GEMM Flash Attention backward on MLU590."""
    ipus_per_cluster = T.cores_per_cluster()
    assert dim % 64 == 0 and tile_q % 64 == 0 and tile_k % 64 == 0
    assert tile_k % ipus_per_cluster == 0

    batch = T.dynamic("batch")
    heads = T.dynamic("heads")
    seq_q = T.dynamic("seq_q")
    seq_kv = T.dynamic("seq_kv")
    T.assume(seq_q > 0)
    T.assume(seq_kv > 0)

    Q: T.Tensor[[batch, heads, seq_q, dim], torch.bfloat16]
    K: T.Tensor[[batch, heads, seq_kv, dim], torch.bfloat16]
    V: T.Tensor[[batch, heads, seq_kv, dim], torch.bfloat16]
    dO: T.Tensor[[batch, heads, seq_q, dim], torch.bfloat16]
    LSE: T.Tensor[[batch, heads, seq_q], "float32"]
    Delta: T.Tensor[[batch, heads, seq_q], "float32"]
    dQ_fp32: T.Tensor[[batch, heads, seq_q, dim], "float32"]
    dK: T.Tensor[[batch, heads, seq_kv, dim], torch.bfloat16]
    dV: T.Tensor[[batch, heads, seq_kv, dim], torch.bfloat16]

    num_k_tiles = T.ceildiv(seq_kv, tile_k)
    q_grp_sz = ipus_per_cluster * tile_q
    num_q_groups = seq_q // q_grp_sz
    rem_q_total = seq_q - num_q_groups * q_grp_sz
    red_rows = tile_k // ipus_per_cluster

    scale = (1.0 / dim) ** 0.5
    scale_log2 = scale * LOG2E

    # Map16 WRAM offsets (bf16 elems per LT bank, all < 16384):
    # w_kt: [dim, tile_k] <= 2048 elems/bank; w_q/w_do/w_qt/w_dot <= 1024 each.
    wkt_off = 0
    wq_off = 2048
    wdo_off = 3072
    wqt_off = 4096
    wdot_off = 5120

    with T.Kernel(T.num_ipus()) as bx:
        # Cluster-shared SRAM (<= 1800 KiB for D=128, within MLU590 1984 KiB usable SRAM):
        # Double-buffered Q/dO/LSE/Delta + shared K/V + per-IPU partial dK/dV + tail scratch.
        s_q = T.alloc_shared((q_grp_sz, dim), torch.bfloat16)
        s_do = T.alloc_shared((q_grp_sz, dim), torch.bfloat16)
        s_lse = T.alloc_shared((q_grp_sz,), "float32")
        s_delta = T.alloc_shared((q_grp_sz,), "float32")
        s_k = T.alloc_shared((tile_k, dim), torch.bfloat16)
        s_v = T.alloc_shared((tile_k, dim), torch.bfloat16)
        s_dk = T.alloc_shared((ipus_per_cluster * tile_k, dim), "float32")
        s_dv = T.alloc_shared((ipus_per_cluster * tile_k, dim), "float32")
        s_tail = T.alloc_shared((q_grp_sz, dim), torch.bfloat16)

        # IPU-private NRAM (<= 449 KiB for both D=64 and D=128, within MLU590 512 KiB):
        kv_nram = T.alloc_fragment((tile_k, dim), torch.bfloat16)
        dkv_acc = T.alloc_fragment((tile_k, dim), "float32")
        score = T.alloc_fragment((tile_k, tile_q), "float32")
        ds_bf = T.alloc_fragment((tile_k, tile_q), torch.bfloat16)
        dst_bf = T.alloc_fragment((tile_q, tile_k), torch.bfloat16)
        lse_buf = T.alloc_fragment((tile_q,), "float32")
        delta_buf = T.alloc_fragment((tile_q,), "float32")
        # When dim == tile_q (128), reuse score for dQ and epilogue reduction to stay at 449 KiB.
        dq_buf = score if dim == tile_q else T.alloc_fragment((tile_q, dim), "float32")
        red_buf = score if dim == tile_q else T.alloc_fragment((tile_k, dim), "float32")

        w_mem = T.alloc_wram((262144,), torch.bfloat16)

        ipu_id = T.ipu_id()
        srow = ipu_id * tile_q
        sched = T.MluClusterWaveScheduler(
            batch=batch, heads=heads, num_tiles=num_k_tiles
        )

        for wave_idx in T.serial(sched.num_waves):
            if sched.has_tile(wave_idx):
                b, h, k_tile_idx = sched.decode(wave_idx)
                k_row0 = k_tile_idx * tile_k
                valid_k_rows = T.min(tile_k, seq_kv - k_row0)

                # Load shared K and V into cluster SRAM once per K/V tile (MPU-native
                # tail zero-pad via __sramset when valid_k_rows < tile_k).
                T.copy(
                    K[b, h, k_row0 : k_row0 + valid_k_rows, :],
                    s_k[0:valid_k_rows, :],
                    pad_value=0.0,
                    check_bounds=False,
                )
                T.copy(
                    V[b, h, k_row0 : k_row0 + valid_k_rows, :],
                    s_v[0:valid_k_rows, :],
                    pad_value=0.0,
                    check_bounds=False,
                )
                T.sync("cluster")

                # Pack K^T into WRAM directly from SRAM and preload K in kv_nram for iter 0.
                T.conv.reshape_filter(
                    w_mem[wkt_off], s_k[0, 0], dim, tile_k, transpose=True
                )
                T.copy(s_k, kv_nram, sync=False, check_bounds=False)
                T.clear(dkv_acc)
                T.sync("compute")
                T.sync("move")

                for qg_raw in T.Pipelined(num_q_groups, num_stages=2):
                    qg = (qg_raw + k_tile_idx) % num_q_groups
                    grow = qg * q_grp_sz + srow
                    T.copy(
                        Q[b, h, qg * q_grp_sz : (qg + 1) * q_grp_sz, :],
                        s_q,
                        check_bounds=False,
                    )
                    T.copy(
                        dO[b, h, qg * q_grp_sz : (qg + 1) * q_grp_sz, :],
                        s_do,
                        check_bounds=False,
                    )
                    T.copy(
                        LSE[b, h, qg * q_grp_sz : (qg + 1) * q_grp_sz],
                        s_lse,
                        check_bounds=False,
                    )
                    T.copy(
                        Delta[b, h, qg * q_grp_sz : (qg + 1) * q_grp_sz],
                        s_delta,
                        check_bounds=False,
                    )

                    # Minimal pre-GEMM-1 MOVE: w_q + LSE/Delta (K already preloaded in kv_nram).
                    T.conv.reshape_filter(w_mem[wq_off], s_q[srow, 0], tile_q, dim)
                    T.cluster_copy(s_lse, lse_buf, sync=False)
                    T.cluster_copy(s_delta, delta_buf, sync=False)
                    # Drain prior async dQ atomic (IO) + K/w_q/lse (MOVE) before writing score.
                    T.sync_io_move_compute(True, True, False, False, False, True)

                    for j in T.Parallel(tile_q):
                        lse_buf[j] = lse_buf[j] * LOG2E

                    # Overlap direct S2W (w_do, w_dot) with fused GEMM 1 (S = K@Q^T*scale - lse).
                    T.conv.reshape_filter(w_mem[wdo_off], s_do[srow, 0], tile_q, dim)
                    T.conv.reshape_filter(
                        w_mem[wdot_off], s_do[srow, 0], dim, tile_q, transpose=True
                    )
                    T.conv.matmul(
                        score,
                        kv_nram,
                        w_mem[wq_off],
                        dim,
                        tile_k,
                        tile_q,
                        scale=scale_log2,
                        sub_bias=lse_buf,
                    )
                    # Free kv_nram -> overlap IO(V, dK->s_dk, dV<-s_dv) with exp2.
                    T.sync_io_move_compute(False, False, True, True, True, False)
                    T.copy(s_v, kv_nram, sync=False, check_bounds=False)
                    if qg_raw > 0:
                        T.cluster_copy(dkv_acc, s_dk, sync=False)
                        T.cluster_copy(s_dv, dkv_acc, sync=False)
                    if valid_k_rows < tile_k:
                        T.fill(score[valid_k_rows:tile_k, :], NEG_INF_SENTINEL)
                    for i, j in T.Parallel(tile_k, tile_q):
                        score[i, j] = T.exp2(score[i, j])

                    # Wait for V/w_do/w_dot/dV -> fused GEMM 2 (dS_bf = bf16((V@dO^T - Delta) * P)).
                    T.sync_io_move_compute(False, True, False, False, False, True)
                    T.conv.matmul(
                        ds_bf,
                        kv_nram,
                        w_mem[wdo_off],
                        dim,
                        tile_k,
                        tile_q,
                        sub_bias=delta_buf,
                        mul_partial=score,
                    )

                    # Overlap MOVE(w_qt + async dS^T) with GEMM 3 (dV += P @ dO^T).
                    T.sync_io_move_compute(False, False, True, False, True, False)
                    T.conv.reshape_filter(
                        w_mem[wqt_off], s_q[srow, 0], dim, tile_q, transpose=True
                    )
                    T.transpose(ds_bf, dst_bf, sync=False)

                    if qg_raw == 0:
                        T.conv.matmul(
                            dkv_acc,
                            score,
                            w_mem[wdot_off],
                            tile_q,
                            tile_k,
                            dim,
                            accumulate=False,
                        )
                    else:
                        T.conv.matmul(
                            dkv_acc,
                            score,
                            w_mem[wdot_off],
                            tile_q,
                            tile_k,
                            dim,
                            accumulate=True,
                        )

                    # Overlap MOVE(dV->s_dv, dK<-s_dk) with GEMM 4 (dQ -> dq_buf[0:tile_q, :]).
                    T.sync_io_move_compute(False, True, True, False, True, True)
                    T.cluster_copy(dkv_acc, s_dv, sync=False)
                    if qg_raw > 0:
                        T.cluster_copy(s_dk, dkv_acc, sync=False)

                    T.conv.matmul(
                        dq_buf,
                        dst_bf,
                        w_mem[wkt_off],
                        tile_k,
                        tile_q,
                        dim,
                        scale=scale,
                        accumulate=False,
                    )
                    T.sync_io_move_compute(False, False, True, True, False, False)
                    T.atomic_add(
                        dQ_fp32[b, h, grow : grow + tile_q, :],
                        dq_buf[0:tile_q, :],
                        sync=False,
                    )

                    # Overlap MOVE(K<-s_k for next iter) + IO(dQ atomic) with GEMM 5 (dK += dS @ Q^T).
                    T.sync_io_move_compute(False, True, False, False, False, True)
                    T.copy(s_k, kv_nram, sync=False, check_bounds=False)
                    if qg_raw == 0:
                        T.conv.matmul(
                            dkv_acc,
                            ds_bf,
                            w_mem[wqt_off],
                            tile_q,
                            tile_k,
                            dim,
                            accumulate=False,
                        )
                    else:
                        T.conv.matmul(
                            dkv_acc,
                            ds_bf,
                            w_mem[wqt_off],
                            tile_q,
                            tile_k,
                            dim,
                            accumulate=True,
                        )

                # Save main-loop dK (or zero-initialize s_dk/s_dv when num_q_groups == 0).
                if num_q_groups > 0:
                    T.sync("compute")
                    T.cluster_copy(dkv_acc, s_dk)
                else:
                    T.clear(dkv_acc)
                    T.sync("compute")
                    T.cluster_copy(dkv_acc, s_dk)
                    T.cluster_copy(dkv_acc, s_dv)
                T.sync("io")
                T.sync("move")

                # Unaligned remainder Q tiles (0 < rem_q_total < 4 * tile_q):
                # Each IPU handles at most one [my_rem_q, dim] slice in parallel.
                if rem_q_total > 0:
                    q_rem0 = num_q_groups * q_grp_sz + srow
                    my_rem_q = T.max(0, T.min(tile_q, seq_q - q_rem0))
                    if my_rem_q > 0:
                        _stage_tail_to_wram(
                            Q[b, h, q_rem0 : q_rem0 + my_rem_q, :],
                            kv_nram, s_tail, w_mem, wq_off, wqt_off,
                            srow, my_rem_q, tile_q, dim,
                        )
                        _stage_tail_to_wram(
                            dO[b, h, q_rem0 : q_rem0 + my_rem_q, :],
                            kv_nram, s_tail, w_mem, wdo_off, wdot_off,
                            srow, my_rem_q, tile_q, dim,
                        )

                        T.copy(
                            LSE[b, h, q_rem0 : q_rem0 + my_rem_q],
                            lse_buf[0:my_rem_q],
                            pad_value=1e30,
                            check_bounds=False,
                        )
                        T.copy(
                            Delta[b, h, q_rem0 : q_rem0 + my_rem_q],
                            delta_buf[0:my_rem_q],
                            pad_value=0.0,
                            check_bounds=False,
                        )
                        for j in T.Parallel(tile_q):
                            lse_buf[j] = lse_buf[j] * LOG2E

                        T.copy(s_k, kv_nram, check_bounds=False)
                        T.sync("move")
                        T.conv.matmul(
                            score,
                            kv_nram,
                            w_mem[wq_off],
                            dim,
                            tile_k,
                            tile_q,
                            scale=scale_log2,
                            sub_bias=lse_buf,
                        )
                        if valid_k_rows < tile_k:
                            T.fill(score[valid_k_rows:tile_k, :], NEG_INF_SENTINEL)
                        for i, j in T.Parallel(tile_k, tile_q):
                            score[i, j] = T.exp2(score[i, j])

                        T.sync("compute")
                        T.copy(s_v, kv_nram, check_bounds=False)
                        T.sync("move")
                        T.conv.matmul(
                            ds_bf,
                            kv_nram,
                            w_mem[wdo_off],
                            dim,
                            tile_k,
                            tile_q,
                            sub_bias=delta_buf,
                            mul_partial=score,
                        )

                        T.cluster_copy(s_dv, dkv_acc)
                        T.sync("move")
                        T.conv.matmul(
                            dkv_acc,
                            score,
                            w_mem[wdot_off],
                            tile_q,
                            tile_k,
                            dim,
                            accumulate=True,
                        )
                        T.sync("compute")
                        T.cluster_copy(dkv_acc, s_dv)

                        T.transpose(ds_bf, dst_bf, sync=False)
                        T.sync("move")
                        T.conv.matmul(
                            dq_buf,
                            dst_bf,
                            w_mem[wkt_off],
                            tile_k,
                            tile_q,
                            dim,
                            scale=scale,
                            accumulate=False,
                        )
                        T.sync("compute")
                        T.atomic_add(
                            dQ_fp32[b, h, q_rem0 : q_rem0 + my_rem_q, :],
                            dq_buf[0:my_rem_q, :],
                            sync=False,
                        )
                        T.sync("io")

                        T.cluster_copy(s_dk, dkv_acc)
                        T.sync("move")
                        T.conv.matmul(
                            dkv_acc,
                            ds_bf,
                            w_mem[wqt_off],
                            tile_q,
                            tile_k,
                            dim,
                            accumulate=True,
                        )
                        T.sync("compute")
                        T.cluster_copy(dkv_acc, s_dk)
                        T.sync("move")

                # Cluster barrier before 4-IPU parallel reduction of s_dk / s_dv.
                T.sync("cluster")

                my_r0 = ipu_id * red_rows
                my_valid_k = T.max(0, T.min(red_rows, valid_k_rows - my_r0))

                T.clear(red_buf)
                T.sync("compute")
                _reduce_sram_dkv(
                    s_dk, dK, red_buf, dkv_acc, kv_nram,
                    b, h, k_row0, my_r0, my_valid_k, red_rows, tile_k, dim,
                    scale=scale,
                )
                _reduce_sram_dkv(
                    s_dv, dV, red_buf, dkv_acc, kv_nram,
                    b, h, k_row0, my_r0, my_valid_k, red_rows, tile_k, dim,
                )
                # Ensure all IPUs finished reading SRAM before next wave overwrites it.
                T.sync("cluster")


_PRE_KERNEL_CACHE: dict[int, object] = {}
_MAIN_KERNEL_CACHE: dict[int, object] = {}


def flash_attention_bwd(
    Q: torch.Tensor,
    K: torch.Tensor,
    V: torch.Tensor,
    O: torch.Tensor,
    dO: torch.Tensor,
    LSE: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run TileLang MLU590 Flash Attention backward and return ``(dQ, dK, dV)``."""
    B, H, Sq, D = Q.shape
    Delta = torch.empty((B, H, Sq), device=Q.device, dtype=torch.float32)
    dQ_fp32 = torch.empty((B, H, Sq, D), device=Q.device, dtype=torch.float32)
    dQ = torch.empty_like(Q)
    dK = torch.empty_like(K)
    dV = torch.empty_like(V)

    pre_kernel = _PRE_KERNEL_CACHE.get(D)
    if pre_kernel is None:
        pre_kernel = flash_attention_bwd_preprocess.compile(
            O, dO, Delta, dQ_fp32, dim=D
        )
        _PRE_KERNEL_CACHE[D] = pre_kernel
    main_kernel = _MAIN_KERNEL_CACHE.get(D)
    if main_kernel is None:
        main_kernel = flash_attention_bwd_dyn_kq.compile(
            Q, K, V, dO, LSE, Delta, dQ_fp32, dK, dV, dim=D
        )
        _MAIN_KERNEL_CACHE[D] = main_kernel

    pre_kernel(O, dO, Delta, dQ_fp32)
    main_kernel(Q, K, V, dO, LSE, Delta, dQ_fp32, dK, dV)
    dQ.copy_(dQ_fp32)
    return dQ, dK, dV


def main() -> None:
    """Verify accuracy vs FA2 backward and benchmark on MLU590."""
    from flash_attn import flash_attn_func

    cases = (
        (1, 1, 17, 33, 64, 5),
        (1, 1, 300, 200, 128, 5),
        (1, 4, 1500, 1500, 128, 6),
        (1, 32, 4096, 4096, 64, 8),
        (1, 32, 4096, 4096, 128, 8),
        (1, 56, 7168, 7168, 128, 5),
        (1, 32, 8192, 8192, 128, 5),
        (1, 32, 16384, 16384, 128, 3),
    )

    for B, H, Sq, Sk, D, iters in cases:
        torch.manual_seed(0)
        q = torch.randn((B, H, Sq, D), device="mlu", dtype=torch.bfloat16)
        k = torch.randn((B, H, Sk, D), device="mlu", dtype=torch.bfloat16)
        v = torch.randn((B, H, Sk, D), device="mlu", dtype=torch.bfloat16)
        do = torch.randn((B, H, Sq, D), device="mlu", dtype=torch.bfloat16)

        # Reference via Cambricon FA2 forward (to get O + LSE) and backward
        qt = q.transpose(1, 2).contiguous().detach().requires_grad_(True)
        kt = k.transpose(1, 2).contiguous().detach().requires_grad_(True)
        vt = v.transpose(1, 2).contiguous().detach().requires_grad_(True)
        dot = do.transpose(1, 2).contiguous()
        out_t, lse_fa2, _ = flash_attn_func(
            qt, kt, vt, causal=False, return_attn_probs=True
        )
        ref_dq_t, ref_dk_t, ref_dv_t = torch.autograd.grad(
            out_t, (qt, kt, vt), dot, retain_graph=True
        )
        torch.mlu.synchronize()

        o_bhsd = out_t.detach().transpose(1, 2).contiguous()
        # Cambricon flash_attn_func returns lse as [H, B * Sq] (or [B, H, Sq]).
        lse_bhs = (
            lse_fa2.detach().view(H, B, Sq).transpose(0, 1).contiguous().float()
            if lse_fa2.ndim == 2
            else lse_fa2.detach().contiguous().float()
        )
        ref_dq = ref_dq_t.transpose(1, 2).contiguous()
        ref_dk = ref_dk_t.transpose(1, 2).contiguous()
        ref_dv = ref_dv_t.transpose(1, 2).contiguous()

        dq, dk, dv = flash_attention_bwd(q, k, v, o_bhsd, do, lse_bhs)
        torch.mlu.synchronize()

        err_dq = (dq.float() - ref_dq.float()).abs().max().item()
        err_dk = (dk.float() - ref_dk.float()).abs().max().item()
        err_dv = (dv.float() - ref_dv.float()).abs().max().item()
        assert not (
            torch.isnan(dq).any() or torch.isnan(dk).any() or torch.isnan(dv).any()
        ), f"NaN detected on {B}x{H} {Sq}x{Sk} D={D}"
        assert max(err_dq, err_dk, err_dv) < 0.08, (
            f"Mismatch on {B}x{H} {Sq}x{Sk} D={D}: "
            f"dQ={err_dq:.4f} dK={err_dk:.4f} dV={err_dv:.4f}"
        )

        # Benchmark TileLang backward (including Delta preprocess + zero + cast)
        tl_ms = do_bench(
            lambda: flash_attention_bwd(q, k, v, o_bhsd, do, lse_bhs),
            _n_warmup=2,
            _n_repeat=iters,
            return_mode="median",
        )

        # Benchmark FA2 backward
        fa2_ms = do_bench(
            lambda: torch.autograd.grad(out_t, (qt, kt, vt), dot, retain_graph=True),
            _n_warmup=2,
            _n_repeat=iters,
            return_mode="median",
        )

        # Backward FLOPs = 5 * 2 * B * H * Sq * Sk * D = 10 * B * H * Sq * Sk * D
        flops = 10.0 * B * H * Sq * Sk * D
        tl_tf = flops / (tl_ms * 1e-3) / 1e12
        fa2_tf = flops / (fa2_ms * 1e-3) / 1e12
        print(
            f"PASS {B}x{H} D={D:3d} {Sq:5d}x{Sk:<5d} | "
            f"tl_bwd={tl_ms:6.2f}ms ({tl_tf:5.1f}TF) | "
            f"fa2_bwd={fa2_ms:6.2f}ms ({fa2_tf:5.1f}TF) | "
            f"ratio={tl_ms/fa2_ms:.3f} | "
            f"err(dQ/dK/dV)={err_dq:.4f}/{err_dk:.4f}/{err_dv:.4f}",
            flush=True,
        )
        del q, k, v, do, qt, kt, vt, dot, out_t, lse_fa2, o_bhsd, lse_bhs
        del ref_dq_t, ref_dk_t, ref_dv_t, ref_dq, ref_dk, ref_dv, dq, dk, dv
        torch.mlu.empty_cache()


if __name__ == "__main__":
    main()
