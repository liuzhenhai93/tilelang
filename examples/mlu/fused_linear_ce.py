"""Fused Linear Cross-Entropy with Token Entropy in TileLang for MLU590.


Architecture (MLU590, 8 clusters x 4 IPUs = 32 IPUs):
- BF16 fast path (forward ``_linear_ce_local_stats_bf16_sram`` and backward
  ``_linear_ce_dlogits_bf16_sram``):
  * Persistent ``T.MluClusterWaveScheduler`` across all 8 clusters with 4x1 IPU
    tiling per cluster (``block_m = 128, block_n = 256, block_k = 256``,
    ``cluster_m = 512, cluster_n = 256``) so all 4 IPUs share one Weight tile.
  * Single 2D strided ``GDRAM2SRAM`` DMA per tile on the cluster MPU
    (``T.copy`` lowered by ``LowerMLUElementwise`` and projected by
    ``LowerClusterStaging``), eliminating the row-by-row scalar DMA loop for
    non-packed ``[M, K]`` / ``[V, K]`` inputs.
  * 2-stage double-buffered Cluster SRAM + NRAM (``a0``/``a1``) + bank-striped
    WRAM (``T.conv.reshape_filter``) overlapped with ``T.conv.matmul`` TFU
    compute via ``T.bang.sync_cluster_cmv`` and asynchronous
    ``T.sync_io_move_compute``.
  * Single-transpose ``(128, 256) -> (256, 128)`` + zero-copy ``T.view`` reuse
    + ``log2``-domain ``T.Parallel`` / ``T.reduce_sum`` / ``T.reduce_max``
    epilogue with zero ``call_extern`` or scalar loops.
  * Backward writes transposed ``DLogitsT [chunk_vocab, num_tokens]`` via async
    ``T.copy(..., sync=False)`` and applies sparse target-label gradients
    externally without CPU-MLU sync, capped within a 256 MiB workspace budget.
- FP16 path uses 1-hop ``T.Pipelined(..., num_stages=2)`` NRAM double-buffering
  with ``T.MluTileScheduler`` and ``T.gemm``.
"""

import math
import typing

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import tilelang
import tilelang.mlu.language as T

_LOG2_E = math.log2(math.e)
_NEG_INF_SENTINEL = -1e30
_BACKWARD_CHUNK_SIZES = (16384, 8192, 4096)
_BACKWARD_WORKSPACE_BYTES = 256 * 1024**2


def _dtype_name(dtype: torch.dtype) -> str:
    """Map PyTorch floating dtype to TileLang dtype string."""
    if dtype == torch.bfloat16:
        return "bfloat16"
    if dtype == torch.float16:
        return "float16"
    raise TypeError(
        "MLU TileLang linear_cross_entropy supports bfloat16/float16 inputs, "
        f"got {dtype}"
    )


def _world_size(group: dist.ProcessGroup | None) -> int:
    return 1 if group is None else dist.get_world_size(group)


def _vocab_offset(
    local_vocab_size: int,
    group: dist.ProcessGroup | None,
) -> int:
    rank = 0 if group is None else dist.get_rank(group)
    return rank * local_vocab_size


def _backward_chunk_size(
    num_tokens: int,
    element_size: int,
    aligned_vocab_size: int,
    align: int = 256,
) -> int:
    """Select an aligned backward vocab chunk size within the 256 MiB budget."""
    for chunk_size in _BACKWARD_CHUNK_SIZES:
        actual = min(chunk_size, aligned_vocab_size)
        if num_tokens * actual * element_size <= _BACKWARD_WORKSPACE_BYTES:
            return max(align, (actual // align) * align)
    actual = min(_BACKWARD_CHUNK_SIZES[-1], aligned_vocab_size)
    return max(align, (actual // align) * align)


@tilelang.jit(target="mlu")
def _linear_ce_local_stats_bf16_sram(
    hidden_size: int,
    aligned_vocab_size: int,
    temperature: float,
    vocab_per_split: int = 4096,
    block_m: int = 128,
    block_n: int = 256,
    block_k: int = 256,
):
    """Build MLU590 BF16 forward kernel with 4x1 2D-DMA Cluster-SRAM + single-transpose epilogue.

    All 4 IPUs in each cluster share the same ``(block_n, block_k)`` weight tile
    while processing disjoint ``block_m`` token slices (``cluster_m = 4 * block_m``,
    ``cluster_n = block_n``).  After the K-loop, a single ``(bm, bn) -> (bn, bm)``
    transpose converts all row broadcasts and reductions into vector
    ``T.Parallel`` / ``T.reduce_sum`` / ``T.reduce_max`` ops.
    """
    cluster_m = block_m * 4
    cluster_n = block_n
    assert hidden_size % (2 * block_k) == 0
    assert aligned_vocab_size > 0 and aligned_vocab_size % cluster_n == 0
    assert vocab_per_split % cluster_n == 0

    num_tokens = T.dynamic("num_tokens")
    T.assume(num_tokens > 0)

    num_k_pairs = hidden_size // (2 * block_k)
    num_splits = (aligned_vocab_size + vocab_per_split - 1) // vocab_per_split
    tiles_per_split = vocab_per_split // cluster_n
    num_m_clusters = T.ceildiv(num_tokens, cluster_m)
    inv_t_log2e = _LOG2_E / temperature
    inv_log2e = 1.0 / _LOG2_E
    wram_slot_elems = (block_n // 64) * 4 * block_k
    assert wram_slot_elems * 2 < 32768

    @T.prim_func
    def linear_ce_local_stats_bf16_kernel(
        Hidden: T.Tensor((num_tokens, hidden_size), "bfloat16"),
        Weight: T.Tensor((aligned_vocab_size, hidden_size), "bfloat16"),
        PartialStats: T.Tensor((3, num_splits, num_tokens), "float32"),
    ):
        with T.Kernel(T.num_ipus()) as bx:
            im = T.ipu_id()

            sched = T.MluClusterWaveScheduler(
                batch=1,
                heads=num_m_clusters,
                num_tiles=num_splits,
            )

            s_a0 = T.alloc_shared((cluster_m, block_k), "bfloat16")
            s_a1 = T.alloc_shared((cluster_m, block_k), "bfloat16")
            s_b0 = T.alloc_shared((cluster_n, block_k), "bfloat16")
            s_b1 = T.alloc_shared((cluster_n, block_k), "bfloat16")

            a0 = T.alloc_fragment((block_m, block_k), "bfloat16")
            a1 = T.alloc_fragment((block_m, block_k), "bfloat16")
            wram = T.alloc_wram((262144,), "bfloat16")
            logits = T.alloc_fragment((block_m, block_n), "float32")
            logits_t = T.alloc_fragment((block_n, block_m), "float32")
            # Zero-copy transposed view reusing dead `logits` NRAM after T.transpose.
            exp_t = T.view(logits, (block_n, block_m))

            running_max = T.alloc_fragment((block_m,), "float32")
            prev_max = T.alloc_fragment((block_m,), "float32")
            blk_max = T.alloc_fragment((block_m,), "float32")
            max_scale = T.alloc_fragment((block_m,), "float32")
            running_sum = T.alloc_fragment((block_m,), "float32")
            running_moment = T.alloc_fragment((block_m,), "float32")
            blk_sum = T.alloc_fragment((block_m,), "float32")
            blk_moment = T.alloc_fragment((block_m,), "float32")

            T.assume_no_conflict(a0, a1, wram, logits)

            for wave_idx in T.serial(sched.num_waves):
                if sched.has_tile(wave_idx):
                    _, mc, pid_n = sched.decode(wave_idx)
                    m_base = mc * cluster_m
                    m_ipu = m_base + im * block_m

                    T.fill(running_max, _NEG_INF_SENTINEL)
                    T.clear(running_sum)
                    T.clear(running_moment)

                    for tile_n in T.serial(tiles_per_split):
                        n_base = pid_n * vocab_per_split + tile_n * cluster_n
                        if n_base < aligned_vocab_size:
                            # Prologue: MPU fills stage 0 via single 2D GDRAM2SRAM DMAs
                            T.copy(
                                Hidden[m_base : m_base + cluster_m, 0:block_k],
                                s_a0,
                                check_bounds=False,
                            )
                            T.copy(
                                Weight[n_base : n_base + cluster_n, 0:block_k],
                                s_b0,
                                check_bounds=False,
                            )
                            T.bang.sync_cluster_cmv(0)

                            T.copy(
                                s_a0[im * block_m : (im + 1) * block_m, :],
                                a0,
                                sync=False,
                                check_bounds=False,
                            )
                            T.conv.reshape_filter(wram, s_b0, block_n, block_k)

                            for ko in T.serial(num_k_pairs):
                                k_odd = ko * 2 * block_k + block_k

                                T.copy(
                                    Hidden[m_base : m_base + cluster_m, k_odd : k_odd + block_k],
                                    s_a1,
                                    check_bounds=False,
                                )
                                T.copy(
                                    Weight[n_base : n_base + cluster_n, k_odd : k_odd + block_k],
                                    s_b1,
                                    check_bounds=False,
                                )

                                T.sync("io")
                                T.sync("move")
                                if ko > 0:
                                    T.sync_io_move_compute(0, 0, 1, 1, 1, 0)
                                T.conv.matmul(
                                    logits,
                                    a0,
                                    wram,
                                    block_k,
                                    block_m,
                                    block_n,
                                    accumulate=(ko > 0),
                                )
                                T.bang.sync_cluster_cmv(1)
                                T.copy(
                                    s_a1[im * block_m : (im + 1) * block_m, :],
                                    a1,
                                    sync=False,
                                    check_bounds=False,
                                )
                                T.conv.reshape_filter(
                                    wram[wram_slot_elems:],
                                    s_b1,
                                    block_n,
                                    block_k,
                                )

                                if ko + 1 < num_k_pairs:
                                    k_nxt = k_odd + block_k
                                    T.copy(
                                        Hidden[m_base : m_base + cluster_m, k_nxt : k_nxt + block_k],
                                        s_a0,
                                        check_bounds=False,
                                    )
                                    T.copy(
                                        Weight[n_base : n_base + cluster_n, k_nxt : k_nxt + block_k],
                                        s_b0,
                                        check_bounds=False,
                                    )

                                T.sync("io")
                                T.sync("move")
                                T.sync_io_move_compute(0, 0, 1, 1, 1, 0)
                                T.conv.matmul(
                                    logits,
                                    a1,
                                    wram[wram_slot_elems:],
                                    block_k,
                                    block_m,
                                    block_n,
                                    accumulate=True,
                                )
                                if ko + 1 < num_k_pairs:
                                    T.bang.sync_cluster_cmv(0)
                                    T.copy(
                                        s_a0[im * block_m : (im + 1) * block_m, :],
                                        a0,
                                        sync=False,
                                        check_bounds=False,
                                    )
                                    T.conv.reshape_filter(wram, s_b0, block_n, block_k)

                            T.sync("compute")
                            T.sync("io")
                            T.sync("move")
                            T.bang.sync_cluster_cmv(2)

                            # Single transpose: logits(bm, bn) -> logits_t(bn, bm)
                            # Work in log2-scaled domain; reuse dead `logits` buffer via `exp_t`.
                            T.transpose(logits, logits_t)
                            for j, i in T.Parallel(block_n, block_m):
                                logits_t[j, i] = logits_t[j, i] * inv_t_log2e

                            T.reduce_max(logits_t, blk_max, dim=0, clear=True)
                            for i in T.Parallel(block_m):
                                prev_max[i] = running_max[i]
                            for i in T.Parallel(block_m):
                                running_max[i] = T.max(prev_max[i], blk_max[i])
                            for i in T.Parallel(block_m):
                                max_scale[i] = prev_max[i] - running_max[i]
                            for i in T.Parallel(block_m):
                                max_scale[i] = T.exp2(max_scale[i])

                            for j, i in T.Parallel(block_n, block_m):
                                exp_t[j, i] = T.exp2(logits_t[j, i] - running_max[i])
                            T.reduce_sum(exp_t, blk_sum, dim=0, clear=True)
                            for j, i in T.Parallel(block_n, block_m):
                                exp_t[j, i] = exp_t[j, i] * logits_t[j, i]
                            T.reduce_sum(exp_t, blk_moment, dim=0, clear=True)

                            for i in T.Parallel(block_m):
                                running_sum[i] = running_sum[i] * max_scale[i] + blk_sum[i]
                            for i in T.Parallel(block_m):
                                running_moment[i] = (
                                    running_moment[i] * max_scale[i] + blk_moment[i]
                                )

                    # Convert log2-scaled max & moment back to natural-log units
                    for i in T.Parallel(block_m):
                        running_max[i] = running_max[i] * inv_log2e
                    for i in T.Parallel(block_m):
                        running_moment[i] = running_moment[i] * inv_log2e

                    T.copy(
                        running_max,
                        PartialStats[0, pid_n, m_ipu : m_ipu + block_m],
                        check_bounds=False,
                    )
                    T.copy(
                        running_sum,
                        PartialStats[1, pid_n, m_ipu : m_ipu + block_m],
                        check_bounds=False,
                    )
                    T.copy(
                        running_moment,
                        PartialStats[2, pid_n, m_ipu : m_ipu + block_m],
                        check_bounds=False,
                    )

    return linear_ce_local_stats_bf16_kernel


@tilelang.jit(target="mlu")
def _linear_ce_dlogits_bf16_sram(
    hidden_size: int,
    temperature: float,
    block_m: int = 128,
    block_n: int = 256,
    block_k: int = 256,
    tiles_per_wave: int = 8,
):
    """Build MLU590 BF16 backward dlogits kernel with 4x1 Cluster-SRAM + transposed output.

    Outputs ``DLogitsT`` of shape ``(chunk_vocab, num_tokens)`` containing the
    softmax + entropy gradient terms without a scalar target-label loop; the
    sparse per-token target gradient is applied directly to ``dH`` / ``dW``.
    """
    cluster_m = block_m * 4
    cluster_n = block_n
    assert hidden_size % (2 * block_k) == 0

    num_tokens = T.dynamic("num_tokens")
    chunk_vocab = T.dynamic("chunk_vocab")
    T.assume(num_tokens > 0)
    T.assume(chunk_vocab > 0)

    num_k_pairs = hidden_size // (2 * block_k)
    num_m_clusters = T.ceildiv(num_tokens, cluster_m)
    num_n_groups = T.ceildiv(chunk_vocab, cluster_n * tiles_per_wave)
    inv_temperature = 1.0 / temperature
    inv_t_log2e = inv_temperature * _LOG2_E
    neg_inv_temperature = -inv_temperature
    neg_inv_t_div_log2e = -inv_temperature / _LOG2_E
    wram_slot_elems = (block_n // 64) * 4 * block_k
    assert wram_slot_elems * 2 < 32768

    @T.prim_func
    def linear_ce_dlogits_bf16_kernel(
        Hidden: T.Tensor((num_tokens, hidden_size), "bfloat16"),
        Weight: T.Tensor((chunk_vocab, hidden_size), "bfloat16"),
        Lse: T.Tensor((num_tokens,), "float32"),
        MeanLogit: T.Tensor((num_tokens,), "float32"),
        GradLogProbs: T.Tensor((num_tokens,), "float32"),
        GradEntropy: T.Tensor((num_tokens,), "float32"),
        DLogitsT: T.Tensor((chunk_vocab, num_tokens), "bfloat16"),
    ):
        with T.Kernel(T.num_ipus()) as bx:
            im = T.ipu_id()

            sched = T.MluClusterWaveScheduler(
                batch=1,
                heads=num_m_clusters,
                num_tiles=num_n_groups,
            )

            s_a0 = T.alloc_shared((cluster_m, block_k), "bfloat16")
            s_a1 = T.alloc_shared((cluster_m, block_k), "bfloat16")
            s_b0 = T.alloc_shared((cluster_n, block_k), "bfloat16")
            s_b1 = T.alloc_shared((cluster_n, block_k), "bfloat16")

            a0 = T.alloc_fragment((block_m, block_k), "bfloat16")
            a1 = T.alloc_fragment((block_m, block_k), "bfloat16")
            wram = T.alloc_wram((262144,), "bfloat16")
            logits = T.alloc_fragment((block_m, block_n), "float32")
            logits_t = T.alloc_fragment((block_n, block_m), "float32")
            # Zero-copy transposed view reusing dead `logits` NRAM after T.transpose.
            prob_t = T.view(logits, (block_n, block_m))
            dlogits_out = T.alloc_fragment((block_n, block_m), "bfloat16")

            lse_log2 = T.alloc_fragment((block_m,), "float32")
            mean_f = T.alloc_fragment((block_m,), "float32")
            g_bias = T.alloc_fragment((block_m,), "float32")
            g_ent_log2 = T.alloc_fragment((block_m,), "float32")

            T.assume_no_conflict(a0, a1, wram, logits)

            for wave_idx in T.serial(sched.num_waves):
                if sched.has_tile(wave_idx):
                    _, mc, pid_ng = sched.decode(wave_idx)
                    m_base = mc * cluster_m
                    m_ipu = m_base + im * block_m

                    # Load and pre-scale 1D per-token vectors ONCE per wave group
                    T.copy(Lse[m_ipu : m_ipu + block_m], lse_log2, check_bounds=False)
                    T.copy(MeanLogit[m_ipu : m_ipu + block_m], mean_f, check_bounds=False)
                    T.copy(GradLogProbs[m_ipu : m_ipu + block_m], g_bias, check_bounds=False)
                    T.copy(GradEntropy[m_ipu : m_ipu + block_m], g_ent_log2, check_bounds=False)
                    for i in T.Parallel(block_m):
                        lse_log2[i] = lse_log2[i] * _LOG2_E
                    for i in T.Parallel(block_m):
                        mean_f[i] = mean_f[i] * g_ent_log2[i]
                    for i in T.Parallel(block_m):
                        g_bias[i] = g_bias[i] - mean_f[i]
                    for i in T.Parallel(block_m):
                        g_bias[i] = g_bias[i] * neg_inv_temperature
                    for i in T.Parallel(block_m):
                        g_ent_log2[i] = g_ent_log2[i] * neg_inv_t_div_log2e

                    for tile_n in T.serial(tiles_per_wave):
                        n_base = (pid_ng * tiles_per_wave + tile_n) * cluster_n
                        if n_base < chunk_vocab:
                            T.copy(
                                Hidden[m_base : m_base + cluster_m, 0:block_k],
                                s_a0,
                                check_bounds=False,
                            )
                            T.copy(
                                Weight[n_base : n_base + cluster_n, 0:block_k],
                                s_b0,
                                check_bounds=False,
                            )
                            T.bang.sync_cluster_cmv(0)

                            T.copy(
                                s_a0[im * block_m : (im + 1) * block_m, :],
                                a0,
                                sync=False,
                                check_bounds=False,
                            )
                            T.conv.reshape_filter(wram, s_b0, block_n, block_k)

                            for ko in T.serial(num_k_pairs):
                                k_odd = ko * 2 * block_k + block_k

                                T.copy(
                                    Hidden[m_base : m_base + cluster_m, k_odd : k_odd + block_k],
                                    s_a1,
                                    check_bounds=False,
                                )
                                T.copy(
                                    Weight[n_base : n_base + cluster_n, k_odd : k_odd + block_k],
                                    s_b1,
                                    check_bounds=False,
                                )

                                T.sync("io")
                                T.sync("move")
                                if ko > 0:
                                    T.sync_io_move_compute(0, 0, 1, 1, 1, 0)
                                T.conv.matmul(
                                    logits,
                                    a0,
                                    wram,
                                    block_k,
                                    block_m,
                                    block_n,
                                    accumulate=(ko > 0),
                                )
                                T.bang.sync_cluster_cmv(1)
                                T.copy(
                                    s_a1[im * block_m : (im + 1) * block_m, :],
                                    a1,
                                    sync=False,
                                    check_bounds=False,
                                )
                                T.conv.reshape_filter(
                                    wram[wram_slot_elems:],
                                    s_b1,
                                    block_n,
                                    block_k,
                                )

                                if ko + 1 < num_k_pairs:
                                    k_nxt = k_odd + block_k
                                    T.copy(
                                        Hidden[m_base : m_base + cluster_m, k_nxt : k_nxt + block_k],
                                        s_a0,
                                        check_bounds=False,
                                    )
                                    T.copy(
                                        Weight[n_base : n_base + cluster_n, k_nxt : k_nxt + block_k],
                                        s_b0,
                                        check_bounds=False,
                                    )

                                T.sync("io")
                                T.sync("move")
                                T.sync_io_move_compute(0, 0, 1, 1, 1, 0)
                                T.conv.matmul(
                                    logits,
                                    a1,
                                    wram[wram_slot_elems:],
                                    block_k,
                                    block_m,
                                    block_n,
                                    accumulate=True,
                                )
                                if ko + 1 < num_k_pairs:
                                    T.bang.sync_cluster_cmv(0)
                                    T.copy(
                                        s_a0[im * block_m : (im + 1) * block_m, :],
                                        a0,
                                        sync=False,
                                        check_bounds=False,
                                    )
                                    T.conv.reshape_filter(wram, s_b0, block_n, block_k)

                            T.sync("compute")
                            T.sync("io")
                            T.sync("move")
                            T.bang.sync_cluster_cmv(2)

                            # Single transpose: logits(bm, bn) -> logits_t(bn, bm)
                            # All row broadcasts lower to 1-instruction __bang_cycle_* ops.
                            T.transpose(logits, logits_t)
                            for j, i in T.Parallel(block_n, block_m):
                                logits_t[j, i] = logits_t[j, i] * inv_t_log2e

                            for j, i in T.Parallel(block_n, block_m):
                                prob_t[j, i] = T.exp2(logits_t[j, i] - lse_log2[i])
                            for j, i in T.Parallel(block_n, block_m):
                                logits_t[j, i] = (
                                    logits_t[j, i] * g_ent_log2[i] + g_bias[i]
                                ) * prob_t[j, i]
                            for j, i in T.Parallel(block_n, block_m):
                                dlogits_out[j, i] = T.cast(logits_t[j, i], "bfloat16")

                            # Async store overlapped with next tile's K-loop (drained by next ko=0 sync('io'))
                            T.copy(
                                dlogits_out,
                                DLogitsT[n_base : n_base + block_n, m_ipu : m_ipu + block_m],
                                sync=False,
                                check_bounds=False,
                            )
                    T.sync("io")

    return linear_ce_dlogits_bf16_kernel


@tilelang.jit(target="mlu")
def _linear_ce_local_stats_nram(
    hidden_size: int,
    aligned_vocab_size: int,
    temperature: float,
    dtype: str,
    vocab_per_split: int = 2048,
    block_m: int = 256,
    block_n: int = 128,
    block_k: int = 128,
):
    """Build MLU590 1-hop NRAM-pipelined forward kernel (FP16 / fallback)."""
    assert hidden_size % block_k == 0
    assert aligned_vocab_size > 0 and aligned_vocab_size % block_n == 0
    assert vocab_per_split % block_n == 0

    num_tokens = T.dynamic("num_tokens")
    T.assume(num_tokens > 0)

    num_k_tiles = hidden_size // block_k
    num_splits = (aligned_vocab_size + vocab_per_split - 1) // vocab_per_split
    tiles_per_split = vocab_per_split // block_n
    inv_temperature = 1.0 / temperature

    @T.prim_func
    def linear_ce_local_stats_nram_kernel(
        Hidden: T.Tensor((num_tokens, hidden_size), dtype),
        Weight: T.Tensor((aligned_vocab_size, hidden_size), dtype),
        PartialStats: T.Tensor((3, num_splits, num_tokens), "float32"),
    ):
        with T.Kernel(T.num_ipus()) as bx:
            sched = T.MluTileScheduler(
                block_m=block_m,
                block_n=vocab_per_split,
                shape_m=num_tokens,
                shape_n=aligned_vocab_size,
                num_workers=T.num_ipus(),
                swizzle_size=4,
            )
            a = T.alloc_fragment((block_m, block_k), dtype)
            b = T.alloc_fragment((block_n, block_k), dtype)
            logits = T.alloc_fragment((block_m, block_n), "float32")
            exp_buf = T.alloc_fragment((block_m, block_n), "float32")

            running_max = T.alloc_fragment((block_m,), "float32")
            prev_max = T.alloc_fragment((block_m,), "float32")
            blk_max = T.alloc_fragment((block_m,), "float32")
            max_scale = T.alloc_fragment((block_m,), "float32")
            running_sum = T.alloc_fragment((block_m,), "float32")
            running_moment = T.alloc_fragment((block_m,), "float32")
            blk_sum = T.alloc_fragment((block_m,), "float32")
            blk_moment = T.alloc_fragment((block_m,), "float32")

            sched.init(bx)
            while sched.valid():
                m0, n_split_base, _, _ = sched.tile()
                pid_n = n_split_base // vocab_per_split
                T.fill(running_max, _NEG_INF_SENTINEL)
                T.clear(running_sum)
                T.clear(running_moment)

                for tile_n in T.serial(tiles_per_split):
                    n0 = n_split_base + tile_n * block_n
                    if n0 < aligned_vocab_size:
                        T.clear(logits)
                        for ko in T.Pipelined(num_k_tiles, num_stages=2):
                            k0 = ko * block_k
                            T.copy(
                                Hidden[m0 : m0 + block_m, k0 : k0 + block_k],
                                a,
                                check_bounds=False,
                            )
                            T.copy(
                                Weight[n0 : n0 + block_n, k0 : k0 + block_k],
                                b,
                                check_bounds=False,
                            )
                            T.gemm(a, b, logits, transpose_B=True, clear_accum=False)

                        for i, j in T.Parallel(block_m, block_n):
                            logits[i, j] = logits[i, j] * inv_temperature

                        T.reduce_max(logits, blk_max, dim=1, clear=True)
                        for i in T.Parallel(block_m):
                            prev_max[i] = running_max[i]
                        for i in T.Parallel(block_m):
                            running_max[i] = T.max(prev_max[i], blk_max[i])
                        for i in T.Parallel(block_m):
                            max_scale[i] = prev_max[i] - running_max[i]
                        for i in T.Parallel(block_m):
                            max_scale[i] = max_scale[i] * _LOG2_E
                        for i in T.Parallel(block_m):
                            max_scale[i] = T.exp2(max_scale[i])

                        for i, j in T.Parallel(block_m, block_n):
                            exp_buf[i, j] = logits[i, j] - running_max[i]
                        for i, j in T.Parallel(block_m, block_n):
                            exp_buf[i, j] = exp_buf[i, j] * _LOG2_E
                        for i, j in T.Parallel(block_m, block_n):
                            exp_buf[i, j] = T.exp2(exp_buf[i, j])

                        T.reduce_sum(exp_buf, blk_sum, dim=1, clear=True)
                        for i, j in T.Parallel(block_m, block_n):
                            exp_buf[i, j] = exp_buf[i, j] * logits[i, j]
                        T.reduce_sum(exp_buf, blk_moment, dim=1, clear=True)

                        for i in T.Parallel(block_m):
                            running_sum[i] = running_sum[i] * max_scale[i] + blk_sum[i]
                        for i in T.Parallel(block_m):
                            running_moment[i] = (
                                running_moment[i] * max_scale[i] + blk_moment[i]
                            )

                T.copy(
                    running_max,
                    PartialStats[0, pid_n, m0 : m0 + block_m],
                    check_bounds=False,
                )
                T.copy(
                    running_sum,
                    PartialStats[1, pid_n, m0 : m0 + block_m],
                    check_bounds=False,
                )
                T.copy(
                    running_moment,
                    PartialStats[2, pid_n, m0 : m0 + block_m],
                    check_bounds=False,
                )
                sched.next_block()

    return linear_ce_local_stats_nram_kernel


@tilelang.jit(target="mlu")
def _linear_ce_dlogits_nram(
    hidden_size: int,
    temperature: float,
    dtype: str,
    block_m: int = 256,
    block_n: int = 128,
    block_k: int = 128,
):
    """Build MLU590 1-hop NRAM-pipelined backward dlogits kernel (FP16 / fallback)."""
    assert hidden_size % block_k == 0

    num_tokens = T.dynamic("num_tokens")
    chunk_vocab = T.dynamic("chunk_vocab")
    T.assume(num_tokens > 0)
    T.assume(chunk_vocab > 0)

    num_k_tiles = hidden_size // block_k
    inv_temperature = 1.0 / temperature
    neg_inv_temperature = -inv_temperature

    @T.prim_func
    def linear_ce_dlogits_nram_kernel(
        Hidden: T.Tensor((num_tokens, hidden_size), dtype),
        Weight: T.Tensor((chunk_vocab, hidden_size), dtype),
        Labels: T.Tensor((num_tokens,), "int32"),
        Lse: T.Tensor((num_tokens,), "float32"),
        MeanLogit: T.Tensor((num_tokens,), "float32"),
        GradLogProbs: T.Tensor((num_tokens,), "float32"),
        GradEntropy: T.Tensor((num_tokens,), "float32"),
        VocabOffset: T.int32,
        DLogits: T.Tensor((num_tokens, chunk_vocab), dtype),
    ):
        with T.Kernel(T.num_ipus()) as bx:
            sched = T.MluTileScheduler(
                block_m=block_m,
                block_n=block_n,
                shape_m=num_tokens,
                shape_n=chunk_vocab,
                num_workers=T.num_ipus(),
                swizzle_size=4,
            )
            a = T.alloc_fragment((block_m, block_k), dtype)
            b = T.alloc_fragment((block_n, block_k), dtype)
            logits = T.alloc_fragment((block_m, block_n), "float32")
            prob = T.alloc_fragment((block_m, block_n), "float32")
            dlogits_out = T.alloc_fragment((block_m, block_n), dtype)

            lse_f = T.alloc_fragment((block_m,), "float32")
            mean_f = T.alloc_fragment((block_m,), "float32")
            g_lp_f = T.alloc_fragment((block_m,), "float32")
            g_ent_f = T.alloc_fragment((block_m,), "float32")
            lbl_f = T.alloc_fragment((block_m,), "int32")

            sched.init(bx)
            while sched.valid():
                m0, n0, _, _ = sched.tile()
                T.clear(logits)
                for ko in T.Pipelined(num_k_tiles, num_stages=2):
                    k0 = ko * block_k
                    T.copy(
                        Hidden[m0 : m0 + block_m, k0 : k0 + block_k],
                        a,
                        check_bounds=False,
                    )
                    T.copy(
                        Weight[n0 : n0 + block_n, k0 : k0 + block_k],
                        b,
                        check_bounds=False,
                    )
                    T.gemm(a, b, logits, transpose_B=True, clear_accum=False)

                T.copy(Lse[m0 : m0 + block_m], lse_f, check_bounds=False)
                T.copy(MeanLogit[m0 : m0 + block_m], mean_f, check_bounds=False)
                T.copy(GradLogProbs[m0 : m0 + block_m], g_lp_f, check_bounds=False)
                T.copy(GradEntropy[m0 : m0 + block_m], g_ent_f, check_bounds=False)
                T.copy(Labels[m0 : m0 + block_m], lbl_f, check_bounds=False)

                for i, j in T.Parallel(block_m, block_n):
                    logits[i, j] = logits[i, j] * inv_temperature

                for i, j in T.Parallel(block_m, block_n):
                    prob[i, j] = logits[i, j] - lse_f[i]
                for i, j in T.Parallel(block_m, block_n):
                    prob[i, j] = prob[i, j] * _LOG2_E
                for i, j in T.Parallel(block_m, block_n):
                    prob[i, j] = T.exp2(prob[i, j])

                for i, j in T.Parallel(block_m, block_n):
                    logits[i, j] = logits[i, j] - mean_f[i]
                for i, j in T.Parallel(block_m, block_n):
                    logits[i, j] = logits[i, j] * g_ent_f[i]
                for i, j in T.Parallel(block_m, block_n):
                    logits[i, j] = logits[i, j] + g_lp_f[i]
                for i, j in T.Parallel(block_m, block_n):
                    logits[i, j] = logits[i, j] * prob[i, j]
                for i, j in T.Parallel(block_m, block_n):
                    logits[i, j] = logits[i, j] * neg_inv_temperature

                for i in T.serial(block_m):
                    local_col = lbl_f[i] - VocabOffset - n0
                    if local_col >= 0 and local_col < block_n:
                        logits[i, local_col] = (
                            logits[i, local_col] + g_lp_f[i] * inv_temperature
                        )

                for i, j in T.Parallel(block_m, block_n):
                    dlogits_out[i, j] = T.cast(logits[i, j], dtype)

                T.copy(
                    dlogits_out,
                    DLogits[m0 : m0 + block_m, n0 : n0 + block_n],
                    check_bounds=False,
                )
                sched.next_block()

    return linear_ce_dlogits_nram_kernel


def _compute_target_logits_chunked(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    vocab_offset: int,
    inv_temperature: float,
    chunk_tokens: int = 512,
) -> torch.Tensor:
    """Compute per-token target logits in bounded workspace memory without host sync."""
    num_tokens = hidden.shape[0]
    local_vocab_size = weight.shape[0]
    out = torch.empty((num_tokens,), device=hidden.device, dtype=torch.float32)

    for start in range(0, num_tokens, chunk_tokens):
        end = min(start + chunk_tokens, num_tokens)
        local_labels = labels[start:end] - vocab_offset
        in_range = (local_labels >= 0) & (local_labels < local_vocab_size)
        safe_labels = local_labels.clamp(0, local_vocab_size - 1)
        w_sel = weight.index_select(0, safe_labels)
        dots = (hidden[start:end].float() * w_sel.float()).sum(dim=-1) * inv_temperature
        out[start:end] = dots * in_range.to(torch.float32)
    return out


def _use_bf16_sram_path(dtype: torch.dtype, hidden_size: int) -> bool:
    return dtype == torch.bfloat16 and hidden_size % 256 == 0


def _forward_token_stats(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    group: dist.ProcessGroup | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run MLU TileLang forward stats kernel + optional tiny tail + TP reduction."""
    num_tokens, hidden_size = hidden.shape
    local_vocab_size = weight.shape[0]
    inv_temperature = 1.0 / float(temperature)
    vocab_offset = _vocab_offset(local_vocab_size, group)
    use_sram = _use_bf16_sram_path(hidden.dtype, hidden_size)

    if use_sram:
        block_m, block_n = 128, 256
        block_k = 256 if hidden_size % 512 == 0 else 128
        align_m, align_n = block_m * 4, block_n
        default_split = 4096
    else:
        block_m, block_n = 256, 128
        block_k = 128 if hidden_size % 128 == 0 else 64
        align_m, align_n = block_m, block_n
        default_split = 2048

    aligned_vocab = (local_vocab_size // align_n) * align_n
    stat_chunks: list[torch.Tensor] = []

    if aligned_vocab > 0:
        vocab_per_split = min(default_split, aligned_vocab)
        vocab_per_split = max(align_n, (vocab_per_split // align_n) * align_n)
        num_splits = (aligned_vocab + vocab_per_split - 1) // vocab_per_split

        pad_m = (align_m - num_tokens % align_m) % align_m
        hidden_padded = F.pad(hidden, (0, 0, 0, pad_m)) if pad_m > 0 else hidden
        padded_tokens = hidden_padded.shape[0]

        partial_stats = torch.empty(
            (3, num_splits, padded_tokens),
            device=hidden.device,
            dtype=torch.float32,
        )
        if use_sram:
            stats_kernel = _linear_ce_local_stats_bf16_sram(
                hidden_size,
                aligned_vocab,
                float(temperature),
                vocab_per_split=vocab_per_split,
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
            )
        else:
            stats_kernel = _linear_ce_local_stats_nram(
                hidden_size,
                aligned_vocab,
                float(temperature),
                _dtype_name(hidden.dtype),
                vocab_per_split=vocab_per_split,
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
            )
        stats_kernel(hidden_padded, weight[:aligned_vocab], partial_stats)
        if pad_m > 0:
            partial_stats = partial_stats[:, :, :num_tokens]
        stat_chunks.append(partial_stats)

    if aligned_vocab < local_vocab_size:
        tail_logits = F.linear(hidden, weight[aligned_vocab:]).float() * inv_temperature
        tail_max = tail_logits.amax(dim=-1)
        tail_exp = torch.exp(tail_logits - tail_max.unsqueeze(-1))
        tail_sum = tail_exp.sum(dim=-1)
        tail_moment = (tail_exp * tail_logits).sum(dim=-1)
        stat_chunks.append(
            torch.stack((tail_max, tail_sum, tail_moment), dim=0).unsqueeze(1)
        )

    partial_stats_all = (
        stat_chunks[0] if len(stat_chunks) == 1 else torch.cat(stat_chunks, dim=1)
    )

    target_logits = _compute_target_logits_chunked(
        hidden,
        weight,
        labels,
        vocab_offset,
        inv_temperature,
    )

    local_maximum = partial_stats_all[0].amax(dim=0)
    global_maximum = local_maximum.clone()
    if _world_size(group) > 1:
        dist.all_reduce(global_maximum, op=dist.ReduceOp.MAX, group=group)

    scale = torch.exp(partial_stats_all[0] - global_maximum.unsqueeze(0))
    global_stats = torch.stack(
        (
            torch.sum(partial_stats_all[1] * scale, dim=0),
            torch.sum(partial_stats_all[2] * scale, dim=0),
            target_logits,
        )
    )
    if _world_size(group) > 1:
        dist.all_reduce(global_stats, op=dist.ReduceOp.SUM, group=group)

    lse = global_maximum + torch.log(global_stats[0])
    mean_logit = global_stats[1] / global_stats[0]
    log_probs = global_stats[2] - lse
    entropy = lse - mean_logit
    return log_probs, entropy, lse, mean_logit


def _backward_projection(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    lse: torch.Tensor,
    mean_logit: torch.Tensor,
    grad_log_probs: torch.Tensor,
    grad_entropy: torch.Tensor,
    temperature: float,
    group: dist.ProcessGroup | None,
    compute_hidden_grad: bool,
    compute_weight_grad: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Run MLU TileLang chunked dlogits kernel + CNNL matmuls for d_hidden/d_weight."""
    num_tokens, hidden_size = hidden.shape
    local_vocab_size = weight.shape[0]
    inv_temperature = 1.0 / float(temperature)
    vocab_offset = _vocab_offset(local_vocab_size, group)
    use_sram = _use_bf16_sram_path(hidden.dtype, hidden_size)

    if use_sram:
        block_m, block_n = 128, 256
        block_k = 256 if hidden_size % 512 == 0 else 128
        align_m, align_n = block_m * 4, block_n
    else:
        block_m, block_n, block_k = 256, 128, 64
        align_m, align_n = block_m, block_n

    aligned_vocab = (local_vocab_size // align_n) * align_n
    hidden_grad = torch.empty_like(hidden) if compute_hidden_grad else None
    weight_grad = torch.empty_like(weight) if compute_weight_grad else None
    has_hidden_acc = False

    if aligned_vocab > 0:
        pad_m = (align_m - num_tokens % align_m) % align_m
        if pad_m > 0:
            hidden_p = F.pad(hidden, (0, 0, 0, pad_m))
            lse_p = F.pad(lse, (0, pad_m))
            mean_p = F.pad(mean_logit, (0, pad_m))
            g_lp_p = F.pad(grad_log_probs, (0, pad_m))
            g_ent_p = F.pad(grad_entropy, (0, pad_m))
        else:
            hidden_p = hidden
            lse_p = lse
            mean_p = mean_logit
            g_lp_p = grad_log_probs
            g_ent_p = grad_entropy
        padded_tokens = hidden_p.shape[0]
        chunk_size = _backward_chunk_size(
            padded_tokens,
            hidden.element_size(),
            aligned_vocab,
            align=align_n,
        )

        if use_sram:
            num_m_clusters = padded_tokens // align_m
            n_tiles_chunk = chunk_size // align_n
            tiles_per_wave = 8 if (num_m_clusters * n_tiles_chunk) >= 64 else 1
            dlogits_kernel = _linear_ce_dlogits_bf16_sram(
                hidden_size,
                float(temperature),
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
                tiles_per_wave=tiles_per_wave,
            )
            dlogits_t_buf = torch.empty(
                (chunk_size, padded_tokens),
                device=hidden.device,
                dtype=hidden.dtype,
            )
            for start in range(0, aligned_vocab, chunk_size):
                end = min(start + chunk_size, aligned_vocab)
                cur_chunk = end - start
                weight_chunk = weight[start:end]
                dlogits_t_cur = dlogits_t_buf[:cur_chunk]
                dlogits_kernel(
                    hidden_p,
                    weight_chunk,
                    lse_p,
                    mean_p,
                    g_lp_p,
                    g_ent_p,
                    dlogits_t_cur,
                )
                dlogits_t_valid = (
                    dlogits_t_cur[:, :num_tokens] if pad_m > 0 else dlogits_t_cur
                )
                if compute_hidden_grad:
                    assert hidden_grad is not None
                    if not has_hidden_acc:
                        torch.mm(
                            dlogits_t_valid.transpose(0, 1),
                            weight_chunk,
                            out=hidden_grad,
                        )
                        has_hidden_acc = True
                    else:
                        hidden_grad.addmm_(
                            dlogits_t_valid.transpose(0, 1), weight_chunk
                        )
                if compute_weight_grad:
                    assert weight_grad is not None
                    torch.mm(
                        dlogits_t_valid,
                        hidden,
                        out=weight_grad[start:end],
                    )

            # Sparse target-label gradient contribution for aligned vocab range
            for st in range(0, num_tokens, 512):
                en = min(st + 512, num_tokens)
                loc = labels[st:en] - vocab_offset
                in_aligned = (loc >= 0) & (loc < aligned_vocab)
                safe = loc.clamp(0, aligned_vocab - 1)
                sc = (
                    grad_log_probs[st:en]
                    * inv_temperature
                    * in_aligned.to(torch.float32)
                ).to(hidden.dtype).unsqueeze(-1)
                if compute_hidden_grad:
                    assert hidden_grad is not None
                    hidden_grad[st:en].addcmul_(weight.index_select(0, safe), sc)
                if compute_weight_grad:
                    assert weight_grad is not None
                    weight_grad.index_add_(0, safe, hidden[st:en] * sc)
        else:
            labels_p = (
                F.pad(labels.to(torch.int32), (0, pad_m), value=-1)
                if pad_m > 0
                else labels.to(torch.int32)
            )
            dlogits_kernel = _linear_ce_dlogits_nram(
                hidden_size,
                float(temperature),
                _dtype_name(hidden.dtype),
                block_m=block_m,
                block_n=block_n,
                block_k=block_k,
            )
            dlogits_buf = torch.empty(
                (padded_tokens, chunk_size),
                device=hidden.device,
                dtype=hidden.dtype,
            )
            for start in range(0, aligned_vocab, chunk_size):
                end = min(start + chunk_size, aligned_vocab)
                cur_chunk = end - start
                weight_chunk = weight[start:end]
                dlogits_cur = (
                    dlogits_buf
                    if cur_chunk == chunk_size
                    else dlogits_buf.view(-1)[: padded_tokens * cur_chunk].view(
                        padded_tokens, cur_chunk
                    )
                )
                dlogits_kernel(
                    hidden_p,
                    weight_chunk,
                    labels_p,
                    lse_p,
                    mean_p,
                    g_lp_p,
                    g_ent_p,
                    vocab_offset + start,
                    dlogits_cur,
                )
                dlogits_valid = dlogits_cur[:num_tokens] if pad_m > 0 else dlogits_cur

                if compute_hidden_grad:
                    assert hidden_grad is not None
                    if not has_hidden_acc:
                        torch.mm(dlogits_valid, weight_chunk, out=hidden_grad)
                        has_hidden_acc = True
                    else:
                        hidden_grad.addmm_(dlogits_valid, weight_chunk)
                if compute_weight_grad:
                    assert weight_grad is not None
                    torch.mm(
                        dlogits_valid.transpose(0, 1),
                        hidden,
                        out=weight_grad[start:end],
                    )

    if aligned_vocab < local_vocab_size:
        weight_tail = weight[aligned_vocab:]
        tail_cols = weight_tail.shape[0]
        tail_logits = F.linear(hidden, weight_tail).float() * inv_temperature
        tail_prob = torch.exp(tail_logits - lse.unsqueeze(-1))
        tail_grad = -(
            tail_prob
            * (
                grad_log_probs.unsqueeze(-1)
                + grad_entropy.unsqueeze(-1) * (tail_logits - mean_logit.unsqueeze(-1))
            )
        )
        local_tail_lbl = labels - (vocab_offset + aligned_vocab)
        in_tail = (local_tail_lbl >= 0) & (local_tail_lbl < tail_cols)
        if bool(in_tail.any()):
            rows = torch.nonzero(in_tail, as_tuple=False).view(-1)
            tail_grad[rows, local_tail_lbl[rows]] += grad_log_probs[rows]
        tail_dlogits = (tail_grad * inv_temperature).to(hidden.dtype)

        if compute_hidden_grad:
            assert hidden_grad is not None
            if not has_hidden_acc:
                torch.mm(tail_dlogits, weight_tail, out=hidden_grad)
            else:
                hidden_grad.addmm_(tail_dlogits, weight_tail)
        if compute_weight_grad:
            assert weight_grad is not None
            torch.mm(
                tail_dlogits.transpose(0, 1),
                hidden,
                out=weight_grad[aligned_vocab:],
            )

    return hidden_grad, weight_grad


class _LinearCrossEntropyMLU(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        weight: torch.Tensor,
        labels: torch.Tensor,
        temperature: float,
        dist_process_group: dist.ProcessGroup | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        original_hidden_shape = hidden.shape
        hidden = hidden.reshape(-1, hidden.shape[-1]).contiguous()
        weight = weight.contiguous()
        labels = labels.reshape(-1).contiguous()
        log_probs, entropy, lse, mean_logit = _forward_token_stats(
            hidden,
            weight,
            labels,
            temperature,
            dist_process_group,
        )
        ctx.save_for_backward(hidden, weight, labels, lse, mean_logit)
        ctx.original_hidden_shape = original_hidden_shape
        ctx.temperature = temperature
        ctx.dist_process_group = dist_process_group
        ctx.compute_hidden_grad = ctx.needs_input_grad[0]
        ctx.compute_weight_grad = ctx.needs_input_grad[1]
        return log_probs, entropy

    @staticmethod
    def backward(
        ctx,
        grad_log_probs: torch.Tensor | None,
        grad_entropy: torch.Tensor | None,
    ):
        hidden, weight, labels, lse, mean_logit = ctx.saved_tensors
        if grad_log_probs is None:
            grad_log_probs = torch.zeros_like(lse)
        else:
            grad_log_probs = grad_log_probs.reshape(-1).float().contiguous()
        if grad_entropy is None:
            grad_entropy = torch.zeros_like(lse)
        else:
            grad_entropy = grad_entropy.reshape(-1).float().contiguous()

        hidden_grad, weight_grad = _backward_projection(
            hidden,
            weight,
            labels,
            lse,
            mean_logit,
            grad_log_probs,
            grad_entropy,
            ctx.temperature,
            ctx.dist_process_group,
            ctx.compute_hidden_grad,
            ctx.compute_weight_grad,
        )
        if hidden_grad is not None:
            hidden_grad = hidden_grad.to(hidden.dtype).view(ctx.original_hidden_shape)
        if weight_grad is not None:
            weight_grad = weight_grad.to(weight.dtype)
        return hidden_grad, weight_grad, None, None, None


def _validate_inputs(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: float,
    reduction: str,
    dist_process_group: dist.ProcessGroup | None,
) -> None:
    if (
        not isinstance(temperature, (int, float))
        or not math.isfinite(temperature)
        or temperature <= 0
    ):
        raise ValueError(
            f"temperature must be a finite positive float, got {temperature!r}"
        )
    if reduction not in ("none", "sum", "mean"):
        raise ValueError(
            f"Invalid reduction: {reduction!r}; choose from none, sum, mean"
        )
    assert hidden.ndim >= 2 and weight.ndim == 2
    assert labels.shape == hidden.shape[:-1]
    assert hidden.shape[-1] == weight.shape[1]
    assert hidden.dtype == weight.dtype
    _dtype_name(hidden.dtype)
    assert hidden.shape[-1] % 64 == 0, "hidden_size must be a multiple of 64 on MLU590"
    assert weight.shape[0] > 0
    assert labels.dtype in (torch.long, torch.int32)
    assert hidden.device.type != "cpu"
    assert hidden.device == weight.device == labels.device
    assert dist_process_group is None or dist.is_initialized()


def linear_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    temperature: typing.Optional[float] = 1.0,
    reduction: typing.Optional[str] = "none",
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    return_entropy: bool = False,
):
    """Compute fused linear cross-entropy with optional token entropy on MLU590."""
    assert temperature is not None
    assert reduction is not None
    reduction = reduction.lower()
    _validate_inputs(
        hidden,
        weight,
        labels,
        float(temperature),
        reduction,
        dist_process_group,
    )
    if labels.numel() == 0:
        zero = (
            hidden.reshape(-1)[:0].sum().float() * 0
            + weight.reshape(-1)[:1].sum().float() * 0
        )
        loss = hidden[..., 0].float() * 0 + zero
        entropy = loss
        if reduction == "sum":
            loss = loss.sum()
        elif reduction == "mean":
            loss = loss.mean()
        if return_entropy:
            return loss, entropy.view(labels.shape)
        return loss

    log_probs, entropy = _LinearCrossEntropyMLU.apply(
        hidden,
        weight,
        labels,
        float(temperature),
        dist_process_group,
    )
    loss = -log_probs
    if reduction == "sum":
        loss = loss.sum()
    elif reduction == "mean":
        loss = loss.mean()
    else:
        loss = loss.view(labels.shape)

    if return_entropy:
        return loss, entropy.view(labels.shape)
    return loss


def _can_use_fused_linear_ce_mlu(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
) -> bool:
    """Return True when ``lm_head`` + ``F.cross_entropy`` can safely use MLU TileLang."""
    if not isinstance(lm_head, nn.Linear) or lm_head.bias is not None:
        return False
    if (
        lm_head._forward_pre_hooks
        or lm_head._forward_hooks
        or lm_head._backward_hooks
        or getattr(lm_head, "_full_backward_pre_hooks", None)
        or getattr(lm_head, "_full_backward_hooks", None)
    ):
        return False
    weight = lm_head.weight
    if hasattr(weight, "_local_tensor"):
        return False
    return (
        hidden.ndim >= 2
        and labels.shape == hidden.shape[:-1]
        and hidden.device.type == "mlu"
        and weight.device == hidden.device
        and labels.device == hidden.device
        and hidden.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == hidden.dtype
        and labels.dtype in (torch.long, torch.int32)
        and hidden.shape[-1] == weight.shape[1]
        and hidden.shape[-1] % 64 == 0
        and weight.shape[0] > 0
    )


def fused_linear_cross_entropy_mlu(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    labels: torch.Tensor,
    *,
    ignore_index: int = -100,
    temperature: float = 1.0,
    reduction: str = "none",
    dist_process_group: typing.Optional[dist.ProcessGroup] = None,
    return_entropy: bool = False,
):
    """Drop-in fused ``lm_head`` + ``F.cross_entropy`` on MLU590 with eager fallback.

    Falls back cleanly to ``F.cross_entropy(lm_head(hidden), labels, ...)`` when
    ``lm_head`` has bias/hooks/sharded DTensor weights or inputs do not satisfy
    the MLU TileLang preconditions.
    """
    if not _can_use_fused_linear_ce_mlu(hidden, lm_head, labels):
        logits = lm_head(hidden)
        if temperature != 1.0:
            logits = logits / temperature
        flat_logits = logits.reshape(-1, logits.shape[-1])
        flat_labels = labels.reshape(-1)
        loss = F.cross_entropy(
            flat_logits,
            flat_labels,
            ignore_index=ignore_index,
            reduction=reduction,
        )
        if reduction == "none":
            loss = loss.view(labels.shape)
        if return_entropy:
            logits_f = flat_logits.float()
            lse = torch.logsumexp(logits_f, dim=-1)
            probs = torch.softmax(logits_f, dim=-1)
            entropy = (lse - (probs * logits_f).sum(dim=-1)).view(labels.shape)
            return loss, entropy
        return loss

    valid_mask = labels != ignore_index
    safe_labels = labels.masked_fill(~valid_mask, 0)
    out = linear_cross_entropy(
        hidden,
        lm_head.weight,
        safe_labels,
        temperature=temperature,
        reduction="none",
        dist_process_group=dist_process_group,
        return_entropy=return_entropy,
    )
    if return_entropy:
        loss, entropy = out
    else:
        loss = out
        entropy = None

    loss = loss.masked_fill(~valid_mask, 0.0)
    reduction_l = reduction.lower()
    if reduction_l == "sum":
        loss = loss.sum()
    elif reduction_l == "mean":
        loss = loss.sum() / valid_mask.sum().to(loss.dtype)

    if return_entropy:
        assert entropy is not None
        return loss, entropy.masked_fill(~valid_mask, 0.0)
    return loss


__all__ = [
    "linear_cross_entropy",
    "fused_linear_cross_entropy_mlu",
]


def main() -> None:
    """Run accuracy verification and fwd/bwd benchmark on MLU590."""
    torch.manual_seed(42)
    device = "mlu"

    def _torch_ref(h: torch.Tensor, w: torch.Tensor, labels: torch.Tensor, temp: float):
        logits = F.linear(h.float(), w.float()) / temp
        lse = torch.logsumexp(logits, dim=-1)
        probs = torch.softmax(logits, dim=-1)
        mean_logit = (probs * logits).sum(dim=-1)
        target = logits.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        return lse - target, lse - mean_logit

    print("=== Accuracy Verification (TileLang MLU590 fused_linear_ce) ===")
    for num_tokens, hidden_size, vocab_size, dtype in (
        (512, 4096, 8192, torch.bfloat16),
        (512, 4096, 8300, torch.bfloat16),
        (137, 4096, 2100, torch.bfloat16),
        (512, 4096, 8192, torch.float16),
    ):
        h = torch.randn(num_tokens, hidden_size, device=device, dtype=dtype, requires_grad=True)
        w = (torch.randn(vocab_size, hidden_size, device=device, dtype=dtype) / hidden_size**0.5).requires_grad_()
        y = torch.randint(0, vocab_size, (num_tokens,), device=device)

        loss_tl, ent_tl = linear_cross_entropy(h, w, y, temperature=1.7, reduction="none", return_entropy=True)
        (loss_tl.mean() + 0.01 * ent_tl.mean()).backward()
        gh_tl, gw_tl = h.grad.detach().clone(), w.grad.detach().clone()

        h_ref = h.detach().clone().requires_grad_(True)
        w_ref = w.detach().clone().requires_grad_(True)
        loss_ref, ent_ref = _torch_ref(h_ref, w_ref, y, 1.7)
        (loss_ref.mean() + 0.01 * ent_ref.mean()).backward()

        loss_err = (loss_tl - loss_ref).abs().max().item()
        ent_err = (ent_tl - ent_ref).abs().max().item()
        gh_cos = F.cosine_similarity(gh_tl.float().flatten(), h_ref.grad.float().flatten(), dim=0).item()
        gw_cos = F.cosine_similarity(gw_tl.float().flatten(), w_ref.grad.float().flatten(), dim=0).item()
        print(
            f"  N={num_tokens:4d} H={hidden_size} V={vocab_size:6d} {str(dtype):14s} | "
            f"loss_err={loss_err:.2e} ent_err={ent_err:.2e} cos=({gh_cos:.6f}, {gw_cos:.6f})"
        )

    print("\n=== Benchmark (H=4096, V=129280, T=1.7, bf16) ===")

    def _bench(fn, warmup: int = 3, iters: int = 8) -> float:
        for _ in range(warmup):
            fn()
        torch.mlu.synchronize()
        s = torch.mlu.Event(enable_timing=True)
        e = torch.mlu.Event(enable_timing=True)
        ts = []
        for _ in range(iters):
            s.record()
            fn()
            e.record()
            torch.mlu.synchronize()
            ts.append(s.elapsed_time(e))
        return sorted(ts)[len(ts) // 2]

    hidden_size, vocab_size, temp = 4096, 129280, 1.7
    w_base = torch.randn(vocab_size, hidden_size, device=device, dtype=torch.bfloat16) / hidden_size**0.5
    for num_tokens in (512, 2048):
        h = torch.randn(num_tokens, hidden_size, device=device, dtype=torch.bfloat16, requires_grad=True)
        w = w_base.detach().clone().requires_grad_(True)
        y = torch.randint(0, vocab_size, (num_tokens,), device=device)

        def _fwd():
            with torch.no_grad():
                return linear_cross_entropy(h, w, y, temperature=temp, reduction="none", return_entropy=True)

        def _full():
            h.grad = None
            w.grad = None
            loss, ent = linear_cross_entropy(h, w, y, temperature=temp, reduction="none", return_entropy=True)
            (loss.mean() + 0.01 * ent.mean()).backward()

        t_fwd = _bench(_fwd)
        t_full = _bench(_full)
        flops_1 = 2 * num_tokens * hidden_size * vocab_size
        print(
            f"  N={num_tokens:4d} | fwd={t_fwd:6.3f} ms ({flops_1 / t_fwd / 1e9:6.2f} TF) | "
            f"full={t_full:6.3f} ms ({4 * flops_1 / t_full / 1e9:6.2f} TF)"
        )


if __name__ == "__main__":
    main()
