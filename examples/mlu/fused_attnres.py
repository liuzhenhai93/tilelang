"""Fused AttnRes stage-1 v3: CAT-FREE + FUSED DEPTH SOFTMAX + DYNAMIC-SEQ
(pad-free: any s_len >= B runs on ONE compiled kernel; the clamped
tile window overlaps the tail and the per-token outputs are idempotent).

v2 read the depth sources directly (blocks / partial / extras as
separate args) and emitted dot/sq panels (n_tot, s, CO) whose column 0
the torch chain turned into logits = dot/sqrt(sq/d+eps) and a softmax
over the DEPTH axis n. v3 folds that epilogue into the kernel:

  - each phase still runs the conv per row, but now ALSO extracts
    column 0 (transpose + row move, 2 small ops) into a per-tile stash
    panel (MAXN x b); one 64B-segment 2D store per tile flushes it;
  - after both phases a per-tile softmax pass (all panel ops on
    <= MAXN*b elems): reload the compact dot/sq, mask the dummy rows
    to -1e30 via the FLAG panel (cycle broadcast), lg = dot*rsqrt(
    sq/d+eps), per-token max = pool_max(m=b, w=n_tot), exp2, per-token
    sum = pool_sum, recip, cycle_mul -> ws (n_tot, s) f32;
  - outputs shrink 512 B/token/row (dot+sq, CO-wide) to 3x4 B (ws, dot,
    sq compact) -- ~100x less GDRAM output traffic, and the torch
    div/rsqrt/softmax disappears.

The weighted sum (mixed = sum_n ws[n]*values[n]) stays in torch ON
PURPOSE: fusing it needs a per-row (b, d) f32 accumulation ~ 1.5 MB of
NRAM traffic per (row, tile) -- more MOVE time than the torch bmm it
would replace (the values re-read is GDRAM-side and bandwidth-bound).

Autograd: forward returns ws (n, s) (the n real rows; the 3 padding
rows are masked to zero weight). backward: softmax backward over n
(dlogits = ws*(gws - sum gws*ws)) + the logit chain (ddot = dlogits*r,
dsq = -dlogits*dot*r^3/(2d)) + the v2 reduction backward.
"""

import math
import time

import torch

import tilelang
import tilelang.mlu.language as T

CO = 64          # conv output channels (0 = dot, 1 = sq; reshape needs %64)
B = 32           # tokens per tile
MAXN = 32        # max depth rows (n_tot = n_blk + 3 <= MAXN)
LOG2E = 1.4426950408889634
EPS = 1e-6


@tilelang.jit(target="mlu")
def attnres_logits(BLOCKS, PARTIAL, EX1, EX2, NW, PW, FLAGC,
                   OUT_WS, OUT_DOT, OUT_SQ,
                   d: int = 2048, tokens_per_task: int = B, grid: int = 32):
    s_len = T.dynamic("s_len")
    n_blk = T.dynamic("n_blk")       # completed-block depth rows (runtime)
    n_tot = T.dynamic("n_tot")       # = n_blk + 3 (caller contract)
    co = CO
    b = tokens_per_task
    nb = n_tot * b                   # elems of the per-tile stash panels
    # padded count: a multiple of 64 (the NFU granule) -- the pad lanes
    # are forced to -1e30 after the mask, so any rounding-up is harmless
    nbp = ((nb + 63) // 64) * 64

    BLOCKS: T.Tensor[[n_blk, s_len, d], torch.bfloat16]
    PARTIAL: T.Tensor[[s_len, d], torch.bfloat16]
    EX1: T.Tensor[[s_len, d], torch.bfloat16]     # may be a zero dummy
    EX2: T.Tensor[[s_len, d], torch.bfloat16]
    NW: T.Tensor[[d], torch.bfloat16]             # RMSNorm affine weight
    PW: T.Tensor[[d], torch.bfloat16]             # (1,D) projection weight
    FLAGC: T.Tensor[[n_tot, b], "float32"]            # row-repeated flag
    OUT_WS: T.Tensor[[n_tot, s_len], torch.float32]
    OUT_DOT: T.Tensor[[n_tot, s_len], torch.float32]
    OUT_SQ: T.Tensor[[n_tot, s_len], torch.float32]

    tiles = (s_len + b - 1) // b    # ANY s_len: the clamped window keeps
    # every tile in-bounds and the tail tile overlaps the previous one;
    # the per-token outputs are idempotent, so the overlap is free
    base_tiles = tiles // grid
    rem_tiles = tiles % grid

    with T.Kernel(grid) as bx:
        t_start = bx * base_tiles + T.min(bx, rem_tiles)
        t_cnt = base_tiles + T.if_then_else(bx < rem_tiles, 1, 0)

        # Single WRAM filter packs BOTH rows: row 0 = nw*pw (dot), row 1 = 1.0
        # (sq). After reshape_filter, wf (64*d bf16 = 256 KiB) is dead and is
        # reused as two 128 KiB slots: asq = wf[0:b*d] (v^2) and slot1 =
        # wf[b*d:2*b*d] (ping-pong DMA buffer paired with slot0 = a0).
        wf = T.alloc_fragment((co * d,), torch.bfloat16)
        w_wram = T.alloc_wram((co, d), torch.bfloat16)
        a0 = T.alloc_fragment((b * d,), torch.bfloat16)
        od = T.alloc_fragment((b, co), "float32")
        os_ = T.alloc_fragment((b, co), "float32")
        colt = T.alloc_fragment((co * b,), "float32")    # transpose scratch
        dotp = T.alloc_fragment((MAXN * b,), "float32")  # per-tile dot
        sqp = T.alloc_fragment((MAXN * b,), "float32")   # per-tile sq
        negm = T.alloc_fragment((MAXN * b,), "float32")  # (1-flagc)*(-1e30)
        flagc = T.alloc_fragment((MAXN * b,), "float32")
        mp = T.alloc_fragment((64,), "float32")          # per-token max
        ss = T.alloc_fragment((64,), "float32")          # per-token sum
        nw = T.alloc_fragment((d,), torch.bfloat16)
        pw = T.alloc_fragment((d,), torch.bfloat16)

        # Build shared 2-row WRAM filter ONCE (row 0 = nw*pw, row 1 = 1.0)
        T.copy(NW, nw)
        T.copy(PW, pw)
        T.sync_queue_pair("move", "io")
        T.bang.mul(wf[0:d], nw, pw, d)
        T.fill(wf[d:2 * d], 1.0)
        T.sync("move")
        T.conv.reshape_filter(w_wram, wf, co, d)
        T.sync("move")

        # Load FLAGC and precompute negm = (1 - flagc) * (-1e30) ONCE
        T.fill(negm, 1.0)
        T.bang.memcpy(flagc[0:nb], FLAGC[:, :], nb * 4, "GDRAM2NRAM")
        T.sync_queue_pair("move", "io")
        T.fill(flagc[nb:nbp], 0.0)
        T.bang.sub(negm[0:nbp], negm[0:nbp], flagc[0:nbp], nbp)
        T.bang.mul_scalar(negm[0:nbp], negm[0:nbp], -1.0e30, nbp)
        T.fill(dotp, 0.0)
        T.fill(sqp, 0.0)

        n_pairs = n_blk // 2
        has_odd = n_blk % 2

        # ---------- single-pass fused dot + sq + in-NRAM softmax ----------
        for t in T.serial(t_cnt):
            t0 = T.min((t_start + t) * b, s_len - b)

            # Prologue: prefetch BLOCKS[0] into slot0 (a0)
            T.bang.memcpy_async(a0, BLOCKS[0, t0:t0 + b, :], b * d * 2,
                                "GDRAM2NRAM")

            # Ping-pong over pairs of BLOCKS rows: IO prefetch of next row
            # overlaps TFU conv(od) + Move mul(asq) + TFU conv(os_) + Move
            # transpose/move_at of current row.
            # wf[0:b*d] = asq (v^2), wf[b*d:2*b*d] = slot1 (ping-pong DMA)
            for p in T.serial(n_pairs):
                r0 = p * 2
                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.bang.memcpy_async(wf[b * d:2 * b * d],
                                    BLOCKS[r0 + 1, t0:t0 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, a0, w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], a0, a0, b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, r0 * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, r0 * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                if r0 + 2 < n_blk:
                    T.bang.memcpy_async(a0, BLOCKS[r0 + 2, t0:t0 + b, :],
                                        b * d * 2, "GDRAM2NRAM")
                else:
                    T.bang.memcpy_async(a0, PARTIAL[t0:t0 + b, :],
                                        b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, wf[b * d:2 * b * d], w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], wf[b * d:2 * b * d],
                           wf[b * d:2 * b * d], b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, (r0 + 1) * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, (r0 + 1) * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

            # Tail BLOCKS row (if n_blk is odd) + PARTIAL + EX1 + EX2
            if has_odd == 1:
                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.bang.memcpy_async(wf[b * d:2 * b * d],
                                    PARTIAL[t0:t0 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, a0, w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], a0, a0, b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, (n_blk - 1) * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, (n_blk - 1) * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.bang.memcpy_async(a0, EX1[t0:t0 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, wf[b * d:2 * b * d], w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], wf[b * d:2 * b * d],
                           wf[b * d:2 * b * d], b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, n_blk * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, n_blk * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.bang.memcpy_async(wf[b * d:2 * b * d],
                                    EX2[t0:t0 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, a0, w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], a0, a0, b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, (n_blk + 1) * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, (n_blk + 1) * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.conv.matmul(od, wf[b * d:2 * b * d], w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], wf[b * d:2 * b * d],
                           wf[b * d:2 * b * d], b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, (n_blk + 2) * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, (n_blk + 2) * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")
            else:
                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.bang.memcpy_async(wf[b * d:2 * b * d],
                                    EX1[t0:t0 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, a0, w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], a0, a0, b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, n_blk * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, n_blk * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.bang.memcpy_async(a0, EX2[t0:t0 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.conv.matmul(od, wf[b * d:2 * b * d], w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], wf[b * d:2 * b * d],
                           wf[b * d:2 * b * d], b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, (n_blk + 1) * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, (n_blk + 1) * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

                T.sync_queue_pair("compute", "io")
                T.sync_queue_pair("move", "io")
                T.conv.matmul(od, a0, w_wram, d, b, co)
                T.bang.mul(wf[0:b * d], a0, a0, b * d)
                T.sync_queue_pair("compute", "move")
                T.conv.matmul(os_, wf[0:b * d], w_wram, d, b, co)
                T.sync_queue_pair("move", "compute")
                T.bang.transpose(colt, od, b, co)
                T.bang.move_at(dotp, (n_blk + 2) * b, colt[0:b], b * 4)
                T.bang.transpose(colt, os_, b, co)
                T.bang.move_at(sqp, (n_blk + 2) * b, colt[b:2 * b], b * 4)
                T.sync_queue_pair("compute", "move")
                T.sync_queue_pair("io", "compute")

            # Flush raw dot/sq for backward while keeping them resident in NRAM
            T.sync_queue_pair("io", "move")
            T.bang.store_2d(OUT_DOT, dotp, t0, b * 4, s_len * 4, b * 4,
                            n_tot)
            T.bang.store_2d(OUT_SQ, sqp, t0, b * 4, s_len * 4, b * 4,
                            n_tot)

            # In-NRAM depth softmax (zero OUT_DOT/OUT_SQ GDRAM reload!)
            T.fill(sqp[nb:nbp], 0.0)
            T.bang.mul_scalar(sqp[0:nbp], sqp[0:nbp], 1.0 / d, nbp)
            T.bang.add_scalar(sqp[0:nbp], sqp[0:nbp], EPS, nbp)
            T.bang.rsqrt(sqp[0:nbp], sqp[0:nbp], nbp)
            T.bang.mul(dotp[0:nbp], dotp[0:nbp], sqp[0:nbp], nbp)
            T.bang.mul(dotp[0:nbp], dotp[0:nbp], flagc[0:nbp], nbp)
            T.bang.add(dotp[0:nbp], dotp[0:nbp], negm[0:nbp], nbp)
            T.fill(dotp[nb:nbp], -1.0e30)
            T.bang.pool_max(mp[0:b], dotp[0:nbp], b, n_tot, 1, n_tot,
                            1, 1, 1, 1)
            T.bang.cycle_sub(dotp[0:nbp], dotp[0:nbp], mp[0:b], nbp, b)
            T.bang.mul_scalar(dotp[0:nbp], dotp[0:nbp], LOG2E, nbp)
            T.bang.pow2(dotp[0:nbp], dotp[0:nbp], nbp)
            T.bang.pool_sum(ss[0:b], dotp[0:nbp], b, n_tot)
            T.bang.recip(ss[0:b], ss[0:b], b)
            T.bang.cycle_mul(dotp[0:nbp], dotp[0:nbp], ss[0:b], nbp, b)
            T.sync("move")
            T.bang.store_2d(OUT_WS, dotp, t0, b * 4, s_len * 4, b * 4,
                            n_tot)


_FLAGC_CACHE = {}


def _flagc_tile(n, device):
    """The host-built row-repeated flag panel ((n_tot, B) = (n+3, B)):
    rows < n are 1.0 (real), rows n..n+2 are 0.0 (the zero dummies the
    Function pads with) -- the kernel's mask turns them into -1e30.
    Static per microbatch."""
    key = (n, str(device))
    f = _FLAGC_CACHE.get(key)
    if f is None:
        row = torch.zeros(n + 3, device=device, dtype=torch.float32)
        row[:n] = 1.0
        f = row.unsqueeze(1).expand(n + 3, B).reshape(n + 3, B).contiguous()
        _FLAGC_CACHE[key] = f
    return f


@tilelang.jit(target="mlu")
def attnres_bwd(VALUES, DDOT, DSQ2, W_EFF, GRAD_V, PARTIAL_GW,
                d: int = 2048, b: int = 16, grid: int = 32):
    """Fused single-pass reduction backward:
      grad_v[r, :] = dsq2[r] * values[r, :] + ddot[r] * w_eff[:]
      partial_gw[bx, :] = sum_{r in bx} ddot[r] * values[r, :]  (f32 accum)

    Reads VALUES once and writes GRAD_V once with full-duplex double-buffered
    async DMA (simultaneous GDRAM2NRAM prefetch + NRAM2GDRAM flush overlapping
    vector Move), cutting backward HBM traffic from 3.32 GB to 1.33 GB.
    """
    n_rows = T.dynamic("n_rows")

    VALUES: T.Tensor[[n_rows, d], torch.bfloat16]
    DDOT: T.Tensor[[n_rows], torch.bfloat16]
    DSQ2: T.Tensor[[n_rows], torch.bfloat16]
    W_EFF: T.Tensor[[d], torch.bfloat16]
    GRAD_V: T.Tensor[[n_rows, d], torch.bfloat16]
    PARTIAL_GW: T.Tensor[[grid, d], torch.float32]

    base_rows = n_rows // grid
    rem_rows = n_rows % grid

    with T.Kernel(grid) as bx:
        row_start = bx * base_rows + T.min(bx, rem_rows)
        my_rows = base_rows + T.if_then_else(bx < rem_rows, 1, 0)
        n_full = my_rows // b
        tail = my_rows % b
        n_pairs = n_full // 2
        has_odd = n_full % 2

        v0 = T.alloc_fragment((b * d,), torch.bfloat16)
        v1 = T.alloc_fragment((b * d,), torch.bfloat16)
        gv0 = T.alloc_fragment((b * d,), torch.bfloat16)
        gv1 = T.alloc_fragment((b * d,), torch.bfloat16)
        dd0 = T.alloc_fragment((b,), torch.bfloat16)
        dd1 = T.alloc_fragment((b,), torch.bfloat16)
        ds0 = T.alloc_fragment((b,), torch.bfloat16)
        ds1 = T.alloc_fragment((b,), torch.bfloat16)
        w_b = T.alloc_fragment((d,), torch.bfloat16)
        tmp_b = T.alloc_fragment((d,), torch.bfloat16)
        tmp_f = T.alloc_fragment((d,), "float32")
        gw_acc = T.alloc_fragment((d,), "float32")

        T.bang.memcpy(w_b, W_EFF[:], d * 2, "GDRAM2NRAM")
        T.fill(gw_acc, 0.0)
        T.sync_queue_pair("move", "io")

        if n_full > 0:
            T.bang.memcpy_async(v0, VALUES[row_start:row_start + b, :],
                                b * d * 2, "GDRAM2NRAM")
            T.bang.memcpy_async(dd0, DDOT[row_start:row_start + b],
                                b * 2, "GDRAM2NRAM")
            T.bang.memcpy_async(ds0, DSQ2[row_start:row_start + b],
                                b * 2, "GDRAM2NRAM")

            for p in T.serial(n_pairs):
                r0 = row_start + (p * 2) * b
                r1 = r0 + b
                T.sync("io")
                if p > 0:
                    T.bang.memcpy_async(GRAD_V[r0 - b:r0, :], gv1,
                                        b * d * 2, "NRAM2GDRAM")
                T.bang.memcpy_async(v1, VALUES[r1:r1 + b, :],
                                    b * d * 2, "GDRAM2NRAM")
                T.bang.memcpy_async(dd1, DDOT[r1:r1 + b],
                                    b * 2, "GDRAM2NRAM")
                T.bang.memcpy_async(ds1, DSQ2[r1:r1 + b],
                                    b * 2, "GDRAM2NRAM")
                for i in T.serial(b):
                    T.bang.mul_scalar(gv0[i * d:(i + 1) * d],
                                      v0[i * d:(i + 1) * d], ds0[i], d)
                    T.bang.mul_scalar(tmp_b, w_b, dd0[i], d)
                    T.bang.add(gv0[i * d:(i + 1) * d],
                               gv0[i * d:(i + 1) * d], tmp_b, d)
                    T.bang.mul_scalar(tmp_b, v0[i * d:(i + 1) * d],
                                      dd0[i], d)
                    T.bang.bfloat162float(tmp_f, tmp_b, d)
                    T.bang.add(gw_acc, gw_acc, tmp_f, d)
                T.sync_queue_pair("io", "move")

                T.sync("io")
                T.bang.memcpy_async(GRAD_V[r0:r1, :], gv0,
                                    b * d * 2, "NRAM2GDRAM")
                if p * 2 + 2 < n_full:
                    T.bang.memcpy_async(v0, VALUES[r1 + b:r1 + 2 * b, :],
                                        b * d * 2, "GDRAM2NRAM")
                    T.bang.memcpy_async(dd0, DDOT[r1 + b:r1 + 2 * b],
                                        b * 2, "GDRAM2NRAM")
                    T.bang.memcpy_async(ds0, DSQ2[r1 + b:r1 + 2 * b],
                                        b * 2, "GDRAM2NRAM")
                for i in T.serial(b):
                    T.bang.mul_scalar(gv1[i * d:(i + 1) * d],
                                      v1[i * d:(i + 1) * d], ds1[i], d)
                    T.bang.mul_scalar(tmp_b, w_b, dd1[i], d)
                    T.bang.add(gv1[i * d:(i + 1) * d],
                               gv1[i * d:(i + 1) * d], tmp_b, d)
                    T.bang.mul_scalar(tmp_b, v1[i * d:(i + 1) * d],
                                      dd1[i], d)
                    T.bang.bfloat162float(tmp_f, tmp_b, d)
                    T.bang.add(gw_acc, gw_acc, tmp_f, d)
                T.sync_queue_pair("io", "move")

            r_last = row_start + (n_full - 1) * b
            if has_odd == 1:
                T.sync("io")
                if n_pairs > 0:
                    T.bang.memcpy_async(GRAD_V[r_last - b:r_last, :], gv1,
                                        b * d * 2, "NRAM2GDRAM")
                for i in T.serial(b):
                    T.bang.mul_scalar(gv0[i * d:(i + 1) * d],
                                      v0[i * d:(i + 1) * d], ds0[i], d)
                    T.bang.mul_scalar(tmp_b, w_b, dd0[i], d)
                    T.bang.add(gv0[i * d:(i + 1) * d],
                               gv0[i * d:(i + 1) * d], tmp_b, d)
                    T.bang.mul_scalar(tmp_b, v0[i * d:(i + 1) * d],
                                      dd0[i], d)
                    T.bang.bfloat162float(tmp_f, tmp_b, d)
                    T.bang.add(gw_acc, gw_acc, tmp_f, d)
                T.sync_queue_pair("io", "move")
                T.bang.memcpy_async(GRAD_V[r_last:r_last + b, :], gv0,
                                    b * d * 2, "NRAM2GDRAM")
                T.sync("io")
            else:
                T.sync("io")
                T.bang.memcpy_async(GRAD_V[r_last:r_last + b, :], gv1,
                                    b * d * 2, "NRAM2GDRAM")
                T.sync("io")

        if tail > 0:
            r_tail = row_start + n_full * b
            T.bang.memcpy(v0, VALUES[r_tail:r_tail + tail, :],
                          tail * d * 2, "GDRAM2NRAM")
            T.bang.memcpy(dd0, DDOT[r_tail:r_tail + tail],
                          tail * 2, "GDRAM2NRAM")
            T.bang.memcpy(ds0, DSQ2[r_tail:r_tail + tail],
                          tail * 2, "GDRAM2NRAM")
            T.sync("io")
            for i in T.serial(tail):
                T.bang.mul_scalar(gv0[i * d:(i + 1) * d],
                                  v0[i * d:(i + 1) * d], ds0[i], d)
                T.bang.mul_scalar(tmp_b, w_b, dd0[i], d)
                T.bang.add(gv0[i * d:(i + 1) * d],
                           gv0[i * d:(i + 1) * d], tmp_b, d)
                T.bang.mul_scalar(tmp_b, v0[i * d:(i + 1) * d], dd0[i], d)
                T.bang.bfloat162float(tmp_f, tmp_b, d)
                T.bang.add(gw_acc, gw_acc, tmp_f, d)
            T.sync_queue_pair("io", "move")
            T.bang.memcpy(GRAD_V[r_tail:r_tail + tail, :], gv0,
                          tail * d * 2, "NRAM2GDRAM")

        T.sync_queue_pair("io", "move")
        T.bang.memcpy(PARTIAL_GW[bx, :], gw_acc, d * 4, "NRAM2GDRAM")


class AttnResLogitsFn(torch.autograd.Function):
    """Differentiable wrapper around attnres_logits (v3, fused softmax).

    forward(values [N, T, D] bf16, nw [D], pw [D]) -> ws [N, T] f32:
      ws = softmax_n(dot/sqrt(sq/d+eps)) over the depth axis, fused
      in-kernel; the 3 padding rows are masked to zero weight via FLAG.
    backward: softmax backward over n (dlogits = ws*(gws - sum gws*ws))
      + the logit chain (ddot = dlogits*r; dsq = -dlogits*dot*r^3/(2d))
      + fused single-pass TileLang backward kernel (grad_v + grad_w_eff).
    """

    @staticmethod
    def forward(ctx, values, nw, pw):
        n, t, d = values.shape
        assert n + 3 <= MAXN, f"depth {n}+3 exceeds MAXN {MAXN}"
        assert t >= B, f"seq {t} < tile size {B}: pad at the call site"
        ws_f = torch.empty(n + 3, t, device=values.device,
                           dtype=torch.float32)
        dot_f = torch.empty(n + 3, t, device=values.device,
                            dtype=torch.float32)
        sq_f = torch.empty(n + 3, t, device=values.device,
                           dtype=torch.float32)
        flagc = _flagc_tile(n, values.device)
        attnres_logits(values, partial_dummy(values), partial_dummy(values),
                       partial_dummy(values), nw, pw, flagc,
                       ws_f, dot_f, sq_f, d=d, n_blk=n, n_tot=n + 3)
        ctx.save_for_backward(values, nw, pw, ws_f[:n], dot_f[:n], sq_f[:n])
        return ws_f[:n]

    @staticmethod
    def backward(ctx, gws):
        values, nw, pw, ws, dot, sq = ctx.saved_tensors
        n, t, d = values.shape
        # softmax backward over the depth axis
        s1 = (gws * ws).sum(0, keepdim=True)
        dlogits = ws * (gws - s1)
        # logit chain: lg = dot * r, r = (sq/d+eps)^-1/2
        r = torch.rsqrt(sq.float() / d + EPS)
        ddot_b = (dlogits * r).to(values.dtype).contiguous().reshape(-1)
        dsq2_b = (dlogits * dot.float() * (-1.0) * r * r * r / d
                  ).to(values.dtype).contiguous().reshape(-1)
        w_eff = (nw * pw).contiguous()
        val_2d = values.contiguous().reshape(-1, d)
        grad_v_2d = torch.empty_like(val_2d)
        partial_gw = torch.empty(32, d, device=values.device,
                                 dtype=torch.float32)
        attnres_bwd(val_2d, ddot_b, dsq2_b, w_eff, grad_v_2d, partial_gw,
                    d=d, n_rows=n * t)
        grad_w_eff = partial_gw.sum(0).to(values.dtype)
        grad_nw = grad_w_eff * pw
        grad_pw = grad_w_eff * nw
        return grad_v_2d.reshape(n, t, d), grad_nw, grad_pw


def partial_dummy(values):
    """v3's kernel takes BLOCKS/PARTIAL/EX1/EX2 as separate args; the
    Function form passes the pre-assembled values as BLOCKS and zero
    single-row dummies for the other three (masked to zero weight via
    FLAG -- the kernel's dummy rows contribute nothing)."""
    return torch.zeros(values.shape[1], values.shape[2],
                       device=values.device, dtype=values.dtype)


def fused_attnres_autograd(values, nw, pw):
    return AttnResLogitsFn.apply(values, nw, pw)


def main() -> None:
    torch.manual_seed(0)
    d = 2048
    weight = torch.randn(1, d, device="mlu", dtype=torch.bfloat16)
    w_eff = weight.reshape(-1)          # = nw*pw (the folded coefficient)
    nw = w_eff.clone()                  # the test folds into nw; pw = ones
    pw = torch.ones(d, device="mlu", dtype=torch.bfloat16)
    eps = EPS

    def block_attn_ref(values, weight):
        normed = torch.nn.functional.rms_norm(values.float(), (d,), None, eps)
        logits = torch.nn.functional.linear(normed, weight.float())
        ws = torch.softmax(logits.squeeze(-1), dim=0, dtype=torch.float32)
        return ws, (ws.unsqueeze(-1) * values).sum(0).to(values.dtype)

    # gen-like: real partial + 2 real extras; und-like: zero dummies whose
    # rows the kernel masks to zero weight via FLAG
    for (n_blk, s, with_ex) in ((4, 1024, True), (11, 14720, True),
                                (4, 1024, False), (8, 14720, False)):
        values = torch.randn(n_blk, s, d, device="mlu", dtype=torch.bfloat16)
        partial = torch.randn(s, d, device="mlu", dtype=torch.bfloat16)
        ex1 = torch.randn(s, d, device="mlu", dtype=torch.bfloat16) if with_ex \
            else torch.zeros(s, d, device="mlu", dtype=torch.bfloat16)
        ex2 = torch.randn(s, d, device="mlu", dtype=torch.bfloat16) if with_ex \
            else torch.zeros(s, d, device="mlu", dtype=torch.bfloat16)
        n_tot = n_blk + 3
        # gen-like: all n_tot rows real; und-like: the ex rows are zero
        # dummies excluded from the softmax (real rows = n_blk + 1)
        row = torch.ones(n_tot, device="mlu", dtype=torch.float32)
        if not with_ex:
            row[n_blk + 1:] = 0.0
        flagc = row.unsqueeze(1).expand(n_tot, B).reshape(
            n_tot, B).contiguous()
        ws_f = torch.zeros(n_tot, s, device="mlu", dtype=torch.float32)
        dot_f = torch.zeros(n_tot, s, device="mlu", dtype=torch.float32)
        sq_f = torch.zeros(n_tot, s, device="mlu", dtype=torch.float32)
        attnres_logits(values, partial, ex1, ex2, nw, pw, flagc,
                       ws_f, dot_f, sq_f, d=d, n_blk=n_blk, n_tot=n_tot)
        torch.mlu.synchronize()
        # reference: the assembled-normed-linear torch softmax
        assembled = torch.cat((values, partial.unsqueeze(0),
                               ex1.unsqueeze(0), ex2.unsqueeze(0)), dim=0)
        normed = torch.nn.functional.rms_norm(
            assembled.float(), (d,), None, eps)
        ref_logits = torch.nn.functional.linear(
            normed, weight.float()).squeeze(-1)
        if not with_ex:
            ref_logits[n_blk + 1:] = float("-inf")
        ref_ws = torch.softmax(ref_logits, dim=0, dtype=torch.float32)
        err = (ws_f - ref_ws).abs().max().item()
        n_use = n_tot if with_ex else n_blk + 1
        got = (ws_f[:n_use].unsqueeze(-1) * assembled[:n_use]).sum(0)
        _, ref_mixed = block_attn_ref(assembled[:n_use], weight)
        merr = (got.float() - ref_mixed.float()).abs().max().item()
        scale = ref_mixed.float().abs().max().item()
        print(f"{'PASS' if err <= 1e-2 and merr <= max(2e-2, scale * 2 ** -7) else 'FAIL'} "
              f"cat-free+softmax n_blk={n_blk} s={s} ex={with_ex}: "
              f"ws_err={err:.2e} mixed_err={merr:.6f} "
              f"(rel {merr / scale * 100:.3f}%)")

    # ---- autograd: the fused reduction+softmax inside the torch chain ----
    for (n_dep, s) in ((3, 1008), (11, 14700), (11, 250)):
        values = torch.randn(n_dep, s, d, device="mlu",
                             dtype=torch.bfloat16).requires_grad_(True)
        nw = torch.randn(d, device="mlu",
                         dtype=torch.bfloat16).requires_grad_(True)
        pw = torch.randn(d, device="mlu",
                         dtype=torch.bfloat16).requires_grad_(True)
        g_mixed = torch.randn(s, d, device="mlu", dtype=torch.bfloat16)

        ws = fused_attnres_autograd(values, nw, pw)
        mixed = (ws.unsqueeze(-1) * values).sum(0)
        torch.autograd.backward(mixed, g_mixed)
        torch.mlu.synchronize()

        v_r = values.detach().clone().requires_grad_(True)
        w_r = (nw.detach() * pw.detach()).requires_grad_(True)
        _, ref = block_attn_ref(v_r, w_r.reshape(1, -1))
        torch.autograd.backward(ref, g_mixed)
        torch.mlu.synchronize()

        v_t = values.detach().float().requires_grad_(True)
        w_t = (nw.detach().float() * pw.detach().float()).requires_grad_(True)
        _, ref_t = block_attn_ref(v_t, w_t.reshape(1, -1))
        torch.autograd.backward(ref_t, g_mixed.float())
        torch.mlu.synchronize()

        e_v = (values.grad.float() - v_r.grad.float()).abs().max().item()
        e_nw = (nw.grad.float() - w_r.grad.float() * pw.detach().float()).abs().max().item()
        e_pw = (pw.grad.float() - w_r.grad.float() * nw.detach().float()).abs().max().item()
        t_v = (values.grad.float() - v_t.grad.float()).abs().max().item()
        r_v = (v_r.grad.float() - v_t.grad.float()).abs().max().item()
        vs_v = max(v_r.grad.float().abs().max().item(), 1.0)
        vs_w = max(w_r.grad.float().abs().max().item(), 1.0)
        ok = (e_v <= vs_v * 2 ** -6 and e_nw <= vs_w * 2 ** -6
              and e_pw <= vs_w * 2 ** -6)   # 2 bf16 ulps of each grad's scale
        print(f"{'PASS' if ok else 'FAIL'} bwd n={n_dep} s={s}: "
              f"grad-vs-torchref v={e_v:.4f} nw={e_nw:.4f} pw={e_pw:.4f} "
              f"(vs_v={vs_v:.1f} vs_w={vs_w:.1f}) | vs-fp32truth: "
              f"fused v={t_v:.4f} | torchref v={r_v:.4f}")

    # bench: gen-like shape, fused kernel vs the torch cat+chain
    n_blk, s = 11, 14720
    values = torch.randn(n_blk, s, d, device="mlu", dtype=torch.bfloat16)
    partial = torch.randn(s, d, device="mlu", dtype=torch.bfloat16)
    ex1 = torch.randn(s, d, device="mlu", dtype=torch.bfloat16)
    ex2 = torch.randn(s, d, device="mlu", dtype=torch.bfloat16)
    n_tot = n_blk + 3
    row = torch.ones(n_tot, device="mlu", dtype=torch.float32)
    flagc = row.unsqueeze(1).expand(n_tot, B).reshape(n_tot, B).contiguous()
    ws_f = torch.zeros(n_tot, s, device="mlu", dtype=torch.float32)
    dot_f = torch.zeros(n_tot, s, device="mlu", dtype=torch.float32)
    sq_f = torch.zeros(n_tot, s, device="mlu", dtype=torch.float32)

    def torch_chain():
        assembled = torch.cat((values, partial.unsqueeze(0),
                               ex1.unsqueeze(0), ex2.unsqueeze(0)), dim=0)
        return block_attn_ref(assembled, weight)[1]

    def bench(fn, iters=10):
        for _ in range(2):
            fn()
        torch.mlu.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.mlu.synchronize()
        return (time.perf_counter() - start) / iters * 1e3

    t_kernel = bench(lambda: attnres_logits(values, partial, ex1, ex2,
                                            nw, pw, flagc,
                                            ws_f, dot_f, sq_f, d=d,
                                            n_blk=n_blk, n_tot=n_tot))
    t_torch = bench(torch_chain)
    print(f"cat-free+softmax: {t_kernel:.2f}ms vs torch cat+chain "
          f"{t_torch:.2f}ms  speedup={t_torch / t_kernel:.2f}x")

    # fwd+bwd bench: fused autograd (kernel fwd + kernel/fused bwd) vs the
    # pure-torch autograd chain, same cotangent on ws
    g_w = torch.randn(n_blk, s, device="mlu", dtype=torch.float32)
    v_l = values.detach().requires_grad_(True)
    nw_l = nw.detach().requires_grad_(True)
    pw_l = pw.detach().requires_grad_(True)

    def fused_fb():
        ws = fused_attnres_autograd(v_l, nw_l, pw_l)
        ws.backward(g_w)

    v_t = values.detach().requires_grad_(True)   # bf16 leaf; chain upcasts
    w_t = w_eff.detach().requires_grad_(True)

    def torch_fb():
        ws2, _ = block_attn_ref(v_t, w_t.reshape(1, -1))
        ws2.backward(g_w)

    t_fused_fb = bench(fused_fb)
    t_torch_fb = bench(torch_fb)
    print(f"fwd+bwd: fused={t_fused_fb:.2f}ms vs torch {t_torch_fb:.2f}ms  "
          f"speedup={t_torch_fb / t_fused_fb:.2f}x  "
          f"(bwd-only fused~{t_fused_fb - t_kernel:.2f}ms "
          f"torch~{t_torch_fb - t_torch:.2f}ms)")
    # n_blk scaling law (is the cost linear in the depth rows?)
    for nb in (1, 2, 4, 8, 11):
        vb = torch.randn(nb, s, d, device="mlu", dtype=torch.bfloat16)
        n_t = nb + 3
        row = torch.ones(n_t, device="mlu", dtype=torch.float32)
        fc = row.unsqueeze(1).expand(n_t, B).reshape(n_t, B).contiguous()
        wsb = torch.zeros(n_t, s, device="mlu", dtype=torch.float32)
        db = torch.zeros(n_t, s, device="mlu", dtype=torch.float32)
        sb = torch.zeros(n_t, s, device="mlu", dtype=torch.float32)
        tk = bench(lambda: attnres_logits(vb, partial, ex1, ex2,
                                          nw, pw, fc, wsb, db, sb, d=d,
                                          n_blk=nb, n_tot=n_t))
        print(f"  n_blk={nb:2d}: {tk:8.2f}ms  "
              f"({tk / (nb + 3) / (s // 32) * 1000:.1f}us per (n,tile))")


if __name__ == "__main__":
    main()