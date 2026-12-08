"""Dynamic-seq fused rope, route B (pad-free): ONE compiled kernel serves
ANY seq_len with no padding at all.

Final form (validated piecewise by probe_rope_dyn_b.py / probe_rope_move.py:
  - EAGER jit style (annotations in the body, no inner prim_func/return);
  - 2-D tensor annotations [s_pad, h*d] with a PLAIN symbolic leading dim
    (the wrapper extracts dynamic shapes from the runtime tensors);
  - NO T.assume, NO T.If, NO symbolic task grid -- all three trip backend
    bugs (assume/exact-div forms and If frames crash StorageRewrite with a
    scalable-vector InternalError; the symbolic grid likewise). Instead:
    fixed compile-time grid + runtime per-task tile loop + a CLAMPED tile
    base (idle/redundant tail tasks recompute the last tile -- rope is
    per-token elementwise and idempotent, so redundant recompute+store is
    harmless);
  - route-B tail: the tail tile's memcpys use RUNTIME nbytes
    (rem * row * 2B, rem = min(s_pad - t0, g) in [1, g]) -- only valid
    tokens are read/written; the NFU chain runs the full static panel and
    its garbage lanes are simply never stored (elementwise: no cross-lane
    pollution, NaNs stay in dead lanes);
  - loads/stores via T.bang.memcpy (raw addresses; no T.copy dim-matching
    between 3-D globals and 1-D NRAM panels);
  - queue edges via T.sync_queue_pair (later-Move-waits-prior-IO after the
    loads; later-IO-waits-prior-Move before the stores);
  - SINR = [-sin1; +sin2], supplied by the caller (static per microbatch),
    folds the rotate_half sign so the on-chip swap needs no negation.
"""

import time

import torch

import tilelang
import tilelang.mlu.language as T
from fused_rope import rope_reference, sin_half_negated


@tilelang.jit(target="mlu")
def fused_rope_dyn(Q, COS, SINR, OQ, K, OK,
                   h_q: int = 32, h_kv: int = 4, d: int = 128,
                   tokens_per_task: int = 8, grid: int = 32):
    s_pad = T.dynamic("s_pad")
    g = tokens_per_task
    half = d // 2
    # real hardware constraint: half-panels must be 64-elem NFU granules
    # (and 128B-aligned) -> d must be a multiple of 128. d = 128/256/384...
    # all fine; h_q/h_kv/g/grid are unconstrained.
    assert d % 128 == 0 and d >= 128

    Q: T.Tensor[[s_pad, h_q * d], torch.bfloat16]
    COS: T.Tensor[[s_pad, d], torch.bfloat16]
    SINR: T.Tensor[[s_pad, d], torch.bfloat16]
    OQ: T.Tensor[[s_pad, h_q * d], torch.bfloat16]
    K: T.Tensor[[s_pad, h_kv * d], torch.bfloat16]
    OK: T.Tensor[[s_pad, h_kv * d], torch.bfloat16]

    q_bytes = g * h_q * d * 2
    k_bytes = g * h_kv * d * 2
    cs_bytes = g * d * 2
    total_tiles = (s_pad + g - 1) // g
    tpt = (total_tiles + grid - 1) // grid   # runtime tiles per task

    with T.Kernel(grid) as bx:
        qpanel = T.alloc_fragment((g * h_q * d,), torch.bfloat16)
        rbuf = T.alloc_fragment((g * h_q * d,), torch.bfloat16)
        t1 = T.alloc_fragment((g * h_q * d,), torch.bfloat16)
        t2 = T.alloc_fragment((g * h_q * d,), torch.bfloat16)
        kpanel = T.alloc_fragment((g * h_kv * d,), torch.bfloat16)
        kr = T.alloc_fragment((g * h_kv * d,), torch.bfloat16)
        kt1 = T.alloc_fragment((g * h_kv * d,), torch.bfloat16)
        kt2 = T.alloc_fragment((g * h_kv * d,), torch.bfloat16)
        cosf = T.alloc_fragment((g * d,), torch.bfloat16)
        sinf = T.alloc_fragment((g * d,), torch.bfloat16)

        for t in T.serial(tpt):
            t0 = T.min((bx * tpt + t) * g, s_pad - g)
            rem = T.min(s_pad - t0, g)
            qnb = rem * h_q * d * 2
            knb = rem * h_kv * d * 2
            cnb = rem * d * 2
            T.bang.memcpy(qpanel[0:g * h_q * d], Q[t0:t0 + g, :],
                          qnb, "GDRAM2NRAM")
            T.bang.memcpy(kpanel[0:g * h_kv * d], K[t0:t0 + g, :],
                          knb, "GDRAM2NRAM")
            T.bang.memcpy(cosf[0:g * d], COS[t0:t0 + g, :], cnb,
                          "GDRAM2NRAM")
            T.bang.memcpy(sinf[0:g * d], SINR[t0:t0 + g, :], cnb,
                          "GDRAM2NRAM")
            T.sync_queue_pair("move", "io")

            for gi in range(g):
                tok = gi * h_q * d
                cbase = gi * d
                for h in range(h_q):
                    hb = tok + h * d
                    T.bang.move(rbuf[hb:hb + half],
                                qpanel[hb + half:hb + d], half * 2)
                    T.bang.move(rbuf[hb + half:hb + d],
                                qpanel[hb:hb + half], half * 2)
                T.bang.cycle_mul(t1[tok:tok + h_q * d],
                                 qpanel[tok:tok + h_q * d],
                                 cosf[cbase:cbase + d], h_q * d, d)
                T.bang.cycle_mul(t2[tok:tok + h_q * d],
                                 rbuf[tok:tok + h_q * d],
                                 sinf[cbase:cbase + d], h_q * d, d)
                T.bang.add(qpanel[tok:tok + h_q * d], t1[tok:tok + h_q * d],
                           t2[tok:tok + h_q * d], h_q * d)

            for gi in range(g):
                tok = gi * h_kv * d
                cbase = gi * d
                for h in range(h_kv):
                    hb = tok + h * d
                    T.bang.move(kr[hb:hb + half],
                                kpanel[hb + half:hb + d], half * 2)
                    T.bang.move(kr[hb + half:hb + d],
                                kpanel[hb:hb + half], half * 2)
                T.bang.cycle_mul(kt1[tok:tok + h_kv * d],
                                 kpanel[tok:tok + h_kv * d],
                                 cosf[cbase:cbase + d], h_kv * d, d)
                T.bang.cycle_mul(kt2[tok:tok + h_kv * d],
                                 kr[tok:tok + h_kv * d],
                                 sinf[cbase:cbase + d], h_kv * d, d)
                T.bang.add(kpanel[tok:tok + h_kv * d],
                           kt1[tok:tok + h_kv * d],
                           kt2[tok:tok + h_kv * d], h_kv * d)

            T.sync_queue_pair("io", "move")
            T.bang.memcpy(OQ[t0:t0 + g, :], qpanel[0:g * h_q * d],
                          qnb, "NRAM2GDRAM")
            T.bang.memcpy(OK[t0:t0 + g, :], kpanel[0:g * h_kv * d],
                          knb, "NRAM2GDRAM")


def sin_backward(sin):
    """W = [+sin2; -sin1] -- the SINR-variant for the BACKWARD pass.

    d(out)/d(q) transposed: dq[j] = g[j]*cos[j] + swap(g)[j]*W[j]
    (the swap permutation is an involution, so backward is the SAME kernel
    with sin' replaced by W; cos enters unchanged). Static per microbatch.
    """
    half = sin.shape[-1] // 2
    return torch.cat((sin[..., half:], -sin[..., :half]), dim=-1)


class FusedRopeDynFn(torch.autograd.Function):
    """Differentiable wrapper around fused_rope_dyn (forward AND backward
    both run the same MLU kernel; backward feeds the upstream grads as the
    "q/k" inputs and W = sin_backward(sin) as SINR)."""

    @staticmethod
    def forward(ctx, q, k, cos, sin):
        s, h_q, d = q.shape
        h_kv = k.shape[1]
        ctx.save_for_backward(cos, sin)
        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        sinr = sin_half_negated(sin)
        fused_rope_dyn(q.reshape(s, -1), cos, sinr, oq.reshape(s, -1),
                       k.reshape(s, -1), ok.reshape(s, -1),
                       h_q=h_q, h_kv=h_kv, d=d)
        return oq, ok

    @staticmethod
    def backward(ctx, gq_out, gk_out):
        cos, sin = ctx.saved_tensors
        s, h_q, d = gq_out.shape
        h_kv = gk_out.shape[1]
        w = sin_backward(sin)
        dq = torch.empty_like(gq_out)
        dk = torch.empty_like(gk_out)
        fused_rope_dyn(gq_out.reshape(s, -1).contiguous(), cos, w,
                       dq.reshape(s, -1), gk_out.reshape(s, -1).contiguous(),
                       dk.reshape(s, -1), h_q=h_q, h_kv=h_kv, d=d)
        # cos/sin are non-leaf buffers (positions), no grads flow to them
        return dq, dk, None, None


def fused_rope_autograd(q, k, cos, sin):
    """Drop-in differentiable rope for the wgov4 integration path."""
    return FusedRopeDynFn.apply(q, k, cos, sin)


def fused_qwen3vl_apply_rotary_pos_emb(q, k, cos, sin, position_ids=None,
                                       unsqueeze_dim=1):
    """Interface-compatible drop-in for transformers'
    ``qwen3vl_apply_rotary_pos_emb`` (the wgov4 attention.py call site:
    q [bs, H, S, D], k [bs, HKV, S, D], cos/sin [bs, S, D] precomputed
    per-token, unsqueeze_dim=1) with fused MLU kernels + autograd.

    position_ids is accepted and ignored: the mrope 3-D folding already
    happened upstream -- cos/sin arrive per-token.

    Returns (q_embed, k_embed) with the input shapes. The returns are
    transposed views (non-contiguous, like any HF elementwise rope consumer
    must tolerate); the wgov4 caller immediately transposes back to the
    packed [S, H, D] layout, which this makes CONTIGUOUS -- strictly better
    than the eager path's strided packed_q.
    """
    del position_ids
    assert q.dim() == 4 and k.dim() == 4, "qwen3vl interface: 4-D q/k"
    bs, h_q, s, d = q.shape
    h_kv = k.shape[1]
    # unsqueeze_dim is cos/sin's broadcast dim -- both are flattened to
    # 2-D here, so it only needs to be accepted, not honored.
    del unsqueeze_dim

    # head-major [bs, H, S, D] -> token-major [bs, S, H, D] panels
    qq = q.transpose(1, 2).contiguous().view(bs * s, h_q, d)
    kk = k.transpose(1, 2).contiguous().view(bs * s, h_kv, d)
    cos2d = cos.reshape(bs * s, d)
    sin2d = sin.reshape(bs * s, d)

    oq, ok = FusedRopeDynFn.apply(qq, kk, cos2d, sin2d)

    return (oq.view(bs, s, h_q, d).transpose(1, 2),
            ok.view(bs, s, h_kv, d).transpose(1, 2))


def main() -> None:
    torch.manual_seed(0)
    h_q, h_kv, d, g = 32, 4, 128, 8

    # ONE compiled kernel, ARBITRARY seq lens AND both d=128 / d=256
    for s, dd in ((250, 128), (2048, 128), (3000, 128), (16384, 128),
                  (777, 256), (2048, 256)):
        h_q_l, h_kv_l = (h_q, h_kv) if dd == 128 else (16, 2)
        q = torch.randn(s, h_q_l, dd, device="mlu", dtype=torch.float32).to(torch.bfloat16)
        k = torch.randn(s, h_kv_l, dd, device="mlu", dtype=torch.float32).to(torch.bfloat16)
        cos = torch.rand(s, dd, device="mlu", dtype=torch.float32).to(torch.bfloat16) * 2 - 1
        sin = torch.rand(s, dd, device="mlu", dtype=torch.float32).to(torch.bfloat16) * 2 - 1
        sinr = sin_half_negated(sin)
        oq = torch.empty_like(q)
        ok = torch.empty_like(k)
        fused_rope_dyn(q.view(s, -1), cos, sinr, oq.view(s, -1),
                       k.view(s, -1), ok.view(s, -1),
                       h_q=h_q_l, h_kv=h_kv_l, d=dd, tokens_per_task=g,
                       grid=32)
        ref_q, ref_k = rope_reference(q, k, cos, sin)
        torch.mlu.synchronize()
        err_q = (oq.float() - ref_q.float()).abs().max().item()
        err_k = (ok.float() - ref_k.float()).abs().max().item()
        print(f"{'PASS' if err_q < 2e-2 and err_k < 2e-2 else 'FAIL'} "
              f"dyn s={s} d={dd} max_err q={err_q:.5f} k={err_k:.5f}")

    # ---- autograd check: kernel backward vs torch autograd of the
    # reference block, on bf16 leaves, tail shape s=250 ----
    for s in (250, 2048):
        q = torch.randn(s, h_q, d, device="mlu", dtype=torch.bfloat16).requires_grad_(True)
        k = torch.randn(s, h_kv, d, device="mlu", dtype=torch.bfloat16).requires_grad_(True)
        cos = torch.rand(s, d, device="mlu", dtype=torch.bfloat16) * 2 - 1
        sin = torch.rand(s, d, device="mlu", dtype=torch.bfloat16) * 2 - 1
        gq = torch.randn(s, h_q, d, device="mlu", dtype=torch.bfloat16)
        gk = torch.randn(s, h_kv, d, device="mlu", dtype=torch.bfloat16)

        oq_a, ok_a = fused_rope_autograd(q, k, cos, sin)
        torch.autograd.backward([oq_a, ok_a], [gq, gk])
        torch.mlu.synchronize()

        q_r = q.detach().clone().requires_grad_(True)
        k_r = k.detach().clone().requires_grad_(True)
        oq_r, ok_r = rope_reference(q_r, k_r, cos, sin)
        torch.autograd.backward([oq_r, ok_r], [gq, gk])
        torch.mlu.synchronize()

        eq = (q.grad.float() - q_r.grad.float()).abs().max().item()
        ek = (k.grad.float() - k_r.grad.float()).abs().max().item()
        print(f"{'PASS' if eq < 2e-2 and ek < 2e-2 else 'FAIL'} "
              f"bwd s={s} grad_err q={eq:.5f} k={ek:.5f}")

    # ---- qwen3vl-interface wrapper: forward + autograd, HF call form ----
    for s in (250, 2048):
        packed_q = torch.randn(s, h_q, d, device="mlu", dtype=torch.bfloat16)
        packed_k = torch.randn(s, h_kv, d, device="mlu", dtype=torch.bfloat16)
        cos3 = torch.rand(s, d, device="mlu", dtype=torch.bfloat16) * 2 - 1
        sin3 = torch.rand(s, d, device="mlu", dtype=torch.bfloat16) * 2 - 1
        q4 = packed_q.transpose(0, 1).unsqueeze(0)   # [1, H, S, D] (call site)
        k4 = packed_k.transpose(0, 1).unsqueeze(0)
        cos4 = cos3.unsqueeze(0)
        sin4 = sin3.unsqueeze(0)
        q4 = q4.requires_grad_(True)
        k4 = k4.requires_grad_(True)
        gq = torch.randn_like(q4)
        gk = torch.randn_like(k4)

        oq_w, ok_w = fused_qwen3vl_apply_rotary_pos_emb(q4, k4, cos4, sin4,
                                                        unsqueeze_dim=1)
        torch.autograd.backward([oq_w, ok_w], [gq, gk])
        torch.mlu.synchronize()

        # reference: the validated torch block on the transposed views
        q_r = q4.detach().transpose(1, 2).contiguous().squeeze(0).requires_grad_(True)
        k_r = k4.detach().transpose(1, 2).contiguous().squeeze(0).requires_grad_(True)
        rq, rk = rope_reference(q_r, k_r, cos3, sin3)
        torch.autograd.backward([rq.transpose(0, 1).unsqueeze(0),
                                 rk.transpose(0, 1).unsqueeze(0)], [gq, gk])
        ref_q4 = rq.transpose(0, 1).unsqueeze(0)
        ref_k4 = rk.transpose(0, 1).unsqueeze(0)
        torch.mlu.synchronize()

        ef = max((oq_w.float() - ref_q4.float()).abs().max().item(),
                 (ok_w.float() - ref_k4.float()).abs().max().item())
        eg = max((q4.grad.float() - q_r.grad.transpose(0, 1).unsqueeze(0).float()).abs().max().item(),
                 (k4.grad.float() - k_r.grad.transpose(0, 1).unsqueeze(0).float()).abs().max().item())
        packed_back = oq_w.squeeze(0).transpose(0, 1)
        print(f"{'PASS' if ef < 2e-2 and eg < 2e-2 else 'FAIL'} "
              f"qwen3vl-iface s={s} fwd_err={ef:.5f} grad_err={eg:.5f} "
              f"packed-back contiguous={packed_back.is_contiguous()}")

    # bench: dyn vs static (515.9us) vs torch
    s = 16384
    q = torch.randn(s, h_q, d, device="mlu", dtype=torch.float32).to(torch.bfloat16)
    k = torch.randn(s, h_kv, d, device="mlu", dtype=torch.float32).to(torch.bfloat16)
    cos = torch.rand(s, d, device="mlu", dtype=torch.float32).to(torch.bfloat16)
    sin = torch.rand(s, d, device="mlu", dtype=torch.float32).to(torch.bfloat16)
    sinr = sin_half_negated(sin).contiguous()
    oq = torch.empty_like(q)
    ok = torch.empty_like(k)

    def bench(fn, iters=20):
        for _ in range(3):
            fn()
        torch.mlu.synchronize()
        start = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.mlu.synchronize()
        return (time.perf_counter() - start) / iters * 1e6

    t_dyn = bench(lambda: fused_rope_dyn(q.view(s, -1), cos, sinr,
                                         oq.view(s, -1), k.view(s, -1),
                                         ok.view(s, -1), h_q=h_q,
                                         h_kv=h_kv, d=d,
                                         tokens_per_task=g, grid=32))
    t_torch = bench(lambda: rope_reference(q, k, cos, sin))
    print(f"BENCH dyn s={s}: dyn={t_dyn:.1f}us (static 515.9us) "
          f"torch={t_torch:.1f}us speedup={t_torch / t_dyn:.2f}x")


if __name__ == "__main__":
    main()