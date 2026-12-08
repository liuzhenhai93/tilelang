"""T.bang.* - direct BANG intrinsic emission.

Mirrors ``tilelang/ascend/language/simd.py``: these functions emit raw BANG C
intrinsics so a kernel can express exactly what a hand-written mlu-ops kernel
expresses, without relying on the automatic pattern matchers.
``CodeGenBANG`` prints ``call_extern`` names verbatim, so no codegen changes
are needed.

All counts are element counts unless the intrinsic takes bytes (``move``).
NFU legality (128-byte alignment, counts divisible by 64 where required) is
the caller's responsibility, exactly as in mlu-ops.
"""

from __future__ import annotations

from tvm import tirx


def _call(name: str, *args):
    return tirx.call_extern("void", name, *args)


def _flat_index(buf, indices):
    """Row-major flat offset of `indices` within `buf`'s shape."""
    flat = None
    shape = buf.shape
    stride = 1
    for dim_size, idx in zip(reversed(shape), reversed(indices)):
        term = tirx.Mul(idx, tirx.IntImm("int32", int(stride)))
        flat = term if flat is None else tirx.Add(flat, term)
        stride *= int(dim_size)
    return flat if flat is not None else tirx.IntImm("int32", 0)


def _arg(x):
    """Address expressions pass through; BufferLoads and fragment handles
    get wrapped with ``address_of`` (the codegen prints a bare BufferLoad
    argument as a VALUE, not an address). BufferRegions (slices like
    ``buf[a:b, :]``) resolve to the sub-region's base address. Scalars
    pass through.

    NOTE: use ZERO indices for the address_of forms and carry any
    non-zero offset as an INTEGER parameter (the *_at helpers) -- the
    layout-inference pass rewrites multi-dim loads inside address_of and
    drops the address context."""
    if isinstance(x, tirx.PrimExpr):
        return x
    if isinstance(x, (int, float, bool, str)):
        return x
    from tilelang.language import address_of

    if isinstance(x, tirx.Buffer):
        # full-rank zero index: the base address of the buffer
        return address_of(tirx.BufferLoad(x, [tirx.IntImm("int32", 0)] * len(x.shape)))
    if isinstance(x, tirx.BufferRegion):
        # slice view: the address of its first element
        return address_of(
            tirx.BufferLoad(x.buffer, [r.min for r in x.region])
        )
    try:
        return address_of(x[0, 0])
    except TypeError:
        return address_of(x[0])


class _BangIntrinsic:
    """A namespaced intrinsic: ``T.bang.add(dst, a, b, n)`` -> ``__bang_add``."""

    def __init__(self, name: str) -> None:
        self._name = name

    def __call__(self, *args):
        return _call(self._name, *[_arg(a) for a in args])


class BangNamespace:
    """``T.bang.<intrinsic>(...)`` emits ``__bang_<intrinsic>(...)``.

    Any BANG intrinsic works through ``T.bang.<name>``; ``T.bang.raw`` covers
    names that are not valid Python identifiers.
    """

    def __getattr__(self, name: str) -> _BangIntrinsic:
        return _BangIntrinsic("__bang_" + name)

    @staticmethod
    def raw(name: str, *args):
        """Emit ``__bang_<name>(...)`` for intrinsics without a wrapper."""
        return _call("__bang_" + name, *args)

    @staticmethod
    def move(dst, src, nbytes):
        """On-chip copy; ``nbytes`` is in BYTES."""
        return _call("__bang_move", _arg(dst), _arg(src), _arg(nbytes))

    @staticmethod
    def gather_n2n(dst, src, offs, seg, num, stride):
        """One ``gather.vector.nram.nram.nram.u16``: on-chip indexed move
        ``dst[i*stride .. +seg) = src[offs[i] .. +seg)`` for ``i`` in
        ``[0, num)``. ``seg``/``stride`` are BYTES; ``offs`` is an int16
        fragment holding byte offsets relative to ``src``. Device-verified
        (151 GB/s, 2.9x the MOVE engine; rope-swap pattern EXACT --
        probe_pred/gather_n2n_check.mlu). Replaces fan-outs of
        :meth:`move` (one call per gather instead of one per segment)."""
        return _call("__tl_mlu_gather_n2n", _arg(dst), _arg(src), _arg(offs),
                     _arg(seg), _arg(num), _arg(stride), _arg(1))

    @staticmethod
    def memcpy_async(dst, src, nbytes, direction):
        """Async copy; ``direction`` is 0/1 or a direction NAME string
        (see :meth:`memcpy`)."""
        if isinstance(direction, str):
            name = direction
        else:
            name = "GDRAM2NRAM" if direction == 0 else "NRAM2GDRAM"
        return _call(
            "__memcpy_async",
            _arg(dst),
            _arg(src),
            nbytes,
            tirx.call_extern("int32", name),
        )

    @staticmethod
    def memcpy(dst, src, nbytes, direction):
        """Synchronous copy. ``direction`` is 0 (GDRAM2NRAM), 1
        (NRAM2GDRAM), a direction NAME string among those codegen_bang
        knows: GDRAM2NRAM / NRAM2GDRAM / NRAM2NRAM / GDRAM2SRAM /
        SRAM2NRAM / SRAM2GDRAM / NRAM2WRAM (the SRAM forms reach the DMA's
        separate SRAM port), or a raw PrimExpr/IntImm DMA-direction enum
        value (e.g. GDRAM2WRAM = 4, which the codegen prints as a literal
        -- the DMA has a direct GDRAM<->WRAM port, see the BANG matmul
        sample)."""
        if isinstance(direction, str):
            name = direction
        elif isinstance(direction, tirx.PrimExpr):
            name = direction
        else:
            name = "GDRAM2NRAM" if direction == 0 else "NRAM2GDRAM"
        return _call(
            "__memcpy",
            _arg(dst),
            _arg(src),
            nbytes,
            tirx.call_extern("int32", name),
        )

    @staticmethod
    def transpose(dst, src, height, width):
        return _call("__bang_transpose", _arg(dst), _arg(src), height, width)

    @staticmethod
    def ld_nram_sram(dst, src, n=16384):
        """LSU load SRAM -> NRAM (each task's own LSU; the Triton staging
        read path -- NOT the global-memory DMU). n = bytes."""
        return _call("__tl_mlu_ld_nram_sram_n", _arg(dst), _arg(src), n)

    @staticmethod
    def ld_nram_sram_chunked(dst, src, nbytes):
        """Triton's chunked 128B LSU loads SRAM -> NRAM (fa_kernel.mlisa
        line 145/155; byte-pointer arithmetic inside)."""
        return _call("__tl_mlu_ld_nram_sram_chunked", _arg(dst), _arg(src), nbytes)

    @staticmethod
    def ld_sram_gdram(dst, src, n):
        """THE TRITON FILL: per-lane LSU GDRAM->SRAM load (fa_kernel.mlisa
        lines 50/99/103). No cluster DMA, no initiator discipline: each
        task stages its OWN slice into its own lane window. n = bytes."""
        return _call("__tl_mlu_ld_sram_gdram_n", _arg(dst), _arg(src), n)

    @staticmethod
    def barrier(tag: int):
        """Triton-MLU's cluster barrier verbatim: the pio/pmv/cio/cmv tag
        set drains every context's queues at the rendezvous. Operands are
        immediates -- a register form faults (CNRT 100121). The count
        operand = the number of arriving IPU cores (4); the MPU is not
        part of the "local" barrier domain (5 faults, CNRT 100121)."""
        return _call("__tl_mlu_bar_tag_" + str(int(tag)))

    @staticmethod
    def sync_all():
        """__sync_all(): the whole-device sync -- the last untested
        candidate for retiring/visibility of SRAM fills."""
        return tirx.call_extern("void", "__sync_all")

    @staticmethod
    def pool_max(dst, src, a, b, c, d, e, f, g, h):
        """Raw pool.max.mstride.nram.f32 via the __tl_mlu_pool_max asm
        helper (instruction form decoded from the Triton-MLU fa_dump;
        the eight numeric args are under differential decode)."""
        return _call("__tl_mlu_pool_max", _arg(dst), _arg(src),
                     a, b, c, d, e, f, g, h)

    @staticmethod
    def load_2d(dst, src, off_elems, segbytes, dst_str, src_str, segs):
        """Raw 2D strided GDRAM2NRAM __memcpy: segs segments of segbytes;
        dst spaced dst_str, src spaced src_str, base = src + off_elems
        (the TileLang T.copy cannot express strided 2D GDRAM views).
        bf16 tensors."""
        return _call("__tl_mlu_load_2d", _arg(dst), _arg(src), off_elems,
                     segbytes, dst_str, src_str, segs)

    @staticmethod
    def load_2d_f32(dst, src, off_elems, segbytes, dst_str, src_str, segs):
        """f32 variant of load_2d."""
        return _call("__tl_mlu_load_2d_f32", _arg(dst), _arg(src),
                     off_elems, segbytes, dst_str, src_str, segs)

    @staticmethod
    def store_2d(dst, src, off_elems, segbytes, dst_str, src_str, segs):
        """Raw 2D strided NRAM2GDRAM __memcpy (mirror of load_2d)."""
        return _call("__tl_mlu_store_2d", _arg(dst), _arg(src), off_elems,
                     segbytes, dst_str, src_str, segs)

    @staticmethod
    def probe_bcast(dst, src, segbytes, segs):
        """Probe: NRAM2NRAM __memcpy broadcast -- segs copies of the same
        segbytes block (src_stride=0) at dst_stride=segbytes spacing."""
        return _call("__tl_mlu_probe_bcast", _arg(dst), _arg(src),
                     segbytes, segs)

    @staticmethod
    def bcast(dst, src, segbytes, segs):
        """Broadcast broadcast: segs copies of the same segbytes block
        (src_stride=0) at dst_stride=segbytes spacing -- the per-token
        maxima broadcast over an (E, g) panel, in one DMA."""
        return _call("__tl_mlu_probe_bcast", _arg(dst), _arg(src),
                     segbytes, segs)

    @staticmethod
    def move_at(dst, off_elems, src, nbytes):
        """bang_move with an element offset on the dst side (per-round
        row writes into a (k, g)-major panel)."""
        return _call("__tl_mlu_move_at", _arg(dst), off_elems, _arg(src),
                     nbytes)

    @staticmethod
    def probe_cstore_pool(out, p, n):
        """Probe: a plain C scalar store (p[3] -= 1000) followed by a
        pool.max over p -- does the pool see the C store?"""
        return _call("__tl_mlu_probe_cstore_pool", _arg(out), _arg(p), n)

    @staticmethod
    def ld_sram_gdram_at(dst, dst_off_elems, src, src_off_elems, n):
        """The fill with ELEMENT offsets on both sides (the tail rows of
        a partial panel: dst = the slot base + the valid rows; src = 0).
        The pointer arithmetic lives in the helper's C body -- the TIR
        add cannot mix a handle with an int."""
        return _call("__tl_mlu_ld_sram_gdram_n_at", _arg(dst), dst_off_elems,
                     _arg(src), src_off_elems, n)

    @staticmethod
    def ld3d_k(wk, sbuf_plane):
        """K filter DIRECT SRAM->WRAM: the Triton ld.3d.w16.wram.sram
        form (fa_kernel.mlisa) -- the SRAM->NRAM consume, the NRAM
        transpose and the reshape_filter all disappear."""
        return _call("__tl_mlu_ld3d_k", _arg(wk), _arg(sbuf_plane))

    @staticmethod
    def trans_tiling_v(wv, sbuf_plane):
        """V filter DIRECT SRAM->WRAM with the transpose folded in
        (Triton's trans.tiling.wram.sram.b16 form)."""
        return _call("__tl_mlu_trans_tiling_v", _arg(wv), _arg(sbuf_plane))

    @staticmethod
    def ew_f32_min_scalar(score, scalar, n):
        """f32 min-clamp in place: score = min(score, scalar)."""
        return _call("__tl_mlu_ew_f32_min_scalar", _arg(score),
                     _arg(score), scalar, n)

    @staticmethod
    def pool_sum(dst, src, rows, width):
        """pool.sum column sums (m=rows, w=width) of an f32 NRAM
        fragment -- feed it the TRANSPOSED score for row sums."""
        return _call("__tl_mlu_pool_sum", _arg(dst), _arg(src), rows, width)

    @staticmethod
    def ew_f32_add(dst, a, b, n):
        """f32 vector add in place: dst += b (element count n)."""
        return _call("__tl_mlu_ew_f32_add", _arg(dst), _arg(a), _arg(b), n)

    @staticmethod
    def memcpy_io0_async(dst, src, nbytes, direction, *stride_args):
        """Async copy on IO0 queue (supports 1D, 2D, and 3D stride args)."""
        dir_expr = (
            tirx.call_extern("int32", direction)
            if isinstance(direction, str)
            else direction
        )
        return _call(
            "__memcpy_io0_async", _arg(dst), _arg(src), nbytes, dir_expr, *stride_args
        )

    @staticmethod
    def memcpy_io1_async(dst, src, nbytes, direction, *stride_args):
        """Async copy on IO1 queue (supports 1D, 2D, and 3D stride args)."""
        dir_expr = (
            tirx.call_extern("int32", direction)
            if isinstance(direction, str)
            else direction
        )
        return _call(
            "__memcpy_io1_async", _arg(dst), _arg(src), nbytes, dir_expr, *stride_args
        )

    @staticmethod
    def _gather_scatter(
        fn: str,
        dst,
        src,
        offset,
        transfer_size,
        direction,
        stride,
        transfer_num,
        mask=None,
        offset_unit: int = 1,
    ):
        dir_expr = (
            tirx.call_extern("int32", direction)
            if isinstance(direction, str)
            else direction
        )
        args = [_arg(dst), _arg(src), _arg(offset)]
        if mask is not None:
            args.append(_arg(mask))
        args.extend([transfer_size, dir_expr, stride, transfer_num])
        if offset_unit != 1:
            args.append(offset_unit)
        return _call(fn, *args)

    @staticmethod
    def gather(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Discrete gather ``__gather`` (BANG C §3.12, offset/mask in NRAM, byte units)."""
        return BangNamespace._gather_scatter(
            "__gather", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def gather_async(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Async discrete gather ``__gather_async``."""
        return BangNamespace._gather_scatter(
            "__gather_async", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def gather_io0_async(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Async discrete gather on IO0 ``__gather_io0_async``."""
        return BangNamespace._gather_scatter(
            "__gather_io0_async", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def gather_io1_async(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Async discrete gather on IO1 ``__gather_io1_async``."""
        return BangNamespace._gather_scatter(
            "__gather_io1_async", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def scatter(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Discrete scatter ``__scatter`` (BANG C §3.12.8, offset/mask in NRAM, byte units)."""
        return BangNamespace._gather_scatter(
            "__scatter", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def scatter_async(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Async discrete scatter ``__scatter_async``."""
        return BangNamespace._gather_scatter(
            "__scatter_async", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def scatter_io0_async(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Async discrete scatter on IO0 ``__scatter_io0_async``."""
        return BangNamespace._gather_scatter(
            "__scatter_io0_async", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def scatter_io1_async(
        dst, src, offset, transfer_size, direction, stride, transfer_num,
        mask=None, offset_unit: int = 1,
    ):
        """Async discrete scatter on IO1 ``__scatter_io1_async``."""
        return BangNamespace._gather_scatter(
            "__scatter_io1_async", dst, src, offset, transfer_size, direction, stride,
            transfer_num, mask=mask, offset_unit=offset_unit,
        )

    @staticmethod
    def sync_cluster_cmv(tag: int):
        """Triton-MLU's cluster barrier VERBATIM (fa_kernel.mlisa):
        ``barrier.sync.local.pio.pmv.cio.cmv <tag>, 5`` -- count 5 =
        the 4 IPU tasks + the MPU context (coreid 0x80). Distinct from
        :meth:`barrier` (count 4, the MPU excluded). Immediates only."""
        return _call("__sync_cluster_cmv" + str(int(tag)))


bang = BangNamespace()
