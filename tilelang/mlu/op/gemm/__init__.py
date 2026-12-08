"""MLU BANG lowering for one per-IPU GEMM tile.

The region passed to ``T.gemm`` is one IPU task's tile (``M`` a multiple of
16 and at most 256; ``N``/``K`` multiples of ``target.attrs.compute_count_align``).
The whole fragment lives in that task's NRAM. The kernel's ``T.Kernel`` index
selects the tile directly. WRAM scratch capacity is read from
``target.attrs.wram_bytes``.

Fragment ``transpose_A`` has no native BANG matmul path: lower emits an NRAM
``T.transpose`` into ``[M, K]`` scratch, then the usual helpers. Global-operand
GEMM still rejects ``transpose_A`` / ``transpose_B``.
"""

from __future__ import annotations

from tilelang import language as T
from tilelang import tvm
from tilelang.layout import Fragment
from tilelang.tileop.gemm.gemm_base import GemmBase
from tilelang.tileop.gemm.registry import register_gemm_impl
from tilelang.transform.simplify import _Simplify
from tilelang.utils.language import is_fragment
from tvm import tirx

GEMM_INST_BANG = "mlu.bang_gemm"


def _access_ptr(buffer, region, rw_mask: int):
    offset = tirx.const(0, "int32")
    for axis, item in enumerate(region.region):
        stride = tirx.const(1, "int32")
        for shape in buffer.shape[axis + 1 :]:
            stride = stride * shape
        offset = offset + tirx.Cast("int32", item.min) * stride
    extent = tirx.const(1, "int32")
    for item in region.region:
        extent = extent * item.extent
    return tirx.op.tvm_access_ptr(
        tirx.op.type_annotation(buffer.dtype),
        buffer.data,
        offset,
        extent,
        tirx.IntImm("int32", rw_mask),
    )


def _const_dim(expr) -> int:
    if isinstance(expr, int):
        return expr
    value = getattr(expr, "value", None)
    if isinstance(value, int):
        return value
    raise TypeError(f"MLU GEMM layout requires a constant buffer dimension, got {expr}")


def _ptr_access(buf, count: int):
    """Flat tvm_access_ptr over the first ``count`` elements of ``buf``."""
    return tirx.op.tvm_access_ptr(
        tirx.op.type_annotation(buf.dtype), buf.data,
        tirx.const(0, "int32"), tirx.IntImm("int32", count),
        tirx.IntImm("int32", 1),
    )


def _nram_fragment(buffer) -> Fragment:
    """Row-major NRAM, wholly owned by one IPU task."""
    shape = [_const_dim(dim) for dim in buffer.shape]

    def forward(*indices):
        offset = 0
        for coord, extent in zip(indices, shape, strict=True):
            offset = offset * extent + coord
        return 0, offset

    return Fragment(shape, forward_fn=forward)


def _target_wram_bytes(target) -> int:
    """Return the target's WRAM capacity in bytes (defaulting to 512 KiB)."""
    attrs = getattr(target, "attrs", None) or {}
    val = attrs.get("wram_bytes")
    if val is None:
        return 512 * 1024
    parsed = int(val)
    return parsed if parsed >= 0 else 512 * 1024


def _target_compute_count_align(target) -> int:
    """NFU/GEMM count alignment from target attrs (mtp_592=64, mtp_617=256)."""
    attrs = getattr(target, "attrs", None) or {}
    val = attrs.get("compute_count_align")
    if val is None:
        return 64
    parsed = int(val)
    return parsed if parsed > 0 else 64


class GemmBang(GemmBase):
    """Lower one per-IPU MLU BANG GEMM tile."""

    def __post_init__(self):
        if not (
            str(self.A.dtype) == "float32"
            and str(self.B.dtype) == "bfloat16"
            and str(self.C.dtype) == "float32"
        ):
            super().__post_init__()

    def infer_layout(self, target, thread_nums: int):
        # Tiles are per-IPU: every fragment lives wholly in one task.
        return {buf: _nram_fragment(buf) for buf in (self.A, self.B, self.C) if is_fragment(buf)}

    def lower(self, layout_map, target, thread_bounds, thread_index, mbar_phase_expr=None):
        count_align = _target_compute_count_align(target)
        aligned = (
            self.M % 16 == 0
            and self.N % count_align == 0
            and self.K % count_align == 0
        )
        if self.M <= 0 or self.N <= 0 or self.K <= 0 or self.M > 256 or not aligned:
            raise ValueError(
                "MLU BANG GEMM tiles are per-IPU: M must be a positive multiple "
                f"of 16 at most 256, and N and K positive multiples of {count_align}; "
                f"got M={self.M}, N={self.N}, K={self.K}"
            )
        operands = (self.A, self.B, self.C)
        nram = all(is_fragment(buf) for buf in operands)
        if not nram and self.M > 64:
            raise ValueError(
                "MLU global-operand BANG GEMM requires M <= 64 (a_nram[64*64]); "
                f"got M={self.M}"
            )
        if not nram and any(buf.scope() != "global" for buf in operands):
            raise ValueError("MLU BANG GEMM operands must all be global or all be fragments")

        dtype_str = str(self.A.dtype)
        b_dtype_str = str(self.B.dtype)
        c_dtype_str = str(self.C.dtype)
        f32_bf16 = dtype_str == "float32" and b_dtype_str == "bfloat16" and c_dtype_str == "float32"
        # BANG matmul has no A-transpose; fragment path rewrites via NRAM
        # T.transpose into [M, K] scratch, then the existing helpers.
        rewrite_trans_a = nram and bool(self.trans_A)
        if nram:
            if not f32_bf16 and (
                dtype_str not in ("float32", "bfloat16", "float16")
                or b_dtype_str != dtype_str
                or c_dtype_str != "float32"
            ):
                raise ValueError(
                    "MLU fragment BANG GEMM requires matching float32/bfloat16/float16 A and B "
                    "with float32 C, or float32 A x bfloat16 B -> float32 C; "
                    f"got A={self.A.dtype}, B={self.B.dtype}, C={self.C.dtype}"
                )
        else:
            if self.trans_A or bool(self.trans_B):
                raise ValueError("MLU global-operand BANG GEMM does not support transpose_A or transpose_B")
            if dtype_str != "float32" or b_dtype_str != "float32" or c_dtype_str != "float32":
                raise ValueError(
                    "MLU global-operand BANG GEMM requires float32 A, B, and C; "
                    f"got A={self.A.dtype}, B={self.B.dtype}, C={self.C.dtype}"
                )

        trans_b = self.trans_B if isinstance(self.trans_B, tirx.PrimExpr) else tirx.const(bool(self.trans_B), "bool")
        # Every helper scratch is allocated by the CALLER (TIR buffers land
        # in the uninit sections): helper-side statics would be
        # nram/wram_zero_init sections that the runtime clears via GDRAM
        # once per task (512 KB of task-switch write traffic).
        is_lowp = b_dtype_str in ("bfloat16", "float16")
        wram_dtype = b_dtype_str
        elem_bytes = 2 if is_lowp else 4
        nk = self.N * self.K
        wram_bytes = _target_wram_bytes(target)
        # Single-shot lean path passes (M, K, N) straight to __bang_matmul /
        # conv.nram / stream muladd. BANG C Developer Guide Table 3.12 caps
        # K * sizeof(src0) <= 8192 B and N * sizeof(dst) <= 32768 B.
        # Note: the f32 lean helper uses fixed 64x64 a_panel/b_nk scratches,
        # so f32 lean is only safe when M <= 64.
        lean = (
            nram
            and bool(self.trans_B)
            and nk <= 65536
            and nk * elem_bytes <= wram_bytes
            and self.K * elem_bytes <= 8192
            and self.N * 4 <= 32768
            and (is_lowp or self.M <= 64)
        )
        if f32_bf16 and not lean:
            raise ValueError(
                "MLU mixed float32 x bfloat16 GEMM requires transpose_B=True and single-shot lean tile; "
                f"got M={self.M}, N={self.N}, K={self.K}, trans_B={self.trans_B}"
            )
        # Full tiled helpers write rows*64 elements into a_panel (and b_nk for f32);
        # ensure scratch covers both [N, K] filter/transpose and [M, 64] A panels.
        panel_elems = max(nk, self.M * 64)
        wram_elems = nk if (lean or is_lowp) else 64 * 64
        if nram and wram_elems * elem_bytes > wram_bytes:
            raise ValueError(
                f"MLU fragment BANG GEMM WRAM scratch ({wram_elems * elem_bytes} bytes) "
                f"exceeds target wram_bytes ({wram_bytes} bytes) for N={self.N}, K={self.K}, dtype={wram_dtype}"
            )

        @T.prim_func
        def _gemm_bang() -> None:
            if rewrite_trans_a:
                # A is stored as [K, M]; helpers expect [M, K].
                # Use local shared (not fragment): nested GemmBang prim_func
                # cannot introduce fragment vars into the outer Kernel API.
                a_t = T.alloc_shared((self.M, self.K), dtype_str, scope="local")
                T.transpose(self.ARegion, a_t)
                a_ptr = _ptr_access(a_t, self.M * self.K)
            else:
                a_ptr = _access_ptr(self.ARegion.buffer, self.ARegion, 1)
            if nram and lean:
                wram = T.alloc_shared((wram_elems,), wram_dtype, scope="local.wram")
                wram_ptr = tirx.op.tvm_access_ptr(
                    tirx.op.type_annotation(wram.dtype), wram.data,
                    tirx.const(0, "int32"), tirx.IntImm("int32", wram_elems),
                    tirx.IntImm("int32", 1),
                )
                call = tirx.call_intrin(
                    "void",
                    tirx.op.Op.get("tl.mlu_nram_gemm"),
                    _access_ptr(self.CRegion.buffer, self.CRegion, 2),
                    a_ptr,
                    _access_ptr(self.BRegion.buffer, self.BRegion, 1),
                    wram_ptr,
                    tirx.IntImm("int32", self.M),
                    tirx.IntImm("int32", self.N),
                    tirx.IntImm("int32", self.K),
                    self.clear_accum,
                    trans_b,
                    tirx.IntImm("int32", 0),
                )
            elif nram:
                wram = T.alloc_shared((wram_elems,), dtype_str, scope="local.wram")
                a_panel = T.alloc_shared((panel_elems,), dtype_str, scope="local")
                b_nk = T.alloc_shared((panel_elems,), dtype_str, scope="local")
                c_part = T.alloc_shared((self.M * self.N,), "float32", scope="local")
                call = tirx.call_intrin(
                    "void",
                    tirx.op.Op.get("tl.mlu_nram_gemm"),
                    _access_ptr(self.CRegion.buffer, self.CRegion, 2),
                    a_ptr,
                    _access_ptr(self.BRegion.buffer, self.BRegion, 1),
                    _ptr_access(wram, wram_elems), _ptr_access(a_panel, panel_elems),
                    _ptr_access(b_nk, panel_elems),
                    _ptr_access(c_part, self.M * self.N),
                    tirx.IntImm("int32", self.M),
                    tirx.IntImm("int32", self.N),
                    tirx.IntImm("int32", self.K),
                    self.clear_accum,
                    trans_b,
                    tirx.IntImm("int32", 0),
                )
            else:
                call = tirx.call_intrin(
                    "void",
                    tirx.op.Op.get("tl.mlu_bang_gemm"),
                    _access_ptr(self.CRegion.buffer, self.CRegion, 2),
                    a_ptr,
                    _access_ptr(self.BRegion.buffer, self.BRegion, 1),
                    tirx.IntImm("int32", self.M),
                    tirx.IntImm("int32", self.N),
                    tirx.IntImm("int32", self.K),
                    self.clear_accum,
                )
            T.evaluate(call)

        return _Simplify(_gemm_bang, inline_let=True)


register_gemm_impl(
    "mlu.Gemm",
    GEMM_INST_BANG,
    lambda target: target.kind.name == "mlu",
    GemmBang,
)
