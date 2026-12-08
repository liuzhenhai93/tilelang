"""MLU-only TIR transform passes (the python-implemented half).

``tilelang/mlu/pipeline.py`` owns the pass ORDER; the python passes live
here, mirroring ``tilelang/ascend/transform``. The C++ passes live in
``src/mlu``.
"""

from __future__ import annotations

import os
import sys

from tvm import DataType, IRModule, s_tir, tirx
from tvm.ir import structural_equal
from tvm.target import Target
from tvm.tirx.stmt_functor import ir_transform, post_order_visit
from tvm.tirx.transform import prim_func_pass

import tilelang
from tilelang.backend.pass_pipeline import PassPipeline
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    should_enable_race_check,
    should_force_let_inline,
)


def _mlu_scalar_warn_enabled() -> bool:
    """Return whether LowerMLUElementwise should report kept scalar loops."""
    return os.environ.get("TL_MLU_SCALAR_WARN", "0") == "1"


def _mlu_perf_warn_enabled() -> bool:
    """Return whether MLU performance/degradation diagnostics are enabled."""
    for env_key in ("TL_MLU_PERF_WARN", "TL_MLU_MEM_REPORT"):
        val = os.environ.get(env_key, "").strip().lower()
        if val not in ("", "0", "false", "off"):
            return True
    return False


def _warn_mlu_perf(msg: str) -> None:
    print(f"[MLU perf] {msg}", file=sys.stderr)


def _warn_mlu_scalar_loop(loop: tirx.For, store: tirx.BufferStore, reason: str) -> None:
    """Emit a stderr diagnostic for an NRAM loop that stayed scalar."""
    extent = _const_int(loop.extent)
    extent_s = str(extent) if extent is not None else str(loop.extent)
    print(
        f"[TL_MLU_SCALAR_WARN] kept scalar loop `{loop.loop_var.name}` "
        f"extent={extent_s} store={store.buffer.name}:{store.buffer.scope()}:"
        f"{store.buffer.dtype} ({reason})",
        file=sys.stderr,
    )


def _int_arg(x):
    """x as an int32 PrimExpr: a python int -> IntImm; an already-symbolic
    PrimExpr passes through (the runtime-extent matchers produce
    symbolic rows/cols -- wrapping them in IntImm trips the py
    binding)."""
    if isinstance(x, tirx.PrimExpr):
        return x
    return tirx.IntImm("int32", x)


def _const_int(expr) -> int | None:
    if isinstance(expr, tirx.IntImm):
        return int(expr.value)
    return None


def _collect_loop_vars(fn_body) -> list:
    """Every For loop variable in the function, for loop-variant checks."""
    vars_found: list = []

    def visit(node) -> None:
        if isinstance(node, tirx.For):
            vars_found.append(node.loop_var)

    post_order_visit(fn_body, visit)
    return vars_found


def _uses_sync_io(fn_body) -> bool:
    """True when the kernel manages GDRAM load waits with __sync_io itself."""
    found = [False]

    def visit(node) -> None:
        if isinstance(node, tirx.Call):
            name = getattr(node, "name", None)
            if name is None and len(node.args) >= 1:
                a0 = node.args[0]
                if isinstance(a0, tirx.StringImm):
                    name = a0.value
            if name in ("__sync_io", "__sync_io_move_compute"):
                found[0] = True

    post_order_visit(fn_body, visit)
    return found[0]


def LowerMLUElementwise():
    """Replace contiguous NRAM scalar loops with BANG NFU calls.

    Unit-stride panels that only move bytes become one ``__memcpy``. A fused
    store of ``cast(output / row_sum)`` divides each row in place, casts the
    owned panel once, then copies that panel in one transfer. Other shapes
    keep the scalar loop. Set ``TL_MLU_SCALAR_WARN=1`` to print each kept
    leaf NRAM store loop (extent >= 16) that failed to match an NFU pattern.
    """

    def pass_fn(func: tirx.PrimFunc, mod, ctx):
        del mod, ctx
        from tvm import arith, ir as tvm_ir

        analyzer = arith.Analyzer()
        all_loop_vars = _collect_loop_vars(func.body)
        uses_sync_io = _uses_sync_io(func.body)
        # The gemm A/C fragments: loads into these are issued async (the old
        # split-pass behavior). NOTE (2026-11-02): __memcpy_async LOADS have
        # NO fence on this stack -- sync("io"/"move"/"cluster") and even the
        # raw pio-tagged barrier all return without waiting (probe_fence.py
        # / probe_syncload.py / probe_barpio.py). An async load is only
        # drained by a LATER SYNC __memcpy. Do not extend this set: an
        # unfenced async load races its consumer (stale filters -> wrong
        # output).
        gemm_ac_vars: set = set()

        def scan_gemm(node) -> None:
            if isinstance(node, tirx.Call) and len(node.args) >= 4:
                callee = getattr(node, "op", None)
                name = str(getattr(callee, "name", "")) if callee is not None else ""
                if name == "tl.mlu_nram_gemm":
                    for slot in (1, 2):
                        acc = node.args[slot]
                        if isinstance(acc, tirx.Call) and len(acc.args) >= 2:
                            gemm_ac_vars.add(acc.args[1])

        post_order_visit(func.body, scan_gemm)
        loop_var_stack: list[tirx.Var] = []
        warned_scalar_loops: set[tuple] = set()

        def is_private(buffer) -> bool:
            return buffer.scope() in ("local.fragment", "local", "local.var")

        def is_shared(buffer) -> bool:
            return buffer.scope() in ("shared", "shared.dyn")

        def uses_var(expr, var: tirx.Var) -> bool:
            found = False

            def visit(node) -> None:
                nonlocal found
                if isinstance(node, tirx.Var) and node.same_as(var):
                    found = True

            post_order_visit(expr, visit)
            return found

        def with_body(loop, body):
            return tirx.For(
                loop.loop_var,
                loop.min,
                loop.extent,
                loop.kind,
                body,
                loop.thread_binding,
                loop.annotations,
                loop.step,
            )

        def flat_index(buffer, indices):
            indices = list(indices)
            shape = list(buffer.shape)
            if len(indices) == 1:
                return indices[0]
            if len(indices) != len(shape):
                return None
            strides = list(buffer.strides) if buffer.strides is not None else []
            if len(strides) == len(shape):
                offset = indices[0] * strides[0]
                for index, stride in zip(indices[1:], strides[1:]):
                    offset = offset + index * stride
                return offset
            if len(strides) != 0:
                return None
            offset = indices[0]
            for dim, index in zip(shape[1:], indices[1:]):
                offset = offset * dim + index
            return offset

        def element_ptr(buffer, offset, length, rw_mask):
            # length may be a runtime expression (dynamic seq): the
            # tvm_access_ptr count accepts a PrimExpr
            length_arg = (length if isinstance(length, tirx.PrimExpr)
                          else tirx.IntImm("int32", int(length)))
            return tirx.op.tvm_access_ptr(
                tirx.op.type_annotation(buffer.dtype),
                buffer.data,
                offset,
                length_arg,
                tirx.IntImm("int32", rw_mask),
            )

        direction_names = {0: "GDRAM2NRAM", 1: "NRAM2GDRAM"}
        _io_stream_dirs = frozenset({
            "GDRAM2NRAM", "NRAM2GDRAM", "GDRAM2WRAM", "GDRAM2SRAM", "SRAM2GDRAM",
        })

        def _memcpy_callee(direction_name: str, async_copy: bool = False, io_stream=None) -> str:
            if io_stream is not None:
                if direction_name not in _io_stream_dirs:
                    raise ValueError(
                        f"MLU io_stream={io_stream} only supports {_io_stream_dirs}, "
                        f"got direction={direction_name!r}."
                    )
                return "__memcpy_io0_async" if io_stream == 0 else "__memcpy_io1_async"
            return "__memcpy_async" if async_copy else "__memcpy"

        def _check_gdram_dma_perf(direction_name: str, seg_bytes_expr, is_strided: bool) -> None:
            if not _mlu_perf_warn_enabled():
                return
            seg_b = _const_int(analyzer.simplify(seg_bytes_expr))
            if seg_b is None:
                return
            if direction_name in ("NRAM2GDRAM", "SRAM2GDRAM"):
                if seg_b < 64:
                    _warn_mlu_perf(
                        f"{direction_name} segment {seg_b}B < 64B triggers DRAM "
                        f"Read-Modify-Write (BANG C 101 §5.4.1 p. 61)."
                    )
                elif seg_b < 512 or (seg_b % 512) != 0:
                    _warn_mlu_perf(
                        f"{direction_name} segment {seg_b}B is < 512B or not 512B-aligned; "
                        f"smaller transfer packets reduce bandwidth (BANG C 101 §5.4.1 p. 61)."
                    )
            elif is_strided and direction_name in ("GDRAM2NRAM", "GDRAM2SRAM", "GDRAM2WRAM"):
                if seg_b < 512:
                    _warn_mlu_perf(
                        f"strided {direction_name} segment {seg_b}B < 512B splits into narrow "
                        f"packets (BANG C 101 §5.4.2.1 pp. 63-64; prefer contiguous load + Move)."
                    )

        def memcpy_stmt(
            dst, dst_offset, src, src_offset, nbytes, direction, async_copy=False, io_stream=None
        ):
            dst_count = nbytes // (dst.dtype.bits // 8)
            src_count = nbytes // (src.dtype.bits // 8)
            direction_name = (
                direction if isinstance(direction, str) else direction_names[direction]
            )
            _check_gdram_dma_perf(direction_name, nbytes, is_strided=False)
            name = _memcpy_callee(direction_name, async_copy, io_stream)
            nbytes_arg = (nbytes if isinstance(nbytes, tirx.PrimExpr)
                          else tirx.IntImm("int32", nbytes))
            return tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    name,
                    element_ptr(dst, dst_offset, dst_count, 2),
                    element_ptr(src, src_offset, src_count, 1),
                    nbytes_arg,
                    tirx.call_extern("int32", direction_name),
                )
            )

        def memcpy_2d_stmt(
            dst,
            dst_offset,
            src,
            src_offset,
            seg_bytes,
            direction,
            dst_stride_bytes,
            src_stride_bytes,
            segnum,
            dst_span_elems,
            src_span_elems,
            async_copy=False,
            io_stream=None,
        ):
            direction_name = (
                direction if isinstance(direction, str) else direction_names[direction]
            )
            _check_gdram_dma_perf(direction_name, seg_bytes, is_strided=True)
            name = _memcpy_callee(direction_name, async_copy, io_stream)
            return tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    name,
                    element_ptr(dst, dst_offset, dst_span_elems, 2),
                    element_ptr(src, src_offset, src_span_elems, 1),
                    _int_arg(seg_bytes),
                    tirx.call_extern("int32", direction_name),
                    _int_arg(dst_stride_bytes),
                    _int_arg(src_stride_bytes),
                    _int_arg(segnum),
                )
            )

        def memcpy_3d_stmt(
            dst,
            dst_offset,
            src,
            src_offset,
            seg_bytes,
            direction,
            dst_stride0_bytes,
            dst_segnum1,
            dst_stride1_bytes,
            dst_segnum2,
            src_stride0_bytes,
            src_segnum1,
            src_stride1_bytes,
            src_segnum2,
            dst_span_elems,
            src_span_elems,
            async_copy=False,
            io_stream=None,
        ):
            direction_name = (
                direction if isinstance(direction, str) else direction_names[direction]
            )
            _check_gdram_dma_perf(direction_name, seg_bytes, is_strided=True)
            name = _memcpy_callee(direction_name, async_copy, io_stream)
            return tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    name,
                    element_ptr(dst, dst_offset, dst_span_elems, 2),
                    element_ptr(src, src_offset, src_span_elems, 1),
                    _int_arg(seg_bytes),
                    tirx.call_extern("int32", direction_name),
                    _int_arg(dst_stride0_bytes),
                    _int_arg(dst_segnum1),
                    _int_arg(dst_stride1_bytes),
                    _int_arg(dst_segnum2),
                    _int_arg(src_stride0_bytes),
                    _int_arg(src_segnum1),
                    _int_arg(src_stride1_bytes),
                    _int_arg(src_segnum2),
                )
            )

        def fill_stmt(dst, dst_offset, src, src_offset, nbytes):
            """The in-stream LSU fill (the Triton producer form,
            fa_kernel.mlisa's ld.nopred.stride.sram.gdram): a regular
            LSU instruction in the producer's program order -- the
            round's cluster barrier genuinely publishes it (the DMA
            engine's completion has no fence contract with the barrier,
            and it measured 3.7x slower: 2.6 vs 9.4 GB/s)."""
            if str(dst.dtype) != "bfloat16":
                return memcpy_stmt(dst, dst_offset, src, src_offset, nbytes, "GDRAM2SRAM", False)
            elem_count = nbytes // (dst.dtype.bits // 8)
            return tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__tl_mlu_ld_sram_gdram_n",
                    element_ptr(dst, dst_offset, elem_count, 2),
                    element_ptr(src, src_offset, elem_count, 1),
                    nbytes if isinstance(nbytes, tirx.PrimExpr)
                    else tirx.IntImm("int32", nbytes),
                )
            )

        def guard_positive(body_stmt, *extents):
            conds = []
            for ext in extents:
                ext_expr = _int_arg(ext)
                if not analyzer.can_prove(ext_expr > 0):
                    conds.append(ext_expr > 0)
            if not conds:
                return body_stmt
            cond = conds[0]
            for c in conds[1:]:
                cond = tirx.And(cond, c)
            return tirx.IfThenElse(analyzer.simplify(cond), body_stmt, None)

        def prove_same(lhs, rhs) -> bool:
            if analyzer.can_prove_equal(lhs, rhs):
                return True
            return structural_equal(analyzer.simplify(lhs), analyzer.simplify(rhs))

        def unit_step(loop) -> bool:
            return loop.step is None or _const_int(loop.step) == 1

        def sync_stmt(name):
            return tirx.Evaluate(tirx.call_extern("void", name))

        def _scope_kind(scope: str) -> str:
            if scope in ("local", "local.fragment", "local.var", "nram"):
                return "nram"
            if scope in ("shared", "shared.dyn"):
                return "sram"
            if scope in ("local.wram", "wram"):
                return "wram"
            if scope == "global":
                return "gdram"
            return scope

        _DIR_TABLE = {
            ("nram", "gdram"): "GDRAM2NRAM",
            ("gdram", "nram"): "NRAM2GDRAM",
            ("nram", "nram"): "NRAM2NRAM",
            ("sram", "gdram"): "GDRAM2SRAM",
            ("gdram", "sram"): "SRAM2GDRAM",
            ("sram", "sram"): "SRAM2SRAM",
            ("nram", "sram"): "SRAM2NRAM",
            ("sram", "nram"): "NRAM2SRAM",
            ("wram", "gdram"): "GDRAM2WRAM",
            ("wram", "nram"): "NRAM2WRAM",
            ("wram", "sram"): "SRAM2WRAM",
            ("nram", "wram"): "WRAM2NRAM",
        }

        def _validate_wram_1d(dst_scope: str, src_scope: str, nbytes_expr) -> None:
            if "wram" not in (_scope_kind(dst_scope), _scope_kind(src_scope)):
                return
            nb = _const_int(analyzer.simplify(nbytes_expr))
            if nb is not None and nb % 16 != 0:
                raise ValueError(
                    f"MLU WRAM 1D __memcpy requires byte size to be 16-byte aligned "
                    f"(BANG C §3.1.2), got {nb} bytes."
                )

        def _validate_wram_2d3d(dst_scope: str, *dst_strides_bytes) -> None:
            if _scope_kind(dst_scope) != "wram":
                return
            for st in dst_strides_bytes:
                sv = _const_int(analyzer.simplify(st))
                if sv is not None and sv % 8 != 0:
                    raise ValueError(
                        f"MLU WRAM 2D/3D __memcpy requires dst_stride to be 8-byte aligned "
                        f"(BANG C §3.2.2 / §3.3.2), got {sv} bytes."
                    )

        def _emit_2d_memcpy_safe(
            dst_buf,
            dst_start,
            src_buf,
            src_start,
            cols,
            rows,
            dst_row_stride,
            src_row_stride,
            direction_name: str,
            elem_bytes: int,
            async_flag: bool,
            io_stream,
            loop_dtype: str,
        ):
            seg_bytes = analyzer.simplify(_int_arg(cols) * elem_bytes)
            dst_stride_bytes = analyzer.simplify(dst_row_stride * elem_bytes)
            src_stride_bytes = analyzer.simplify(src_row_stride * elem_bytes)
            _validate_wram_2d3d(dst_buf.scope(), dst_stride_bytes)

            def _single(r_off, n_rows):
                segnum = analyzer.simplify(_int_arg(n_rows) - 1)
                d_off = analyzer.simplify(dst_start + r_off * dst_row_stride)
                s_off = analyzer.simplify(src_start + r_off * src_row_stride)
                d_span = analyzer.simplify(segnum * dst_row_stride + cols)
                s_span = (
                    analyzer.simplify(segnum * src_row_stride + cols)
                    if analyzer.can_prove(src_row_stride >= 0)
                    else cols
                )
                return memcpy_2d_stmt(
                    dst_buf,
                    d_off,
                    src_buf,
                    s_off,
                    seg_bytes,
                    direction_name,
                    dst_stride_bytes,
                    src_stride_bytes,
                    segnum,
                    d_span,
                    s_span,
                    async_flag,
                    io_stream=io_stream,
                )

            rows_const = _const_int(rows)
            if (rows_const is not None and 1 <= rows_const <= 65536) or analyzer.can_prove(
                _int_arg(rows) <= 65536
            ):
                return guard_positive(_single(tirx.IntImm(loop_dtype, 0), rows), rows, cols)

            chunk_var = tirx.Var("dma_c", loop_dtype)
            chunk_lim = tirx.IntImm(loop_dtype, 65536)
            n_chunks = tirx.FloorDiv(_int_arg(rows) + 65535, chunk_lim)
            rem_rows = tirx.Min(chunk_lim, _int_arg(rows) - chunk_var * chunk_lim)
            chunk_loop = tirx.For(
                chunk_var,
                tirx.IntImm(loop_dtype, 0),
                n_chunks,
                tirx.ForKind.SERIAL,
                _single(chunk_var * chunk_lim, rem_rows),
            )
            if rows_const is not None and rows_const > 65536:
                return guard_positive(chunk_loop, rows, cols)
            return guard_positive(
                tirx.IfThenElse(
                    _int_arg(rows) <= 65536,
                    _single(tirx.IntImm(loop_dtype, 0), rows),
                    chunk_loop,
                ),
                rows,
                cols,
            )


        def _try_memcpy_3d(loops, store, load, explicit_async, io_stream):
            from tvm.tirx.stmt_functor import substitute

            lp2, lp1, lp0 = loops
            if (
                not unit_step(lp2)
                or not unit_step(lp1)
                or not unit_step(lp0)
                or _const_int(lp0.min) != 0
            ):
                return None
            dir_name = _DIR_TABLE.get(
                (_scope_kind(store.buffer.scope()), _scope_kind(load.buffer.scope()))
            )
            if dir_name is None:
                return None
            sflat = flat_index(store.buffer, store.indices)
            lflat = flat_index(load.buffer, load.indices)
            if sflat is None or lflat is None:
                return None
            v0 = {lp2.loop_var: lp2.min, lp1.loop_var: lp1.min, lp0.loop_var: lp0.min}
            s_start = substitute(sflat, v0)
            l_start = substitute(lflat, v0)
            v1 = {lp2.loop_var: lp2.min, lp1.loop_var: lp1.min + 1, lp0.loop_var: lp0.min}
            v2 = {lp2.loop_var: lp2.min + 1, lp1.loop_var: lp1.min, lp0.loop_var: lp0.min}
            s_st0 = analyzer.simplify(substitute(sflat, v1) - s_start)
            s_st1 = analyzer.simplify(substitute(sflat, v2) - s_start)
            l_st0 = analyzer.simplify(substitute(lflat, v1) - l_start)
            l_st1 = analyzer.simplify(substitute(lflat, v2) - l_start)
            loop_vars = (lp2.loop_var, lp1.loop_var, lp0.loop_var)
            for st in (s_st0, s_st1, l_st0, l_st1):
                if any(uses_var(st, v) for v in loop_vars):
                    return None
            if not (
                prove_same(
                    sflat,
                    s_start + (lp2.loop_var - lp2.min) * s_st1 + (lp1.loop_var - lp1.min) * s_st0 + lp0.loop_var,
                )
                and prove_same(
                    lflat,
                    l_start + (lp2.loop_var - lp2.min) * l_st1 + (lp1.loop_var - lp1.min) * l_st0 + lp0.loop_var,
                )
            ):
                return None
            d2, d1, d0 = lp2.extent, lp1.extent, lp0.extent
            for d in (d1, d2):
                dc = _const_int(d)
                if dc is not None and not (1 <= dc <= 65536):
                    return None
                if dc is None and not analyzer.can_prove(_int_arg(d) <= 65536):
                    return None
            if (
                analyzer.can_prove(tirx.abs(s_st0) < d0)
                or analyzer.can_prove(tirx.abs(s_st1) < d0)
                or analyzer.can_prove(s_st0 == 0)
                or analyzer.can_prove(s_st1 == 0)
            ):
                return None
            elem_bytes = store.buffer.dtype.bits // 8
            seg_bytes = analyzer.simplify(_int_arg(d0) * elem_bytes)
            dst_st0_b = analyzer.simplify(s_st0 * elem_bytes)
            dst_st1_b = analyzer.simplify(s_st1 * elem_bytes)
            src_st0_b = analyzer.simplify(l_st0 * elem_bytes)
            src_st1_b = analyzer.simplify(l_st1 * elem_bytes)
            _validate_wram_2d3d(store.buffer.scope(), dst_st0_b, dst_st1_b)
            seg1 = analyzer.simplify(_int_arg(d1) - 1)
            seg2 = analyzer.simplify(_int_arg(d2) - 1)
            d_span = (
                analyzer.simplify(seg2 * s_st1 + seg1 * s_st0 + d0)
                if (analyzer.can_prove(s_st0 >= 0) and analyzer.can_prove(s_st1 >= 0))
                else d0
            )
            s_span = (
                analyzer.simplify(seg2 * l_st1 + seg1 * l_st0 + d0)
                if (analyzer.can_prove(l_st0 >= 0) and analyzer.can_prove(l_st1 >= 0))
                else d0
            )
            return guard_positive(
                memcpy_3d_stmt(
                    store.buffer, s_start, load.buffer, l_start,
                    seg_bytes, dir_name,
                    dst_st0_b, seg1, dst_st1_b, seg2,
                    src_st0_b, seg1, src_st1_b, seg2,
                    d_span, s_span,
                    async_copy=explicit_async,
                    io_stream=io_stream,
                ),
                d2, d1, d0,
            )

        def try_memcpy(stmt):
            import os as _os
            _dbg = _os.environ.get("TL_MLU_DEBUG_MATCH") == "1"
            all_loops: list[tirx.For] = []
            cur = stmt
            while isinstance(cur, tirx.For) and len(all_loops) < 4:
                all_loops.append(cur)
                cur = cur.body
            leaf = cur
            dst_pred = None
            if isinstance(leaf, tirx.IfThenElse):
                if leaf.else_case is not None or not isinstance(leaf.then_case, tirx.BufferStore):
                    if _dbg:
                        print(f"[cpy] skip: body=IfThenElse(else={leaf.else_case is not None})", file=sys.stderr)
                    return None
                dst_pred = leaf.condition
                store = leaf.then_case
            elif isinstance(leaf, tirx.BufferStore):
                store = leaf
                dst_pred = store.predicate
            else:
                if _dbg:
                    print(f"[cpy] skip: body={type(leaf).__name__}", file=sys.stderr)
                return None

            src_pred = None
            cast_to = None
            val = store.value
            if isinstance(val, tirx.Call):
                op_name = str(getattr(val.op, "name", ""))
                if op_name in ("tirx.if_then_else", "tir.if_then_else") and len(val.args) == 3:
                    if isinstance(val.args[1], tirx.BufferLoad):
                        src_pred = val.args[0]
                        val = val.args[1]
            if isinstance(val, tirx.Cast) and isinstance(val.value, tirx.BufferLoad):
                if (
                    store.buffer.scope() == "global"
                    and is_private(val.value.buffer)
                    and str(val.value.buffer.dtype) == "float32"
                    and str(val.dtype) == str(store.buffer.dtype)
                    and str(val.dtype) in ("bfloat16", "float16")
                ):
                    cast_to = str(val.dtype)
                    val = val.value
                elif (
                    is_private(store.buffer)
                    and val.value.buffer.scope() == "global"
                    and str(val.dtype) == "float32"
                    and str(store.buffer.dtype) == "float32"
                    and str(val.value.buffer.dtype) in ("bfloat16", "float16")
                ):
                    cast_to = "float32"
                    val = val.value
            if not isinstance(val, tirx.BufferLoad):
                if _dbg:
                    v = store.value
                    extra = ""
                    if isinstance(v, tirx.Call) and v.args:
                        extra = f" callee={v.args[0]}"
                    elif isinstance(v, tirx.Cast):
                        extra = f" value_type={type(v.value).__name__}"
                    print(f"[cpy] skip: store={type(store.value).__name__}{extra}"
                          f" pred={dst_pred is not None}", file=sys.stderr)
                return None
            load = val
            if getattr(load, "predicate", None) is not None:
                src_pred = load.predicate if src_pred is None else tirx.And(src_pred, load.predicate)

            ann = getattr(stmt, "annotations", None)
            marker = ann["mlu_sync"] if (ann is not None and "mlu_sync" in ann) else None
            marker_val = _const_int(marker)
            explicit_async = marker_val is not None and (marker_val & 1) == 0
            no_bounds_check = marker_val is not None and (marker_val & 2) != 0
            io_stream = (
                (1 if (marker_val & 8) else 0)
                if (marker_val is not None and (marker_val & 4) != 0)
                else None
            )

            if (dst_pred is not None or src_pred is not None) and not no_bounds_check:
                for lp in all_loops:
                    analyzer.bind(
                        lp.loop_var,
                        tvm_ir.Range.from_min_extent(lp.min, lp.extent),
                        allow_override=True,
                    )

                def _can_prove_pred(pred) -> bool:
                    if analyzer.can_prove(pred, arith.ProofStrength.SYMBOLIC_BOUND):
                        return True
                    local_ana = arith.Analyzer()
                    for lp in all_loops:
                        local_ana.bind(
                            lp.loop_var,
                            tvm_ir.Range.from_min_extent(lp.min, lp.extent),
                        )
                    return local_ana.can_prove(pred, arith.ProofStrength.SYMBOLIC_BOUND)

                for pred_name, pred in (("dst", dst_pred), ("src", src_pred)):
                    if pred is not None and not _can_prove_pred(pred):
                        if _dbg:
                            print(f"[cpy] skip: unproved {pred_name}_pred={pred}", file=sys.stderr)
                        return None

            if cast_to is None and str(store.buffer.dtype) != str(load.buffer.dtype):
                if _dbg:
                    print(f"[cpy] skip: dtype {store.buffer.dtype} vs {load.buffer.dtype}", file=sys.stderr)
                return None
            if _dbg:
                print(f"[cpy] reach: store={store.buffer.name}({store.buffer.scope()}) "
                      f"load={load.buffer.name}({load.buffer.scope()})", file=sys.stderr)

            from tvm.tirx.stmt_functor import substitute

            # Peel leading extent-1 loops if >1 loop, keeping up to 3 active loops.
            unit_subs = {}
            while len(all_loops) > 1 and _const_int(all_loops[0].extent) == 1:
                lp = all_loops.pop(0)
                unit_subs[lp.loop_var] = lp.min
            if len(all_loops) > 3:
                return None
            if unit_subs:
                store = tirx.BufferStore(
                    store.buffer,
                    store.value,
                    [analyzer.simplify(substitute(i, unit_subs)) for i in store.indices],
                    store.predicate,
                )
                load = tirx.BufferLoad(
                    load.buffer,
                    [analyzer.simplify(substitute(i, unit_subs)) for i in load.indices],
                    load.predicate,
                )
            if len(all_loops) == 3:
                if cast_to is not None:
                    return None
                return _try_memcpy_3d(all_loops, store, load, explicit_async, io_stream)

            outer = all_loops[0]
            inner = all_loops[1] if len(all_loops) == 2 else None
            # rows/cols may be RUNTIME extents (dynamic shapes): the
            # nbytes and the element_ptr lengths become expressions, and
            # the DMA/in-stream fill take runtime counts. The affine
            # unit-step checks below still gate the match.
            rows = outer.extent if inner is not None else tirx.IntImm("int32", 1)
            cols = inner.extent if inner is not None else outer.extent
            if (
                inner is not None
                and (_const_int(inner.min) != 0 or not unit_step(inner))
                or not unit_step(outer)
            ):
                return None
            nbytes_head = rows * cols * (store.buffer.dtype.bits // 8)

            dst_kind = _scope_kind(store.buffer.scope())
            src_kind = _scope_kind(load.buffer.scope())
            dir_name = _DIR_TABLE.get((dst_kind, src_kind))

            # Handle SRAM / WRAM / NRAM<->NRAM(2D strided) in unified affine path.
            if "sram" in (dst_kind, src_kind) or "wram" in (dst_kind, src_kind) or (
                dst_kind == "nram" and src_kind == "nram"
            ):
                if cast_to is not None or dir_name is None:
                    return None
                if inner is None:
                    element = outer.loop_var
                    vmap = {outer.loop_var: outer.min}
                else:
                    element = outer.loop_var * _int_arg(cols) + inner.loop_var
                    vmap = {outer.loop_var: outer.min, inner.loop_var: inner.min}
                element_start = substitute(element, vmap)
                sflat = flat_index(store.buffer, store.indices)
                lflat = flat_index(load.buffer, load.indices)
                if sflat is None or lflat is None:
                    return None
                s_start = substitute(sflat, vmap)
                l_start = substitute(lflat, vmap)
                if dst_kind == "wram" and src_kind == "sram":
                    # Preserve FlashAttention's ld.3d fast path for (128, 64) bf16.
                    geo = (_const_int(rows) * _const_int(cols) == 8192
                           and str(store.buffer.dtype) == "bfloat16")
                    d0 = _const_int(store.buffer.shape[0])
                    d1 = _const_int(store.buffer.shape[1])
                    if geo and d0 == 128 and d1 == 64 and prove_same(
                            sflat, s_start + (element - element_start)):
                        if prove_same(lflat,
                                      l_start + (element - element_start)):
                            return tirx.Evaluate(tirx.call_extern(
                                "void", "__tl_mlu_ld3d_k",
                                element_ptr(store.buffer, s_start,
                                            rows * cols, 2),
                                element_ptr(load.buffer, l_start,
                                            rows * cols, 1),
                            ))
                flat_match = prove_same(
                    sflat, s_start + (element - element_start)
                ) and prove_same(
                    lflat, l_start + (element - element_start)
                )
                if flat_match:
                    # Leave contiguous NRAM<->NRAM to try_elementwise (__bang_move).
                    if dst_kind == "nram" and src_kind == "nram":
                        return None
                    if dir_name == "GDRAM2SRAM" and not explicit_async and io_stream is None:
                        return guard_positive(
                            fill_stmt(
                                store.buffer, s_start, load.buffer, l_start,
                                nbytes_head,
                            ),
                            rows,
                            cols,
                        )
                    _validate_wram_1d(store.buffer.scope(), load.buffer.scope(), nbytes_head)
                    return guard_positive(
                        memcpy_stmt(
                            store.buffer, s_start, load.buffer, l_start,
                            nbytes_head, dir_name, explicit_async, io_stream=io_stream,
                        ),
                        rows,
                        cols,
                    )
                if inner is not None:
                    next_row = {outer.loop_var: outer.min + 1, inner.loop_var: inner.min}
                    s_row_stride = analyzer.simplify(substitute(sflat, next_row) - s_start)
                    l_row_stride = analyzer.simplify(substitute(lflat, next_row) - l_start)
                    if (
                        not uses_var(s_row_stride, outer.loop_var)
                        and not uses_var(s_row_stride, inner.loop_var)
                        and not uses_var(l_row_stride, outer.loop_var)
                        and not uses_var(l_row_stride, inner.loop_var)
                        and prove_same(
                            sflat,
                            s_start + (outer.loop_var - outer.min) * s_row_stride + inner.loop_var,
                        )
                        and prove_same(
                            lflat,
                            l_start + (outer.loop_var - outer.min) * l_row_stride + inner.loop_var,
                        )
                    ):
                        if (
                            not analyzer.can_prove(s_row_stride < cols)
                            and not analyzer.can_prove(s_row_stride <= 0)
                        ):
                            elem_bytes = store.buffer.dtype.bits // 8
                            return _emit_2d_memcpy_safe(
                                store.buffer,
                                s_start,
                                load.buffer,
                                l_start,
                                cols,
                                rows,
                                s_row_stride,
                                l_row_stride,
                                dir_name,
                                elem_bytes,
                                explicit_async,
                                io_stream,
                                outer.loop_var.dtype,
                            )
                return None

            if is_private(store.buffer) and load.buffer.scope() == "global":
                direction = 0
                private, global_buf = store.buffer, load.buffer
                private_index = flat_index(private, store.indices)
                global_indices = list(load.indices)
            elif store.buffer.scope() == "global" and is_private(load.buffer):
                direction = 1
                private, global_buf = load.buffer, store.buffer
                private_index = flat_index(private, load.indices)
                global_indices = list(store.indices)
            else:
                return None
            if private_index is None:
                return None

            glinear = flat_index(global_buf, global_indices)
            if glinear is None:
                return None
            if inner is None:
                # Single-loop form: the one loop walks the contiguous dim.
                element = outer.loop_var
                vmap = {outer.loop_var: outer.min}
            else:
                element = outer.loop_var * _int_arg(cols) + inner.loop_var
                vmap = {outer.loop_var: outer.min, inner.loop_var: inner.min}
            element_start = substitute(element, vmap)
            local_start = substitute(private_index, vmap)
            global_start = substitute(glinear, vmap)
            elem_bytes = (
                load.buffer.dtype.bits // 8
                if cast_to == "float32"
                else store.buffer.dtype.bits // 8
            )
            # Software pipelining may add a leading buffer-version dimension to
            # the private tile (``k[v, i, j]``).  Accept it as long as the
            # version offset is invariant across the matched loops, i.e. the
            # private flat index is ``element + c`` for a loop-invariant ``c``.
            contiguous_match = (
                prove_same(private_index, element + (local_start - element_start))
                and prove_same(glinear, global_start + (element - element_start))
            )

            p_row_stride = None
            g_row_stride = None
            if not contiguous_match:
                if inner is None:
                    return None
                next_row = {outer.loop_var: outer.min + 1, inner.loop_var: inner.min}
                p_row_stride = analyzer.simplify(
                    substitute(private_index, next_row) - local_start
                )
                g_row_stride = analyzer.simplify(
                    substitute(glinear, next_row) - global_start
                )
                if (
                    uses_var(p_row_stride, outer.loop_var)
                    or uses_var(p_row_stride, inner.loop_var)
                    or uses_var(g_row_stride, outer.loop_var)
                    or uses_var(g_row_stride, inner.loop_var)
                ):
                    return None
                if not (
                    prove_same(
                        private_index,
                        local_start
                        + (outer.loop_var - outer.min) * p_row_stride
                        + inner.loop_var,
                    )
                    and prove_same(
                        glinear,
                        global_start
                        + (outer.loop_var - outer.min) * g_row_stride
                        + inner.loop_var,
                    )
                ):
                    return None
                dst_row_stride = p_row_stride if direction == 0 else g_row_stride
                if (
                    analyzer.can_prove(dst_row_stride < cols)
                    or analyzer.can_prove(dst_row_stride <= 0)
                ):
                    return None

            # T.copy(..., sync=False) sets mlu_sync bit 0 to 0 on the outermost
            # loop. That one copy is __memcpy_async; the caller still owes sync("io").
            # An explicit ring buffer (e.g. ``k[ko % 2]``) keeps
            # ``versions * rows * cols`` elements and each copy targets one
            # slot at a ``rows * cols``-aligned offset. Load copies into such
            # a slot become ``__memcpy_async`` so the DMA overlaps compute;
            # the source's ``T.sync("io")`` waits for them. Stores to global
            # stay synchronous.
            total = 1
            for dim in private.shape:
                const = _const_int(dim)
                if const is None:
                    total = None
                    break
                total *= const
            if contiguous_match:
                slot_cols = cols
            else:
                p_stride_const = _const_int(p_row_stride)
                slot_cols = p_row_stride if (p_stride_const is not None and p_stride_const > 0) else None
            tile_c = _const_int(rows * slot_cols) if slot_cols is not None else None
            versioned = (
                os.environ.get("TL_MLU_SYNC_COPY") != "1"
                and total is not None
                and tile_c is not None
                and tile_c > 0
                and total % tile_c == 0
                and total // tile_c > 1
            )
            if direction == 0:
                async_flag = (
                    True
                    if (versioned or io_stream is not None)
                    else (
                        explicit_async
                        or (uses_sync_io and private.data in gemm_ac_vars)
                    )
                )
            else:
                async_flag = explicit_async or (io_stream is not None)

            if cast_to is not None:
                count_c = _const_int(analyzer.simplify(rows * cols))
                if count_c is None or count_c <= 0:
                    return None
                if not contiguous_match and not prove_same(p_row_stride, cols):
                    return None
                pad_count = ((count_c + 63) // 64) * 64
                if cast_to == "float32" and direction == 0:
                    src_dt = str(load.buffer.dtype)
                    cast_op = "__bang_bfloat162float" if src_dt == "bfloat16" else "__bang_half2float"
                    tmp = tirx.decl_buffer((pad_count,), src_dt, scope="local", name="in_cast")
                    if contiguous_match:
                        copy_stmt = memcpy_stmt(
                            tmp, 0, global_buf, global_start, count_c * elem_bytes, 0,
                            False, io_stream=io_stream,
                        )
                    else:
                        copy_stmt = _emit_2d_memcpy_safe(
                            tmp, 0, global_buf, global_start, cols, rows, cols, g_row_stride,
                            "GDRAM2NRAM", elem_bytes, False, io_stream, outer.loop_var.dtype,
                        )
                    cast_stmt = tirx.Evaluate(
                        tirx.call_extern(
                            "void",
                            cast_op,
                            element_ptr(private, local_start, count_c, 2),
                            element_ptr(tmp, 0, count_c, 1),
                            _int_arg(count_c),
                        )
                    )
                    stmts_seq = [tirx.AllocBuffer(tmp, {}), copy_stmt]
                    if io_stream is not None:
                        tmpl = (
                            "true, false, false, false, true, true, true, true"
                            if io_stream == 0
                            else "false, true, false, false, true, true, true, true"
                        )
                        stmts_seq.append(sync_stmt(f"__sync_io0_io1_move_compute<{tmpl}>"))
                    stmts_seq.append(cast_stmt)
                    return guard_positive(tirx.SeqStmt(stmts_seq), rows, cols)
                if direction != 1:
                    return None
                cast_op = "__bang_float2bfloat16" if cast_to == "bfloat16" else "__bang_float2half"
                tmp = tirx.decl_buffer((pad_count,), cast_to, scope="local", name="out_cast")
                cast_stmt = tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        cast_op,
                        element_ptr(tmp, 0, count_c, 2),
                        element_ptr(private, local_start, count_c, 1),
                        _int_arg(count_c),
                    )
                )
                if contiguous_match:
                    copy_stmt = memcpy_stmt(
                        global_buf, global_start, tmp, 0, count_c * elem_bytes, 1,
                        async_flag, io_stream=io_stream,
                    )
                else:
                    copy_stmt = _emit_2d_memcpy_safe(
                        global_buf, global_start, tmp, 0, cols, rows, g_row_stride, cols,
                        "NRAM2GDRAM", elem_bytes, async_flag, io_stream, outer.loop_var.dtype,
                    )
                return guard_positive(
                    tirx.SeqStmt([tirx.AllocBuffer(tmp, {}), cast_stmt, copy_stmt]),
                    rows,
                    cols,
                )

            if contiguous_match:
                nbytes = rows * cols * elem_bytes
                if direction == 0:
                    return guard_positive(
                        memcpy_stmt(
                            private,
                            local_start,
                            global_buf,
                            global_start,
                            nbytes,
                            0,
                            async_flag,
                            io_stream=io_stream,
                        ),
                        rows,
                        cols,
                    )
                return guard_positive(
                    memcpy_stmt(
                        global_buf,
                        global_start,
                        private,
                        local_start,
                        nbytes,
                        1,
                        async_flag,
                        io_stream=io_stream,
                    ),
                    rows,
                    cols,
                )

            if direction == 0:
                dst_buf, dst_start, dst_row_stride = private, local_start, p_row_stride
                src_buf, src_start, src_row_stride = global_buf, global_start, g_row_stride
            else:
                dst_buf, dst_start, dst_row_stride = global_buf, global_start, g_row_stride
                src_buf, src_start, src_row_stride = private, local_start, p_row_stride
            return _emit_2d_memcpy_safe(
                dst_buf,
                dst_start,
                src_buf,
                src_start,
                cols,
                rows,
                dst_row_stride,
                src_row_stride,
                direction_names[direction],
                elem_bytes,
                async_flag,
                io_stream,
                outer.loop_var.dtype,
            )

        def try_gather_scatter(stmt):
            """Lower 2D indexed gather/scatter loops over NRAM unsigned-int offsets
            into ``__bang_mul_scalar`` + ``__gather`` / ``__scatter`` (BANG C §3.12).
            """
            from tvm.tirx.stmt_functor import substitute

            def _peel_unit_for(node):
                subs = {}
                while isinstance(node, tirx.For) and _const_int(node.extent) == 1:
                    subs[node.loop_var] = node.min
                    node = node.body
                return node, subs

            inner, outer_subs = _peel_unit_for(stmt.body)
            if not isinstance(inner, tirx.For):
                return None
            leaf, inner_subs = _peel_unit_for(inner.body)
            if not isinstance(leaf, tirx.BufferStore):
                return None
            all_subs = {**outer_subs, **inner_subs}
            store = substitute(leaf, all_subs) if all_subs else leaf
            if store.predicate is not None or not isinstance(store.value, tirx.BufferLoad):
                return None
            load = store.value
            if getattr(load, "predicate", None) is not None:
                return None
            if str(store.buffer.dtype) != str(load.buffer.dtype):
                return None
            if not unit_step(stmt) or not unit_step(inner) or _const_int(inner.min) != 0:
                return None
            dir_name = _DIR_TABLE.get(
                (_scope_kind(store.buffer.scope()), _scope_kind(load.buffer.scope()))
            )
            if dir_name not in (
                "GDRAM2NRAM", "NRAM2GDRAM", "SRAM2NRAM", "NRAM2SRAM", "NRAM2NRAM", "GDRAM2GDRAM",
            ):
                return None
            rows_c = _const_int(stmt.extent)
            if rows_c is None or not (1 <= rows_c <= 65535):
                return None
            cols = inner.extent
            sflat = flat_index(store.buffer, store.indices)
            lflat = flat_index(load.buffer, load.indices)
            if sflat is None or lflat is None:
                return None

            from tvm.tirx.stmt_functor import substitute

            def _match_linear(flat_expr):
                if uses_var(flat_expr, stmt.loop_var) or uses_var(flat_expr, inner.loop_var):
                    v0 = {stmt.loop_var: stmt.min, inner.loop_var: inner.min}
                    start = substitute(flat_expr, v0)
                    st = analyzer.simplify(
                        substitute(flat_expr, {stmt.loop_var: stmt.min + 1, inner.loop_var: inner.min})
                        - start
                    )
                    if uses_var(st, stmt.loop_var) or uses_var(st, inner.loop_var):
                        return None
                    if not prove_same(flat_expr, start + (stmt.loop_var - stmt.min) * st + inner.loop_var):
                        return None
                    if analyzer.can_prove(st < cols) or analyzer.can_prove(st <= 0):
                        return None
                    return start, st
                return None

            def _match_indexed(flat_expr):
                # Expect base + idx_load * row_stride_elems + inner.loop_var
                idx_loads: list[tirx.BufferLoad] = []

                def _collect(node):
                    if isinstance(node, tirx.BufferLoad):
                        idx_loads.append(node)

                post_order_visit(flat_expr, _collect)
                if len(idx_loads) != 1:
                    return None
                idx_load = idx_loads[0]
                if not is_private(idx_load.buffer):
                    return None
                if str(idx_load.buffer.dtype) not in ("uint8", "uint16", "uint32", "uint64"):
                    return None
                if uses_var(idx_load, inner.loop_var):
                    return None
                idx_flat = flat_index(idx_load.buffer, idx_load.indices)
                if idx_flat is None:
                    return None
                idx_start = substitute(idx_flat, {stmt.loop_var: stmt.min})
                if not prove_same(idx_flat, idx_start + (stmt.loop_var - stmt.min)):
                    return None
                if uses_var(idx_start, stmt.loop_var) or uses_var(idx_start, inner.loop_var):
                    return None
                sym = tirx.Var("_gs_idx", "int32")
                rewritten = analyzer.simplify(
                    substitute(
                        flat_expr,
                        {inner.loop_var: tirx.IntImm(inner.loop_var.dtype, 0)},
                    )
                )
                if not prove_same(flat_expr - inner.loop_var, rewritten):
                    return None

                def _sub_idx(node):
                    if isinstance(node, tirx.Cast) and node.value.same_as(idx_load):
                        return tirx.Cast(node.dtype, sym)
                    if node.same_as(idx_load):
                        return tirx.Cast(node.dtype, sym)
                    return None

                expr_sym = ir_transform(tirx.Evaluate(rewritten), None, _sub_idx).value
                expr_sym = analyzer.simplify(expr_sym)
                base = analyzer.simplify(substitute(expr_sym, {sym: tirx.IntImm(sym.dtype, 0)}))
                stride_elems = analyzer.simplify(
                    substitute(expr_sym, {sym: tirx.IntImm(sym.dtype, 1)}) - base
                )
                if uses_var(base, stmt.loop_var) or uses_var(base, inner.loop_var) or uses_var(base, sym):
                    return None
                if uses_var(stride_elems, stmt.loop_var) or uses_var(stride_elems, inner.loop_var) or uses_var(stride_elems, sym):
                    return None
                if not prove_same(expr_sym, base + tirx.Cast(expr_sym.dtype, sym) * stride_elems):
                    return None
                if analyzer.can_prove(stride_elems <= 0):
                    return None
                return base, stride_elems, idx_load.buffer, idx_start

            lin_s = _match_linear(sflat)
            idx_l = _match_indexed(lflat)
            if lin_s is not None and idx_l is not None:
                is_gather = True
                lin_buf, lin_start, lin_stride = store.buffer, lin_s[0], lin_s[1]
                idx_buf_target, (idx_base, idx_row_stride, idx_buf, idx_start) = load.buffer, idx_l
            else:
                lin_l = _match_linear(lflat)
                idx_s = _match_indexed(sflat)
                if lin_l is None or idx_s is None:
                    return None
                is_gather = False
                lin_buf, lin_start, lin_stride = load.buffer, lin_l[0], lin_l[1]
                idx_buf_target, (idx_base, idx_row_stride, idx_buf, idx_start) = store.buffer, idx_s

            elem_bytes = store.buffer.dtype.bits // 8
            seg_bytes = analyzer.simplify(_int_arg(cols) * elem_bytes)
            lin_stride_bytes = analyzer.simplify(lin_stride * elem_bytes)
            idx_stride_bytes = analyzer.simplify(idx_row_stride * elem_bytes)
            lin_span = analyzer.simplify((rows_c - 1) * lin_stride + cols)
            idx_dt = str(idx_buf.dtype)
            offs_buf = tirx.decl_buffer((rows_c,), idx_dt, scope="local", name="gs_offs")
            mul_stmt = tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__bang_mul_scalar",
                    element_ptr(offs_buf, 0, rows_c, 2),
                    element_ptr(idx_buf, idx_start, rows_c, 1),
                    tirx.Cast(idx_dt, idx_stride_bytes),
                    _int_arg(rows_c),
                )
            )
            offs_ptr = element_ptr(offs_buf, 0, rows_c, 1)
            fn_name = "__gather" if is_gather else "__scatter"
            if is_gather:
                dst_ptr = element_ptr(lin_buf, lin_start, lin_span, 2)
                src_ptr = element_ptr(idx_buf_target, idx_base, cols, 1)
            else:
                dst_ptr = element_ptr(idx_buf_target, idx_base, cols, 2)
                src_ptr = element_ptr(lin_buf, lin_start, lin_span, 1)
            gs_stmt = tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    fn_name,
                    dst_ptr,
                    src_ptr,
                    offs_ptr,
                    _int_arg(seg_bytes),
                    tirx.call_extern("int32", dir_name),
                    _int_arg(lin_stride_bytes),
                    _int_arg(rows_c),
                )
            )
            return guard_positive(
                tirx.SeqStmt([tirx.AllocBuffer(offs_buf, {}), mul_stmt, sync_stmt("__sync_compute"), gs_stmt]),
                cols,
            )

        def try_transpose(stmt):
            """A stride-1 scan of one private buffer stored transposed into
            another becomes one ``__bang_transpose``.

            The builder flattens ``dst[j, i] = src[i, j]`` into a flat scan
            where one side keeps the linear index and the other side is the
            composite ``FloorMod(f, W) * H + FloorDiv(f, W)``.
            """
            if not isinstance(stmt, tirx.For) or not isinstance(stmt.body, tirx.BufferStore):
                return None
            store = stmt.body
            if store.predicate is not None or not isinstance(store.value, tirx.BufferLoad):
                return None
            load = store.value
            if getattr(load, "predicate", None) is not None:
                return None
            if str(store.buffer.dtype) != str(load.buffer.dtype):
                return None
            if not (is_private(store.buffer) and is_private(load.buffer)):
                return None
            # BANG C Developer Guide §3.20.6: __bang_transpose forbids dst/src overlap.
            if store.buffer.same_as(load.buffer) or store.buffer.data.same_as(load.buffer.data):
                return None
            if len(store.indices) != 1 or len(load.indices) != 1:
                return None
            store_total = 1
            for dim in store.buffer.shape:
                value = _const_int(dim)
                if value is None:
                    return None
                store_total *= value
            load_total = 1
            for dim in load.buffer.shape:
                value = _const_int(dim)
                if value is None:
                    return None
                load_total *= value
            flat_side = None
            composite_side = None
            flat_base = None
            composite_base = None

            def strip_invariant_addend(index):
                """Split ``index`` into (core, invariant addend).

                A software-pipelined ring buffer indexes its slot as
                ``version * tile + element``; the version term is invariant
                across the matched loop and becomes the side's base offset.
                Nested Add chains are flattened first so the version term is
                found even when it sits mid-tree (e.g. a chunked transpose
                writes ``(chunk * tile + element) * stride + col``).
                """
                terms = []

                def flatten(node) -> None:
                    if isinstance(node, tirx.Add):
                        flatten(node.a)
                        flatten(node.b)
                    else:
                        terms.append(node)

                flatten(index)
                if len(terms) <= 1:
                    return index, None

                def uses_loop_var(node) -> bool:
                    found = [False]

                    def visit_var(node) -> None:
                        if isinstance(node, tirx.Var) and node.same_as(stmt.loop_var):
                            found[0] = True

                    post_order_visit(node, visit_var)
                    return found[0]

                core_terms = [t for t in terms if uses_loop_var(t)]
                inv_terms = [t for t in terms if not uses_loop_var(t)]
                if not core_terms or not inv_terms:
                    return index, None
                core = core_terms[0]
                for term in core_terms[1:]:
                    core = core + term
                base = inv_terms[0]
                for term in inv_terms[1:]:
                    base = base + term
                return core, base

            for side, index in ((load, load.indices[0]), (store, store.indices[0])):
                core, base = strip_invariant_addend(index)
                if structural_equal(core, stmt.loop_var):
                    if flat_side is not None:
                        return None
                    flat_side = side
                    flat_base = base
                elif isinstance(core, tirx.Add):
                    mul_part, div_part = core.a, core.b
                    if isinstance(div_part, tirx.Mul) and isinstance(mul_part, tirx.FloorDiv):
                        # Add flattening may hand back the terms in either
                        # order; accept both.
                        mul_part, div_part = div_part, mul_part
                    if (
                        isinstance(mul_part, tirx.Mul)
                        and isinstance(mul_part.a, tirx.FloorMod)
                        and isinstance(div_part, tirx.FloorDiv)
                        and structural_equal(mul_part.a.a, stmt.loop_var)
                        and structural_equal(div_part.a, stmt.loop_var)
                    ):
                        width = _const_int(mul_part.a.b)
                        height = _const_int(mul_part.b)
                        if (
                            width is None
                            or height is None
                            or width <= 0
                            or height <= 0
                            or _const_int(div_part.b) != width
                        ):
                            return None
                        if composite_side is not None:
                            return None
                        composite_side = side
                        composite_base = base
                    else:
                        return None
                else:
                    return None
            length = height * width
            # Ring buffers hold several versions of the tile, so each side's
            # total must be a whole multiple of the per-slot H*W.
            if store_total % length != 0 or load_total % length != 0:
                return None
            if flat_side is None or composite_side is None:
                return None
            if _const_int(stmt.min) != 0 or _const_int(stmt.extent) != length:
                return None
            # The instruction transposes src [h, w] into dst [w, h]. The flat
            # side is the [H, W] view; the composite side is [W, H]. A ring
            # slot's invariant base offset rides on each side's pointer.
            if flat_side is load:
                inst_height, inst_width = height, width
            else:
                inst_height, inst_width = width, height
            # BANG C Developer Guide §3.20.6: height in [1, 2^16 - 1],
            # width * sizeof(T) in [1, 2^22 - 1].
            elem_bytes_t = (DataType(str(store.buffer.dtype)).bits + 7) // 8
            if inst_height > 65535 or inst_width * elem_bytes_t >= (1 << 22):
                return None
            store_base = composite_base if composite_side is store else flat_base
            load_base = flat_base if flat_side is load else composite_base
            dst_ptr = element_ptr(
                store.buffer,
                store_base if store_base is not None else 0,
                length,
                2,
            )
            src_ptr = element_ptr(
                load.buffer,
                load_base if load_base is not None else 0,
                length,
                1,
            )
            transpose = tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__bang_transpose",
                    dst_ptr,
                    src_ptr,
                    tirx.IntImm("int32", int(inst_height)),
                    tirx.IntImm("int32", int(inst_width)),
                )
            )
            # Layered sync contract: single-op __bang_transpose (T.bang.transpose,
            # T.transpose, and matched transpose loops) never injects an implicit
            # queue barrier; callers control cross-queue sync explicitly via T.sync*.
            return transpose

        def try_epilogue(stmt):
            inner = stmt.body if isinstance(stmt.body, tirx.For) else None
            if inner is None:
                return None
            leaf = inner.body
            bind = None
            if (
                isinstance(leaf, tirx.SeqStmt)
                and len(leaf.seq) == 2
                and isinstance(leaf.seq[0], tirx.Bind)
                and isinstance(leaf.seq[1], tirx.BufferStore)
            ):
                bind, store = leaf.seq[0], leaf.seq[1]
            elif isinstance(leaf, tirx.BufferStore):
                store = leaf
            else:
                return None
            if store.predicate is not None or store.buffer.scope() != "global":
                return None
            expr = store.value
            if bind is not None:
                from tvm.tirx.stmt_functor import substitute

                expr = substitute(expr, {bind.var: bind.value})
            cast_to = None
            if isinstance(expr, tirx.Cast):
                cast_to = str(expr.dtype)
                expr = expr.value
            if type(expr).__name__ != "Div":
                return None
            numer, denom = expr.a, expr.b
            if (
                not isinstance(numer, tirx.BufferLoad)
                or len(numer.indices) != 1
                or not is_private(numer.buffer)
                or str(numer.buffer.dtype) != "float32"
                or not isinstance(denom, tirx.BufferLoad)
                or len(denom.indices) != 1
                or not is_private(denom.buffer)
            ):
                return None
            rows = stmt.extent
            cols = inner.extent
            if (
                _const_int(inner.min) != 0
                or not unit_step(stmt)
                or not unit_step(inner)
            ):
                return None
            nbytes_head = rows * cols * (store.buffer.dtype.bits // 8)
            if is_shared(store.buffer) and load.buffer.scope() == "global":
                # cluster-SRAM producer fill: GDRAM -> SRAM, in-stream
                # (the program-ordered LSU form; see fill_stmt). rows /
                # cols may be RUNTIME extents (dynamic seq): the fill's
                # byte count rides as a register argument.
                return fill_stmt(
                    store.buffer, flat_index(store.buffer, store.indices),
                    load.buffer, flat_index(load.buffer, load.indices),
                    nbytes_head,
                )
            if is_private(store.buffer) and is_shared(load.buffer):
                # cluster-SRAM consumption: SRAM -> NRAM fragment, async
                return memcpy_stmt(
                    store.buffer, flat_index(store.buffer, store.indices),
                    load.buffer, flat_index(load.buffer, load.indices),
                    nbytes_head, "SRAM2NRAM", True,
                )
            count = rows * cols
            count_c = _const_int(count)
            if count_c is None or count_c % 64 != 0:
                return None
            from tvm.ir import structural_equal
            from tvm.tirx.stmt_functor import substitute

            element = stmt.loop_var * _int_arg(cols) + inner.loop_var
            if not structural_equal(numer.indices[0], element):
                return None
            row_index = denom.indices[0]
            period = None
            if isinstance(row_index, tirx.FloorDiv) and (
                structural_equal(row_index.a, element) or prove_same(row_index.a, element)
            ):
                period = _const_int(row_index.b)
            elif structural_equal(row_index, stmt.loop_var) and cols % 64 == 0:
                period = cols
            if period is None or period % 64 != 0 or count % period != 0:
                return None
            glinear = flat_index(store.buffer, list(store.indices))
            if glinear is None:
                return None
            vmap = {stmt.loop_var: stmt.min, inner.loop_var: inner.min}
            local_start = substitute(element, vmap)
            global_start = substitute(glinear, vmap)
            if not prove_same(glinear, global_start + (element - local_start)):
                return None
            row = tirx.Var("out_row", "int32")
            origin = local_start + row * tirx.IntImm("int32", period)
            reciprocal = tirx.Div(
                tirx.FloatImm("float32", 1.0),
                tirx.BufferLoad(denom.buffer, [tirx.FloorDiv(origin, tirx.IntImm("int32", period))]),
            )
            scale = tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__tl_mlu_ew_f32_mul_scalar",
                    element_ptr(numer.buffer, origin, period, 2),
                    element_ptr(numer.buffer, origin, period, 1),
                    reciprocal,
                    tirx.IntImm("int32", period),
                )
            )
            row_loop = tirx.For(
                row,
                tirx.IntImm("int32", 0),
                tirx.IntImm("int32", count // period),
                tirx.ForKind.SERIAL,
                scale,
            )
            if cast_to in ("bfloat16", "float16"):
                cast_op = "__bang_float2bfloat16" if cast_to == "bfloat16" else "__bang_float2half"
                tmp = tirx.decl_buffer((count,), cast_to, scope="local", name="out_cast")
                cast = tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        cast_op,
                        element_ptr(tmp, 0, count, 2),
                        element_ptr(numer.buffer, local_start, count, 1),
                        _int_arg(count),
                    )
                )
                copy = memcpy_stmt(store.buffer, global_start, tmp, 0, count * 2, 1)
                return tirx.SeqStmt([row_loop, tirx.AllocBuffer(tmp, {}), cast, copy])
            if cast_to is None and str(store.buffer.dtype) == "float32":
                copy = memcpy_stmt(
                    store.buffer, global_start, numer.buffer, local_start, count * 4, 1
                )
                return tirx.SeqStmt([row_loop, copy])
            return None

        def try_fill(stmt):
            """Lower 1D/2D private NRAM parallel fills (including runtime-extent
            slices and 2D strided regions) to 3-arg or 5-arg ``__bang_write_value``.
            """
            if not isinstance(stmt, tirx.For) or stmt.kind != tirx.ForKind.PARALLEL:
                return None
            from tvm.tirx.stmt_functor import substitute

            loops: list[tirx.For] = []
            cur = stmt
            while isinstance(cur, tirx.For):
                if cur.kind != tirx.ForKind.PARALLEL or not unit_step(cur):
                    return None
                loops.append(cur)
                cur = cur.body
            if not isinstance(cur, tirx.BufferStore):
                return None
            store = cur
            if store.predicate is not None or not is_private(store.buffer):
                return None
            dtype_str = str(store.buffer.dtype)
            if dtype_str not in (
                "float32",
                "bfloat16",
                "float16",
                "int32",
                "uint32",
                "int16",
                "uint16",
                "int8",
                "uint8",
                "int64",
                "uint64",
            ):
                return None
            if any(uses_var(store.value, lp.loop_var) for lp in loops):
                return None
            sflat = flat_index(store.buffer, store.indices)
            if sflat is None or isinstance(sflat, tirx.Ramp):
                return None
            # Unwrap leading unit-extent outer loops (e.g., 3D slice buf[slot, :, vk:128]).
            unit_subs = {}
            while len(loops) > 1 and _const_int(loops[0].extent) == 1:
                lp = loops.pop(0)
                unit_subs[lp.loop_var] = lp.min
            if unit_subs:
                sflat = analyzer.simplify(substitute(sflat, unit_subs))
            if len(loops) > 2:
                return None
            val = (
                store.value
                if str(getattr(store.value, "dtype", "")) == dtype_str
                else tirx.Cast(store.buffer.dtype, store.value)
            )
            elem_bytes = store.buffer.dtype.bits // 8

            if len(loops) == 1:
                outer = loops[0]
                rows = outer.extent
                s_start = analyzer.simplify(substitute(sflat, {outer.loop_var: outer.min}))
                stride = analyzer.simplify(
                    substitute(sflat, {outer.loop_var: outer.min + 1}) - s_start
                )
                if uses_var(stride, outer.loop_var):
                    return None
                if not prove_same(sflat, s_start + (outer.loop_var - outer.min) * stride):
                    return None
                if _const_int(stride) == 1:
                    call = tirx.Evaluate(
                        tirx.call_extern(
                            "void",
                            "__bang_write_value",
                            element_ptr(store.buffer, s_start, _int_arg(rows), 2),
                            _int_arg(rows),
                            val,
                        )
                    )
                    return guard_positive(call, rows)
                if dtype_str == "int8" or analyzer.can_prove(stride <= 0):
                    return None
                if _const_int(rows) == 1:
                    call = tirx.Evaluate(
                        tirx.call_extern(
                            "void",
                            "__bang_write_value",
                            element_ptr(store.buffer, s_start, 1, 2),
                            _int_arg(1),
                            val,
                        )
                    )
                    return guard_positive(call, stride)
                span = analyzer.simplify((_int_arg(rows) - 1) * _int_arg(stride) + 1)
                stride_bytes = analyzer.simplify(_int_arg(stride) * elem_bytes)
                segnum = analyzer.simplify(_int_arg(rows) - 1)
                call = tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        "__bang_write_value",
                        element_ptr(store.buffer, s_start, span, 2),
                        _int_arg(1),
                        val,
                        stride_bytes,
                        segnum,
                    )
                )
                return guard_positive(call, rows, stride)

            outer, inner = loops
            rows = outer.extent
            cols = inner.extent
            v0 = {outer.loop_var: outer.min, inner.loop_var: inner.min}
            v_row = {outer.loop_var: outer.min + 1, inner.loop_var: inner.min}
            v_col = {outer.loop_var: outer.min, inner.loop_var: inner.min + 1}
            s_start = analyzer.simplify(substitute(sflat, v0))
            row_stride = analyzer.simplify(substitute(sflat, v_row) - s_start)
            col_stride = analyzer.simplify(substitute(sflat, v_col) - s_start)
            if _const_int(col_stride) != 1:
                return None
            if uses_var(row_stride, outer.loop_var) or uses_var(row_stride, inner.loop_var):
                return None
            if not prove_same(
                sflat,
                s_start
                + (outer.loop_var - outer.min) * row_stride
                + (inner.loop_var - inner.min),
            ):
                return None
            if prove_same(row_stride, cols):
                total = analyzer.simplify(_int_arg(rows) * _int_arg(cols))
                call = tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        "__bang_write_value",
                        element_ptr(store.buffer, s_start, total, 2),
                        total,
                        val,
                    )
                )
                return guard_positive(call, rows, cols)
            if dtype_str == "int8":
                return None
            if analyzer.can_prove(row_stride < cols) or analyzer.can_prove(row_stride <= 0):
                return None
            if _const_int(rows) == 1:
                call = tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        "__bang_write_value",
                        element_ptr(store.buffer, s_start, _int_arg(cols), 2),
                        _int_arg(cols),
                        val,
                    )
                )
                return guard_positive(call, cols)
            span = analyzer.simplify((_int_arg(rows) - 1) * _int_arg(row_stride) + _int_arg(cols))
            stride_bytes = analyzer.simplify(_int_arg(row_stride) * elem_bytes)
            segnum = analyzer.simplify(_int_arg(rows) - 1)
            call = tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__bang_write_value",
                    element_ptr(store.buffer, s_start, span, 2),
                    _int_arg(cols),
                    val,
                    stride_bytes,
                    segnum,
                )
            )
            return guard_positive(call, rows, cols, row_stride)

        def lower(stmt):
            if not isinstance(stmt, tirx.For):
                return None
            # Fragment binding often wraps a store in extent-1 Parallel
            # loops. Peel them so NFU/memcpy matchers see the BufferStore.
            peeled_body = stmt.body
            while True:
                if isinstance(peeled_body, tirx.SeqStmt) and len(peeled_body.seq) == 1:
                    peeled_body = peeled_body.seq[0]
                    continue
                if isinstance(peeled_body, (tirx.AttrStmt, tirx.AssertStmt, tirx.DeclBuffer)):
                    peeled_body = peeled_body.body
                    continue
                if isinstance(peeled_body, tirx.For) and _const_int(peeled_body.extent) == 1:
                    peeled_body = peeled_body.body
                    continue
                break
            if not peeled_body.same_as(stmt.body):
                stmt = with_body(stmt, peeled_body)
            copied = try_memcpy(stmt)
            if copied is not None:
                return copied
            gs = try_gather_scatter(stmt)
            if gs is not None:
                return gs
            epilogue = try_epilogue(stmt)
            if epilogue is not None:
                return epilogue
            transposed = try_transpose(stmt)
            if transposed is not None:
                return transposed
            # A loop that updates several vectors, such as row_max and row_scale,
            # is one SeqStmt. Lower each store on its own and keep the order.
            nested = stmt.body if isinstance(stmt.body, tirx.For) else None
            leaf = nested.body if nested is not None else stmt.body
            if isinstance(leaf, tirx.SeqStmt):
                parts = []
                any_lowered = False
                for item in leaf.seq:
                    if not isinstance(item, tirx.BufferStore):
                        return None
                    body = with_body(nested, item) if nested is not None else item
                    single_loop = with_body(stmt, body)
                    lowered = lower(single_loop)
                    if lowered is not None:
                        any_lowered = True
                        parts.append(lowered)
                    else:
                        parts.append(single_loop)
                if not any_lowered:
                    return None
                return parts[0] if len(parts) == 1 else tirx.SeqStmt(parts)
            filled = try_fill(stmt)
            if filled is not None:
                return filled
            inner = nested
            store = leaf
            if not isinstance(store, tirx.BufferStore):
                return None
            outer_count = _const_int(stmt.extent)
            inner_count = _const_int(inner.extent) if inner is not None else 1
            if (
                outer_count is None
                or outer_count <= 0
                or inner is not None
                and (_const_int(inner.min) != 0 or inner_count is None or inner_count <= 0)
            ):
                return None
            if len(store.indices) != 1 or not is_private(store.buffer):
                return None

            def base_index(index):
                if isinstance(index, tirx.Ramp):
                    lanes = _const_int(index.lanes)
                    if _const_int(index.stride) != 1 or lanes is None:
                        return None
                    return index.base, lanes
                return index, 1

            store_index = base_index(store.indices[0])
            if store_index is None:
                return None
            from tvm.ir import structural_equal
            from tvm.tirx.stmt_functor import substitute

            store_base, lanes = store_index
            loop_count = outer_count * inner_count
            loop_offset = stmt.loop_var * inner_count
            if inner is not None:
                loop_offset = loop_offset + inner.loop_var
            count = loop_count * lanes
            def _has_expensive_unary(expr) -> bool:
                found = [False]
                _EXPENSIVE = frozenset({
                    "rsqrt", "sqrt", "exp", "exp2", "log", "log2", "log10",
                    "tanh", "sigmoid", "erf", "sin", "cos",
                })

                def _visit(node) -> None:
                    if isinstance(node, tirx.Call):
                        name = str(getattr(node.op, "name", "")).split(".")[-1]
                        if name in _EXPENSIVE:
                            found[0] = True

                post_order_visit(expr, _visit)
                return found[0]

            small_pad_count: int | None = None
            if count % 64 != 0:
                if (
                    inner is None
                    and lanes == 1
                    and 0 < count < 64
                    and _const_int(stmt.min) == 0
                    and structural_equal(store_base, stmt.loop_var)
                    and _has_expensive_unary(store.value)
                ):
                    small_pad_count = count
                else:
                    return None
            if not uses_var(store_base, stmt.loop_var):
                return None
            if inner is not None and not uses_var(store_base, inner.loop_var):
                return None

            def divisible(expr, divisor: int) -> bool:
                if isinstance(expr, tirx.IntImm):
                    return int(expr.value) % divisor == 0
                if isinstance(expr, tirx.Mul):
                    return divisible(expr.a, divisor) or divisible(expr.b, divisor)
                if isinstance(expr, tirx.Add):
                    return divisible(expr.a, divisor) and divisible(expr.b, divisor)
                return False

            def broadcast_period(index) -> int | None:
                if isinstance(index, tirx.FloorDiv):
                    period = _const_int(index.b)
                    if period is None or period <= 0 or period % 64 != 0:
                        return None
                    if not structural_equal(index.a, store_base):
                        return None
                    return period
                if (
                    inner is not None
                    and inner_count % 64 == 0
                    and structural_equal(index, stmt.loop_var)
                ):
                    return inner_count
                return None

            def col_broadcast_period(index) -> int | None:
                if isinstance(index, tirx.FloorMod):
                    period = _const_int(index.b)
                    if period is None or period <= 0 or period % 64 != 0:
                        return None
                    if not structural_equal(index.a, store_base):
                        return None
                    return period
                if (
                    inner is not None
                    and inner_count % 64 == 0
                    and structural_equal(index, inner.loop_var)
                ):
                    return inner_count
                return None

            def find_period(expr) -> int | None:
                found: int | None = None
                col_found: int | None = None
                rejected = False

                def visit(node) -> None:
                    nonlocal found, col_found, rejected
                    if rejected or not isinstance(node, tirx.BufferLoad) or len(node.indices) != 1:
                        return
                    index = node.indices[0]
                    normalized = base_index(index)
                    if normalized is not None and normalized[1] == lanes and structural_equal(normalized[0], store_base):
                        return
                    if not uses_var(index, stmt.loop_var) and (inner is None or not uses_var(index, inner.loop_var)):
                        return
                    row_p = broadcast_period(index)
                    if row_p is not None:
                        if (found is not None and found != row_p) or (
                            col_found is not None and col_found != row_p
                        ):
                            rejected = True
                            return
                        found = row_p
                        return
                    col_p = col_broadcast_period(index)
                    if col_p is not None:
                        if (col_found is not None and col_found != col_p) or (
                            found is not None and found != col_p
                        ):
                            rejected = True
                            return
                        col_found = col_p
                        return
                    rejected = True

                post_order_visit(expr, visit)
                if rejected or found is None:
                    return None
                if col_found is not None and col_found != found:
                    return None
                return found

            # A row broadcast such as ``row_max[(i * 64 + j) // 64]`` is constant
            # for one NFU-sized row and changes on the next row. Emit one vector
            # chain per row instead of one scalar for the whole loop.
            def contiguous_start():
                if lanes != 1:
                    return None
                expected = stmt.loop_var if inner is None else (
                    stmt.loop_var * tirx.IntImm("int32", inner_count) + inner.loop_var
                )
                if not structural_equal(store_base, expected):
                    return None
                vmap = {stmt.loop_var: stmt.min}
                if inner is not None:
                    vmap[inner.loop_var] = inner.min
                return substitute(store_base, vmap)

            period = None if small_pad_count is not None else find_period(store.value)
            chunk_origin = None
            emit_count = 64 if small_pad_count is not None else count
            row_var = None
            expand_rows = None
            row_len = None
            # Row-broadcast lowering: "row" (default) keeps the per-row chain;
            # "expand"/"cycle" opt into whole-panel instructions. __bang_expand_*
            # needs BANG arch >= 613 and is unavailable on mtp_592.
            bcast_op = os.environ.get("TL_MLU_BCAST_OP", "row")
            if os.environ.get("TL_MLU_DEBUG_MATCH"):
                import sys
                print(
                    f"[loop] buf={store.buffer.name} min={stmt.min} ext={_const_int(stmt.extent)} "
                    f"body={type(stmt.body).__name__} "
                    f"inner_ext={_const_int(inner_count) if inner else None} lanes={lanes} "
                    f"period={period} store_base={store_base}",
                    file=sys.stderr,
                )
            if period is None:
                if _const_int(stmt.min) != 0:
                    # The cluster pass has already narrowed this loop. One vector
                    # call covers the owned elements; the pointer starts at min.
                    start = contiguous_start()
                    if start is None or not divisible(start, 64):
                        return None
                    chunk_origin = start
            else:
                if lanes != 1 or count % period != 0:
                    return None
                start = contiguous_start()
                if start is None or not divisible(start, period):
                    return None
                if bcast_op == "expand" and period % 64 == 0:
                    # The FloorDiv broadcast maps 1:1 onto __bang_expand_*:
                    # dst[i] op src1[i / expand_times]. One whole-panel call
                    # replaces the per-row call chain.
                    chunk_origin = start
                    row_len = period
                    expand_rows = count // period
                else:
                    row_var = tirx.Var("row", "int32")
                    chunk_origin = start + row_var * tirx.IntImm("int32", period)
                    emit_count = period

            # A row broadcast of the form ``row_max[i]`` — the outer loop
            # variable itself indexing one scalar per NFU row — would cost one
            # call chain per row. When every loop-dependent operand is either
            # the panel itself or such a row vector, the BANG ``__bang_expand_*``
            # ops cover the whole panel in one instruction.
            def panel_broadcasts_ok(expr) -> bool:
                ok = True

                def visit(node) -> None:
                    nonlocal ok
                    if not ok or not isinstance(node, tirx.BufferLoad) or len(node.indices) != 1:
                        return
                    index = node.indices[0]
                    normalized = base_index(index)
                    if (
                        normalized is not None
                        and normalized[1] == lanes
                        and structural_equal(normalized[0], store_base)
                    ):
                        return
                    if not uses_var(index, stmt.loop_var) and (
                        inner is None or not uses_var(index, inner.loop_var)
                    ):
                        return
                    if not structural_equal(index, stmt.loop_var):
                        ok = False

                post_order_visit(expr, visit)
                return ok

            if period is None and lanes == 1 and inner is not None and bcast_op != "row":
                candidate = _const_int(inner_count)
                start = contiguous_start()
                if (
                    candidate is not None
                    and candidate > 0
                    and count % candidate == 0
                    and start is not None
                    and divisible(start, 64)
                    and panel_broadcasts_ok(store.value)
                ):
                    chunk_origin = start
                    row_len = candidate
                    expand_rows = count // row_len

            # A column-indexed broadcast on a transposed panel flattens to
            # ``row_max[flat % period]``. The BANG cycle ops apply
            # ``seg[i % seg_count]``, which is exactly this form, so the whole
            # panel lowers to one instruction instead of a scalar gather.
            cycle_period = None

            def cycle_period_of(expr):
                found = None
                rejected = False

                def visit(node) -> None:
                    nonlocal found, rejected
                    if rejected or not isinstance(node, tirx.BufferLoad) or len(node.indices) != 1:
                        return
                    index = node.indices[0]
                    normalized = base_index(index)
                    if (
                        normalized is not None
                        and normalized[1] == lanes
                        and structural_equal(normalized[0], store_base)
                    ):
                        return
                    if not uses_var(index, stmt.loop_var) and (
                        inner is None or not uses_var(index, inner.loop_var)
                    ):
                        return
                    if not (
                        isinstance(index, tirx.FloorMod)
                        and structural_equal(index.a, store_base)
                    ):
                        rejected = True
                        return
                    candidate = _const_int(index.b)
                    if (
                        candidate is None
                        or candidate <= 0
                        or candidate % 64 != 0
                        or (found is not None and found != candidate)
                    ):
                        rejected = True
                        return
                    found = candidate

                post_order_visit(expr, visit)
                return None if rejected else found

            if period is None and expand_rows is None and lanes == 1:
                candidate = cycle_period_of(store.value)
                if candidate is not None:
                    start = contiguous_start()
                    if start is not None and divisible(start, candidate):
                        chunk_origin = start
                        cycle_period = candidate

            def access(buffer, index, rw_mask: int):
                normalized = base_index(index)
                if normalized is None:
                    return None
                base, source_lanes = normalized
                if source_lanes != lanes:
                    return None
                if chunk_origin is not None:
                    if not structural_equal(base, store_base):
                        return None
                    offset = chunk_origin
                    length = emit_count
                else:
                    offset = base - loop_offset * lanes
                    # The map must be contiguous: offset has to be invariant
                    # in the loop vars. Prove it arithmetically (a fused
                    # parallel loop flattens to floor-div/floor-mod forms
                    # that are syntactically loop-dependent but constant).
                    loop_vars = [stmt.loop_var] + (
                        [inner.loop_var] if inner is not None else []
                    )
                    from tvm import arith as _arith

                    linear = _arith.detect_linear_equation(offset, loop_vars)
                    _an = _arith.Analyzer()
                    if linear is None or any(
                        not isinstance(_zero := _an.simplify(c), tirx.IntImm)
                        or int(_zero.value) != 0
                        for c in list(linear)[:-1]
                    ):
                        return None
                    offset = _an.simplify(linear[-1])
                    length = count
                return tirx.op.tvm_access_ptr(
                    tirx.op.type_annotation(buffer.dtype),
                    buffer.data,
                    offset,
                    tirx.IntImm("int32", length),
                    tirx.IntImm("int32", rw_mask),
                )

            real_dst = access(store.buffer, store.indices[0], 2)
            if real_dst is None:
                return None
            dtype = store.buffer.dtype
            dtype_str = str(dtype)
            suffix = {"bfloat16": "bf16", "float16": "f16", "float32": "f32"}.get(dtype_str)
            if suffix is None:
                return None
            calls: list[tirx.Stmt] = []
            temp_buffers: list[tirx.Buffer] = []

            def alloc_temp(name: str, buf_dtype=None):
                use_dtype = dtype if buf_dtype is None else buf_dtype
                buf = tirx.decl_buffer(
                    (emit_count,), use_dtype, scope="local", name=f"{name}_{len(temp_buffers)}"
                )
                temp_buffers.append(buf)
                return buf

            small_dst_buf = None
            small_src_cache: list[tuple[tirx.PrimExpr, tirx.PrimExpr]] = []
            if small_pad_count is not None:
                small_dst_buf = alloc_temp("small_dst")
                dst = element_ptr(small_dst_buf, 0, emit_count, 2)
            else:
                dst = real_dst

            def _stage_small_src(raw_ptr, src_dtype):
                for prev_ptr, staged_r in small_src_cache:
                    if structural_equal(prev_ptr, raw_ptr):
                        return staged_r
                s_buf = alloc_temp("small_src", src_dtype)
                s_w = element_ptr(s_buf, 0, emit_count, 2)
                s_r = element_ptr(s_buf, 0, emit_count, 1)
                s_dt_str = str(src_dtype)
                one_val = tirx.FloatImm("float32", 1.0)
                if s_dt_str in ("bfloat16", "float16"):
                    one_val = tirx.Cast(src_dtype, one_val)
                elem_bytes = (DataType(s_dt_str).bits + 7) // 8
                calls.append(
                    tirx.Evaluate(
                        tirx.call_extern(
                            "void",
                            "__bang_write_value",
                            s_w,
                            tirx.IntImm("int32", emit_count),
                            one_val,
                        )
                    )
                )
                call_row_dep.append(False)
                calls.append(
                    tirx.Evaluate(
                        tirx.call_extern(
                            "void",
                            "__bang_move",
                            s_w,
                            raw_ptr,
                            tirx.IntImm("int32", small_pad_count * elem_bytes),
                        )
                    )
                )
                call_row_dep.append(False)
                small_src_cache.append((raw_ptr, s_r))
                return s_r

            def vector_typed(expr, expected_dtype_str: str):
                if not isinstance(expr, tirx.BufferLoad) or len(expr.indices) != 1:
                    return None
                if str(expr.buffer.dtype) != expected_dtype_str or not is_private(expr.buffer):
                    return None
                if (
                    period is not None
                    and row_var is not None
                    and lanes == 1
                    and col_broadcast_period(expr.indices[0]) == period
                ):
                    return element_ptr(expr.buffer, 0, emit_count, 1)
                normalized = base_index(expr.indices[0])
                if normalized is None or normalized[1] != lanes:
                    return None
                if chunk_origin is not None and not structural_equal(normalized[0], store_base):
                    return None
                ptr = access(expr.buffer, expr.indices[0], 1)
                if ptr is None:
                    return None
                if small_pad_count is not None:
                    return _stage_small_src(ptr, expr.buffer.dtype)
                return ptr

            def vector(expr):
                if isinstance(expr, tirx.Cast) and isinstance(expr.value, tirx.BufferLoad):
                    if str(expr.value.dtype) == dtype_str:
                        expr = expr.value
                return vector_typed(expr, dtype_str)

            def scalar(expr):
                if isinstance(expr, (tirx.FloatImm, tirx.IntImm)):
                    return tirx.Cast(dtype, expr) if dtype_str in ("bfloat16", "float16") else expr
                if isinstance(expr, tirx.BufferLoad) and len(expr.indices) == 1:
                    if expr.buffer.dtype != dtype or not is_private(expr.buffer):
                        return None
                    if (
                        expand_rows is None
                        and period is not None
                        and chunk_origin is not None
                        and broadcast_period(expr.indices[0]) == period
                    ):
                        return tirx.BufferLoad(
                            expr.buffer,
                            [tirx.floordiv(chunk_origin, tirx.IntImm("int32", period))],
                        )
                    if not uses_var(expr.indices[0], stmt.loop_var) and (
                        inner is None or not uses_var(expr.indices[0], inner.loop_var)
                    ):
                        return expr
                return None

            def row_operand(expr):
                """Access pointer for a row-broadcast load (expand operand)."""
                if expand_rows is None:
                    return None
                if not isinstance(expr, tirx.BufferLoad) or len(expr.indices) != 1:
                    return None
                index = expr.indices[0]
                if isinstance(index, tirx.FloorDiv):
                    if not (
                        structural_equal(index.a, store_base)
                        and _const_int(index.b) == row_len
                    ):
                        return None
                elif not structural_equal(index, stmt.loop_var):
                    return None
                if expr.buffer.dtype != dtype or not is_private(expr.buffer):
                    return None
                return element_ptr(
                    expr.buffer,
                    tirx.floordiv(chunk_origin, tirx.IntImm("int32", row_len)),
                    expand_rows,
                    1,
                )

            def cycle_operand(expr):
                """Access pointer for a ``buf[flat % period]`` cycle load."""
                if cycle_period is None:
                    return None
                if not isinstance(expr, tirx.BufferLoad) or len(expr.indices) != 1:
                    return None
                index = expr.indices[0]
                if not (
                    isinstance(index, tirx.FloorMod)
                    and structural_equal(index.a, store_base)
                    and _const_int(index.b) == cycle_period
                ):
                    return None
                if expr.buffer.dtype != dtype or not is_private(expr.buffer):
                    return None
                return element_ptr(expr.buffer, 0, cycle_period, 1)

            call_row_dep: list[bool] = []

            def mentions_row(expr) -> bool:
                if row_var is None:
                    return False
                found = [False]

                def visit(node) -> None:
                    if isinstance(node, tirx.Var) and node.same_as(row_var):
                        found[0] = True

                post_order_visit(expr, visit)
                return found[0]

            def is_access_ptr(expr) -> bool:
                return (
                    isinstance(expr, tirx.Call)
                    and str(getattr(expr.op, "name", "")).endswith("tvm_access_ptr")
                )

            def call_depends_on_row(args) -> bool:
                # Pointer arguments with a sliding row offset (base + row * period)
                # are uniform across rows, whereas a fixed-offset column-broadcast
                # pointer (e.g. w[0:d]) or a row-indexed scalar MUST stay inside row_var.
                for a in args:
                    if is_access_ptr(a):
                        if len(a.args) >= 3 and not mentions_row(a.args[2]):
                            return True
                    elif mentions_row(a):
                        return True
                return False

            def emit(name: str, *args) -> None:
                if os.environ.get("TL_MLU_DEBUG_MATCH"):
                    import sys
                    print(f"[emit] {store.buffer.name} {name} count={emit_count}", file=sys.stderr)
                stmt = tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        f"__tl_mlu_ew_{suffix}_{name}",
                        *args,
                        tirx.IntImm("int32", emit_count),
                    )
                )
                call_row_dep.append(call_depends_on_row(args))
                calls.append(stmt)

            def emit_bang(name: str, *args) -> None:
                if os.environ.get("TL_MLU_DEBUG_MATCH"):
                    import sys
                    print(f"[emitb] {store.buffer.name} {name}", file=sys.stderr)
                stmt = tirx.Evaluate(tirx.call_extern("void", name, *args))
                call_row_dep.append(call_depends_on_row(args))
                calls.append(stmt)

            def loop_invariant(expr) -> bool:
                if uses_var(expr, stmt.loop_var):
                    return False
                return inner is None or not uses_var(expr, inner.loop_var)

            import math

            count_imm = tirx.IntImm("int32", emit_count)

            def imm_const(v: float):
                imm = tirx.FloatImm("float32", v)
                return tirx.Cast(dtype, imm) if dtype_str in ("bfloat16", "float16") else imm

            def is_zero_imm(expr) -> bool:
                if isinstance(expr, tirx.Cast):
                    expr = expr.value
                return isinstance(expr, (tirx.FloatImm, tirx.IntImm)) and float(expr.value) == 0.0

            _VECTOR_CAST_INTRIN = {
                ("float32", "bfloat16"): "__bang_float2bfloat16",
                ("bfloat16", "float32"): "__bang_bfloat162float",
                ("float32", "float16"): "__bang_float2half",
                ("float16", "float32"): "__bang_half2float",
                ("bfloat16", "float16"): "__bang_bfloat162half",
                ("float16", "bfloat16"): "__bang_half2bfloat16",
            }
            _UNARY_BANG_OPS = {
                "exp": {"float32": "__bang_exp", "float16": "__bang_active_exp"},
                "log": {
                    "float32": "__bang_log",
                    "bfloat16": "__bang_log",
                    "float16": "__bang_log",
                },
                "log2": {"float32": "__bang_log2", "bfloat16": "__bang_log2"},
                "log10": {
                    "float32": "__bang_log10",
                    "bfloat16": "__bang_log10",
                    "float16": "__bang_log10",
                },
                "sqrt": {"float32": "__bang_sqrt", "bfloat16": "__bang_sqrt"},
                "rsqrt": {"float32": "__bang_rsqrt", "bfloat16": "__bang_rsqrt"},
                "tanh": {"float32": "__bang_active_tanh", "float16": "__bang_active_tanh"},
                "sigmoid": {
                    "float32": "__bang_active_sigmoid",
                    "float16": "__bang_active_sigmoid",
                },
                "erf": {
                    "float32": "__bang_erf",
                    "bfloat16": "__bang_erf",
                    "float16": "__bang_erf",
                },
                "fabs": {
                    "float32": "__bang_abs",
                    "bfloat16": "__bang_abs",
                    "float16": "__bang_abs",
                },
                "abs": {
                    "float32": "__bang_abs",
                    "bfloat16": "__bang_abs",
                    "float16": "__bang_abs",
                },
                "floor": {
                    "float32": "__bang_floor",
                    "bfloat16": "__bang_floor",
                    "float16": "__bang_floor",
                },
                "ceil": {
                    "float32": "__bang_ceil",
                    "bfloat16": "__bang_ceil",
                    "float16": "__bang_ceil",
                },
                "round": {
                    "float32": "__bang_round",
                    "bfloat16": "__bang_round",
                    "float16": "__bang_round",
                },
                "sin": {"float32": "__bang_sin", "bfloat16": "__bang_sin"},
                "cos": {"float32": "__bang_cos", "bfloat16": "__bang_cos"},
            }
            # BANG C Developer Guide §3.31.34 / §3.31.45: __bang_floor and
            # __bang_round forbid dst/src memory overlap.
            _NO_OVERLAP_UNARY_OPS = frozenset({"__bang_floor", "__bang_round"})

            def _ptr_buffer_var(ptr):
                if is_access_ptr(ptr) and len(ptr.args) >= 2:
                    return ptr.args[1]
                return None

            def _ptrs_alias(a, b) -> bool:
                va = _ptr_buffer_var(a)
                vb = _ptr_buffer_var(b)
                return va is not None and vb is not None and va.same_as(vb)
            _CMP_MAP = {
                "EQ": "eq",
                "NE": "ne",
                "LT": "lt",
                "LE": "le",
                "GT": "gt",
                "GE": "ge",
            }
            _CMP_SWAP = {
                "eq": "eq",
                "ne": "ne",
                "lt": "gt",
                "le": "ge",
                "gt": "lt",
                "ge": "le",
            }
            _CMP_INVERT = {
                "eq": "ne",
                "ne": "eq",
                "lt": "ge",
                "le": "gt",
                "gt": "le",
                "ge": "lt",
            }

            def emit_cmp(cond_expr, mask_w, invert: bool = False) -> bool:
                cmp_key = _CMP_MAP.get(type(cond_expr).__name__)
                if cmp_key is None:
                    return False
                if str(getattr(cond_expr.a, "dtype", "")) != dtype_str:
                    return False
                if invert:
                    cmp_key = _CMP_INVERT[cmp_key]
                lhs_sc = scalar(cond_expr.a)
                rhs_sc = scalar(cond_expr.b)
                if lhs_sc is not None:
                    rhs_ptr = materialize(cond_expr.b, mask_w)
                    if rhs_ptr is None:
                        return False
                    emit_bang(
                        f"__bang_{_CMP_SWAP[cmp_key]}_scalar",
                        mask_w,
                        rhs_ptr,
                        lhs_sc,
                        count_imm,
                    )
                    return True
                lhs_ptr = materialize(cond_expr.a, mask_w)
                if lhs_ptr is None:
                    return False
                if rhs_sc is not None:
                    emit_bang(f"__bang_{cmp_key}_scalar", mask_w, lhs_ptr, rhs_sc, count_imm)
                    return True
                rhs_ptr = vector(cond_expr.b)
                if rhs_ptr is not None:
                    emit_bang(f"__bang_{cmp_key}", mask_w, lhs_ptr, rhs_ptr, count_imm)
                    return True
                return False

            def materialize(expr, out_dst=None):
                out = dst if out_dst is None else out_dst
                if (
                    isinstance(expr, tirx.Cast)
                    and str(expr.dtype) == dtype_str
                    and isinstance(expr.value, tirx.BufferLoad)
                ):
                    src_dtype = str(expr.value.dtype)
                    cast_intrin = _VECTOR_CAST_INTRIN.get((src_dtype, dtype_str))
                    if cast_intrin is not None:
                        src = vector_typed(expr.value, src_dtype)
                        if src is None:
                            return None
                        emit_bang(cast_intrin, out, src, count_imm)
                        return out
                source = vector(expr)
                if source is not None:
                    return source
                if isinstance(expr, tirx.Cast) and dtype_str in ("bfloat16", "float16"):
                    if str(getattr(expr.value, "dtype", "")) == dtype_str:
                        return materialize(expr.value, out)
                if isinstance(expr, tirx.Select) or (
                    isinstance(expr, tirx.Call)
                    and str(getattr(expr.op, "name", "")).split(".")[-1] == "if_then_else"
                    and len(expr.args) == 3
                ):
                    if isinstance(expr, tirx.Select):
                        cond_e, t_e, f_e = expr.condition, expr.true_value, expr.false_value
                    else:
                        cond_e, t_e, f_e = expr.args[0], expr.args[1], expr.args[2]
                    # Bitwise select via __tl_mlu_ew_<suffix>_select[_zero]:
                    # immune to IEEE 0.0 * (±Inf / NaN) = NaN poisoning.
                    mask_buf = alloc_temp("cmp_mask")
                    mask_rw = element_ptr(mask_buf, 0, emit_count, 3)
                    if is_zero_imm(f_e):
                        if not emit_cmp(cond_e, mask_rw, invert=False):
                            return None
                        t_sc = scalar(t_e)
                        if t_sc is not None:
                            t_buf = alloc_temp("sel_t")
                            t_w = element_ptr(t_buf, 0, emit_count, 2)
                            t_r = element_ptr(t_buf, 0, emit_count, 1)
                            emit("fill", t_w, t_sc)
                            emit("select_zero", out, mask_rw, t_r)
                            return out
                        t_ptr = materialize(t_e, out)
                        if t_ptr is None:
                            return None
                        emit("select_zero", out, mask_rw, t_ptr)
                        return out
                    if is_zero_imm(t_e):
                        if not emit_cmp(cond_e, mask_rw, invert=True):
                            return None
                        f_sc = scalar(f_e)
                        if f_sc is not None:
                            f_buf = alloc_temp("sel_f")
                            f_w = element_ptr(f_buf, 0, emit_count, 2)
                            f_r = element_ptr(f_buf, 0, emit_count, 1)
                            emit("fill", f_w, f_sc)
                            emit("select_zero", out, mask_rw, f_r)
                            return out
                        f_ptr = materialize(f_e, out)
                        if f_ptr is None:
                            return None
                        emit("select_zero", out, mask_rw, f_ptr)
                        return out
                    if not emit_cmp(cond_e, mask_rw, invert=False):
                        return None
                    t_buf = alloc_temp("sel_t")
                    t_w = element_ptr(t_buf, 0, emit_count, 2)
                    t_r = element_ptr(t_buf, 0, emit_count, 1)
                    t_sc = scalar(t_e)
                    if t_sc is not None:
                        emit("fill", t_w, t_sc)
                        t_ptr = t_r
                    else:
                        t_ptr = materialize(t_e, t_w)
                        if t_ptr is None:
                            return None
                    # Avoid clobbering out before select reads t_ptr when t_ptr aliases out.
                    f_target = out
                    if _ptrs_alias(t_ptr, out):
                        f_buf = alloc_temp("sel_f")
                        f_target = element_ptr(f_buf, 0, emit_count, 2)
                    f_sc = scalar(f_e)
                    if f_sc is not None:
                        emit("fill", f_target, f_sc)
                        f_ptr = element_ptr(f_buf, 0, emit_count, 1) if _ptrs_alias(t_ptr, out) else f_target
                    else:
                        f_ptr = materialize(f_e, f_target)
                        if f_ptr is None:
                            return None
                    emit("select", out, mask_rw, t_w, t_ptr, f_ptr)
                    return out
                if isinstance(expr, tirx.Call):
                    op_short = str(getattr(expr.op, "name", "")).split(".")[-1]
                    if op_short == "exp2" and dtype_str in ("float32", "bfloat16"):
                        if len(expr.args) != 1:
                            return None
                        # Triton-style chain fusion (mtp_592): the online-softmax
                        # panel update exp2((panel - cycle(row)) * scalar) is one
                        # NFU instruction, __bang_cycle_sub_mul_exp, instead of
                        # the cycle_sub + mul_scalar + pow2 triple.
                        arg = expr.args[0]
                        fused = None
                        mul_a = mul_b = None
                        if isinstance(arg, tirx.Mul):
                            mul_a, mul_b = arg.a, arg.b
                            if scalar(mul_a) is not None and isinstance(mul_b, tirx.Sub):
                                mul_a, mul_b = mul_b, mul_a
                        if (
                            mul_a is not None
                            and row_var is None
                            and scalar(mul_b) is not None
                            and isinstance(mul_a, tirx.Sub)
                            and cycle_operand(mul_a.b) is not None
                            and vector(mul_a.a) is not None
                        ):
                            fused = (
                                out,
                                vector(mul_a.a),
                                cycle_operand(mul_a.b),
                                scalar(mul_b),
                            )
                        if fused is not None:
                            emit_bang(
                                "__bang_cycle_sub_mul_exp",
                                *fused,
                                count_imm,
                                tirx.IntImm("int32", cycle_period),
                            )
                            return out
                        source = materialize(expr.args[0], out)
                        if source is None:
                            return None
                        emit("exp2", out, source)
                        return out
                    unary_map = _UNARY_BANG_OPS.get(op_short)
                    if unary_map is not None and len(expr.args) == 1:
                        bang_fn = unary_map.get(dtype_str)
                        if bang_fn is None:
                            return None
                        if bang_fn in _NO_OVERLAP_UNARY_OPS:
                            tmp_buf = alloc_temp("unary_no_overlap")
                            tmp_w = element_ptr(tmp_buf, 0, emit_count, 2)
                            tmp_r = element_ptr(tmp_buf, 0, emit_count, 1)
                            source = materialize(expr.args[0], tmp_w)
                            if source is None:
                                return None
                            if _ptrs_alias(source, out):
                                elem_bytes = (DataType(dtype_str).bits + 7) // 8
                                emit_bang(bang_fn, tmp_w, source, count_imm)
                                emit_bang(
                                    "__bang_move",
                                    out,
                                    tmp_r,
                                    tirx.IntImm("int32", emit_count * elem_bytes),
                                )
                            else:
                                emit_bang(bang_fn, out, source, count_imm)
                            return out
                        source = materialize(expr.args[0], out)
                        if source is None:
                            return None
                        emit_bang(bang_fn, out, source, count_imm)
                        return out
                op_name = {
                    "Add": "add",
                    "Sub": "sub",
                    "Mul": "mul",
                    "Div": "div",
                    "Max": "max",
                    "Min": "min",
                }.get(type(expr).__name__)
                if op_name is None:
                    return None
                lhs_sc = scalar(expr.a)
                if lhs_sc is not None:
                    rhs_mat = materialize(expr.b, out)
                    if rhs_mat is None:
                        return None
                    if op_name == "div":
                        emit_bang("__bang_div", out, lhs_sc, rhs_mat, count_imm)
                        return out
                    if op_name == "sub":
                        emit("mul_scalar", out, rhs_mat, imm_const(-1.0))
                        if not is_zero_imm(expr.a):
                            emit("add_scalar", out, out, lhs_sc)
                        return out
                    if op_name in ("add", "mul", "max", "min"):
                        emit(f"{op_name}_scalar", out, rhs_mat, lhs_sc)
                        return out
                    return None
                lhs = materialize(expr.a, out)
                if lhs is None:
                    return None
                if os.environ.get("TL_MLU_DEBUG_MATCH"):
                    import sys
                    print(
                        f"[mat] {store.buffer.name} {op_name} scalar={scalar(expr.b) is not None} "
                        f"row={row_operand(expr.b) is not None} expand_rows={expand_rows} "
                        f"b={expr.b}",
                        file=sys.stderr,
                    )
                rhs = vector(expr.b)
                if rhs is not None:
                    if op_name == "div":
                        emit_bang("__bang_div", out, lhs, rhs, count_imm)
                    else:
                        emit(op_name, out, lhs, rhs)
                    return out
                rhs = scalar(expr.b)
                if rhs is not None:
                    if op_name == "div":
                        emit_bang("__bang_div", out, lhs, rhs, count_imm)
                    else:
                        emit(f"{op_name}_scalar", out, lhs, rhs)
                    return out
                rhs = row_operand(expr.b)
                if rhs is not None and op_name in ("add", "sub", "mul", "max"):
                    bang = {"add": "add", "sub": "sub", "mul": "mul", "max": "maximum"}[op_name]
                    if os.environ.get("TL_MLU_BCAST_OP") == "cycle":
                        # __bang_expand_* needs arch >= 613; on mtp_592 fall
                        # back to the cycle variant (semantics under test).
                        emit_bang(
                            f"__bang_cycle_{bang}",
                            out,
                            lhs,
                            rhs,
                            count_imm,
                            tirx.IntImm("int32", expand_rows),
                        )
                    else:
                        emit_bang(
                            f"__bang_expand_{bang}",
                            out,
                            lhs,
                            rhs,
                            tirx.IntImm("int32", expand_rows),
                            tirx.IntImm("int32", row_len),
                        )
                    return out
                rhs = cycle_operand(expr.b)
                if rhs is not None and op_name in ("add", "sub", "mul", "max"):
                    bang = {"add": "add", "sub": "sub", "mul": "mul", "max": "maximum"}[op_name]
                    emit_bang(
                        f"__bang_cycle_{bang}",
                        out,
                        lhs,
                        rhs,
                        count_imm,
                        tirx.IntImm("int32", cycle_period),
                    )
                    return out
                saved_temps = len(temp_buffers)
                saved_calls = len(calls)
                saved_small = len(small_src_cache)
                rhs_buf = alloc_temp("rhs")
                rhs_w = element_ptr(rhs_buf, 0, emit_count, 2)
                rhs_r = element_ptr(rhs_buf, 0, emit_count, 1)
                rhs_mat = materialize(expr.b, rhs_w)
                if rhs_mat is not None:
                    rhs_arg = rhs_r if rhs_mat.same_as(rhs_w) else rhs_mat
                    if op_name == "div":
                        emit_bang("__bang_div", out, lhs, rhs_arg, count_imm)
                    else:
                        emit(op_name, out, lhs, rhs_arg)
                    return out
                del temp_buffers[saved_temps:]
                del calls[saved_calls:]
                del small_src_cache[saved_small:]
                return None

            value = scalar(store.value)
            copied = vector(store.value)
            if value is None and copied is None and loop_invariant(store.value):
                value = (
                    tirx.Cast(dtype, store.value)
                    if dtype_str in ("bfloat16", "float16")
                    else store.value
                )
            if value is not None:
                emit("fill", dst, value)
            elif copied is not None:
                emit_bang(
                    "__bang_move",
                    dst,
                    copied,
                    tirx.IntImm("int32", emit_count * dtype.bits // 8),
                )
            elif materialize(store.value) is None or not calls:
                return None

            if small_pad_count is not None:
                emit_bang(
                    "__bang_move",
                    real_dst,
                    element_ptr(small_dst_buf, 0, emit_count, 1),
                    tirx.IntImm("int32", small_pad_count * dtype.bits // 8),
                )

            def wrap_temps(stmt_node):
                if not temp_buffers:
                    return stmt_node
                allocs = [tirx.AllocBuffer(buf, {}) for buf in temp_buffers]
                return tirx.SeqStmt(allocs + [stmt_node])

            result = calls[0] if len(calls) == 1 else tirx.SeqStmt(calls)
            if row_var is None:
                return wrap_temps(result)
            # Hoist the broadcast-independent tail of the chain out of the row
            # loop. Ops after the last row-dependent call touch only dst and
            # loop-invariant scalars, so one whole-panel call (count scaled by
            # the row count, offsets pinned at the panel start) replaces the
            # per-row copies. The row loop's vector ops and the hoisted calls
            # share the compute queue, so program order keeps the dependence.
            from tvm.tirx.stmt_functor import substitute

            def _try_rowbcast(loop_stmts):
                """Fold a 1-op f32 row-broadcast scalar loop into __tl_mlu_ew_f32_rowbcast_*."""
                if (
                    os.environ.get("TL_MLU_ROWBCAST", "1").strip().lower() in ("0", "false", "off")
                    or len(loop_stmts) != 1
                    or dtype != "float32"
                    or period is None
                    or period % 64 != 0
                    or period > 128
                ):
                    return None
                rows_n = count // period
                if rows_n < 64 or rows_n % 64 != 0:
                    return None
                st = loop_stmts[0]
                if not (isinstance(st, tirx.Evaluate) and isinstance(st.value, tirx.Call)):
                    return None
                c = st.value
                if getattr(c.op, "name", "") != "tirx.call_extern" or len(c.args) != 5:
                    return None
                fname = getattr(c.args[0], "value", None)
                op_map = {
                    "__tl_mlu_ew_f32_sub_scalar": "__tl_mlu_ew_f32_rowbcast_sub",
                    "__tl_mlu_ew_f32_add_scalar": "__tl_mlu_ew_f32_rowbcast_add",
                    "__tl_mlu_ew_f32_mul_scalar": "__tl_mlu_ew_f32_rowbcast_mul",
                }
                rb_name = op_map.get(fname)
                if rb_name is None or _const_int(c.args[4]) != period:
                    return None
                dst_p, src_p, sc = c.args[1], c.args[2], c.args[3]
                if not (isinstance(sc, tirx.BufferLoad) and len(sc.indices) == 1):
                    return None
                if sc.buffer.scope() != "local" or str(sc.buffer.dtype) != "float32":
                    return None
                zero = tirx.IntImm("int32", 0)
                one = tirx.IntImm("int32", 1)
                v0 = analyzer.simplify(substitute(sc.indices[0], {row_var: zero}))
                v1 = analyzer.simplify(substitute(sc.indices[0], {row_var: one}))
                if _const_int(analyzer.simplify(v1 - v0)) != 1:
                    return None
                if uses_var(v0, row_var):
                    return None
                panel_elems = tirx.IntImm("int32", rows_n * period)

                def _widen(ptr_expr):
                    if (
                        isinstance(ptr_expr, tirx.Call)
                        and getattr(ptr_expr.op, "name", "") == "tirx.tvm_access_ptr"
                        and len(ptr_expr.args) == 5
                    ):
                        off0 = analyzer.simplify(substitute(ptr_expr.args[2], {row_var: zero}))
                        return tirx.Call(
                            ptr_expr.dtype,
                            ptr_expr.op,
                            [ptr_expr.args[0], ptr_expr.args[1], off0, panel_elems, ptr_expr.args[4]],
                        )
                    return None

                dst0 = _widen(dst_p)
                src0 = _widen(src_p)
                if dst0 is None or src0 is None:
                    return None
                vec_ptr = tirx.op.tvm_access_ptr(
                    tirx.op.type_annotation("float32"),
                    sc.buffer.data,
                    v0,
                    tirx.IntImm("int32", rows_n),
                    tirx.IntImm("int32", 1),
                )
                return tirx.Evaluate(
                    tirx.call_extern(
                        "void",
                        rb_name,
                        dst0,
                        src0,
                        vec_ptr,
                        tirx.IntImm("int32", rows_n),
                        tirx.IntImm("int32", period),
                    )
                )

            tail_start = len(calls)
            for idx in range(len(calls) - 1, -1, -1):
                if call_row_dep[idx]:
                    tail_start = idx + 1
                    break
            if tail_start < len(calls) and not temp_buffers:
                rows_n = count // period
                head = calls[:tail_start]
                tail = []
                hoistable = True
                for stmt in calls[tail_start:]:
                    call = stmt.value
                    if not isinstance(call, tirx.Call):
                        hoistable = False
                        break
                    args = list(call.args)
                    amount = _const_int(args[-1])
                    if amount is None:
                        hoistable = False
                        break
                    zero = tirx.IntImm("int32", 0)
                    new_args = [
                        substitute(a, {row_var: zero}) for a in args[1:-1]
                    ]
                    new_args.append(tirx.IntImm("int32", amount * rows_n))
                    tail.append(
                        tirx.Evaluate(tirx.call_extern("void", args[0], *new_args))
                    )
                if hoistable:
                    if not head:
                        return tail[0] if len(tail) == 1 else tirx.SeqStmt(tail)
                    rb = _try_rowbcast(head)
                    if rb is not None:
                        return rb if not tail else tirx.SeqStmt([rb] + tail)
                    loop_body = head[0] if len(head) == 1 else tirx.SeqStmt(head)
                    row_loop = tirx.For(
                        row_var,
                        tirx.IntImm("int32", 0),
                        tirx.IntImm("int32", count // period),
                        tirx.ForKind.SERIAL,
                        loop_body,
                    )
                    return row_loop if not tail else tirx.SeqStmt([row_loop] + tail)
            rb_all = _try_rowbcast(calls) if not temp_buffers else None
            if rb_all is not None:
                return rb_all
            return wrap_temps(
                tirx.For(
                    row_var,
                    tirx.IntImm("int32", 0),
                    tirx.IntImm("int32", count // period),
                    tirx.ForKind.SERIAL,
                    result,
                )
            )

        # Pre-order matching: the OUTERMOST loop wins, so a whole-panel copy
        # lowers to one large memcpy instead of being fragmented into
        # per-inner-row copies by a bottom-up visit. Patterns that only match
        # at an inner level (e.g. single-row copies) still match when the
        # walk descends past an unmatched outer loop.
        def transform_stmt(s):
            if isinstance(s, tirx.AttrStmt):
                if (
                    s.attr_key == "tl.assume"
                    and isinstance(s.node, tirx.PrimExpr)
                    and not (isinstance(s.node, tirx.IntImm) and int(s.node.value) == 1)
                ):
                    with analyzer.constraint_scope(s.node):
                        body = ir_transform(s.body, transform_stmt, None)
                    if body.same_as(s.body):
                        return s
                    return tirx.AttrStmt(s.node, s.attr_key, s.value, body)
                if s.attr_key == "thread_extent" and isinstance(s.node, tirx.IterVar):
                    analyzer.bind(s.node.var, s.node.dom, allow_override=True)
                return None
            if isinstance(s, tirx.IfThenElse):
                with analyzer.constraint_scope(s.condition):
                    then_case = ir_transform(s.then_case, transform_stmt, None)
                else_case = None
                if s.else_case is not None:
                    with analyzer.constraint_scope(tirx.Not(s.condition)):
                        else_case = ir_transform(s.else_case, transform_stmt, None)
                if then_case.same_as(s.then_case) and (
                    else_case is None or else_case.same_as(s.else_case)
                ):
                    return s
                return tirx.IfThenElse(s.condition, then_case, else_case)
            if isinstance(s, tirx.For):
                analyzer.bind(
                    s.loop_var,
                    tvm_ir.Range.from_min_extent(s.min, s.extent),
                    allow_override=True,
                )
                lowered = lower(s)
                if lowered is not None:
                    return lowered
                body = ir_transform(s.body, transform_stmt, None)
                if _mlu_scalar_warn_enabled() or _mlu_perf_warn_enabled():
                    # Warn after children rewrite. Fragment binding often wraps a
                    # store in extent-1 Parallel loops; peel those so the outer
                    # serial panel loop is reported instead of being missed.
                    def _unwrap_leaf(stmt):
                        leaf = stmt
                        while True:
                            if isinstance(leaf, tirx.SeqStmt) and len(leaf.seq) == 1:
                                leaf = leaf.seq[0]
                                continue
                            if isinstance(
                                leaf, (tirx.AttrStmt, tirx.AssertStmt, tirx.DeclBuffer)
                            ):
                                leaf = leaf.body
                                continue
                            if isinstance(leaf, tirx.For) and _const_int(leaf.extent) == 1:
                                leaf = leaf.body
                                continue
                            break
                        return leaf

                    def _expr_has_global_load(expr) -> bool:
                        found = False

                        def _visit(node):
                            nonlocal found
                            if isinstance(node, tirx.BufferLoad) and node.buffer.scope() == "global":
                                found = True

                        post_order_visit(expr, _visit)
                        return found

                    leaf = _unwrap_leaf(body)
                    extent = _const_int(s.extent)
                    if isinstance(leaf, tirx.BufferStore):
                        touches_gdram = (
                            leaf.buffer.scope() == "global"
                            or _expr_has_global_load(leaf.value)
                        )
                        if (
                            _mlu_scalar_warn_enabled()
                            and is_private(leaf.buffer)
                            and extent is not None
                            and extent >= 16
                        ):
                            key = (leaf.buffer.data, str(s.loop_var.name), extent)
                            if key not in warned_scalar_loops:
                                warned_scalar_loops.add(key)
                                _warn_mlu_scalar_loop(
                                    s if body.same_as(s.body) else with_body(s, body),
                                    leaf,
                                    "LowerMLUElementwise: no NFU/memcpy pattern matched",
                                )
                        if (
                            _mlu_perf_warn_enabled()
                            and touches_gdram
                            and (extent is None or extent >= 1)
                        ):
                            key = ("gdram", leaf.buffer.data, str(s.loop_var.name), str(s.extent))
                            if key not in warned_scalar_loops:
                                warned_scalar_loops.add(key)
                                _warn_mlu_perf(
                                    f"scalar GDRAM access in loop `{s.loop_var.name}` "
                                    f"extent={s.extent} store={leaf.buffer.name}:{leaf.buffer.scope()} "
                                    f"-> triggers slow per-element GDRAM scalar IO "
                                    f"(BANG C 101 §5.4.3.4 p. 66)."
                                )
                if body.same_as(s.body):
                    return s
                return with_body(s, body)
            return None

        return func.with_body(ir_transform(func.body, transform_stmt, None))

    return prim_func_pass(pass_fn, opt_level=0, name="tl.LowerMLUElementwise")


def LowerClusterStaging():
    """Lower tl.mlu_stage_load markers into the cluster SRAM protocol.

    See tilelang/mlu/transform/cluster_staging.py for the producer/consumer
    structure the pass injects (the script never mentions the MPU)."""
    from . import cluster_staging

    def pass_fn(func, mod, ctx):
        from . import cluster_staging

        # device funcs only: the host stub has no shared allocation
        if not cluster_staging.has_shared_fill(func.body):
            return func
        # IPU count from the MLU target attrs (src/mlu/target.cc):
        # cluster_dim x core_dim.
        ipus = cluster_staging._IPUS_PER_WAVE_DEFAULT
        target = func.attrs.get("target")
        if target is not None:
            try:
                clusters = int(target.attrs["cluster_dim"])
                cores = int(target.attrs["core_dim"])
                if clusters > 0 and cores > 0:
                    ipus = clusters * cores
            except (KeyError, TypeError, ValueError):
                pass
        def ir_transform(stmt, None_, lower_):
            return cluster_staging.lower(stmt, ipus)

        return func.with_body(ir_transform(func.body, None, None))

    return prim_func_pass(pass_fn, opt_level=0, name="tl.LowerClusterStaging")


_MLU_SCOPE_POOL: dict[str, str] = {
    "local": "NRAM",
    "local.var": "NRAM",
    "local.fragment": "NRAM",
    "nram": "NRAM",
    "wram": "WRAM",
    "local.wram": "WRAM",
    "shared": "SRAM",
    "shared.dyn": "SRAM",
}

_MLU_DEFAULT_LIMITS: dict[str, int] = {
    "NRAM": 512 * 1024,
    "WRAM": 512 * 1024,
    "SRAM": 2 * 1024 * 1024,
}
# CNCC / cnbin reserves ~64 KiB of Cluster SRAM for runtime metadata, so static
# __mlu_shared__ allocations above (2048 - 64) KiB fail at device link time.
_MLU_DEFAULT_SRAM_RESERVE = 64 * 1024

_MLU_ARCH_LABELS: dict[str, str] = {
    "mtp_592": "MLU590",
    "mtp_617": "MLU692",
}


def _mlu_target_limits_and_label(target) -> tuple[dict[str, int], str]:
    """Resolve usable NRAM/WRAM/SRAM byte limits and display label from an MLU target."""
    attrs = getattr(target, "attrs", None) or {}

    def _attr_bytes(key: str, default: int) -> int:
        val = attrs.get(key)
        if val is None:
            return default
        parsed = int(val)
        return parsed if parsed >= 0 else default

    sram_total = _attr_bytes("sram_bytes", _MLU_DEFAULT_LIMITS["SRAM"])
    sram_reserve = _attr_bytes("sram_reserve_bytes", _MLU_DEFAULT_SRAM_RESERVE)
    strict_reserve = os.environ.get("TL_MLU_STRICT_STACK_RESERVE", "").strip().lower() in (
        "1",
        "true",
        "on",
    )
    nram_total = _attr_bytes("nram_bytes", _MLU_DEFAULT_LIMITS["NRAM"])
    nram_reserve = _attr_bytes("nram_stack_reserve", 128 * 1024) if strict_reserve else 0
    if strict_reserve:
        sram_reserve = max(sram_reserve, 128 * 1024)
    limits = {
        "NRAM": max(0, nram_total - nram_reserve),
        "WRAM": _attr_bytes("wram_bytes", _MLU_DEFAULT_LIMITS["WRAM"]),
        "SRAM": max(0, sram_total - sram_reserve),
    }
    raw_arch = attrs.get("mcpu") or attrs.get("arch")
    arch = str(raw_arch) if raw_arch else "mtp_592"
    label = _MLU_ARCH_LABELS.get(arch, f"MLU ({arch})")
    return limits, label


def VerifyMLUMemoryCapacity():
    """Verify peak static NRAM/WRAM/SRAM allocations fit within target MLU hardware limits.

    BANG C 101 §5.3.2: exceeding on-chip NRAM/WRAM/SRAM capacity raises a hardware
    interrupt at runtime; catching overflows at compile time gives an actionable error.
    """

    def pass_fn(func, mod, ctx):
        target = func.attrs.get("target")
        if target is None or target.kind.name != "mlu":
            return func

        current: dict[str, int] = {"NRAM": 0, "WRAM": 0, "SRAM": 0}
        peak: dict[str, int] = {"NRAM": 0, "WRAM": 0, "SRAM": 0}
        peak_allocs: dict[str, list[tuple[str, int]]] = {"NRAM": [], "WRAM": [], "SRAM": []}
        active_allocs: dict[str, list[tuple[str, int]]] = {"NRAM": [], "WRAM": [], "SRAM": []}
        seen_data: set = set()

        def _alloc_scope_and_bytes(node: tirx.AllocBuffer) -> tuple[str, int] | None:
            buf = node.buffer
            pool = _MLU_SCOPE_POOL.get(buf.scope())
            if pool is None:
                return None
            total_elems = 1
            for ext in buf.shape:
                val = _const_int(ext)
                if val is None or val <= 0:
                    return None
                total_elems *= val
            dt = DataType(str(buf.dtype))
            elem_bytes = (dt.bits * dt.lanes + 7) // 8
            return pool, total_elems * elem_bytes

        def _enter_alloc(node: tirx.AllocBuffer) -> tuple[str, int] | None:
            if node.buffer.data in seen_data:
                return None
            info = _alloc_scope_and_bytes(node)
            if info is None:
                return None
            seen_data.add(node.buffer.data)
            pool, nbytes = info
            current[pool] += nbytes
            active_allocs[pool].append((node.buffer.name, nbytes))
            if current[pool] > peak[pool]:
                peak[pool] = current[pool]
                peak_allocs[pool] = list(active_allocs[pool])
            return info

        def _exit_alloc(info: tuple[str, int]) -> None:
            pool, nbytes = info
            # SRAM (__mlu_shared__) is hoisted to file scope in backend.py and never freed mid-kernel.
            if pool == "SRAM":
                return
            current[pool] -= nbytes
            active_allocs[pool].pop()

        def walk(stmt) -> None:
            if stmt is None:
                return
            if isinstance(stmt, tirx.SeqStmt):
                scoped: list[tuple[str, int]] = []
                for s in stmt.seq:
                    if isinstance(s, tirx.AllocBuffer):
                        info = _enter_alloc(s)
                        if info is not None:
                            scoped.append(info)
                    else:
                        walk(s)
                for info in reversed(scoped):
                    _exit_alloc(info)
            elif isinstance(stmt, tirx.AllocBuffer):
                info = _enter_alloc(stmt)
                if info is not None:
                    _exit_alloc(info)
            elif isinstance(stmt, (tirx.For, tirx.While)):
                walk(stmt.body)
            elif isinstance(stmt, tirx.IfThenElse):
                walk(stmt.then_case)
                if stmt.else_case is not None:
                    walk(stmt.else_case)
            elif isinstance(stmt, (tirx.AttrStmt, tirx.AssertStmt, tirx.Bind, tirx.DeclBuffer)):
                body = getattr(stmt, "body", None)
                if body is not None:
                    walk(body)

        walk(func.body)

        limits, label = _mlu_target_limits_and_label(target)
        report_mem = os.environ.get("TL_MLU_MEM_REPORT", "").strip().lower() not in (
            "",
            "0",
            "false",
            "off",
        )
        if report_mem and any(peak.values()):
            import sys

            fn_name = str(func.attrs.get("global_symbol", ""))
            if not fn_name:
                for gvar, f in mod.functions.items():
                    if f is None or f.same_as(func):
                        fn_name = gvar.name_hint
                        break
            fn_name = fn_name or "mlu_kernel"
            parts = []
            for pool, limit in limits.items():
                detail = ", ".join(
                    f"{name}={sz / 1024:.1f}KiB" for name, sz in peak_allocs[pool]
                )
                parts.append(
                    f"  {pool}: {peak[pool] / 1024:.1f} / {limit / 1024:.1f} KiB"
                    + (f" [{detail}]" if detail else "")
                )
            print(f"[MLU mem] {fn_name} ({label}):\n" + "\n".join(parts), file=sys.stderr)

        for pool, limit in limits.items():
            if peak[pool] > limit:
                detail = ", ".join(
                    f"{name}={sz / 1024:.1f}KiB ({sz}B)" for name, sz in peak_allocs[pool]
                )
                raise ValueError(
                    f"{label} {pool} capacity exceeded: peak {peak[pool]} bytes "
                    f"({peak[pool] / 1024:.1f} KiB) > usable limit {limit} bytes "
                    f"({limit // 1024} KiB). Active allocations: [{detail}]"
                )
        attrs = getattr(target, "attrs", None) or {}
        bang_arch = int(attrs.get("bang_arch") or 592)
        if bang_arch >= 613:
            # BANG C 101 §5.3.2: mtp_617 NRAM and WRAM share a 1 MiB physical pool.
            unified_limit = limits["NRAM"] + limits["WRAM"]
            if peak["NRAM"] + peak["WRAM"] > unified_limit:
                raise ValueError(
                    f"{label} shared NRAM+WRAM capacity exceeded: peak "
                    f"{(peak['NRAM'] + peak['WRAM']) / 1024:.1f} KiB > {unified_limit // 1024} KiB."
                )
        stack_reserve = int(attrs.get("nram_stack_reserve") or (128 * 1024))
        if stack_reserve > 0 and peak["NRAM"] > max(0, limits["NRAM"] - stack_reserve):
            import warnings

            warnings.warn(
                f"{label} NRAM peak ({peak['NRAM'] / 1024:.1f} KiB) exceeds conservative "
                f"cncc stack-reserved headroom ({(limits['NRAM'] - stack_reserve) / 1024:.1f} KiB); "
                f"set TL_MLU_STRICT_STACK_RESERVE=1 to enforce mlu-ops 128 KiB reserve.",
                UserWarning,
                stacklevel=2,
            )
        return func

    return prim_func_pass(pass_fn, opt_level=0, name="tl.VerifyMLUMemoryCapacity")
