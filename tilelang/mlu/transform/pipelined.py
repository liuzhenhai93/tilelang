"""Native MLU double-buffering pass for ``T.Pipelined(..., num_stages>=2)``.

Unlike CUDA's ``InjectSoftwarePipeline``, MLU590 IPUs overlap asynchronous DMA
(``__memcpy_async`` on the IO queue) with on-chip Move/Compute execution using
two-slot NRAM ring buffers and pairwise ``__sync_io_move_compute`` edges:

    Prologue (if extent > 0):
        __memcpy_async(slot 0, iter = min)
    For k in [min, min + extent):
        cur = (k - min) % 2; nxt = (k - min + 1) % 2
        __sync_io_move_compute(1, 0, 0, 0, 1, 1)   # Move & Compute wait IO(cur)
        if k + 1 < min + extent:
            __memcpy_async(slot nxt, iter = k + 1) # overlaps Move & Compute(cur)
        <compute body reading slot cur>
        if k + 1 < min + extent:
            __sync_io_move_compute(0, 1, 1, 1, 0, 0) # IO(next reuse of cur) waits Move & Compute

Runs after ``MergeIfStmt`` and before ``VerifyMLUMemoryCapacity`` so expanded
ring buffers are checked against target NRAM limits at compile time.
Disabled when ``TL_MLU_PIPELINED=0`` or ``false``.
"""

from __future__ import annotations

import os
from typing import Any

from tvm import tirx


def _extract_stage_loads(
    loop: tirx.For,
    local_allocs: dict[Any, tuple[tirx.Buffer, int]],
    shared_allocs: dict[Any, tuple[tirx.Buffer, int]],
    outside_vars: set,
) -> tuple[
    list[tirx.Stmt],
    list[tirx.Stmt],
    list[tirx.Stmt],
    list[tirx.Stmt],
    dict[Any, tuple[tirx.Buffer, int]],
    dict[Any, tuple[tirx.Buffer, int]],
] | None:
    """Split a pipelined loop body into decls, optional SRAM loads, NRAM loads, and compute tail.

    Supports both:
      1. 1-hop NRAM double-buffering: leading ``GDRAM2NRAM`` loads into ``local`` buffers.
      2. 2-hop cluster-SRAM + NRAM double-buffering: leading ``GDRAM2SRAM`` loads into
         ``shared`` buffers followed by ``SRAM2NRAM`` loads into ``local`` buffers.

    Returns ``(decls, sram_loads, nram_loads, rest, sram_bufs, nram_bufs)`` or ``None``.
    """
    if not isinstance(loop.body, tirx.SeqStmt):
        return None
    seq = list(loop.body.seq)
    if len(seq) < 2:
        return None

    def _ptr_var_and_zero_off(expr: Any) -> tuple[Any, bool] | None:
        if isinstance(expr, tirx.Call):
            op_name = getattr(expr.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(expr.args) >= 3:
                off = expr.args[2]
                is_zero = isinstance(off, tirx.IntImm) and int(off.value) == 0
                return expr.args[1], is_zero
            if op_name == "tirx.address_of" and expr.args:
                arg = expr.args[0]
                if isinstance(arg, tirx.BufferLoad):
                    is_zero = all(
                        isinstance(i, tirx.IntImm) and int(i.value) == 0
                        for i in arg.indices
                    )
                    return arg.buffer.data, is_zero
        return None

    def _parse_memcpy_call(s: tirx.Stmt, zero_var: tirx.Var | None = None, zero_val: tirx.PrimExpr | None = None):
        if not (isinstance(s, tirx.Evaluate) and isinstance(s.value, tirx.Call)):
            return None
        call = s.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or len(call.args) < 4:
            return None
        callee = getattr(call.args[0], "value", None)

        def _dst_info_of(expr: Any):
            info = _ptr_var_and_zero_off(expr)
            if info is not None and not info[1] and zero_var is not None and zero_val is not None:
                if isinstance(expr, tirx.Call) and getattr(expr.op, "name", "") == "tirx.tvm_access_ptr" and len(expr.args) >= 3:
                    sub_off = tirx.stmt_functor.substitute(expr.args[2], {zero_var: zero_val})
                    if isinstance(sub_off, tirx.IntImm) and int(sub_off.value) == 0:
                        return info[0], True
                    try:
                        from tvm import arith
                        simp = arith.Analyzer().simplify(sub_off)
                        if isinstance(simp, tirx.IntImm) and int(simp.value) == 0:
                            return info[0], True
                    except Exception:
                        pass
            return info

        if callee in ("__tl_mlu_ld_sram_gdram_n", "__tl_mlu_ld_sram_gdram_n_at"):
            return "GDRAM2SRAM", _dst_info_of(call.args[1]), _ptr_var_and_zero_off(call.args[2])
        if callee not in ("__memcpy", "__memcpy_async") or len(call.args) < 5:
            return None
        dir_expr = call.args[4]
        dir_name = (
            getattr(dir_expr.args[0], "value", None)
            if isinstance(dir_expr, tirx.Call) and dir_expr.args
            else getattr(dir_expr, "value", None)
        )
        return dir_name, _dst_info_of(call.args[1]), _ptr_var_and_zero_off(call.args[2])

    def _parse_memcpy(s: tirx.Stmt):
        direct = _parse_memcpy_call(s)
        if direct is not None:
            return direct
        # Also recognize 2D row-strided GDRAM->SRAM loops emitted by try_memcpy:
        # `for r in range(0, rows): __tl_mlu_ld_sram_gdram_n(s_buf + r * stride, ...)`
        inner = s
        if isinstance(inner, tirx.IfThenElse) and inner.else_case is None:
            inner = inner.then_case
        if isinstance(inner, tirx.For):
            parsed_body = _parse_memcpy_call(inner.body, zero_var=inner.loop_var, zero_val=inner.min)
            if parsed_body is not None and parsed_body[0] == "GDRAM2SRAM":
                return parsed_body
        return None

    decls: list[tirx.Stmt] = []
    sram_loads: list[tirx.Stmt] = []
    nram_loads: list[tirx.Stmt] = []
    sram_bufs: dict[Any, tuple[tirx.Buffer, int]] = {}
    ring_bufs: dict[Any, tuple[tirx.Buffer, int]] = {}
    idx = 0
    while idx < len(seq) and isinstance(seq[idx], tirx.DeclBuffer):
        decls.append(seq[idx])
        idx += 1

    # Optional stage A: leading GDRAM2SRAM loads into shared buffers.
    while idx < len(seq):
        if isinstance(seq[idx], tirx.DeclBuffer):
            decls.append(seq[idx])
            idx += 1
            continue
        parsed = _parse_memcpy(seq[idx])
        if parsed is None:
            break
        dir_name, dst_info, _ = parsed
        if dir_name != "GDRAM2SRAM" or dst_info is None:
            break
        dst_var, is_zero = dst_info
        if not is_zero or dst_var not in shared_allocs or dst_var in sram_bufs or dst_var in outside_vars:
            break
        sram_loads.append(seq[idx])
        sram_bufs[dst_var] = shared_allocs[dst_var]
        idx += 1

    # Stage B: GDRAM2NRAM (1-hop NRAM double-buffering when there is no SRAM stage).
    # In 2-hop Cluster-SRAM mode (sram_loads non-empty), SRAM holds the 2-slot ring
    # and SRAM2NRAM copies stay in `rest`, allowing a single shared NRAM staging
    # buffer (e.g., one `kv` reused across K, V, and unaligned tail panels).
    if not sram_loads:
        while idx < len(seq):
            if isinstance(seq[idx], tirx.DeclBuffer):
                decls.append(seq[idx])
                idx += 1
                continue
            parsed = _parse_memcpy(seq[idx])
            if parsed is None:
                break
            dir_name, dst_info, _ = parsed
            if dir_name != "GDRAM2NRAM" or dst_info is None:
                break
            dst_var, is_zero = dst_info
            if not is_zero or dst_var not in local_allocs or dst_var in ring_bufs or dst_var in outside_vars:
                break
            nram_loads.append(seq[idx])
            ring_bufs[dst_var] = local_allocs[dst_var]
            idx += 1

    rest = seq[idx:]
    if (not sram_loads and not nram_loads) or not rest:
        return None

    # Safety check: staged SRAM buffers and NRAM ring buffers must be read-only
    # in the compute tail `rest`.
    unsafe_in_rest = False

    def _check_rest(node: Any) -> None:
        nonlocal unsafe_in_rest
        if isinstance(node, tirx.BufferStore) and (
            node.buffer.data in ring_bufs or node.buffer.data in sram_bufs
        ):
            unsafe_in_rest = True
        elif isinstance(node, tirx.Call):
            op_name = getattr(node.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(node.args) >= 5:
                rw_mask = getattr(node.args[4], "value", 0)
                if (node.args[1] in sram_bufs or node.args[1] in ring_bufs) and (
                    int(rw_mask) & 2
                ) != 0:
                    unsafe_in_rest = True
            elif op_name == "tirx.call_extern" and len(node.args) >= 2:
                cname = getattr(node.args[0], "value", "")
                if isinstance(cname, str) and (
                    cname.startswith("__bang_")
                    or cname.startswith("__tl_mlu_")
                    or cname.startswith("__memcpy")
                ):
                    dst_info = _ptr_var_and_zero_off(node.args[1])
                    if dst_info is not None and (
                        dst_info[0] in ring_bufs or dst_info[0] in sram_bufs
                    ):
                        unsafe_in_rest = True

    for s in rest:
        tirx.stmt_functor.post_order_visit(s, _check_rest)
    if unsafe_in_rest:
        return None
    return decls, sram_loads, nram_loads, rest, sram_bufs, ring_bufs


def _shift_stmt(
    stmt: tirx.Stmt,
    ring_buffers: dict[Any, tuple[tirx.Buffer, int]],
    slot_expr: tirx.PrimExpr,
    *,
    loop_var: tirx.Var | None = None,
    iter_expr: tirx.PrimExpr | None = None,
    to_async: bool = False,
) -> tirx.Stmt:
    """Substitute ``loop_var`` and shift ring buffer accesses by ``slot_expr * stride``."""
    work = (
        tirx.stmt_functor.substitute(stmt, {loop_var: iter_expr})
        if (loop_var is not None and iter_expr is not None)
        else stmt
    )

    def _post_transform(node: Any):
        if isinstance(node, tirx.Call):
            op_name = getattr(node.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(node.args) >= 5:
                buf_var = node.args[1]
                if buf_var in ring_buffers:
                    _, stride = ring_buffers[buf_var]
                    shift = slot_expr * tirx.IntImm(slot_expr.dtype, stride)
                    new_off = node.args[2] + shift
                    return tirx.Call(
                        node.dtype,
                        node.op,
                        [node.args[0], buf_var, new_off, node.args[3], node.args[4]],
                    )
            if to_async and op_name == "tirx.call_extern" and node.args:
                if getattr(node.args[0], "value", None) == "__memcpy":
                    return tirx.Call(
                        node.dtype,
                        node.op,
                        [tirx.StringImm("__memcpy_async"), *list(node.args[1:])],
                    )
        elif isinstance(node, tirx.BufferLoad):
            buf_var = node.buffer.data
            if buf_var in ring_buffers and len(node.indices) == 1:
                new_buf, stride = ring_buffers[buf_var]
                shift = slot_expr * tirx.IntImm(slot_expr.dtype, stride)
                return tirx.BufferLoad(new_buf, [node.indices[0] + shift])
        return None

    return tirx.stmt_functor.ir_transform(
        work, None, _post_transform, ["tirx.Call", "tirx.BufferLoad"]
    )


def _coalesce_gemm_wram_scratch(body: tirx.Stmt) -> tirx.Stmt:
    """Share one base-0 WRAM scratch buffer per dtype across sequential ``T.gemm`` calls.

    ``tl.mlu_nram_gemm`` helpers drain compute before returning, so non-escaping
    compiler-synthesized ``local.wram`` buffers never overlap in time. Coalescing
    them keeps every ``T.gemm`` WRAM filter at offset 0 (< 32 KiB) so MLU590
    ``conv.nram`` stays active even for multiple GEMMs and ``dim=128, bn=128``.
    """
    wram_allocs: dict[Any, tuple[tirx.Buffer, int]] = {}
    gemm_wram_uses: dict[Any, int] = {}
    total_uses: dict[Any, int] = {}

    def _scan(node: Any) -> None:
        if isinstance(node, tirx.AllocBuffer):
            buf = node.buffer
            if buf.scope() == "local.wram" and len(buf.shape) == 1:
                ext = buf.shape[0]
                if isinstance(ext, tirx.IntImm) and int(ext.value) > 0:
                    wram_allocs[buf.data] = (buf, int(ext.value))
        elif isinstance(node, tirx.Call):
            op_name = getattr(node.op, "name", "")
            w_arg = None
            if op_name == "tl.mlu_nram_gemm" and len(node.args) >= 4:
                w_arg = node.args[3]
            elif op_name == "tirx.call_extern" and len(node.args) >= 5:
                cname = getattr(node.args[0], "value", "")
                if isinstance(cname, str) and cname.startswith("__tl_mlu_nram_gemm_"):
                    w_arg = node.args[4]
            if w_arg is not None and isinstance(w_arg, tirx.Call):
                wop = getattr(w_arg.op, "name", "")
                if wop == "tirx.tvm_access_ptr" and len(w_arg.args) >= 2:
                    v = w_arg.args[1]
                    gemm_wram_uses[v] = gemm_wram_uses.get(v, 0) + 1
                elif wop == "tirx.address_of" and w_arg.args and isinstance(w_arg.args[0], tirx.BufferLoad):
                    v = w_arg.args[0].buffer.data
                    gemm_wram_uses[v] = gemm_wram_uses.get(v, 0) + 1
        elif isinstance(node, tirx.Var):
            total_uses[node] = total_uses.get(node, 0) + 1
        elif isinstance(node, tirx.BufferLoad):
            v = node.buffer.data
            total_uses[v] = total_uses.get(v, 0) + 1
        elif isinstance(node, tirx.BufferStore):
            v = node.buffer.data
            total_uses[v] = total_uses.get(v, 0) + 1

    tirx.stmt_functor.post_order_visit(body, _scan)

    # Group eligible WRAM scratches (referenced exclusively as GEMM arg[3]) by dtype.
    by_dtype: dict[str, list[tuple[Any, tirx.Buffer, int]]] = {}
    for v, (buf, ext) in wram_allocs.items():
        g_cnt = gemm_wram_uses.get(v, 0)
        if g_cnt > 0 and total_uses.get(v, 0) == g_cnt:
            by_dtype.setdefault(str(buf.dtype), []).append((v, buf, ext))

    primary_map: dict[Any, tuple[tirx.Buffer, int]] = {}
    alias_to_primary: dict[Any, tirx.Buffer] = {}
    ordered_hoists: list[tirx.Buffer] = []
    for dtype_str, items in by_dtype.items():
        if len(items) == 1:
            # Hoist single-GEMM WRAM scratch out of lexical_alloc_scope so
            # `_schedule_async_gemm` can split single-GEMM loops into async
            # reshape_filter + conv_gen and overlap IO/MOVE/TFU queues.
            p_var, p_buf, ext = items[0]
            sbuf = tirx.decl_buffer(
                (ext,), p_buf.dtype, name=p_buf.name, data=p_buf.data, scope=p_buf.scope()
            )
            primary_map[p_var] = (sbuf, ext)
            ordered_hoists.append(sbuf)
            continue
        # On MLU590, conv.nram requires WRAM filter base offset < 32 KiB.
        # Keep 2 alternating WRAM slots when slot 0 fits strictly under 32 KiB
        # (e.g. D=64: wk=16 KiB @ 0, wv=32 KiB @ 16 KiB) so back-to-back async
        # GEMMs (PV and next QK) can coexist in WRAM without stalling TFU.
        elem_bytes = 2 if dtype_str in ("bfloat16", "float16") else 4
        slot0_items = items[0::2]
        slot1_items = items[1::2]
        ext0 = max(ext for _, _, ext in slot0_items)
        ext1 = max(ext for _, _, ext in slot1_items)
        if dtype_str == "bfloat16" and min(ext0, ext1) * elem_bytes < 32768:
            # Emit smaller slot first so slot 1's WRAM base offset stays < 32 KiB.
            slot_groups = (
                [(slot0_items, ext0), (slot1_items, ext1)]
                if ext0 <= ext1
                else [(slot1_items, ext1), (slot0_items, ext0)]
            )
            for grp, max_ext in slot_groups:
                p_var, p_buf, _ = grp[0]
                sbuf = tirx.decl_buffer(
                    (max_ext,), p_buf.dtype, name=p_buf.name, data=p_buf.data, scope=p_buf.scope()
                )
                primary_map[p_var] = (sbuf, max_ext)
                ordered_hoists.append(sbuf)
                for v, _, _ in grp[1:]:
                    alias_to_primary[v] = sbuf
        else:
            max_ext = max(ext for _, _, ext in items)
            p_var, p_buf, _ = items[0]
            shared_buf = tirx.decl_buffer(
                (max_ext,), p_buf.dtype, name=p_buf.name, data=p_buf.data, scope=p_buf.scope()
            )
            primary_map[p_var] = (shared_buf, max_ext)
            ordered_hoists.append(shared_buf)
            for v, _, _ in items[1:]:
                alias_to_primary[v] = shared_buf

    if not primary_map:
        return body

    def _replace_expr(node: Any):
        if isinstance(node, tirx.Call) and getattr(node.op, "name", "") == "tirx.tvm_access_ptr":
            if len(node.args) >= 5 and node.args[1] in alias_to_primary:
                sbuf = alias_to_primary[node.args[1]]
                return tirx.Call(
                    node.dtype,
                    node.op,
                    [node.args[0], sbuf.data, node.args[2], node.args[3], node.args[4]],
                )
        elif isinstance(node, tirx.BufferLoad) and node.buffer.data in alias_to_primary:
            return tirx.BufferLoad(alias_to_primary[node.buffer.data], node.indices)
        return None

    hoisted_allocs: list[tirx.Stmt] = [tirx.AllocBuffer(sbuf) for sbuf in ordered_hoists]

    def _rewrite_stmt(node: tirx.Stmt) -> tirx.Stmt | None:
        if isinstance(node, tirx.AllocBuffer):
            v = node.buffer.data
            if v in alias_to_primary or v in primary_map:
                return None
            return node
        if isinstance(node, tirx.DeclBuffer):
            v = node.buffer.data
            if v in alias_to_primary or v in primary_map:
                return None
            return node
        if isinstance(node, tirx.SeqStmt):
            out = []
            for s in node.seq:
                ns = _rewrite_stmt(s)
                if ns is not None:
                    out.append(ns)
            return tirx.SeqStmt(out) if len(out) != 1 else out[0]
        if isinstance(node, tirx.For):
            nb = _rewrite_stmt(node.body)
            return tirx.For(
                node.loop_var, node.min, node.extent, node.kind,
                nb if nb is not None else tirx.Evaluate(tirx.const(0, "int32")),
                node.thread_binding, node.annotations, node.step,
            )
        if isinstance(node, tirx.IfThenElse):
            tb = _rewrite_stmt(node.then_case)
            eb = _rewrite_stmt(node.else_case) if node.else_case is not None else None
            return tirx.IfThenElse(
                node.condition,
                tb if tb is not None else tirx.Evaluate(tirx.const(0, "int32")),
                eb,
            )
        if isinstance(node, tirx.AttrStmt):
            nb = _rewrite_stmt(node.body)
            return tirx.AttrStmt(
                node.node, node.attr_key, node.value,
                nb if nb is not None else tirx.Evaluate(tirx.const(0, "int32")),
            )
        if isinstance(node, tirx.While):
            nb = _rewrite_stmt(node.body)
            return tirx.While(
                node.condition,
                nb if nb is not None else tirx.Evaluate(tirx.const(0, "int32")),
            )
        return tirx.stmt_functor.ir_transform(
            node, None, _replace_expr, ["tirx.Call", "tirx.BufferLoad"]
        )

    res = _rewrite_stmt(body)
    if res is None:
        return body
    if isinstance(res, tirx.SeqStmt):
        return tirx.SeqStmt([*hoisted_allocs, *list(res.seq)])
    return tirx.SeqStmt([*hoisted_allocs, res])


def _fuse_bf16_gemm_epilogue(body: tirx.Stmt) -> tirx.Stmt:
    """Fuse ``tl.mlu_nram_gemm(bf16, clear=1)`` + scalar ``mul``/``add``/``sub`` into conv,
    and fold 2-stage full-panel block-max into single-op ``__tl_mlu_reduce_all_max``."""

    def _ptr_key_and_dtype(expr: Any) -> tuple[Any, int | None, str | None] | None:
        if isinstance(expr, tirx.Call):
            op_name = getattr(expr.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(expr.args) >= 3:
                off = expr.args[2]
                off_val = int(off.value) if isinstance(off, tirx.IntImm) else None
                return expr.args[1], off_val, str(expr.args[0].dtype)
            if op_name == "tirx.address_of" and expr.args and isinstance(expr.args[0], tirx.BufferLoad):
                bl = expr.args[0]
                if len(bl.indices) == 1 and isinstance(bl.indices[0], tirx.IntImm):
                    off_val = int(bl.indices[0].value)
                elif bl.indices and all(
                    isinstance(idx, tirx.IntImm) and int(idx.value) == 0 for idx in bl.indices
                ):
                    off_val = 0
                else:
                    off_val = None
                return bl.buffer.data, off_val, str(bl.buffer.dtype)
        return None

    def _ext_call(stmt: tirx.Stmt) -> tuple[str, list[Any]] | None:
        if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
            return None
        call = stmt.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or not call.args:
            return None
        cname = getattr(call.args[0], "value", None)
        if not isinstance(cname, str):
            return None
        return cname, list(call.args[1:])

    def _match_block_max_seq(flat: list[tirx.Stmt], idx: int):
        """Match reduce2da_max(mid, src, R, C, 1) [+ move(mid2, mid, C*4)] + reduce2d_max/reduce_max(dst, mid*, ...)."""
        c0 = _ext_call(flat[idx])
        if c0 is None or c0[0] != "__tl_mlu_reduce2da_max" or len(c0[1]) != 5:
            return None
        mid0 = _ptr_key_and_dtype(c0[1][0])
        src_ptr = c0[1][1]
        rows_e, cols_e, clr0 = c0[1][2], c0[1][3], c0[1][4]
        if (
            mid0 is None
            or mid0[1] != 0
            or not isinstance(rows_e, tirx.IntImm)
            or not isinstance(cols_e, tirx.IntImm)
            or not isinstance(clr0, tirx.IntImm)
            or int(clr0.value) != 1
        ):
            return None
        rows_v, cols_v = int(rows_e.value), int(cols_e.value)
        total = rows_v * cols_v
        if total <= 0 or (total % 64) != 0:
            return None
        cur_mid = mid0[0]
        dead_vars = [cur_mid]
        nxt = idx + 1
        # Optional 1D copy into a (1, C) staging buffer: __bang_move(mid2, mid, C*4)
        if nxt < len(flat):
            cm = _ext_call(flat[nxt])
            if cm is not None and cm[0] in ("__bang_move", "__memcpy") and len(cm[1]) >= 3:
                mdst = _ptr_key_and_dtype(cm[1][0])
                msrc = _ptr_key_and_dtype(cm[1][1])
                mbytes = cm[1][2]
                if (
                    mdst is not None
                    and mdst[1] == 0
                    and msrc is not None
                    and msrc[1] == 0
                    and msrc[0] == cur_mid
                    and isinstance(mbytes, tirx.IntImm)
                    and int(mbytes.value) == cols_v * 4
                ):
                    cur_mid = mdst[0]
                    dead_vars.append(cur_mid)
                    nxt += 1
        if nxt >= len(flat):
            return None
        c1 = _ext_call(flat[nxt])
        if c1 is None:
            return None
        dst_ptr = None
        clr1 = None
        if c1[0] == "__tl_mlu_reduce2d_max" and len(c1[1]) == 5:
            rsrc = _ptr_key_and_dtype(c1[1][1])
            r_e, c_e, cl_e = c1[1][2], c1[1][3], c1[1][4]
            if (
                rsrc is not None
                and rsrc[1] == 0
                and rsrc[0] == cur_mid
                and isinstance(r_e, tirx.IntImm)
                and int(r_e.value) == 1
                and isinstance(c_e, tirx.IntImm)
                and int(c_e.value) == cols_v
                and isinstance(cl_e, tirx.IntImm)
            ):
                dst_ptr = c1[1][0]
                clr1 = int(cl_e.value)
        elif c1[0] == "__tl_mlu_reduce_max" and len(c1[1]) == 4:
            rsrc = _ptr_key_and_dtype(c1[1][1])
            c_e, cl_e = c1[1][2], c1[1][3]
            if (
                rsrc is not None
                and rsrc[1] == 0
                and rsrc[0] == cur_mid
                and isinstance(c_e, tirx.IntImm)
                and int(c_e.value) == cols_v
                and isinstance(cl_e, tirx.IntImm)
            ):
                dst_ptr = c1[1][0]
                clr1 = int(cl_e.value)
        if dst_ptr is None or clr1 is None:
            return None
        return nxt + 1, dead_vars, dst_ptr, src_ptr, total, clr1

    # Count total vs matched references to ensure intermediate buffers are dead elsewhere.
    total_refs: dict[Any, int] = {}
    matched_refs: dict[Any, int] = {}

    def _count_all(n: Any) -> None:
        if isinstance(n, tirx.BufferLoad):
            v = n.buffer.data
            total_refs[v] = total_refs.get(v, 0) + 1
        elif isinstance(n, tirx.BufferStore):
            v = n.buffer.data
            total_refs[v] = total_refs.get(v, 0) + 1
        elif isinstance(n, tirx.Call) and getattr(n.op, "name", "") == "tirx.tvm_access_ptr":
            if len(n.args) >= 2 and isinstance(n.args[1], tirx.Var):
                v = n.args[1]
                total_refs[v] = total_refs.get(v, 0) + 1

    tirx.stmt_functor.post_order_visit(body, _count_all)

    def _scan_matches(node: tirx.Stmt) -> None:
        if isinstance(node, tirx.SeqStmt):
            seq = list(node.seq)
            k = 0
            while k < len(seq):
                m = _match_block_max_seq(seq, k)
                if m is not None:
                    end_k, dead_vars, *_ = m
                    for dv in dead_vars:
                        matched_refs[dv] = matched_refs.get(dv, 0) + 2
                    k = end_k
                else:
                    _scan_matches(seq[k])
                    k += 1
        elif isinstance(node, tirx.For):
            _scan_matches(node.body)
        elif isinstance(node, tirx.IfThenElse):
            _scan_matches(node.then_case)
            if node.else_case is not None:
                _scan_matches(node.else_case)
        elif isinstance(node, tirx.AttrStmt):
            _scan_matches(node.body)
        elif isinstance(node, tirx.While):
            _scan_matches(node.body)

    _scan_matches(body)
    fusable_mids = {v for v, cnt in matched_refs.items() if total_refs.get(v, 0) == cnt}

    def _match_scalar_ew(stmt: tirx.Stmt, c_key: tuple[Any, int], mn: int):
        if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
            return None
        call = stmt.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or len(call.args) != 5:
            return None
        cname = getattr(call.args[0], "value", "")
        if cname not in (
            "__tl_mlu_ew_f32_mul_scalar",
            "__tl_mlu_ew_f32_add_scalar",
            "__tl_mlu_ew_f32_sub_scalar",
        ):
            return None
        dst = _ptr_key_and_dtype(call.args[1])
        src = _ptr_key_and_dtype(call.args[2])
        cnt = call.args[4]
        if (
            dst is None
            or src is None
            or (dst[0], dst[1]) != c_key
            or (src[0], src[1]) != c_key
            or not isinstance(cnt, tirx.IntImm)
            or int(cnt.value) != mn
        ):
            return None
        return cname, call.args[3]

    def _rewrite(node: tirx.Stmt) -> tirx.Stmt:
        if isinstance(node, tirx.SeqStmt):
            flat: list[tirx.Stmt] = []
            for s in node.seq:
                rs = _rewrite(s)
                if isinstance(rs, tirx.SeqStmt):
                    flat.extend(rs.seq)
                else:
                    flat.append(rs)
            out: list[tirx.Stmt] = []
            i = 0
            while i < len(flat):
                cur = flat[i]
                fused = False
                # Unwrap lexical_alloc_scope + AllocBuffer(wram) emitted by GemmBang.lower
                # so we can fuse a trailing scalar mul/add/sub right into the GEMM call.
                gemm_stmt = cur
                prefix_allocs: list[tirx.Stmt] = []
                wrap_attr: tirx.AttrStmt | None = None
                if isinstance(cur, tirx.AttrStmt) and cur.attr_key == "lexical_alloc_scope":
                    wrap_attr = cur
                    inner = cur.body
                    if isinstance(inner, tirx.SeqStmt) and inner.seq:
                        if all(isinstance(x, (tirx.AllocBuffer, tirx.DeclBuffer)) for x in inner.seq[:-1]):
                            prefix_allocs = list(inner.seq[:-1])
                            gemm_stmt = inner.seq[-1]
                    else:
                        gemm_stmt = inner
                if isinstance(gemm_stmt, tirx.Evaluate) and isinstance(gemm_stmt.value, tirx.Call):
                    call = gemm_stmt.value
                    if getattr(call.op, "name", "") == "tl.mlu_nram_gemm" and len(call.args) == 10:
                        c_info = _ptr_key_and_dtype(call.args[0])
                        a_info = _ptr_key_and_dtype(call.args[1])
                        b_info = _ptr_key_and_dtype(call.args[2])
                        m_e, n_e, k_e, clr_e, tb_e, rb_e = call.args[4:10]
                        if (
                            c_info is not None
                            and c_info[1] is not None
                            and a_info is not None
                            and a_info[2] == "bfloat16"
                            and b_info is not None
                            and b_info[2] == "bfloat16"
                            and isinstance(m_e, tirx.IntImm)
                            and isinstance(n_e, tirx.IntImm)
                            and isinstance(k_e, tirx.IntImm)
                            and isinstance(clr_e, tirx.IntImm)
                            and int(clr_e.value) != 0
                            and isinstance(tb_e, tirx.IntImm)
                            and int(tb_e.value) != 0
                            and isinstance(rb_e, tirx.IntImm)
                            and int(rb_e.value) == 0
                        ):
                            c_key = (c_info[0], c_info[1])
                            mn = int(m_e.value) * int(n_e.value)
                            scale_e: tirx.PrimExpr = tirx.FloatImm("float32", 1.0)
                            bias_e: tirx.PrimExpr = tirx.FloatImm("float32", 0.0)
                            j = i + 1
                            if j < len(flat):
                                m1 = _match_scalar_ew(flat[j], c_key, mn)
                                if m1 is not None and m1[0] == "__tl_mlu_ew_f32_mul_scalar":
                                    scale_e = tirx.Cast("float32", m1[1])
                                    j += 1
                            if j < len(flat):
                                m2 = _match_scalar_ew(flat[j], c_key, mn)
                                if m2 is not None and m2[0] == "__tl_mlu_ew_f32_add_scalar":
                                    bias_e = tirx.Cast("float32", m2[1])
                                    j += 1
                                elif m2 is not None and m2[0] == "__tl_mlu_ew_f32_sub_scalar":
                                    bias_e = tirx.FloatImm("float32", 0.0) - tirx.Cast("float32", m2[1])
                                    j += 1
                            if j > i + 1:
                                new_call = tirx.Evaluate(
                                    tirx.call_extern(
                                        "void",
                                        "__tl_mlu_nram_gemm_bf16_task_lean_sb",
                                        *list(call.args),
                                        scale_e,
                                        bias_e,
                                    )
                                )
                                if wrap_attr is not None:
                                    inner_new = (
                                        tirx.SeqStmt([*prefix_allocs, new_call])
                                        if prefix_allocs
                                        else new_call
                                    )
                                    out.append(
                                        tirx.AttrStmt(
                                            wrap_attr.node,
                                            wrap_attr.attr_key,
                                            wrap_attr.value,
                                            inner_new,
                                        )
                                    )
                                else:
                                    out.append(new_call)
                                i = j
                                fused = True
                if not fused:
                    bm_match = _match_block_max_seq(flat, i)
                    if bm_match is not None:
                        end_i, dead_vars, dst_ptr, src_ptr, total, clr1 = bm_match
                        if all(dv in fusable_mids for dv in dead_vars):
                            out.append(
                                tirx.Evaluate(
                                    tirx.call_extern(
                                        "void",
                                        "__tl_mlu_reduce_all_max",
                                        dst_ptr,
                                        src_ptr,
                                        tirx.IntImm("int32", total),
                                        tirx.IntImm("int32", clr1),
                                    )
                                )
                            )
                            i = end_i
                            fused = True
                if not fused:
                    if not (
                        isinstance(cur, (tirx.AllocBuffer, tirx.DeclBuffer))
                        and cur.buffer.data in fusable_mids
                    ):
                        out.append(cur)
                    i += 1
            return tirx.SeqStmt(out) if len(out) != 1 else out[0]
        if isinstance(node, tirx.For):
            nb = _rewrite(node.body)
            return (
                tirx.For(
                    node.loop_var, node.min, node.extent, node.kind, nb,
                    node.thread_binding, node.annotations, node.step,
                )
                if nb != node.body
                else node
            )
        if isinstance(node, tirx.IfThenElse):
            tb = _rewrite(node.then_case)
            eb = _rewrite(node.else_case) if node.else_case is not None else None
            if tb != node.then_case or eb != node.else_case:
                return tirx.IfThenElse(node.condition, tb, eb)
            return node
        if isinstance(node, tirx.AttrStmt):
            nb = _rewrite(node.body)
            return (
                tirx.AttrStmt(node.node, node.attr_key, node.value, nb)
                if nb != node.body
                else node
            )
        if isinstance(node, tirx.While):
            nb = _rewrite(node.body)
            return tirx.While(node.condition, nb) if nb != node.body else node
        return node

    return _rewrite(body)


def _schedule_async_gemm(body: tirx.Stmt) -> tirx.Stmt:
    """Split MLU590 ``T.gemm`` inside loops into TIR ``reshape_filter + sync_move + conv_gen`` and schedule queues.

    Inside ``For`` loops, this pass:
    1. Splits eligible lean BF16 / f32xbf16 ``T.gemm`` calls (WRAM offset < 32 KiB,
       64-aligned N/K, row_begin=0) directly into first-class TIR primitives:
       ``__bang_reshape_filter``, ``__sync_move``, and ``__tl_mlu_conv_gen[_b]``.
    2. Hoists dependency-free ``SRAM2NRAM`` copies and ``__bang_transpose`` ops
       immediately after QK ``conv_gen`` so they overlap TFU.
    3. Converts ``SRAM2NRAM`` ``__memcpy`` inside scheduled loops to
       ``__memcpy_async`` with ``__sync_io()`` right before its destination is read.
    4. Defers ``__sync_compute()`` to the earliest conflicting buffer read/write
       (across loop back-edges too, with a post-loop drain) and hoists
       ``__bang_reshape_filter`` ahead of intervening vector ops (e.g. softmax)
       right after ``__sync_compute()``.
    """
    _KNOWN_DST_SRC_PREFIXES = (
        "__tl_mlu_ew_",
        "__tl_mlu_reduce",
        "__tl_mlu_pool_",
    )
    _KNOWN_DST_SRC_EXACT = {
        "__memcpy",
        "__memcpy_async",
        "__tl_mlu_ld_sram_gdram_n",
        "__tl_mlu_ld_sram_gdram_n_at",
        "__bang_transpose",
        "__bang_float2bfloat16",
        "__bang_move",
        "__bang_reshape_filter",
    }

    # Statically compute WRAM base offsets in allocation order; MLU590 conv.nram
    # requires filter WRAM base offset < 32 KiB.
    safe_conv_wrams: set[Any] = set()
    wram_off = 0

    def _scan_wram_offsets(node: Any) -> None:
        nonlocal wram_off
        if isinstance(node, tirx.AllocBuffer):
            buf = node.buffer
            if buf.scope() == "local.wram" and len(buf.shape) == 1:
                ext = buf.shape[0]
                if isinstance(ext, tirx.IntImm) and int(ext.value) > 0:
                    wram_off = ((wram_off + 63) // 64) * 64
                    if wram_off < 32768:
                        safe_conv_wrams.add(buf.data)
                    eb = 2 if str(buf.dtype) in ("bfloat16", "float16") else 4
                    wram_off += int(ext.value) * eb

    tirx.stmt_functor.post_order_visit(body, _scan_wram_offsets)

    def _is_aligned_offset(off: Any, align: int) -> bool:
        if isinstance(off, tirx.IntImm):
            return (int(off.value) % align) == 0
        if isinstance(off, tirx.Mul):
            return _is_aligned_offset(off.a, align) or _is_aligned_offset(off.b, align)
        if isinstance(off, (tirx.Add, tirx.Sub)):
            return _is_aligned_offset(off.a, align) and _is_aligned_offset(off.b, align)
        return False

    def _ptr_offset_expr(expr: Any) -> Any:
        if isinstance(expr, tirx.Call):
            op_name = getattr(expr.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(expr.args) >= 3:
                return expr.args[2]
            if op_name == "tirx.address_of" and expr.args and isinstance(expr.args[0], tirx.BufferLoad):
                bl = expr.args[0]
                if len(bl.indices) == 1:
                    return bl.indices[0]
        return tirx.IntImm("int32", 0)

    def _ptr_var_dtype_off(expr: Any) -> tuple[Any, str | None, int | None] | None:
        if isinstance(expr, tirx.Call):
            op_name = getattr(expr.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(expr.args) >= 3:
                off = expr.args[2]
                off_v = int(off.value) if isinstance(off, tirx.IntImm) else None
                return expr.args[1], str(expr.args[0].dtype), off_v
            if op_name == "tirx.address_of" and expr.args and isinstance(expr.args[0], tirx.BufferLoad):
                bl = expr.args[0]
                if len(bl.indices) == 1 and isinstance(bl.indices[0], tirx.IntImm):
                    off_v = int(bl.indices[0].value)
                elif bl.indices and all(
                    isinstance(idx, tirx.IntImm) and int(idx.value) == 0 for idx in bl.indices
                ):
                    off_v = 0
                else:
                    off_v = None
                return bl.buffer.data, str(bl.buffer.dtype), off_v
        elif isinstance(expr, tirx.Var):
            return expr, None, 0
        return None

    def _ptr_var_and_dtype(expr: Any) -> tuple[Any, str | None] | None:
        info = _ptr_var_dtype_off(expr)
        return (info[0], info[1]) if info is not None else None

    def _expr_reads(expr: Any) -> set[Any]:
        reads: set[Any] = set()

        def _v(n: Any) -> None:
            if isinstance(n, tirx.BufferLoad):
                reads.add(n.buffer.data)

        tirx.stmt_functor.post_order_visit(tirx.Evaluate(expr), _v)
        return reads

    def _unwrap_gemm_stmt(stmt: tirx.Stmt) -> tirx.Stmt:
        cur = stmt
        if isinstance(cur, tirx.AttrStmt) and cur.attr_key == "lexical_alloc_scope":
            inner = cur.body
            if isinstance(inner, tirx.SeqStmt):
                non_noop = [
                    s for s in inner.seq
                    if not (
                        isinstance(s, tirx.Evaluate)
                        and isinstance(s.value, tirx.IntImm)
                        and int(s.value.value) == 0
                    )
                ]
                if len(non_noop) == 1:
                    cur = non_noop[0]
            else:
                cur = inner
        return cur

    def _match_split_gemm(stmt: tirx.Stmt) -> dict[str, Any] | None:
        inner = _unwrap_gemm_stmt(stmt)
        if not (isinstance(inner, tirx.Evaluate) and isinstance(inner.value, tirx.Call)):
            return None
        call = inner.value
        op_name = getattr(call.op, "name", "")
        if op_name == "tl.mlu_nram_gemm" and len(call.args) == 10:
            c_ptr, a_ptr, b_ptr, w_ptr = call.args[0:4]
            m_e, n_e, k_e, clr_e, tb_e, rb_e = call.args[4:10]
            c_info = _ptr_var_dtype_off(c_ptr)
            a_info = _ptr_var_dtype_off(a_ptr)
            b_info = _ptr_var_dtype_off(b_ptr)
            w_info = _ptr_var_dtype_off(w_ptr)
            if (
                c_info is None or a_info is None or b_info is None or w_info is None
                or w_info[0] not in safe_conv_wrams or w_info[2] != 0
                or not _is_aligned_offset(_ptr_offset_expr(a_ptr), 32)
                or not _is_aligned_offset(_ptr_offset_expr(c_ptr), 16)
                or not isinstance(n_e, tirx.IntImm) or not isinstance(k_e, tirx.IntImm)
                or not isinstance(clr_e, tirx.IntImm) or not isinstance(tb_e, tirx.IntImm)
                or not isinstance(rb_e, tirx.IntImm)
                or int(tb_e.value) == 0 or int(rb_e.value) != 0
                or int(k_e.value) % 64 != 0 or int(n_e.value) % 64 != 0
            ):
                return None
            if a_info[1] == "bfloat16" and b_info[1] == "bfloat16":
                cvt = 0
            elif a_info[1] == "float32" and b_info[1] == "bfloat16":
                cvt = 1
            else:
                return None
            acc = 0 if int(clr_e.value) != 0 else 1
            reshape_stmt = tirx.Evaluate(
                tirx.call_extern(
                    "void", "__bang_reshape_filter",
                    w_ptr, b_ptr, n_e,
                    tirx.IntImm("int32", 1), tirx.IntImm("int32", 1), k_e,
                    tirx.call_extern("int32", "NRAM2WRAM"),
                )
            )
            sync_move_stmt = tirx.Evaluate(tirx.call_extern("void", "__sync_move"))
            conv_stmt = tirx.Evaluate(
                tirx.call_extern(
                    "void", "__tl_mlu_conv_gen",
                    c_ptr, a_ptr, w_ptr, tirx.FloatImm("float32", 1.0),
                    k_e, m_e, n_e, tirx.IntImm("int32", acc), tirx.IntImm("int32", cvt),
                )
            )
            return {
                "reshape_stmt": reshape_stmt,
                "sync_move_stmt": sync_move_stmt,
                "conv_stmt": conv_stmt,
                "c_var": c_info[0],
                "a_var": a_info[0],
                "b_var": b_info[0],
                "w_var": w_info[0],
                "clear_accum": acc == 0,
                "extra_reads": set(),
            }
        if op_name == "tirx.call_extern" and len(call.args) == 13:
            cname = getattr(call.args[0], "value", "")
            if cname == "__tl_mlu_nram_gemm_bf16_task_lean_sb":
                c_ptr, a_ptr, b_ptr, w_ptr = call.args[1:5]
                m_e, n_e, k_e, clr_e, tb_e, rb_e = call.args[5:11]
                scale_e, bias_e = call.args[11], call.args[12]
                c_info = _ptr_var_dtype_off(c_ptr)
                a_info = _ptr_var_dtype_off(a_ptr)
                b_info = _ptr_var_dtype_off(b_ptr)
                w_info = _ptr_var_dtype_off(w_ptr)
                if (
                    c_info is None or a_info is None or b_info is None or w_info is None
                    or w_info[0] not in safe_conv_wrams or w_info[2] != 0
                    or a_info[2] is None or (a_info[2] % 32) != 0
                    or c_info[2] is None or (c_info[2] % 16) != 0
                    or not isinstance(n_e, tirx.IntImm) or not isinstance(k_e, tirx.IntImm)
                    or not isinstance(clr_e, tirx.IntImm) or not isinstance(tb_e, tirx.IntImm)
                    or not isinstance(rb_e, tirx.IntImm)
                    or int(clr_e.value) == 0 or int(tb_e.value) == 0 or int(rb_e.value) != 0
                    or int(k_e.value) % 64 != 0 or int(n_e.value) % 64 != 0
                ):
                    return None
                extra_reads = _expr_reads(scale_e) | _expr_reads(bias_e)
                reshape_stmt = tirx.Evaluate(
                    tirx.call_extern(
                        "void", "__bang_reshape_filter",
                        w_ptr, b_ptr, n_e,
                        tirx.IntImm("int32", 1), tirx.IntImm("int32", 1), k_e,
                        tirx.call_extern("int32", "NRAM2WRAM"),
                    )
                )
                sync_move_stmt = tirx.Evaluate(tirx.call_extern("void", "__sync_move"))
                zero_bias = isinstance(bias_e, tirx.FloatImm) and float(bias_e.value) == 0.0
                if zero_bias:
                    conv_stmt = tirx.Evaluate(
                        tirx.call_extern(
                            "void", "__tl_mlu_conv_gen",
                            c_ptr, a_ptr, w_ptr, scale_e,
                            k_e, m_e, n_e, tirx.IntImm("int32", 0), tirx.IntImm("int32", 0),
                        )
                    )
                else:
                    conv_stmt = tirx.Evaluate(
                        tirx.call_extern(
                            "void", "__tl_mlu_conv_gen_b",
                            c_ptr, a_ptr, w_ptr, scale_e, bias_e,
                            k_e, m_e, n_e, tirx.IntImm("int32", 0),
                        )
                    )
                return {
                    "reshape_stmt": reshape_stmt,
                    "sync_move_stmt": sync_move_stmt,
                    "conv_stmt": conv_stmt,
                    "c_var": c_info[0],
                    "a_var": a_info[0],
                    "b_var": b_info[0],
                    "w_var": w_info[0],
                    "clear_accum": True,
                    "extra_reads": extra_reads,
                }
        return None

    def _match_sram2nram_memcpy(stmt: tirx.Stmt) -> tuple[Any, Any, tirx.Call] | None:
        if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
            return None
        call = stmt.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or len(call.args) < 5:
            return None
        cname = getattr(call.args[0], "value", "")
        if cname not in ("__memcpy", "__memcpy_async"):
            return None
        d = call.args[4]
        dname = getattr(d.args[0], "value", None) if (isinstance(d, tirx.Call) and d.args) else getattr(d, "value", None)
        if dname != "SRAM2NRAM":
            return None
        dst_i = _ptr_var_and_dtype(call.args[1])
        src_i = _ptr_var_and_dtype(call.args[2])
        if dst_i is None or src_i is None:
            return None
        return dst_i[0], src_i[0], call

    def _is_hoistable_prep(stmt: tirx.Stmt) -> tuple[set[Any], set[Any]] | None:
        s2n = _match_sram2nram_memcpy(stmt)
        if s2n is not None:
            return {s2n[1]}, {s2n[0]}
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            call = stmt.value
            if getattr(call.op, "name", "") == "tirx.call_extern" and len(call.args) >= 3:
                if getattr(call.args[0], "value", "") == "__bang_transpose":
                    dst_i = _ptr_var_and_dtype(call.args[1])
                    src_i = _ptr_var_and_dtype(call.args[2])
                    if dst_i is not None and src_i is not None:
                        return {src_i[0]}, {dst_i[0]}
        return None

    def _stmt_rw(stmt: tirx.Stmt) -> tuple[set[Any], set[Any], bool, bool, bool]:
        """Return (reads, writes, unknown, is_sync_compute, is_sync_io)."""
        if isinstance(stmt, tirx.Evaluate):
            if isinstance(stmt.value, tirx.IntImm):
                return set(), set(), False, False, False
            if isinstance(stmt.value, tirx.Call):
                call = stmt.value
                op_name = getattr(call.op, "name", "")
                if op_name == "tirx.call_extern" and call.args:
                    cname = getattr(call.args[0], "value", "")
                    if not isinstance(cname, str):
                        return set(), set(), True, False, False
                    if cname == "__sync_compute":
                        return set(), set(), False, True, False
                    if cname == "__sync_io":
                        return set(), set(), False, False, True
                    if cname == "__sync_move" or cname.startswith("__sync_cluster"):
                        return set(), set(), False, False, False
                    if cname == "__bang_write_value" and len(call.args) >= 2:
                        dst_i = _ptr_var_and_dtype(call.args[1])
                        if dst_i is not None:
                            rds: set[Any] = set()
                            for a in call.args[2:]:
                                rds |= _expr_reads(a)
                            return rds, {dst_i[0]}, False, False, False
                    if (
                        cname in _KNOWN_DST_SRC_EXACT
                        or any(cname.startswith(p) for p in _KNOWN_DST_SRC_PREFIXES)
                    ) and len(call.args) >= 3:
                        dst_i = _ptr_var_and_dtype(call.args[1])
                        src_i = _ptr_var_and_dtype(call.args[2])
                        if dst_i is not None and src_i is not None:
                            rds = {src_i[0]}
                            for a in call.args[3:]:
                                rds |= _expr_reads(a)
                            return rds, {dst_i[0]}, False, False, False
                return set(), set(), True, False, False
            return _expr_reads(stmt.value), set(), False, False, False
        if isinstance(stmt, tirx.BufferStore):
            rds = _expr_reads(stmt.value)
            for idx in stmt.indices:
                rds |= _expr_reads(idx)
            return rds, {stmt.buffer.data}, False, False, False
        if isinstance(stmt, tirx.SeqStmt):
            rr: set[Any] = set()
            ww: set[Any] = set()
            unk = False
            sc = False
            si = False
            for s in stmt.seq:
                sr, sw, su, ssc, ssi = _stmt_rw(s)
                rr |= sr
                ww |= sw
                unk = unk or su
                sc = sc or ssc
                si = si or ssi
            return rr, ww, unk, sc, si
        if isinstance(stmt, tirx.IfThenElse):
            rr = _expr_reads(stmt.condition)
            tr, tw, tu, _, _ = _stmt_rw(stmt.then_case)
            rr |= tr
            ww = set(tw)
            unk = tu
            if stmt.else_case is not None:
                er, ew, eu, _, _ = _stmt_rw(stmt.else_case)
                rr |= er
                ww |= ew
                unk = unk or eu
            return rr, ww, unk, False, False
        if isinstance(stmt, tirx.For):
            br, bw, bu, _, _ = _stmt_rw(stmt.body)
            return br | _expr_reads(stmt.min) | _expr_reads(stmt.extent), bw, bu, False, False
        if isinstance(stmt, tirx.AttrStmt):
            return _stmt_rw(stmt.body)
        if isinstance(stmt, tirx.LetStmt):
            br, bw, bu, bsc, bsi = _stmt_rw(stmt.body)
            return br | _expr_reads(stmt.value), bw, bu, bsc, bsi
        return set(), set(), True, False, False

    def _sync_compute() -> tirx.Stmt:
        return tirx.Evaluate(tirx.call_extern("void", "__sync_compute"))

    def _sync_io() -> tirx.Stmt:
        return tirx.Evaluate(tirx.call_extern("void", "__sync_io"))

    def _flatten_seq(stmt: tirx.Stmt) -> list[tirx.Stmt]:
        if isinstance(stmt, tirx.SeqStmt):
            out: list[tirx.Stmt] = []
            for s in stmt.seq:
                out.extend(_flatten_seq(s))
            return out
        return [stmt]

    def _hoist_prep_after_gemms(stmts: list[tirx.Stmt]) -> list[tirx.Stmt]:
        cur = list(stmts)
        i = 0
        while i < len(cur):
            g = _match_split_gemm(cur[i])
            if g is None:
                i += 1
                continue
            g_reads = {g["a_var"], g["w_var"]}
            g_writes = {g["c_var"]}
            skipped_r: set[Any] = set()
            skipped_w: set[Any] = set()
            hoisted: list[tirx.Stmt] = []
            hoisted_idx: set[int] = set()
            j = i + 1
            while j < len(cur):
                if _match_split_gemm(cur[j]) is not None:
                    break
                prep = _is_hoistable_prep(cur[j])
                if prep is not None:
                    pr, pw = prep
                    no_skip_dep = (
                        not (pr & skipped_w)
                        and not (pw & skipped_r)
                        and not (pw & skipped_w)
                    )
                    no_gemm_dep = (
                        not (pr & g_writes)
                        and not (pw & (g_reads | g_writes))
                    )
                    if no_skip_dep and no_gemm_dep:
                        hoisted.append(cur[j])
                        hoisted_idx.add(j)
                        j += 1
                        continue
                sr, sw, sunk, ssc, ssi = _stmt_rw(cur[j])
                if sunk or ssc or ssi:
                    break
                skipped_r |= sr
                skipped_w |= sw
                j += 1
            if hoisted:
                new_cur = (
                    cur[: i + 1]
                    + hoisted
                    + [cur[k] for k in range(i + 1, len(cur)) if k not in hoisted_idx]
                )
                cur = new_cur
                i = i + 1 + len(hoisted)
            else:
                i += 1
        return cur

    def _schedule_loop_stmts(stmts: list[tirx.Stmt]) -> tuple[list[tirx.Stmt], bool] | None:
        gemm_count = sum(1 for s in stmts if _match_split_gemm(s) is not None)
        if gemm_count == 0:
            return None

        reordered = _hoist_prep_after_gemms(stmts)

        def _run_pass(init_tfu_r: set[Any], init_tfu_w: set[Any]):
            tfu_r = set(init_tfu_r)
            tfu_w = set(init_tfu_w)
            io_dsts: set[Any] = set()
            out: list[tirx.Stmt] = []

            def _drain_tfu() -> None:
                if not (tfu_r or tfu_w):
                    return
                out.append(_sync_compute())
                tfu_r.clear()
                tfu_w.clear()

            def _drain_io() -> None:
                if not io_dsts:
                    return
                out.append(_sync_io())
                io_dsts.clear()

            stmts_pass = list(reordered)
            idx_s = 0
            while idx_s < len(stmts_pass):
                s = stmts_pass[idx_s]
                g = _match_split_gemm(s)
                if g is not None:
                    g_sync_r = {g["a_var"], g["b_var"]} | g["extra_reads"]
                    if not g["clear_accum"]:
                        g_sync_r.add(g["c_var"])
                    g_sync_w = {g["c_var"], g["w_var"]}
                    if (g_sync_r & tfu_w) or (g_sync_w & (tfu_r | tfu_w)):
                        _drain_tfu()
                    # Overlap MOVE (reshape_filter reading b -> wram) with an in-flight
                    # IO copy of A (or other conv-only operands) whenever b & wram are
                    # already ready on IO.
                    reshape_io_deps = {g["b_var"], g["w_var"]}
                    conv_io_deps = (g_sync_r | g_sync_w) - reshape_io_deps
                    if reshape_io_deps & io_dsts:
                        _drain_io()
                    out.append(g["reshape_stmt"])
                    if conv_io_deps & io_dsts:
                        _drain_io()
                    out.append(g["sync_move_stmt"])
                    out.append(g["conv_stmt"])
                    tfu_r.add(g["a_var"])
                    tfu_r.add(g["w_var"])
                    tfu_w.add(g["c_var"])
                    idx_s += 1
                    continue

                s2n = _match_sram2nram_memcpy(s)
                if s2n is not None:
                    # If this SRAM2NRAM copy stalls on in-flight TFU (e.g. A), check if
                    # the immediately following independent SRAM2NRAM copy (e.g. B) is
                    # TFU-free and issue it first so IO overlaps TFU.
                    dst_v, src_v, call = s2n
                    stalls_tfu = (src_v in tfu_w) or (dst_v in tfu_r) or (dst_v in tfu_w)
                    if stalls_tfu and idx_s + 1 < len(stmts_pass):
                        nxt_s2n = _match_sram2nram_memcpy(stmts_pass[idx_s + 1])
                        if nxt_s2n is not None:
                            ndst, nsrc, _ = nxt_s2n
                            nxt_free = (
                                nsrc not in tfu_w
                                and ndst not in tfu_r
                                and ndst not in tfu_w
                                and ndst != dst_v
                                and ndst != src_v
                                and nsrc != dst_v
                            )
                            if nxt_free:
                                stmts_pass[idx_s], stmts_pass[idx_s + 1] = (
                                    stmts_pass[idx_s + 1],
                                    stmts_pass[idx_s],
                                )
                                continue
                    if stalls_tfu:
                        _drain_tfu()
                        # Any earlier TFU-overlapped IO load (e.g. B) has now overlapped
                        # TFU; finish it before issuing A so reshape_filter(B) can run
                        # concurrently with A's SRAM2NRAM copy.
                        if io_dsts:
                            _drain_io()
                    if (src_v in io_dsts) or (dst_v in io_dsts):
                        _drain_io()
                    if getattr(call.args[0], "value", "") == "__memcpy":
                        async_cp = tirx.Evaluate(
                            tirx.call_extern("void", "__memcpy_async", *list(call.args[1:]))
                        )
                    else:
                        async_cp = s
                    out.append(async_cp)
                    io_dsts.add(dst_v)
                    idx_s += 1
                    continue

                sr, sw, sunk, ssc, ssi = _stmt_rw(s)
                if sunk or (sr & tfu_w) or (sw & (tfu_r | tfu_w)):
                    _drain_tfu()
                if sunk or ((sr | sw) & io_dsts):
                    _drain_io()
                out.append(s)
                if ssc:
                    tfu_r.clear()
                    tfu_w.clear()
                if ssi:
                    io_dsts.clear()
                idx_s += 1

            if io_dsts:
                _drain_io()
            return out, tfu_r, tfu_w

        # Pass 1: find TFU footprint still in flight across loop back-edge.
        _, tail_r, tail_w = _run_pass(set(), set())
        # Pass 2: schedule steady-state body carrying tail TFU across iterations.
        out, end_r, end_w = _run_pass(tail_r, tail_w)
        # Verify fixed point: if pass 2 left new pending buffers not covered by
        # pass 1, bail out safely.
        if not (end_r <= tail_r and end_w <= tail_w):
            return None

        # Hoist __bang_reshape_filter ahead of intervening vector ops (e.g.
        # argmax/exp2) right after the preceding __sync_compute() so NRAM->WRAM
        # filter prep overlaps NFU vector math before PV launches.
        idx = 0
        while idx < len(out):
            st = out[idx]
            if isinstance(st, tirx.Evaluate) and isinstance(st.value, tirx.Call):
                call = st.value
                if (
                    getattr(call.op, "name", "") == "tirx.call_extern"
                    and len(call.args) >= 3
                    and getattr(call.args[0], "value", "") == "__bang_reshape_filter"
                ):
                    w_info = _ptr_var_and_dtype(call.args[1])
                    b_info = _ptr_var_and_dtype(call.args[2])
                    if w_info is not None and b_info is not None:
                        w_v, b_v = w_info[0], b_info[0]
                        pos = idx - 1
                        while pos >= 0:
                            sr, sw, sunk, ssc, ssi = _stmt_rw(out[pos])
                            if sunk or ssc or ssi or (b_v in sw) or (w_v in sr) or (w_v in sw):
                                break
                            pos -= 1
                        if pos >= 0 and pos + 1 < idx:
                            _, _, _, hit_sc, _ = _stmt_rw(out[pos])
                            if hit_sc:
                                reshape_st = out.pop(idx)
                                out.insert(pos + 1, reshape_st)
                                idx += 1
                                continue
            idx += 1

        need_post_sync = bool(end_r or end_w)
        return out, need_post_sync

    def _rewrite(node: tirx.Stmt) -> tirx.Stmt:
        if isinstance(node, tirx.For):
            nb = _rewrite(node.body)
            stmts = _flatten_seq(nb)
            sched = _schedule_loop_stmts(stmts)
            if sched is not None:
                new_stmts, need_post_sync = sched
                new_body = tirx.SeqStmt(new_stmts) if len(new_stmts) != 1 else new_stmts[0]
                new_for = tirx.For(
                    node.loop_var, node.min, node.extent, node.kind, new_body,
                    node.thread_binding, node.annotations, node.step,
                )
                return tirx.SeqStmt([new_for, _sync_compute()]) if need_post_sync else new_for
            return (
                tirx.For(
                    node.loop_var, node.min, node.extent, node.kind, nb,
                    node.thread_binding, node.annotations, node.step,
                )
                if nb != node.body
                else node
            )
        if isinstance(node, tirx.SeqStmt):
            out: list[tirx.Stmt] = []
            changed = False
            for s in node.seq:
                ns = _rewrite(s)
                if ns != s:
                    changed = True
                if isinstance(ns, tirx.SeqStmt):
                    out.extend(ns.seq)
                else:
                    out.append(ns)
            return tirx.SeqStmt(out) if changed else node
        if isinstance(node, tirx.IfThenElse):
            tb = _rewrite(node.then_case)
            eb = _rewrite(node.else_case) if node.else_case is not None else None
            if tb != node.then_case or eb != node.else_case:
                return tirx.IfThenElse(node.condition, tb, eb)
            return node
        if isinstance(node, tirx.AttrStmt):
            nb = _rewrite(node.body)
            return (
                tirx.AttrStmt(node.node, node.attr_key, node.value, nb)
                if nb != node.body
                else node
            )
        if isinstance(node, tirx.While):
            nb = _rewrite(node.body)
            return tirx.While(node.condition, nb) if nb != node.body else node
        return node

    return _rewrite(body)


def _promote_sram_gemm_3queue_pipeline(body: tirx.Stmt) -> tirx.Stmt:
    """Promote 2-hop Cluster-SRAM BF16 GEMM loops to full 3-queue ping-pong overlap.

    Matches the ``[prologue(cmv0), For(ko), epilogue(cmv2)]`` pattern produced by
    ``LowerMLUPipelined`` when a single BF16 ``T.gemm(a, b, c, transpose_B=True)``
    consumes ``b`` from Cluster SRAM (``SRAM2NRAM``) and ``a`` from SRAM/GDRAM:

    1. Fuses ``SRAM2NRAM(b, s_b) + reshape_filter(wram, b)`` into direct async
       MOVE-queue ``__tl_mlu_reshape_filter_sram_to_wram_b16(wram, s_b, N, K)``
       and removes the dead NRAM ``b`` buffer.
    2. Double-buffers ``a`` in NRAM (2 slots) and ``wram`` across 16 LT banks
       (slot 0 @ 0, slot 1 @ ``(N * K) // 16``, both < 32 KiB base offset).
    3. Places ``__sync_io_move_compute(compute -> io, move)`` *before* launching
       ``conv_gen(ko)`` so ``a[nxt]`` (IO), ``wram[nxt]`` (MOVE), cluster barriers,
       and MPU ``GDRAM->SRAM`` all overlap concurrently with TFU ``conv_gen(ko)``.
    """
    local_allocs: dict[Any, tuple[tirx.Buffer, int]] = {}
    wram_allocs: dict[Any, tuple[tirx.Buffer, int]] = {}
    total_nram_bytes = 0

    def _scan_allocs(node: Any) -> None:
        nonlocal total_nram_bytes
        if isinstance(node, tirx.AllocBuffer):
            buf = node.buffer
            if len(buf.shape) == 1 and isinstance(buf.shape[0], tirx.IntImm):
                ext = int(buf.shape[0].value)
                eb = 2 if str(buf.dtype) in ("bfloat16", "float16") else 4
                sc = buf.scope()
                if sc == "local":
                    local_allocs[buf.data] = (buf, ext)
                    total_nram_bytes += ext * eb
                elif sc == "local.wram":
                    wram_allocs[buf.data] = (buf, ext)

    tirx.stmt_functor.post_order_visit(body, _scan_allocs)
    if len(wram_allocs) != 1:
        return body

    # Count total Var/Buffer references across the whole function to prove b/a/wram
    # do not escape the promoted loop.
    total_refs: dict[Any, int] = {}

    def _count_refs(table: dict[Any, int]):
        def _v(n: Any) -> None:
            if isinstance(n, tirx.Call):
                if getattr(n.op, "name", "") == "tirx.tvm_access_ptr" and len(n.args) >= 2:
                    table[n.args[1]] = table.get(n.args[1], 0) + 1
            elif isinstance(n, tirx.BufferLoad):
                table[n.buffer.data] = table.get(n.buffer.data, 0) + 1
            elif isinstance(n, tirx.BufferStore):
                table[n.buffer.data] = table.get(n.buffer.data, 0) + 1
        return _v

    tirx.stmt_functor.post_order_visit(body, _count_refs(total_refs))

    def _ptr_info(expr: Any) -> tuple[Any, str | None, Any] | None:
        if isinstance(expr, tirx.Call):
            op_name = getattr(expr.op, "name", "")
            if op_name == "tirx.tvm_access_ptr" and len(expr.args) >= 3:
                return expr.args[1], str(expr.args[0].dtype), expr.args[2]
            if op_name == "tirx.address_of" and expr.args and isinstance(expr.args[0], tirx.BufferLoad):
                bl = expr.args[0]
                off = bl.indices[0] if len(bl.indices) == 1 else tirx.IntImm("int32", 0)
                return bl.buffer.data, str(bl.buffer.dtype), off
        return None

    def _is_zero_imm(expr: Any) -> bool:
        return isinstance(expr, tirx.IntImm) and int(expr.value) == 0

    def _match_memcpy(stmt: tirx.Stmt):
        if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
            return None
        call = stmt.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or len(call.args) < 5:
            return None
        cname = getattr(call.args[0], "value", "")
        if cname not in ("__memcpy", "__memcpy_async"):
            return None
        d = call.args[4]
        dname = getattr(d.args[0], "value", None) if (isinstance(d, tirx.Call) and d.args) else getattr(d, "value", None)
        dst = _ptr_info(call.args[1])
        src = _ptr_info(call.args[2])
        if dst is None or src is None:
            return None
        return dname, dst, src, call

    def _unwrap_single_gemm(stmt: tirx.Stmt):
        cur = stmt
        if isinstance(cur, tirx.AttrStmt) and cur.attr_key == "lexical_alloc_scope":
            inner = cur.body
            if isinstance(inner, tirx.SeqStmt):
                non_noop = [
                    s for s in inner.seq
                    if not (isinstance(s, tirx.Evaluate) and isinstance(s.value, tirx.IntImm) and int(s.value.value) == 0)
                ]
                if len(non_noop) == 1:
                    cur = non_noop[0]
            else:
                cur = inner
        if not (isinstance(cur, tirx.Evaluate) and isinstance(cur.value, tirx.Call)):
            return None
        call = cur.value
        if getattr(call.op, "name", "") != "tl.mlu_nram_gemm" or len(call.args) != 10:
            return None
        return call

    def _ends_with_call(stmt: tirx.Stmt, callee: str) -> bool:
        if isinstance(stmt, tirx.IfThenElse) and stmt.else_case is None:
            stmt = stmt.then_case
        if isinstance(stmt, tirx.SeqStmt) and stmt.seq:
            stmt = stmt.seq[-1]
        if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
            c = stmt.value
            return (
                getattr(c.op, "name", "") == "tirx.call_extern"
                and len(c.args) >= 1
                and getattr(c.args[0], "value", None) == callee
            )
        return False

    def _make_async_copy(call: tirx.Call, dst_var: Any, dst_slot_shift: tirx.PrimExpr, ko: tirx.Var, ko_expr: tirx.PrimExpr) -> tirx.Stmt:
        args = [tirx.stmt_functor.substitute(a, {ko: ko_expr}) for a in list(call.args[1:])]
        dst_ptr = args[0]
        if isinstance(dst_ptr, tirx.Call) and getattr(dst_ptr.op, "name", "") == "tirx.tvm_access_ptr":
            args[0] = tirx.Call(
                dst_ptr.dtype, dst_ptr.op,
                [dst_ptr.args[0], dst_var, dst_ptr.args[2] + dst_slot_shift, dst_ptr.args[3], dst_ptr.args[4]],
            )
        return tirx.Evaluate(tirx.call_extern("void", "__memcpy_async", *args))

    def _make_sram2wram(
        w_ptr_base: tirx.Call,
        w_slot_shift: tirx.PrimExpr,
        src_sram_ptr: tirx.Call,
        n_e: tirx.IntImm,
        k_e: tirx.IntImm,
        ko: tirx.Var,
        ko_expr: tirx.PrimExpr,
    ) -> tirx.Stmt:
        w_ptr = tirx.Call(
            w_ptr_base.dtype, w_ptr_base.op,
            [w_ptr_base.args[0], w_ptr_base.args[1], w_ptr_base.args[2] + w_slot_shift, w_ptr_base.args[3], w_ptr_base.args[4]],
        )
        s_ptr = tirx.stmt_functor.substitute(src_sram_ptr, {ko: ko_expr})
        return tirx.Evaluate(
            tirx.call_extern("void", "__tl_mlu_reshape_filter_sram_to_wram_b16", w_ptr, s_ptr, n_e, k_e)
        )

    deleted_b_vars: set[Any] = set()
    doubled_a_bufs: dict[Any, tirx.Buffer] = {}
    expanded_w_bufs: dict[Any, tirx.Buffer] = {}
    no_conflict_vars: list[Any] = []
    nram_budget_used = total_nram_bytes
    _NRAM_LIMIT = 384 * 1024

    from tvm import ir as tvm_ir
    _addr_of_op = tvm_ir.Op.get("tirx.address_of")

    def _match_write_zero(stmt: tirx.Stmt, c_var: Any, expected_count: int) -> bool:
        if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
            return False
        call = stmt.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or len(call.args) != 4:
            return False
        if getattr(call.args[0], "value", None) != "__bang_write_value":
            return False
        dst = _ptr_info(call.args[1])
        cnt, val = call.args[2], call.args[3]
        return (
            dst is not None
            and dst[0] == c_var
            and _is_zero_imm(dst[2])
            and isinstance(cnt, tirx.IntImm)
            and int(cnt.value) == expected_count
            and isinstance(val, tirx.FloatImm)
            and float(val.value) == 0.0
        )

    def _match_f32_cast(stmt: tirx.Stmt, c_var: Any, expected_count: int):
        if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
            return None
        call = stmt.value
        if getattr(call.op, "name", "") != "tirx.call_extern" or len(call.args) != 4:
            return None
        cname = getattr(call.args[0], "value", None)
        if cname not in ("__bang_float2bfloat16", "__bang_float2half"):
            return None
        dst = _ptr_info(call.args[1])
        src = _ptr_info(call.args[2])
        cnt = call.args[3]
        if (
            dst is None
            or src is None
            or src[0] != c_var
            or not _is_zero_imm(dst[2])
            or not _is_zero_imm(src[2])
            or not (isinstance(cnt, tirx.IntImm) and int(cnt.value) == expected_count)
        ):
            return None
        cast_dtype = "bfloat16" if cname == "__bang_float2bfloat16" else "float16"
        return cname, cast_dtype, dst[0], call

    def _try_promote_triplet(seq: list[tirx.Stmt], idx: int, out_prefix: list[tirx.Stmt], in_outer_loop: bool):
        nonlocal nram_budget_used
        pro_s, lp, epi_s = seq[idx], seq[idx + 1], seq[idx + 2]
        if not (isinstance(lp, tirx.For) and isinstance(lp.body, tirx.SeqStmt)):
            return None
        if not (_ends_with_call(pro_s, "__sync_cluster_cmv0") and _ends_with_call(epi_s, "__sync_cluster_cmv2")):
            return None
        lseq = list(lp.body.seq)
        if len(lseq) != 5:
            return None
        pref_sram_if, ld1, ld2, gemm_s, step_sync_if = lseq
        if not (isinstance(pref_sram_if, tirx.IfThenElse) and isinstance(step_sync_if, tirx.IfThenElse)):
            return None
        m1 = _match_memcpy(ld1)
        m2 = _match_memcpy(ld2)
        gcall = _unwrap_single_gemm(gemm_s)
        if m1 is None or m2 is None or gcall is None:
            return None
        c_info = _ptr_info(gcall.args[0])
        a_info = _ptr_info(gcall.args[1])
        b_info = _ptr_info(gcall.args[2])
        w_info = _ptr_info(gcall.args[3])
        m_e, n_e, k_e, clr_e, tb_e, rb_e = gcall.args[4:10]
        if (
            c_info is None or a_info is None or b_info is None or w_info is None
            or not _is_zero_imm(a_info[2]) or not _is_zero_imm(b_info[2]) or not _is_zero_imm(w_info[2])
            or not _is_zero_imm(c_info[2])
            or a_info[1] != "bfloat16" or b_info[1] != "bfloat16"
            or not all(isinstance(x, tirx.IntImm) for x in (m_e, n_e, k_e, clr_e, tb_e, rb_e))
            or int(clr_e.value) != 0 or int(tb_e.value) == 0 or int(rb_e.value) != 0
            or int(n_e.value) % 64 != 0 or int(k_e.value) % 64 != 0
        ):
            return None
        c_var, a_var, b_var, w_var = c_info[0], a_info[0], b_info[0], w_info[0]
        if a_var not in local_allocs or b_var not in local_allocs or w_var not in wram_allocs:
            return None
        if a_var in doubled_a_bufs or b_var in deleted_b_vars or w_var in expanded_w_bufs:
            return None
        # Match which memcpy populates a_var and which populates b_var.
        ld_map = {m1[1][0]: m1, m2[1][0]: m2}
        if a_var not in ld_map or b_var not in ld_map:
            return None
        ma, mb = ld_map[a_var], ld_map[b_var]
        if mb[0] != "SRAM2NRAM" or ma[0] not in ("SRAM2NRAM", "GDRAM2NRAM"):
            return None
        if not (_is_zero_imm(ma[1][2]) and _is_zero_imm(mb[1][2])):
            return None
        # Verify a, b, wram are completely local to this loop.
        loop_refs: dict[Any, int] = {}
        tirx.stmt_functor.post_order_visit(lp, _count_refs(loop_refs))
        for v in (a_var, b_var, w_var):
            if total_refs.get(v, 0) != loop_refs.get(v, 0):
                return None

        m_v, n_v, k_v = int(m_e.value), int(n_e.value), int(k_e.value)
        c_count = m_v * n_v

        # Optional optimization 1: eliminate preceding T.clear(c) via conv_gen(..., acc=(ko > k_min)).
        clear_out_idx: int | None = None
        if isinstance(lp.extent, tirx.IntImm) and int(lp.extent.value) > 0:
            j = len(out_prefix) - 1
            while j >= 0 and isinstance(out_prefix[j], tirx.DeclBuffer):
                j -= 1
            if j >= 0 and _match_write_zero(out_prefix[j], c_var, c_count):
                clear_out_idx = j

        # Optional optimization 2 & 3: inspect trailing epilogue cast + NRAM2GDRAM store.
        epi_consume = 0
        freed_cast_var = None
        freed_cast_bytes = 0
        cast_match = None
        store_match = None
        decls_before_cast: list[tirx.Stmt] = []
        decls_between: list[tirx.Stmt] = []

        p = idx + 3
        while p < len(seq) and isinstance(seq[p], tirx.DeclBuffer):
            decls_before_cast.append(seq[p])
            p += 1
        if p < len(seq):
            cm = _match_f32_cast(seq[p], c_var, c_count)
            if cm is not None and cm[2] in local_allocs and cm[2] != c_var and cm[2] not in deleted_b_vars:
                tmp_var = cm[2]
                q = p + 1
                while q < len(seq) and isinstance(seq[q], tirx.DeclBuffer):
                    decls_between.append(seq[q])
                    q += 1
                if q < len(seq):
                    sm = _match_memcpy(seq[q])
                    if (
                        sm is not None
                        and sm[0] == "NRAM2GDRAM"
                        and sm[2][0] == tmp_var
                        and _is_zero_imm(sm[2][2])
                        and total_refs.get(tmp_var, 0) == 2
                        and c_var in local_allocs
                        and total_refs.get(c_var, 0) == (1 if clear_out_idx is not None else 0) + loop_refs.get(c_var, 0) + 1
                    ):
                        _, tmp_stride = local_allocs[tmp_var]
                        freed_cast_var = tmp_var
                        freed_cast_bytes = tmp_stride * 2
                        cast_match = cm
                        store_match = sm
                        epi_consume = (q + 1) - (idx + 3)
            else:
                sm = _match_memcpy(seq[p])
                if sm is not None and sm[0] == "NRAM2GDRAM" and sm[2][0] == c_var and _is_zero_imm(sm[2][2]):
                    store_match = sm
                    epi_consume = (p + 1) - (idx + 3)

        # Verify NRAM and WRAM LT-bank capacities (accounting for freed b & in-place out_cast).
        a_buf, a_stride = local_allocs[a_var]
        _, b_stride = local_allocs[b_var]
        w_buf, _ = wram_allocs[w_var]
        w_slot_elems = (n_v * k_v) // 16
        if w_slot_elems * 2 >= 32768 or (w_slot_elems * 2) % 64 != 0:
            return None
        delta_nram = (a_stride - b_stride) * 2 - freed_cast_bytes
        if nram_budget_used + delta_nram > _NRAM_LIMIT:
            return None
        nram_budget_used += delta_nram

        # Record buffer rewrites.
        deleted_b_vars.add(b_var)
        if freed_cast_var is not None:
            deleted_b_vars.add(freed_cast_var)
        a_new = tirx.decl_buffer((2 * a_stride,), a_buf.dtype, name=a_buf.name, data=a_buf.data, scope=a_buf.scope())
        w_new = tirx.decl_buffer((262144,), w_buf.dtype, name=w_buf.name, data=w_buf.data, scope=w_buf.scope())
        doubled_a_bufs[a_var] = a_new
        expanded_w_bufs[w_var] = w_new
        no_conflict_vars.extend([a_var, w_var])
        if clear_out_idx is not None:
            out_prefix.pop(clear_out_idx)

        ko = lp.loop_var
        k_min, k_ext = lp.min, lp.extent
        k_end = k_min + k_ext
        zero = tirx.IntImm(ko.dtype, 0)
        one = tirx.IntImm(ko.dtype, 1)
        two = tirx.IntImm(ko.dtype, 2)
        cur = tirx.floormod(ko - k_min, two)
        nxt = tirx.floormod(ko - k_min + one, two)
        a_stride_e = tirx.IntImm(ko.dtype, a_stride)
        w_stride_e = tirx.IntImm(ko.dtype, w_slot_elems)

        a_ptr_base = gcall.args[1]
        w_ptr_base = gcall.args[3]
        s_b_ptr = mb[3].args[2]

        # Prologue: MPU fills s_a[0], s_b[0] + cmv0 + IPU async prefetch slot 0.
        pro_a0 = _make_async_copy(ma[3], a_var, zero, ko, k_min)
        pro_w0 = _make_sram2wram(w_ptr_base, zero, s_b_ptr, n_e, k_e, ko, k_min)
        if isinstance(pro_s, tirx.IfThenElse) and pro_s.else_case is None:
            pro_inner = list(pro_s.then_case.seq) if isinstance(pro_s.then_case, tirx.SeqStmt) else [pro_s.then_case]
            new_pro = tirx.IfThenElse(pro_s.condition, tirx.SeqStmt([*pro_inner, pro_a0, pro_w0]), None)
        else:
            new_pro = tirx.SeqStmt([pro_s, pro_a0, pro_w0])

        # Steady loop: wait cur -> compute->(io,move) edge -> launch conv(cur) -> cmv + prefetch nxt.
        a_ptr_cur = tirx.Call(
            a_ptr_base.dtype, a_ptr_base.op,
            [a_ptr_base.args[0], a_var, a_ptr_base.args[2] + cur * a_stride_e, a_ptr_base.args[3], a_ptr_base.args[4]],
        )
        w_ptr_cur = tirx.Call(
            w_ptr_base.dtype, w_ptr_base.op,
            [w_ptr_base.args[0], w_var, w_ptr_base.args[2] + cur * w_stride_e, w_ptr_base.args[3], w_ptr_base.args[4]],
        )
        acc_expr = tirx.Cast("int32", ko > k_min) if clear_out_idx is not None else tirx.IntImm("int32", 1)
        conv_cur = tirx.Evaluate(
            tirx.call_extern(
                "void", "__tl_mlu_conv_gen",
                gcall.args[0], a_ptr_cur, w_ptr_cur,
                tirx.FloatImm("float32", 1.0), k_e, m_e, n_e,
                acc_expr, tirx.IntImm("int32", 0),
            )
        )
        sync_io = tirx.Evaluate(tirx.call_extern("void", "__sync_io"))
        sync_move = tirx.Evaluate(tirx.call_extern("void", "__sync_move"))
        sync_compute = tirx.Evaluate(tirx.call_extern("void", "__sync_compute"))
        sync_c2im = tirx.IfThenElse(
            ko > k_min,
            tirx.Evaluate(
                tirx.call_extern(
                    "void", "__sync_io_move_compute",
                    *[tirx.IntImm("int32", v) for v in (0, 0, 1, 1, 1, 0)],
                )
            ),
            None,
        )
        step_bar = tirx.IfThenElse(
            cur == zero,
            tirx.Evaluate(tirx.call_extern("void", "__sync_cluster_cmv1")),
            tirx.Evaluate(tirx.call_extern("void", "__sync_cluster_cmv0")),
        )
        pref_a_nxt = _make_async_copy(ma[3], a_var, nxt * a_stride_e, ko, ko + one)
        pref_w_nxt = _make_sram2wram(w_ptr_base, nxt * w_stride_e, s_b_ptr, n_e, k_e, ko, ko + one)
        nxt_step_if = tirx.IfThenElse(
            ko + one < k_end,
            tirx.SeqStmt([step_bar, pref_a_nxt, pref_w_nxt]),
            None,
        )
        new_loop = tirx.For(
            ko, k_min, k_ext, lp.kind,
            tirx.SeqStmt([pref_sram_if, sync_io, sync_move, sync_c2im, conv_cur, nxt_step_if]),
            lp.thread_binding, lp.annotations, lp.step,
        )

        # Epilogue: drain compute + io + move before final cmv2.
        epi_bar = tirx.Evaluate(tirx.call_extern("void", "__sync_cluster_cmv2"))
        if isinstance(epi_s, tirx.IfThenElse) and epi_s.else_case is None:
            new_epi = tirx.IfThenElse(
                epi_s.condition,
                tirx.SeqStmt([sync_compute, sync_io, sync_move, epi_bar]),
                None,
            )
        else:
            new_epi = tirx.SeqStmt([sync_compute, sync_io, sync_move, epi_bar])

        emitted: list[tirx.Stmt] = [new_pro, new_loop, new_epi]
        emitted_async_store = False
        if store_match is not None:
            emitted.extend(decls_before_cast)
            store_call = store_match[3]
            store_args = list(store_call.args[1:])
            if cast_match is not None:
                cname, cast_dtype, _, cast_call = cast_match
                c_buf, _ = local_allocs[c_var]
                c_cast_view = tirx.decl_buffer((c_count,), cast_dtype, scope="local", name=c_buf.name, data=c_buf.data)
                c_cast_ptr = tirx.Call("handle", _addr_of_op, [tirx.BufferLoad(c_cast_view, [tirx.IntImm("int32", 0)])])
                emitted.append(
                    tirx.Evaluate(tirx.call_extern("void", cname, c_cast_ptr, cast_call.args[2], cast_call.args[3]))
                )
                emitted.append(sync_compute)
                emitted.extend(decls_between)
                store_args[1] = c_cast_ptr
            store_callee = "__memcpy_async" if in_outer_loop else "__memcpy"
            if in_outer_loop:
                emitted_async_store = True
            emitted.append(tirx.Evaluate(tirx.call_extern("void", store_callee, *store_args)))

        return emitted, 3 + epi_consume, emitted_async_store

    def _rewrite_stmts(node: tirx.Stmt, in_outer_loop: bool = False) -> tuple[tirx.Stmt, bool]:
        if isinstance(node, tirx.SeqStmt):
            seq = list(node.seq)
            out: list[tirx.Stmt] = []
            any_async_store = False
            i = 0
            while i < len(seq):
                if i + 2 < len(seq):
                    promoted = _try_promote_triplet(seq, i, out, in_outer_loop)
                    if promoted is not None:
                        stmts_add, consumed, did_async = promoted
                        out.extend(stmts_add)
                        any_async_store = any_async_store or did_async
                        i += consumed
                        continue
                sub_s, sub_async = _rewrite_stmts(seq[i], in_outer_loop)
                out.append(sub_s)
                any_async_store = any_async_store or sub_async
                i += 1
            return (tirx.SeqStmt(out) if len(out) != 1 else out[0]), any_async_store
        if isinstance(node, tirx.For):
            nb, sub_async = _rewrite_stmts(node.body, True)
            new_for = (
                tirx.For(node.loop_var, node.min, node.extent, node.kind, nb, node.thread_binding, node.annotations, node.step)
                if nb != node.body
                else node
            )
            if sub_async and not in_outer_loop:
                return tirx.SeqStmt([new_for, tirx.Evaluate(tirx.call_extern("void", "__sync_io"))]), False
            return new_for, sub_async
        if isinstance(node, tirx.IfThenElse):
            tb, t_async = _rewrite_stmts(node.then_case, in_outer_loop)
            if node.else_case is not None:
                eb, e_async = _rewrite_stmts(node.else_case, in_outer_loop)
            else:
                eb, e_async = None, False
            res_if = tirx.IfThenElse(node.condition, tb, eb) if (tb != node.then_case or eb != node.else_case) else node
            return res_if, (t_async or e_async)
        if isinstance(node, tirx.AttrStmt):
            nb, sub_async = _rewrite_stmts(node.body, in_outer_loop)
            res_attr = tirx.AttrStmt(node.node, node.attr_key, node.value, nb) if nb != node.body else node
            return res_attr, sub_async
        if isinstance(node, tirx.While):
            nb, sub_async = _rewrite_stmts(node.body, True)
            res_w = tirx.While(node.condition, nb) if nb != node.body else node
            if sub_async and not in_outer_loop:
                return tirx.SeqStmt([res_w, tirx.Evaluate(tirx.call_extern("void", "__sync_io"))]), False
            return res_w, sub_async
        return node, False

    body2, _ = _rewrite_stmts(body, False)
    if not (deleted_b_vars or doubled_a_bufs or expanded_w_bufs):
        return body

    # Apply buffer alloc/decl updates and prepend __tl_mlu_no_conflict marker.
    def _fix_allocs(node: tirx.Stmt) -> tirx.Stmt | None:
        if isinstance(node, (tirx.AllocBuffer, tirx.DeclBuffer)):
            v = node.buffer.data
            if v in deleted_b_vars:
                return None
            if v in doubled_a_bufs:
                return tirx.AllocBuffer(doubled_a_bufs[v], node.annotations) if isinstance(node, tirx.AllocBuffer) else tirx.DeclBuffer(doubled_a_bufs[v])
            if v in expanded_w_bufs:
                return tirx.AllocBuffer(expanded_w_bufs[v], node.annotations) if isinstance(node, tirx.AllocBuffer) else tirx.DeclBuffer(expanded_w_bufs[v])
            return node
        if isinstance(node, tirx.SeqStmt):
            out = [ns for s in node.seq if (ns := _fix_allocs(s)) is not None]
            return tirx.SeqStmt(out) if len(out) != 1 else out[0]
        if isinstance(node, tirx.For):
            nb = _fix_allocs(node.body)
            return tirx.For(node.loop_var, node.min, node.extent, node.kind, nb if nb is not None else tirx.Evaluate(tirx.const(0, "int32")), node.thread_binding, node.annotations, node.step)
        if isinstance(node, tirx.IfThenElse):
            tb = _fix_allocs(node.then_case)
            eb = _fix_allocs(node.else_case) if node.else_case is not None else None
            return tirx.IfThenElse(node.condition, tb if tb is not None else tirx.Evaluate(tirx.const(0, "int32")), eb)
        if isinstance(node, tirx.AttrStmt):
            nb = _fix_allocs(node.body)
            return tirx.AttrStmt(node.node, node.attr_key, node.value, nb if nb is not None else tirx.Evaluate(tirx.const(0, "int32")))
        if isinstance(node, tirx.While):
            nb = _fix_allocs(node.body)
            return tirx.While(node.condition, nb if nb is not None else tirx.Evaluate(tirx.const(0, "int32")))
        return node

    res = _fix_allocs(body2)
    if res is None:
        return body
    nc_stmt = tirx.Evaluate(tirx.call_extern("void", "__tl_mlu_no_conflict", *no_conflict_vars))
    if isinstance(res, tirx.SeqStmt):
        return tirx.SeqStmt([nc_stmt, *list(res.seq)])
    return tirx.SeqStmt([nc_stmt, res])


def LowerMLUPipelined():
    """Lower ``T.Pipelined(..., num_stages>=2)`` loops to MLU async double-buffering."""

    def pass_fn(func: tirx.PrimFunc, mod, ctx) -> tirx.PrimFunc:
        target = func.attrs.get("target")
        if target is None or target.kind.name != "mlu":
            return func

        def _finalize(body: tirx.Stmt) -> tirx.PrimFunc:
            if os.environ.get("TL_MLU_GEMM_OPT", "1").strip().lower() not in ("0", "false", "off"):
                body = _fuse_bf16_gemm_epilogue(body)
                body = _coalesce_gemm_wram_scratch(body)
                body = _promote_sram_gemm_3queue_pipeline(body)
                body = _schedule_async_gemm(body)
            if body.same_as(func.body):
                return func
            return func.with_body(body)

        if os.environ.get("TL_MLU_PIPELINED", "1").strip().lower() in ("0", "false", "off"):
            return _finalize(func.body)

        # Collect 1D static local (NRAM) and shared (SRAM) allocations eligible for ring expansion.
        local_allocs: dict[Any, tuple[tirx.Buffer, int]] = {}
        shared_allocs: dict[Any, tuple[tirx.Buffer, int]] = {}
        pipelined_loops: list[tirx.For] = []

        def _scan(node: Any) -> None:
            if isinstance(node, tirx.AllocBuffer):
                buf = node.buffer
                if len(buf.shape) == 1:
                    ext = buf.shape[0]
                    if isinstance(ext, tirx.IntImm) and int(ext.value) > 0:
                        scope = buf.scope()
                        if scope == "local":
                            local_allocs[buf.data] = (buf, int(ext.value))
                        elif scope in ("shared", "shared.dyn"):
                            shared_allocs[buf.data] = (buf, int(ext.value))
            elif isinstance(node, tirx.For):
                ns = node.annotations.get("num_stages") if node.annotations else None
                if isinstance(ns, tirx.IntImm) and int(ns.value) >= 2:
                    pipelined_loops.append(node)

        tirx.stmt_functor.post_order_visit(func.body, _scan)
        if not pipelined_loops or not local_allocs:
            return _finalize(func.body)

        all_allocs = {**local_allocs, **shared_allocs}

        # Collect vars referenced outside each pipelined loop to ensure no escape.
        expanded_buffers: dict[Any, tuple[tirx.Buffer, int]] = {}
        loop_plans: dict[Any, tuple[
            list[tirx.Stmt],
            list[tirx.Stmt],
            list[tirx.Stmt],
            list[tirx.Stmt],
            dict[Any, tuple[tirx.Buffer, int]],
            dict[Any, tuple[tirx.Buffer, int]],
        ]] = {}

        for lp in pipelined_loops:
            # Count total references in func vs inside lp.
            total_refs: dict[Any, int] = {}
            inner_refs: dict[Any, int] = {}

            def _count_into(table: dict[Any, int]):
                def _v(n: Any) -> None:
                    if isinstance(n, tirx.Var) and n in all_allocs:
                        table[n] = table.get(n, 0) + 1
                    elif isinstance(n, tirx.BufferLoad) and n.buffer.data in all_allocs:
                        table[n.buffer.data] = table.get(n.buffer.data, 0) + 1
                    elif isinstance(n, tirx.BufferStore) and n.buffer.data in all_allocs:
                        table[n.buffer.data] = table.get(n.buffer.data, 0) + 1
                return _v

            tirx.stmt_functor.post_order_visit(func.body, _count_into(total_refs))
            tirx.stmt_functor.post_order_visit(lp, _count_into(inner_refs))
            # AllocBuffer itself does not count as a Var ref in post_order_visit.
            outside = {
                v for v in all_allocs if total_refs.get(v, 0) > inner_refs.get(v, 0)
            }
            outside |= set(expanded_buffers.keys())
            plan = _extract_stage_loads(lp, local_allocs, shared_allocs, outside)
            if plan is None:
                continue
            decls, sram_loads, nram_loads, rest, sram_raw, ring_raw = plan
            sram_new: dict[Any, tuple[tirx.Buffer, int]] = {}
            for buf_var, (orig_buf, stride) in sram_raw.items():
                new_buf = tirx.decl_buffer(
                    (2 * stride,),
                    orig_buf.dtype,
                    name=orig_buf.name,
                    data=orig_buf.data,
                    scope=orig_buf.scope(),
                )
                sram_new[buf_var] = (new_buf, stride)
                expanded_buffers[buf_var] = (new_buf, stride)
            ring_new: dict[Any, tuple[tirx.Buffer, int]] = {}
            # In 2-hop Cluster-SRAM mode, SRAM holds the 2-slot ping-pong ring and
            # SRAM2NRAM runs synchronously between compute iterations, so NRAM
            # buffers only need a single slot (saving 32-64 KiB of NRAM).
            if not sram_loads:
                for buf_var, (orig_buf, stride) in ring_raw.items():
                    new_buf = tirx.decl_buffer(
                        (2 * stride,),
                        orig_buf.dtype,
                        name=orig_buf.name,
                        data=orig_buf.data,
                        scope=orig_buf.scope(),
                    )
                    ring_new[buf_var] = (new_buf, stride)
                    expanded_buffers[buf_var] = (new_buf, stride)
            loop_plans[lp] = (decls, sram_loads, nram_loads, rest, sram_new, ring_new)

        if not loop_plans:
            return _finalize(func.body)

        def _sync_move_compute_wait_io() -> tirx.Stmt:
            return tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__sync_io_move_compute",
                    *[tirx.IntImm("int32", v) for v in (1, 0, 0, 0, 1, 1)],
                )
            )

        def _sync_io_wait_move_compute() -> tirx.Stmt:
            return tirx.Evaluate(
                tirx.call_extern(
                    "void",
                    "__sync_io_move_compute",
                    *[tirx.IntImm("int32", v) for v in (0, 1, 1, 1, 0, 0)],
                )
            )

        def _sync_cluster(tag: int) -> tirx.Stmt:
            return tirx.Evaluate(tirx.call_extern("void", f"__sync_cluster_cmv{tag}"))

        def _sync_io() -> tirx.Stmt:
            return tirx.Evaluate(tirx.call_extern("void", "__sync_io"))

        def _rewrite(node: tirx.Stmt) -> tirx.Stmt:
            if isinstance(node, tirx.AllocBuffer) and node.buffer.data in expanded_buffers:
                new_buf, _ = expanded_buffers[node.buffer.data]
                return tirx.AllocBuffer(new_buf, node.annotations)
            if isinstance(node, tirx.DeclBuffer) and node.buffer.data in expanded_buffers:
                new_buf, _ = expanded_buffers[node.buffer.data]
                return tirx.DeclBuffer(new_buf)
            if isinstance(node, tirx.For) and node in loop_plans:
                decls, sram_loads, nram_loads, rest, sram_new, ring_new = loop_plans[node]
                k = node.loop_var
                k_min = node.min
                k_ext = node.extent
                k_end = k_min + k_ext
                zero = tirx.IntImm(k.dtype, 0)
                one = tirx.IntImm(k.dtype, 1)
                two = tirx.IntImm(k.dtype, 2)
                cur = tirx.floormod(k - k_min, two)
                nxt = tirx.floormod(k - k_min + one, two)

                rewritten_decls = [_rewrite(d) for d in decls]
                new_ann = {
                    ak: av for ak, av in node.annotations.items() if ak != "num_stages"
                }

                if sram_loads:
                    # Cluster-SRAM double-buffering (projected by LowerClusterStaging):
                    # MPU fills SRAM[nxt] concurrently with IPUs reading SRAM[cur] in `rest`.
                    pro_sram = [
                        _shift_stmt(ld, sram_new, zero, loop_var=k, iter_expr=k_min, to_async=False)
                        for ld in sram_loads
                    ]
                    prologue = tirx.IfThenElse(
                        k_ext > zero,
                        tirx.SeqStmt([*pro_sram, _sync_cluster(0)]),
                        None,
                    )
                    pref_sram = [
                        _shift_stmt(ld, sram_new, nxt, loop_var=k, iter_expr=k + one, to_async=False)
                        for ld in sram_loads
                    ]
                    pref_sram_if = tirx.IfThenElse(
                        k + one < k_end,
                        tirx.SeqStmt(pref_sram) if len(pref_sram) > 1 else pref_sram[0],
                        None,
                    )
                    compute_stmts = [_shift_stmt(s, sram_new, cur) for s in rest]
                    has_managed_async_atomic = any(
                        "__tl_mlu_atomic_add_async_f32" in str(s)
                        for s in compute_stmts
                    )
                    step_bar = tirx.IfThenElse(
                        cur == zero, _sync_cluster(1), _sync_cluster(0)
                    )
                    step_sync_body = (
                        step_bar
                        if has_managed_async_atomic
                        else tirx.SeqStmt([_sync_io(), step_bar])
                    )
                    step_sync_if = tirx.IfThenElse(
                        k + one < k_end,
                        step_sync_body,
                        None,
                    )
                    steady_body = tirx.SeqStmt([
                        pref_sram_if,
                        *compute_stmts,
                        step_sync_if,
                    ])
                    steady_loop = tirx.For(
                        k, k_min, k_ext, node.kind, steady_body,
                        node.thread_binding, new_ann, node.step,
                    )
                    epilogue = tirx.IfThenElse(
                        k_ext > zero,
                        tirx.SeqStmt([_sync_io(), _sync_cluster(2)]),
                        None,
                    )
                    return tirx.SeqStmt([*rewritten_decls, prologue, steady_loop, epilogue])

                prologue_loads = [
                    _shift_stmt(
                        ld, ring_new, zero, loop_var=k, iter_expr=k_min, to_async=True
                    )
                    for ld in nram_loads
                ]
                prologue = tirx.IfThenElse(
                    k_ext > zero,
                    tirx.SeqStmt(prologue_loads) if len(prologue_loads) > 1 else prologue_loads[0],
                    None,
                )

                prefetch_loads = [
                    _shift_stmt(
                        ld, ring_new, nxt, loop_var=k, iter_expr=k + one, to_async=True
                    )
                    for ld in nram_loads
                ]
                prefetch = tirx.IfThenElse(
                    k + one < k_end,
                    tirx.SeqStmt(prefetch_loads) if len(prefetch_loads) > 1 else prefetch_loads[0],
                    None,
                )

                compute_stmts = [_shift_stmt(s, ring_new, cur) for s in rest]
                tail_sync = _sync_io_wait_move_compute()

                steady_body = tirx.SeqStmt(
                    [_sync_move_compute_wait_io(), prefetch, *compute_stmts, tail_sync]
                )
                steady_loop = tirx.For(
                    k,
                    k_min,
                    k_ext,
                    node.kind,
                    steady_body,
                    node.thread_binding,
                    new_ann,
                    node.step,
                )
                return tirx.SeqStmt([*rewritten_decls, prologue, steady_loop])
            if isinstance(node, tirx.SeqStmt):
                out: list[tirx.Stmt] = []
                changed = False
                for s in node.seq:
                    ns = _rewrite(s)
                    if ns != s:
                        changed = True
                    if isinstance(ns, tirx.SeqStmt):
                        out.extend(ns.seq)
                    else:
                        out.append(ns)
                return tirx.SeqStmt(out) if changed else node
            if isinstance(node, tirx.For):
                body = _rewrite(node.body)
                return (
                    tirx.For(
                        node.loop_var,
                        node.min,
                        node.extent,
                        node.kind,
                        body,
                        node.thread_binding,
                        node.annotations,
                        node.step,
                    )
                    if body != node.body
                    else node
                )
            if isinstance(node, tirx.IfThenElse):
                tb = _rewrite(node.then_case)
                eb = _rewrite(node.else_case) if node.else_case is not None else None
                if tb != node.then_case or eb != node.else_case:
                    return tirx.IfThenElse(node.condition, tb, eb)
                return node
            if isinstance(node, tirx.AttrStmt):
                body = _rewrite(node.body)
                return (
                    tirx.AttrStmt(node.node, node.attr_key, node.value, body)
                    if body != node.body
                    else node
                )
            if isinstance(node, tirx.While):
                body = _rewrite(node.body)
                return tirx.While(node.condition, body) if body != node.body else node
            return node

        new_body = _rewrite(func.body)
        return _finalize(new_body)

    return tirx.transform.prim_func_pass(pass_fn, opt_level=0, name="LowerMLUPipelined")
