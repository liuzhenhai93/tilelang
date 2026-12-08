"""Queue-aware synchronization analysis and insertion pass for MLU590.

MLU590 IPUs issue operations across three asynchronous queues (IO, Move,
Compute) plus the in-order scalar unit. Within one queue instructions execute
in program order; cross-queue RAW/WAR/WAW dependencies on the same NRAM/WRAM
buffer require an explicit queue edge (``__sync_io_move_compute`` /
``__sync_io`` / ``__sync_move`` / ``__sync_compute``).

Controlled by ``TL_MLU_AUTO_SYNC`` (or explicit ``mode`` argument):
- ``"off"`` (default): no-op; preserves hand-synced kernels untouched.
- ``"warn"``: emit Python ``UserWarning`` for missing cross-queue syncs without
  mutating the TIR.
- ``"insert"`` (``1`` / ``true`` / ``auto`` / ``insert``): insert minimal
  queue-pair or queue-drain sync calls right before the consuming statement.
"""

from __future__ import annotations

import os
import warnings
from typing import Any

from tvm import tirx

_QUEUES = ("io", "move", "compute")
_IO_QUEUES = ("io", "io0", "io1")
_ALL_QUEUES = ("io0", "io1", "io", "move", "compute")
_ONCHIP_SCOPES = frozenset({"local", "local.fragment", "local.var", "local.wram"})


def _classify_stmt(
    stmt: tirx.Stmt,
    onchip_vars: frozenset,
) -> tuple[str | None, set, set, set[tuple[str, str]]]:
    """Classify one leaf TIR statement into ``(queue, writes, reads, drains)``.

    Returns:
        queue: ``"io"``, ``"move"``, ``"compute"``, ``"scalar"``, ``"sync"``, or
            ``None`` when the statement does not touch tracked on-chip buffers.
        writes: Set of on-chip buffer data vars written by ``stmt``.
        reads: Set of on-chip buffer data vars read by ``stmt``.
        drains: Set of ``(producer, consumer)`` queue edges drained by ``stmt``
            (used for explicit ``__sync_*`` calls).
    """

    def _extract_buf_var(expr: Any):
        if isinstance(expr, tirx.Var):
            return expr if expr in onchip_vars else None
        if isinstance(expr, tirx.BufferLoad):
            v = expr.buffer.data
            return v if v in onchip_vars else None
        if isinstance(expr, tirx.Call):
            op_name = getattr(expr.op, "name", "")
            if op_name == "tirx.address_of" and expr.args:
                return _extract_buf_var(expr.args[0])
            if op_name == "tirx.tvm_access_ptr" and len(expr.args) >= 2:
                return _extract_buf_var(expr.args[1])
        return None

    def _collect_scalar_rw(node: Any) -> tuple[set, set]:
        w: set = set()
        r: set = set()

        def visit_expr(e: Any) -> None:
            if isinstance(e, tirx.BufferLoad) and e.buffer.data in onchip_vars:
                r.add(e.buffer.data)

        def visit_stmt(s: Any) -> None:
            if isinstance(s, tirx.BufferStore) and s.buffer.data in onchip_vars:
                w.add(s.buffer.data)

        tirx.stmt_functor.post_order_visit(node, lambda n: (
            visit_stmt(n) if isinstance(n, tirx.Stmt) else visit_expr(n)
        ))
        return w, r

    if isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call):
        call = stmt.value
        op_name = getattr(call.op, "name", "")

        # Internal GEMM intrinsic: tl.mlu_nram_gemm(C, A, B, ...)
        if op_name == "tl.mlu_nram_gemm" and len(call.args) >= 3:
            writes = {v for v in (_extract_buf_var(call.args[0]),) if v is not None}
            reads = {
                v
                for arg in (call.args[1], call.args[2])
                for v in (_extract_buf_var(arg),)
                if v is not None
            }
            return "compute", writes, reads, set()

        if op_name == "tirx.call_extern" and call.args:
            callee = getattr(call.args[0], "value", None)
            if not isinstance(callee, str):
                return None, set(), set(), set()

            # Explicit sync primitives clear pending edges.
            if callee == "__sync_io":
                edges = {(p, c) for p in _IO_QUEUES for c in (*_ALL_QUEUES, "scalar")}
                return "sync", set(), set(), edges
            if callee == "__sync_move":
                edges = {("move", c) for c in (*_ALL_QUEUES, "scalar")}
                edges |= {("scalar", c) for c in _ALL_QUEUES}
                return "sync", set(), set(), edges
            if callee == "__sync_compute":
                edges = {("compute", c) for c in (*_ALL_QUEUES, "scalar")}
                return "sync", set(), set(), edges
            if callee in ("__sync_cluster", "__sync_all") or callee.startswith(
                "__sync_cluster"
            ):
                edges = {
                    (p, c)
                    for p in (*_ALL_QUEUES, "scalar")
                    for c in (*_ALL_QUEUES, "scalar")
                }
                return "sync", set(), set(), edges
            if callee == "__sync_io_move_compute":
                if len(call.args) == 1:
                    prods = _ALL_QUEUES
                    cons = _ALL_QUEUES
                elif len(call.args) >= 7:
                    flags = [
                        bool(getattr(call.args[i], "value", 1)) for i in range(1, 7)
                    ]
                    prods_3 = tuple(q for q, f in zip(_QUEUES, flags[:3]) if f)
                    cons_3 = tuple(q for q, f in zip(_QUEUES, flags[3:6]) if f)
                    prods = tuple(
                        q for pq in prods_3 for q in (_IO_QUEUES if pq == "io" else (pq,))
                    )
                    cons = tuple(
                        q for cq in cons_3 for q in (_IO_QUEUES if cq == "io" else (cq,))
                    )
                else:
                    prods, cons = _ALL_QUEUES, _ALL_QUEUES
                edges = {(p, c) for p in prods for c in cons}
                return "sync", set(), set(), edges
            if callee == "__sync_io0_io1_move_compute" or callee.startswith(
                "__sync_io0_io1_move_compute<"
            ):
                q4 = ("io0", "io1", "move", "compute")
                if "<" in callee and callee.endswith(">"):
                    inner = callee[callee.index("<") + 1 : -1]
                    parts = [p.strip().lower() for p in inner.split(",")]
                    if len(parts) == 8:
                        flags = [p in ("1", "true") for p in parts]
                    else:
                        flags = [True] * 8
                else:
                    flags = [True] * 8
                prods_l = [q for q, f in zip(q4, flags[:4]) if f]
                cons_l = [q for q, f in zip(q4, flags[4:8]) if f]
                if flags[0] and flags[1]:
                    prods_l.append("io")
                if flags[4] and flags[5]:
                    cons_l.append("io")
                edges = {(p, c) for p in prods_l for c in cons_l}
                return "sync", set(), set(), edges

            # Async DMA on the IO / IO0 / IO1 queues.
            if callee in ("__memcpy_async", "__memcpy_io0_async", "__memcpy_io1_async") and len(call.args) >= 3:
                w = {v for v in (_extract_buf_var(call.args[1]),) if v is not None}
                r = {v for v in (_extract_buf_var(call.args[2]),) if v is not None}
                q = (
                    "io0" if callee == "__memcpy_io0_async"
                    else ("io1" if callee == "__memcpy_io1_async" else "io")
                )
                return q, w, r, set()

            if callee in (
                "__gather_async",
                "__gather_io0_async",
                "__gather_io1_async",
                "__scatter_async",
                "__scatter_io0_async",
                "__scatter_io1_async",
            ) and len(call.args) >= 4:
                w = {v for v in (_extract_buf_var(call.args[1]),) if v is not None}
                r = {
                    v
                    for arg in call.args[2:4]
                    for v in (_extract_buf_var(arg),)
                    if v is not None
                }
                if callee.endswith("_io0_async"):
                    q = "io0"
                elif callee.endswith("_io1_async"):
                    q = "io1"
                else:
                    q = "io"
                    for arg in call.args[4:]:
                        if isinstance(arg, tirx.Call) and arg.args:
                            d = getattr(arg.args[0], "value", None)
                            if isinstance(d, str) and "GDRAM" not in d and "LDRAM" not in d:
                                q = "move"
                return q, w, r, set()

            # Synchronous __memcpy / __gather / __scatter are left out of default hazard tracking.
            if callee in ("__memcpy", "__gather", "__scatter"):
                return None, set(), set(), set()

            # Move queue: on-chip NRAM<->WRAM filter reshape / move_at.
            # Note: hardware probes on MLU590 show __bang_add/mul/move/transpose
            # and __tl_mlu_reduce_* execute on the Compute queue (not Move)
            # with respect to __sync_io_move_compute.
            if (
                callee == "__bang_reshape_filter"
                or callee.startswith("__tl_mlu_move")
            ):
                w = {v for v in (_extract_buf_var(call.args[1]),) if v is not None} if len(call.args) > 1 else set()
                r = {
                    v
                    for arg in call.args[2:]
                    for v in (_extract_buf_var(arg),)
                    if v is not None
                }
                return "move", w, r, set()

            # Compute queue: vector ALU, transpose, reduce, matmul, conv.
            if (
                callee.startswith("__tl_mlu_conv")
                or callee.startswith("__bang_matmul")
                or callee.startswith("__mlvm_stream_matmul")
                or callee.startswith("__tl_mlu_ew_")
                or callee.startswith("__tl_mlu_reduce_")
                or callee.startswith("__tl_mlu_pool_")
                or callee.startswith("__bang_")
            ):
                w = {v for v in (_extract_buf_var(call.args[1]),) if v is not None} if len(call.args) > 1 else set()
                r = {
                    v
                    for arg in call.args[2:]
                    for v in (_extract_buf_var(arg),)
                    if v is not None
                }
                return "compute", w, r, set()

        return None, set(), set(), set()

    if isinstance(stmt, tirx.BufferStore):
        w, r = _collect_scalar_rw(stmt)
        if w or r:
            return "scalar", w, r, set()
        return None, set(), set(), set()

    return None, set(), set(), set()


def _rewrite_stmt(
    stmt: tirx.Stmt,
    onchip_vars: frozenset,
    mode: str,
) -> tirx.Stmt:
    """Recursively analyze and optionally insert minimal queue syncs in ``stmt``."""

    def _make_sync_stmts(edges: set[tuple[str, str]]) -> list[tirx.Stmt]:
        out: list[tirx.Stmt] = []
        # Scalar boundaries require full queue drains.
        drain_queues: set[str] = set()
        pair_edges: set[tuple[str, str]] = set()
        for prod, cons in sorted(edges):
            if cons == "scalar" and prod in _ALL_QUEUES:
                drain_queues.add("io" if prod in ("io0", "io1") else prod)
            elif prod == "scalar" and cons in _ALL_QUEUES:
                # MLU590 contract: scalar write -> queue read needs __sync_move.
                drain_queues.add("move")
            elif prod in _ALL_QUEUES and cons in _ALL_QUEUES:
                pair_edges.add((prod, cons))

        for q in ("io", "move", "compute"):
            if q in drain_queues:
                out.append(tirx.Evaluate(tirx.call_extern("void", f"__sync_{q}")))
                # Draining producer q satisfies all (q, *) pair edges.
                drained = _IO_QUEUES if q == "io" else (q,)
                pair_edges = {(p, c) for (p, c) in pair_edges if p not in drained}

        q4 = ("io0", "io1", "move", "compute")
        for prod, cons in sorted(pair_edges):
            if prod in ("io0", "io1") or cons in ("io0", "io1"):
                p_flags = [
                    (q == prod) or (prod == "io" and q in ("io0", "io1")) for q in q4
                ]
                c_flags = [
                    (q == cons) or (cons == "io" and q in ("io0", "io1")) for q in q4
                ]
                tmpl = ", ".join(
                    "true" if f else "false" for f in (*p_flags, *c_flags)
                )
                out.append(
                    tirx.Evaluate(
                        tirx.call_extern("void", f"__sync_io0_io1_move_compute<{tmpl}>")
                    )
                )
            else:
                flags = [
                    tirx.IntImm("int32", int(q == prod)) for q in _QUEUES
                ] + [
                    tirx.IntImm("int32", int(q == cons)) for q in _QUEUES
                ]
                out.append(
                    tirx.Evaluate(
                        tirx.call_extern("void", "__sync_io_move_compute", *flags)
                    )
                )
        return out

    def _clear_drains(
        pending_w: dict[Any, set[str]],
        pending_r: dict[Any, set[str]],
        drains: set[tuple[str, str]],
    ) -> None:
        # Remove any producer whose drain covers all queues (or matches future
        # consumer checks via per-queue drain). Here we conservatively clear a
        # producer q from pending_w/r when (q, c) is drained for all queues or
        # for the specific edges that were just satisfied.
        all_drained_prods = {
            p
            for p in (*_ALL_QUEUES, "scalar")
            if all((p, c) in drains for c in _QUEUES)
        }
        if not all_drained_prods:
            return
        for table in (pending_w, pending_r):
            for buf in list(table):
                table[buf] -= all_drained_prods
                if not table[buf]:
                    del table[buf]

    def _walk(node: tirx.Stmt) -> tirx.Stmt:
        if isinstance(node, tirx.SeqStmt):
            pending_w: dict[Any, set[str]] = {}
            pending_r: dict[Any, set[str]] = {}
            # Pairwise edges already satisfied since last write/read on (buf, prod, cons)
            synced_pairs: set[tuple[Any, str, str]] = set()
            new_seq: list[tirx.Stmt] = []

            for raw_s in node.seq:
                s = _walk(raw_s)
                # Classify either a leaf or a pure-scalar For loop.
                queue, writes, reads, drains = _classify_stmt(s, onchip_vars)
                if queue is None and isinstance(s, tirx.For):
                    # Check if loop body is purely scalar on on-chip buffers.
                    has_queue_call = False
                    sw: set = set()
                    sr: set = set()

                    def _inspect(sub: Any) -> None:
                        nonlocal has_queue_call
                        if isinstance(sub, tirx.Stmt):
                            q_sub, _, _, _ = _classify_stmt(sub, onchip_vars)
                            if q_sub in (*_ALL_QUEUES, "sync"):
                                has_queue_call = True
                            elif isinstance(sub, tirx.BufferStore) and sub.buffer.data in onchip_vars:
                                sw.add(sub.buffer.data)
                        elif isinstance(sub, tirx.BufferLoad) and sub.buffer.data in onchip_vars:
                            sr.add(sub.buffer.data)

                    tirx.stmt_functor.post_order_visit(s.body, _inspect)
                    if not has_queue_call and (sw or sr):
                        queue, writes, reads = "scalar", sw, sr
                    elif has_queue_call:
                        # Conservative barrier across nested queue loops.
                        pending_w.clear()
                        pending_r.clear()
                        synced_pairs.clear()
                        new_seq.append(s)
                        continue

                if queue == "sync":
                    _clear_drains(pending_w, pending_r, drains)
                    for buf in set(pending_w) | set(pending_r):
                        for p, c in drains:
                            synced_pairs.add((buf, p, c))
                    new_seq.append(s)
                    continue

                if queue is not None:
                    needed_edges: set[tuple[str, str]] = set()
                    for buf in reads | writes:
                        for prod in pending_w.get(buf, ()):
                            if prod != queue and (buf, prod, queue) not in synced_pairs:
                                needed_edges.add((prod, queue))
                    for buf in writes:
                        for prod in pending_r.get(buf, ()):
                            if prod != queue and (buf, prod, queue) not in synced_pairs:
                                needed_edges.add((prod, queue))

                    if needed_edges:
                        if mode == "warn":
                            edge_str = ", ".join(
                                f"{p}->{c}" for p, c in sorted(needed_edges)
                            )
                            warnings.warn(
                                f"[MLU queue_sync] potential missing cross-queue sync ({edge_str})",
                                UserWarning,
                                stacklevel=2,
                            )
                        elif mode == "insert":
                            sync_stmts = _make_sync_stmts(needed_edges)
                            for ss in sync_stmts:
                                _, _, _, s_drains = _classify_stmt(ss, onchip_vars)
                                _clear_drains(pending_w, pending_r, s_drains)
                                for buf in set(pending_w) | set(pending_r):
                                    for p, c in s_drains:
                                        synced_pairs.add((buf, p, c))
                            new_seq.extend(sync_stmts)

                    # Record new accesses and invalidate stale pair-sync marks.
                    for buf in writes:
                        pending_w.setdefault(buf, set()).add(queue)
                        synced_pairs = {
                            t for t in synced_pairs if not (t[0] == buf and t[1] == queue)
                        }
                    for buf in reads:
                        pending_r.setdefault(buf, set()).add(queue)
                        synced_pairs = {
                            t for t in synced_pairs if not (t[0] == buf and t[1] == queue)
                        }
                elif isinstance(s, (tirx.IfThenElse, tirx.For)):
                    # Control flow with nested queue ops resets local tracking.
                    pending_w.clear()
                    pending_r.clear()
                    synced_pairs.clear()

                new_seq.append(s)
            return tirx.SeqStmt(new_seq) if new_seq != list(node.seq) else node

        if isinstance(node, tirx.For):
            body = _walk(node.body)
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
            tb = _walk(node.then_case)
            eb = _walk(node.else_case) if node.else_case is not None else None
            if tb != node.then_case or eb != node.else_case:
                return tirx.IfThenElse(node.condition, tb, eb)
            return node
        if isinstance(node, tirx.While):
            body = _walk(node.body)
            return tirx.While(node.condition, body) if body != node.body else node
        if isinstance(node, tirx.AttrStmt):
            body = _walk(node.body)
            return (
                tirx.AttrStmt(node.node, node.attr_key, node.value, body)
                if body != node.body
                else node
            )
        if isinstance(node, tirx.SBlock):
            body = _walk(node.body)
            if body != node.body:
                return tirx.SBlock(
                    node.iter_vars,
                    node.reads,
                    node.writes,
                    node.name_hint,
                    body,
                    node.init,
                    node.alloc_buffers,
                    node.match_buffers,
                    node.annotations,
                )
            return node
        if isinstance(node, tirx.SBlockRealize):
            block = node.block
            body = _walk(block.body)
            if body != block.body:
                new_block = tirx.SBlock(
                    block.iter_vars,
                    block.reads,
                    block.writes,
                    block.name_hint,
                    body,
                    block.init,
                    block.alloc_buffers,
                    block.match_buffers,
                    block.annotations,
                )
                return tirx.SBlockRealize(node.iter_values, node.predicate, new_block)
            return node
        return node

    return _walk(stmt)


def _strip_no_conflict_hints(stmt: tirx.Stmt) -> tuple[tirx.Stmt, set]:
    """Collect and remove ``__tl_mlu_no_conflict(buf_var, ...)`` markers from ``stmt``."""
    exempt: set = set()

    def _is_marker(s: tirx.Stmt) -> bool:
        if isinstance(s, tirx.Evaluate) and isinstance(s.value, tirx.Call):
            call = s.value
            if getattr(call.op, "name", "") == "tirx.call_extern" and call.args:
                if getattr(call.args[0], "value", None) == "__tl_mlu_no_conflict":
                    for arg in call.args[1:]:
                        if isinstance(arg, tirx.Var):
                            exempt.add(arg)
                    return True
        return False

    def _visit(node: tirx.Stmt) -> tirx.Stmt:
        if _is_marker(node):
            return tirx.Evaluate(tirx.IntImm("int32", 0))
        if isinstance(node, tirx.SeqStmt):
            kept = []
            changed = False
            for s in node.seq:
                if _is_marker(s):
                    changed = True
                    continue
                ns = _visit(s)
                if not ns.same_as(s):
                    changed = True
                kept.append(ns)
            if not changed:
                return node
            if not kept:
                return tirx.Evaluate(tirx.IntImm("int32", 0))
            return kept[0] if len(kept) == 1 else tirx.SeqStmt(kept)
        if isinstance(node, tirx.For):
            body = _visit(node.body)
            return (
                tirx.For(
                    node.loop_var, node.min, node.extent, node.kind,
                    body, node.thread_binding, node.annotations, node.step,
                )
                if not body.same_as(node.body)
                else node
            )
        if isinstance(node, tirx.IfThenElse):
            tb = _visit(node.then_case)
            eb = _visit(node.else_case) if node.else_case is not None else None
            if not tb.same_as(node.then_case) or (
                node.else_case is not None and not eb.same_as(node.else_case)
            ):
                return tirx.IfThenElse(node.condition, tb, eb)
            return node
        if isinstance(node, tirx.While):
            body = _visit(node.body)
            return tirx.While(node.condition, body) if not body.same_as(node.body) else node
        if isinstance(node, tirx.AttrStmt):
            body = _visit(node.body)
            return (
                tirx.AttrStmt(node.node, node.attr_key, node.value, body)
                if not body.same_as(node.body)
                else node
            )
        if isinstance(node, tirx.SBlock):
            body = _visit(node.body)
            if not body.same_as(node.body):
                return tirx.SBlock(
                    node.iter_vars, node.reads, node.writes, node.name_hint,
                    body, node.init, node.alloc_buffers, node.match_buffers, node.annotations,
                )
            return node
        if isinstance(node, tirx.SBlockRealize):
            body = _visit(node.block.body)
            if not body.same_as(node.block.body):
                blk = node.block
                new_blk = tirx.SBlock(
                    blk.iter_vars, blk.reads, blk.writes, blk.name_hint,
                    body, blk.init, blk.alloc_buffers, blk.match_buffers, blk.annotations,
                )
                return tirx.SBlockRealize(node.iter_values, node.predicate, new_blk)
            return node
        return node

    return _visit(stmt), exempt


def InsertMLUQueueSync(mode: str | None = None):
    """Create a PrimFunc pass for MLU queue-aware sync checking/insertion.

    Args:
        mode: One of ``"off"``, ``"warn"``, ``"insert"``. When ``None``, reads
            ``TL_MLU_AUTO_SYNC`` (defaults to ``"insert"``; set
            ``"0"``/``"false"``/``"off"`` to disable or ``"warn"`` for
            diagnostics only).
    """

    def _resolve_mode() -> str:
        raw = mode if mode is not None else os.environ.get("TL_MLU_AUTO_SYNC", "1")
        val = raw.strip().lower()
        if val in ("0", "false", "off"):
            return "off"
        if val == "warn":
            return "warn"
        if val in ("", "1", "true", "auto", "insert"):
            return "insert"
        return "off"

    def pass_fn(func: tirx.PrimFunc, mod, ctx) -> tirx.PrimFunc:
        target = func.attrs.get("target")
        if target is None or target.kind.name != "mlu":
            return func

        stripped_body, no_conflict_vars = _strip_no_conflict_hints(func.body)
        active_mode = _resolve_mode()
        if active_mode == "off":
            return func if stripped_body.same_as(func.body) else func.with_body(stripped_body)

        onchip_vars: set = set()

        def _collect_allocs(node: Any) -> None:
            if isinstance(node, tirx.AllocBuffer):
                if node.buffer.scope() in _ONCHIP_SCOPES:
                    onchip_vars.add(node.buffer.data)
            elif isinstance(node, tirx.SBlock):
                for buf in node.alloc_buffers:
                    if buf.scope() in _ONCHIP_SCOPES:
                        onchip_vars.add(buf.data)

        tirx.stmt_functor.post_order_visit(stripped_body, _collect_allocs)
        tracked_vars = onchip_vars - no_conflict_vars
        if not tracked_vars:
            return func if stripped_body.same_as(func.body) else func.with_body(stripped_body)

        new_body = _rewrite_stmt(stripped_body, frozenset(tracked_vars), active_mode)
        if new_body.same_as(func.body):
            return func
        return func.with_body(new_body)

    return tirx.transform.prim_func_pass(pass_fn, opt_level=0, name="InsertMLUQueueSync")
