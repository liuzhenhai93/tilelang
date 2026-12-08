"""MPU-projection pass for cluster-SRAM kernels (SPMD script view).

The script is written as SPMD: one body for every context of the cluster
(4 IPU tasks + the MPU helper). The script owns everything -- the SRAM
buffer (``alloc_shared``), the GDRAM->SRAM fills, the ``sync_cluster``
barriers, the SRAM->NRAM consumption copies and the business compute.

This pass ONLY hides the MPU, anchored on two statement classes:

  - a copy whose DESTINATION buffer is SRAM (scope shared/shared.dyn)
    is the producer's fill -> MPU-only (removed from the IPU path);
  - ``__sync_*`` calls are kept on both paths;
  - everything else (the SRAM->NRAM consumption, gemms, softmax,
    epilogue) is IPU-only (removed from the MPU path, which owns no
    fragments).

The loop/if structure is preserved on both sides so the barrier sequence
matches by construction. Under ``cnrtFuncTypeUnion1``, CNRT schedules each
cluster task (4 IPUs + 1 MPU) independently across all waves and grid
dimensions (``taskDimX / 4 * taskDimY * taskDimZ``), so the MPU projection
keeps the exact same loop extents as the IPU path (no wave extension).
"""

from __future__ import annotations

from tvm import tirx

_SHARED_SCOPES = ("shared", "shared.dyn")
# The ⑩-e-validated LSU forms that READ cluster SRAM directly from the
# IPU path (the Triton-MLU filter loads): the K filter straight into
# WRAM and the transposed V filter straight into WRAM. Everything else
# that touches SRAM from a non-memcpy statement stays rejected.
_LSU_SRAM_READ_HELPERS = ("__tl_mlu_ld3d_k", "__tl_mlu_trans_tiling_v",
                          "__tl_mlu_ld_nram_sram_n",
                          "__tl_mlu_ld_nram_sram_chunked",
                          "__tl_mlu_trans_sram_to_nram_b16",
                          "__tl_mlu_trans_sram_to_wram_b16",
                          "__tl_mlu_reshape_filter_sram_to_wram_b16")
# The in-stream GDRAM->SRAM fill (the Triton producer form) and MPU-native
# SRAM memset (__sramset / __sramset_async -> memset.sram.*): WRITEs to
# cluster SRAM projected onto the MPU path.
_SRAM_FILL_HELPERS = (
    "__tl_mlu_ld_sram_gdram_n",
    "__tl_mlu_ld_sram_gdram_n_at",
    "__sramset",
    "__sramset_async",
)
# Fallback only; the pass reads cluster_dim x core_dim from the target
# attrs registered in src/mlu/target.cc (8 clusters x 4 IPUs = 32).
_IPUS_PER_WAVE_DEFAULT = 32


def _call(name, *args):
    return tirx.call_extern("void", name, *args)


def _callee_name(stmt):
    """The callee string of a call_extern Evaluate, else None.

    At this pipeline stage every extern call shows the GENERIC op name
    'tirx.call_extern'; the TIR form is
    call_extern(ret_type, callee, *args) -- args[0] = the RETURN TYPE
    ("void"), args[1] = the actual callee (e.g. '__memcpy',
    '__sync_cluster'). Reading args[0] classified EVERY sync as
    business, which silently dropped the cluster barriers from the MPU
    path."""
    if not (isinstance(stmt, tirx.Evaluate) and isinstance(stmt.value, tirx.Call)):
        return None
    call = stmt.value
    if len(call.args) < 1:
        return None
    a0 = call.args[0]
    return getattr(a0, "value", None)


_MEMCPY_CALLEES = (
    "__memcpy",
    "__memcpy_async",
    "__memcpy_io0_async",
    "__memcpy_io1_async",
    "__gather",
    "__gather_async",
    "__gather_io0_async",
    "__gather_io1_async",
    "__scatter",
    "__scatter_async",
    "__scatter_io0_async",
    "__scatter_io1_async",
)
_MPU_MEMCPY_DIRS = (
    "GDRAM2SRAM",
    "SRAM2GDRAM",
    "SRAM2SRAM",
    "SRAM2LDRAM",
    "LDRAM2SRAM",
)


def _memcpy_dst_var(stmt):
    """Return the destination buffer var of a memcpy call, else None."""
    if _callee_name(stmt) not in _MEMCPY_CALLEES:
        return None
    call = stmt.value
    if len(call.args) < 2:
        return None
    dst = call.args[1]
    # form A: T.address_of(sbuf[i]) -- address_of(BufferLoad(buf, idx))
    if (isinstance(dst, tirx.Call) and len(dst.args) >= 1
            and isinstance(dst.args[0], tirx.BufferLoad)):
        return dst.args[0].buffer.data
    # form B: tvm_access_ptr(anno, var, ...) -- legacy
    if isinstance(dst, tirx.Call) and len(dst.args) >= 2:
        return dst.args[1]
    return None


def _memcpy_src_var(stmt):
    """Return the source buffer var of a memcpy call, else None."""
    if _callee_name(stmt) not in _MEMCPY_CALLEES:
        return None
    call = stmt.value
    if len(call.args) < 3:
        return None
    src = call.args[2]
    # form A: T.address_of(sbuf[i]) -- address_of(BufferLoad(buf, idx))
    if (isinstance(src, tirx.Call) and len(src.args) >= 1
            and isinstance(src.args[0], tirx.BufferLoad)):
        return src.args[0].buffer.data
    # form B: tvm_access_ptr(anno, var, ...) -- legacy
    if isinstance(src, tirx.Call) and len(src.args) >= 2:
        return src.args[1]
    return None


def _memcpy_direction(stmt):
    """The direction symbol of a __memcpy* / __gather* / __scatter* call ('GDRAM2SRAM', ...)."""
    if _callee_name(stmt) not in _MEMCPY_CALLEES:
        return None
    call = stmt.value
    for arg in call.args[4:]:
        if isinstance(arg, tirx.Call) and len(arg.args) >= 1:
            val = getattr(arg.args[0], "value", None)
            if isinstance(val, str) and "2" in val:
                return val
        val = getattr(arg, "value", None)
        if isinstance(val, str) and "2" in val:
            return val
    return None


def validate(body: tirx.Stmt) -> None:
    """Gate the SPMD projection: reject scripts it cannot project safely.

    The projection anchors on exactly two statement classes:

      - a ``__memcpy`` with a shared-scope endpoint: GDRAM2SRAM (and any
        *2SRAM) = the MPU's fill; SRAM2NRAM / SRAM2GDRAM = the IPUs'
        consumption -- and
      - ``__sync_cluster``: the rendezvous, kept on both paths.

    Everything else must not touch cluster SRAM at all: an IPU's LSU
    cannot address SRAM, the MPU projection drops every business
    statement, and a scalar store/read would be silently mis-projected
    by the fallthrough rules. This walk raises a RuntimeError listing
    EVERY violation (buffer, scope, access role, memcpy direction and a
    fix hint) instead of letting one through.
    """
    # pass 1: collect the shared-scope buffer vars
    shared = {}

    def collect(stmt):
        if stmt is None:
            return
        if isinstance(stmt, tirx.AttrStmt):
            if stmt.attr_key == "storage_scope" \
                    and str(stmt.value) in _SHARED_SCOPES:
                shared[stmt.node] = str(stmt.value)
            collect(stmt.body)
        elif isinstance(stmt, tirx.AllocBuffer):
            if str(stmt.buffer.scope()) in _SHARED_SCOPES:
                shared[stmt.buffer.data] = str(stmt.buffer.scope())
        elif isinstance(stmt, tirx.DeclBuffer):
            if str(stmt.buffer.scope()) in _SHARED_SCOPES:
                shared[stmt.buffer.data] = str(stmt.buffer.scope())
        elif isinstance(stmt, tirx.SeqStmt):
            for s in stmt.seq:
                collect(s)
        elif isinstance(stmt, tirx.IfThenElse):
            collect(stmt.then_case)
            collect(stmt.else_case)
        elif isinstance(stmt, tirx.For):
            collect(stmt.body)
        elif hasattr(stmt, "body"):
            collect(stmt.body)

    collect(body)
    if not shared:
        return  # no cluster SRAM in this kernel: nothing to gate

    issues = []

    def expr_hits(expr, hits):
        """Shared-buffer touches inside an expr: (var, role) pairs."""
        def visit(node):
            if isinstance(node, tirx.BufferLoad) \
                    and node.buffer.data in shared:
                hits.append((node.buffer.data, "read"))
            elif isinstance(node, tirx.Var) and node in shared:
                hits.append((node, "address"))
        tirx.stmt_functor.post_order_visit(expr, visit)

    def name_of(var):
        return getattr(var, "name", str(var))

    def check_memcpy(stmt):
        direction = _memcpy_direction(stmt)
        dst_var = _memcpy_dst_var(stmt)
        src_var = _memcpy_src_var(stmt)
        dst_shared = dst_var is not None and dst_var in shared
        src_shared = src_var is not None and src_var in shared
        if dst_shared and src_shared:
            if direction == "SRAM2SRAM":
                return
            issues.append(
                "SRAM-to-SRAM copy: both endpoints of a __memcpy are "
                "cluster SRAM (dst='{}', src='{}', direction={}) -- expected "
                "direction='SRAM2SRAM'".format(
                    name_of(dst_var), name_of(src_var), direction))
            return
        if dst_shared and not (direction or "").endswith("2SRAM"):
            issues.append(
                "destination is cluster SRAM ('{}', scope={}) but the "
                "memcpy direction is {} -- a fill must use a *2SRAM "
                "direction (GDRAM2SRAM)".format(
                    name_of(dst_var), shared[dst_var], direction))
            return
        if src_shared and not (direction or "").startswith("SRAM2"):
            issues.append(
                "source is cluster SRAM ('{}', scope={}) but the memcpy "
                "direction is {} -- a consumption must use an SRAM2* "
                "direction (SRAM2NRAM / SRAM2GDRAM)".format(
                    name_of(src_var), shared[src_var], direction))
            return
        if not dst_shared and not src_shared and direction \
                and "SRAM" in direction:
            issues.append(
                "memcpy direction {} involves SRAM but neither endpoint "
                "resolved to a shared-scope buffer -- the address form "
                "is not matchable (only T.address_of(buf[slice]) forms "
                "are); the copy would be silently mis-projected onto the "
                "IPU path".format(direction))

    def walk(stmt):
        if stmt is None:
            return
        if isinstance(stmt, tirx.Evaluate):
            name = _callee_name(stmt)
            if name in _MEMCPY_CALLEES:
                check_memcpy(stmt)
                return
            if name is not None and name.startswith("__sync"):
                return  # the anchors / the IPU queue drains
            hits = []
            if name not in _LSU_SRAM_READ_HELPERS \
                    and name not in _SRAM_FILL_HELPERS:
                expr_hits(stmt.value, hits)
            if hits:
                seen = {(name_of(v), r) for v, r in hits}
                issues.append(
                    "direct access to cluster SRAM by an extern call "
                    "'{}': {} -- the legal SRAM readers are the memcpy "
                    "forms, __sync_cluster, and the validated LSU filter "
                    "loads {}".format(
                        name, ", ".join("{} ({})".format(n, r)
                                        for n, r in sorted(seen)),
                        list(_LSU_SRAM_READ_HELPERS)))
            return
        if isinstance(stmt, tirx.BufferStore):
            if stmt.buffer.data in shared:
                issues.append(
                    "direct scalar WRITE to cluster SRAM: buffer '{}' "
                    "(scope={}) is stored by a BufferStore statement -- "
                    "cluster SRAM is only reachable through the DMA "
                    "engine; use T.bang.memcpy(..., 'GDRAM2SRAM') (the "
                    "MPU fills)".format(
                        name_of(stmt.buffer.data),
                        shared[stmt.buffer.data]))
            hits = []
            expr_hits(stmt.value, hits)
            for idx in stmt.indices:
                expr_hits(idx, hits)
            if hits:
                seen = {(name_of(v), r) for v, r in hits}
                issues.append(
                    "direct scalar access to cluster SRAM inside a "
                    "BufferStore: {} -- route the data through an NRAM "
                    "fragment with T.bang.memcpy(..., 'SRAM2NRAM') "
                    "first".format(", ".join(
                        "{} ({})".format(n, r) for n, r in sorted(seen))))
            return
        if isinstance(stmt, tirx.AttrStmt):
            walk(stmt.body)
            return
        if isinstance(stmt, tirx.For):
            walk(stmt.body)
            return
        if isinstance(stmt, tirx.IfThenElse):
            walk(stmt.then_case)
            walk(stmt.else_case)
            return
        if isinstance(stmt, tirx.SeqStmt):
            for s in stmt.seq:
                walk(s)
            return
        if isinstance(stmt, (tirx.AllocBuffer, tirx.DeclBuffer)):
            return
        if hasattr(stmt, "body"):
            walk(stmt.body)

    walk(body)

    # the staging handshake: fills without any rendezvous are unordered
    # against the consumes
    has_fill, has_rendezvous = [False], [False]

    def scan_anchors(stmt):
        if stmt is None:
            return
        if isinstance(stmt, tirx.Evaluate):
            name = _callee_name(stmt)
            if name in _MEMCPY_CALLEES:
                dst_var = _memcpy_dst_var(stmt)
                src_var = _memcpy_src_var(stmt)
                if (dst_var is not None and dst_var in shared) or (
                    src_var is not None and src_var in shared
                    and _memcpy_direction(stmt) in _MPU_MEMCPY_DIRS
                ):
                    has_fill[0] = True
            elif name in _SRAM_FILL_HELPERS:
                has_fill[0] = True
            elif name is not None and name.startswith("__sync_cluster"):
                has_rendezvous[0] = True
            return
        if isinstance(stmt, tirx.AttrStmt):
            scan_anchors(stmt.body)
            return
        if isinstance(stmt, tirx.For):
            scan_anchors(stmt.body)
            return
        if isinstance(stmt, tirx.IfThenElse):
            scan_anchors(stmt.then_case)
            scan_anchors(stmt.else_case)
            return
        if isinstance(stmt, tirx.SeqStmt):
            for s in stmt.seq:
                scan_anchors(s)
            return
        if hasattr(stmt, "body"):
            scan_anchors(stmt.body)

    scan_anchors(body)
    if has_fill[0] and not has_rendezvous[0]:
        issues.append(
            "the script stages into cluster SRAM but contains no "
            "__sync_cluster rendezvous -- the MPU's fills are unordered "
            "against the IPUs' consumes; add T.sync('cluster') between "
            "a fill and its consumption")

    if issues:
        raise RuntimeError(
            "LowerClusterStaging: the SPMD script cannot be projected "
            "safely -- {} violation(s):\n  {}".format(
                len(issues), "\n  ".join(
                    "[{}] {}".format(i + 1, msg)
                    for i, msg in enumerate(issues))))


def _is_sync(stmt):
    name = _callee_name(stmt)
    return name is not None and name.startswith("__sync")


class _Projection:
    """Classify statements and build the MPU/IPU projections."""

    def __init__(self):
        self.scopes = {}
        # buffer declarations (AllocBuffer): hoisted OUT of the is_mpu
        # branch -- duplicating them in both paths breaks the codegen's
        # SSA form ("dup v0")
        self.decls = []

    def scope_of(self, var):
        return self.scopes.get(var, None)

    def run(self, stmt):
        """Project ``stmt``; returns (mpu_stmt_or_None, ipu_stmt_or_None)."""
        if isinstance(stmt, tirx.AttrStmt):
            if stmt.attr_key == "storage_scope":
                self.scopes[stmt.node] = str(stmt.value)
            # EVERY AttrStmt carries a body -- recurse and rebuild, or
            # the rest of the program vanishes from the walk
            mpu, ipu = self.run(stmt.body)
            if mpu is None and ipu is None:
                return None, None
            # ALWAYS rebuild: returning the original stmt would discard
            # the body's projection (hoisted allocs, MPU-only fills...)
            head = (stmt.node, stmt.attr_key, stmt.value)
            if mpu is not None and ipu is not None:
                return (tirx.AttrStmt(*head, mpu),
                        tirx.AttrStmt(*head, ipu))
            if mpu is not None:
                return tirx.AttrStmt(*head, mpu), None
            return None, tirx.AttrStmt(*head, ipu)

        if isinstance(stmt, tirx.AllocBuffer):
            self.scopes[stmt.buffer.data] = str(stmt.buffer.scope())
            self.decls.append(stmt)
            return None, None  # hoisted to before the branch by lower()

        if isinstance(stmt, tirx.DeclBuffer):
            # buffer-var/handle declarations: hoist alongside the
            # allocations (duplicating them in both is_mpu branches
            # breaks the codegen's SSA form)
            self.decls.append(stmt)
            return None, None

        # (no classic tirx.Allocate in this IR: allocations are
        # AllocBuffer declarations + storage_scope AttrStmts)

        if isinstance(stmt, tirx.SeqStmt):
            mpu, ipu = [], []
            for s in stmt.seq:
                sm, si = self.run(s)
                if sm is not None:
                    mpu.append(sm)
                if si is not None:
                    ipu.append(si)

            def _flatten(items):
                out = []
                for s in items:
                    if isinstance(s, tirx.SeqStmt):
                        out.extend(_flatten(s.seq))
                    else:
                        out.append(s)
                return out

            mpu, ipu = _flatten(mpu), _flatten(ipu)
            if len(mpu) == 1:
                mpu = mpu[0]
            else:
                mpu = tirx.SeqStmt(mpu) if mpu else None
            if len(ipu) == 1:
                ipu = ipu[0]
            else:
                ipu = tirx.SeqStmt(ipu) if ipu else None
            return mpu, ipu

        if isinstance(stmt, tirx.IfThenElse):
            mpu_t, ipu_t = self.run(stmt.then_case)
            mpu_e, ipu_e = (self.run(stmt.else_case) if stmt.else_case is not None
                            else (None, None))

            def _make_ite(cond, t_case, e_case):
                if t_case is not None:
                    return tirx.IfThenElse(cond, t_case, e_case)
                if e_case is not None:
                    return tirx.IfThenElse(tirx.Not(cond), e_case, None)
                return None

            mpu = _make_ite(stmt.condition, mpu_t, mpu_e)
            ipu = _make_ite(stmt.condition, ipu_t, ipu_e)
            return mpu, ipu

        if isinstance(stmt, tirx.For):
            mpu_b, ipu_b = self.run(stmt.body)
            mpu = tirx.For(stmt.loop_var, stmt.min, stmt.extent, stmt.kind,
                           mpu_b, stmt.thread_binding, stmt.annotations) if mpu_b is not None else None
            ipu = tirx.For(stmt.loop_var, stmt.min, stmt.extent, stmt.kind,
                           ipu_b, stmt.thread_binding, stmt.annotations) if ipu_b is not None else None
            return mpu, ipu

        if isinstance(stmt, tirx.Evaluate):
            name = _callee_name(stmt)
            if name == "__tl_mlu_spin":
                return stmt, stmt  # both paths: the launch-init warmout
            if name is not None and name.startswith("__sync_cluster"):
                return stmt, stmt  # the cluster rendezvous: both paths
            if name is not None and name.startswith("__sync"):
                # io/move/compute queue drains: the MPU owns no such
                # queues (the msda production protocol runs them on the
                # IPU path only)
                return None, stmt
            direction = _memcpy_direction(stmt)
            if direction in _MPU_MEMCPY_DIRS:
                return stmt, None  # SRAM<->GDRAM / SRAM2SRAM: MPU-only
            dst_var = _memcpy_dst_var(stmt)
            if (
                dst_var is not None
                and self.scope_of(dst_var) in _SHARED_SCOPES
                and direction != "NRAM2SRAM"
            ):
                return stmt, None  # SRAM fill: MPU-only
            if name in _SRAM_FILL_HELPERS:
                return stmt, None  # in-stream SRAM fill: MPU-only
            return None, stmt  # the business: IPU-only

        return None, stmt


def has_shared_fill(body: tirx.Stmt) -> bool:
    """True if the body allocates a shared-scope buffer (the staging
    target). The walk must descend through EVERY body-bearing node:
    AttrStmt/Allocate carry the buffer's consumers in their bodies, and
    the shared AllocBuffer typically sits inside them."""
    found = [False]

    def walk(stmt):
        if found[0]:
            return
        if isinstance(stmt, tirx.AllocBuffer):
            if str(stmt.buffer.scope()) in _SHARED_SCOPES:
                found[0] = True
                return
        if isinstance(stmt, tirx.AttrStmt) and stmt.attr_key == "storage_scope":
            if str(stmt.value) in _SHARED_SCOPES:
                found[0] = True
                return
        children = []
        if isinstance(stmt, tirx.SeqStmt):
            children = list(stmt.seq)
        elif isinstance(stmt, tirx.IfThenElse):
            children = [stmt.then_case] + ([stmt.else_case]
                                            if stmt.else_case is not None else [])
        elif hasattr(stmt, "body"):
            children = [stmt.body]
        for ch in children:
            walk(ch)

    walk(body)
    return found[0]


def _rename_mpu_loops(stmt, _ctr=[0]):
    """Clone every For loop variable in the MPU projection.

    MPU and IPU branches share the original PrimFunc's loop Vars; TVM's
    CodeGenC requires strict SSA Var identity across both branches of
    ``IfThenElse(__is_mpu(), mpu, ipu)`` (otherwise ``AllocVarID`` fails
    with ``dup <var>``). Loop bounds stay untouched.
    """
    if isinstance(stmt, tirx.For):
        _ctr[0] += 1
        nv = tirx.Var(f"{stmt.loop_var.name}_mpu_{_ctr[0]}",
                      stmt.loop_var.dtype)
        new_body = tirx.stmt_functor.substitute(
            stmt.body, {stmt.loop_var: nv})
        new_body = _rename_mpu_loops(new_body, _ctr)
        return tirx.For(nv, stmt.min, stmt.extent, stmt.kind, new_body,
                        stmt.thread_binding, stmt.annotations, stmt.step)
    if isinstance(stmt, tirx.SeqStmt):
        return tirx.SeqStmt([_rename_mpu_loops(s, _ctr) for s in stmt.seq])
    if isinstance(stmt, tirx.IfThenElse):
        return tirx.IfThenElse(
            stmt.condition,
            _rename_mpu_loops(stmt.then_case, _ctr),
            _rename_mpu_loops(stmt.else_case, _ctr)
            if stmt.else_case is not None else None,
        )
    if isinstance(stmt, tirx.AttrStmt):
        return tirx.AttrStmt(stmt.node, stmt.attr_key, stmt.value,
                             _rename_mpu_loops(stmt.body, _ctr))
    return stmt


def lower(body: tirx.Stmt, ipus_per_wave: int = _IPUS_PER_WAVE_DEFAULT) -> tirx.Stmt:
    """Project an SPMD kernel body into the MPU/IPU paths."""
    validate(body)
    proj = _Projection()
    mpu, ipu = proj.run(body)
    decls = proj.decls
    if mpu is None:
        # no MPU-role statement found: the body is IPU-only
        return _prepend(decls, ipu)
    if ipu is None:
        branch = tirx.IfThenElse(tirx.NE(tirx.call_extern("int32", "__is_mpu"),
                                         tirx.const(0, "int32")),
                                 mpu, tirx.Evaluate(0))
        return _prepend(decls, branch)
    # Under cnrtFuncTypeUnion1, each cluster invocation spawns its own
    # MPU + 4 IPUs regardless of grid dimensions or wave count, so the
    # MPU executes the exact same loop extents as the IPUs.
    mpu = _rename_mpu_loops(mpu)
    is_mpu = tirx.NE(tirx.call_extern("int32", "__is_mpu"), tirx.const(0, "int32"))
    return _prepend(decls, tirx.IfThenElse(is_mpu, mpu, ipu))


def _prepend(decls, stmt):
    """Re-attach the hoisted buffer declarations ahead of ``stmt``."""
    if not decls:
        return stmt
    return tirx.SeqStmt(list(decls) + [stmt])