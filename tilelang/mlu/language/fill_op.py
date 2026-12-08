"""MLU dialect of ``T.fill`` / ``T.clear`` with MPU-native SRAM ``__sramset``."""

from __future__ import annotations

from tvm import arith, tirx

from tilelang._typing import BufferLikeType
from tilelang.language.common import get_let_value, has_let_value
from tilelang.language.fill_op import clear as _common_clear
from tilelang.language.fill_op import fill as _common_fill

__all__ = ["clear", "fill"]

_SHARED_SCOPES = ("shared", "shared.dyn")
_SRAMSET_DTYPES = (
    "float32",
    "bfloat16",
    "float16",
    "int8",
    "uint8",
    "int16",
    "uint16",
    "int32",
    "uint32",
    "int64",
    "uint64",
)


def _sram_fill_call(
    buffer: BufferLikeType,
    value: int | float | tirx.PrimExpr,
) -> tuple[tirx.PrimExpr, tirx.PrimExpr]:
    """Build ``(__sramset(ptr, elem_count, typed_value), elem_count)`` for SRAM."""
    from tilelang.language import address_of

    analyzer = arith.Analyzer()
    if isinstance(buffer, tirx.Buffer):
        buf = buffer
        start_indices: list[tirx.PrimExpr] = [tirx.IntImm("int32", 0)] * len(buf.shape)
        extents: list[tirx.PrimExpr] = list(buf.shape)
    elif isinstance(buffer, tirx.BufferRegion):
        buf = buffer.buffer
        start_indices = [r.min for r in buffer.region]
        extents = [r.extent for r in buffer.region]
        multi_outer = False
        for dim_idx, (r, full_ext) in enumerate(zip(buffer.region, buf.shape)):
            is_full = analyzer.can_prove_equal(r.min, 0) and analyzer.can_prove_equal(
                r.extent, full_ext
            )
            if multi_outer and not is_full:
                raise ValueError(
                    f"MLU SRAM T.fill/T.clear requires a contiguous SRAM slice, "
                    f"but dim {dim_idx} is partial ({r.min}:{r.min + r.extent} vs {full_ext}) "
                    f"inside a multi-element outer dimension on {buf.name}."
                )
            if not analyzer.can_prove_equal(r.extent, 1):
                multi_outer = True
    else:
        raise TypeError(
            f"MLU SRAM T.fill/T.clear expects a Buffer or BufferRegion, got {type(buffer)}."
        )

    dtype_str = str(buf.dtype)
    if dtype_str not in _SRAMSET_DTYPES:
        raise ValueError(
            f"MLU __sramset does not support dtype {dtype_str!r} on {buf.name}."
        )

    elem_count: tirx.PrimExpr = tirx.IntImm("int32", 1)
    for ext in extents:
        elem_count = analyzer.simplify(elem_count * ext)

    if isinstance(value, tirx.PrimExpr):
        typed_val = (
            value if str(value.dtype) == dtype_str else tirx.Cast(buf.dtype, value)
        )
    elif dtype_str in ("bfloat16", "float16"):
        typed_val = tirx.Cast(buf.dtype, tirx.FloatImm("float32", float(value)))
    elif dtype_str == "float32":
        typed_val = tirx.FloatImm("float32", float(value))
    else:
        typed_val = tirx.IntImm(buf.dtype, int(value))

    ptr = address_of(
        buf[tuple(start_indices)] if len(start_indices) > 1 else buf[start_indices[0]]
    )
    call = tirx.call_extern("void", "__sramset", ptr, tirx.Cast("int32", elem_count), typed_val)
    return call, elem_count


def fill(
    buffer: BufferLikeType,
    value: int | float | tirx.PrimExpr,
    annotations: dict | None = None,
) -> tirx.PrimExpr | None:
    """Fill a buffer or slice with ``value``.

    For Cluster SRAM (``scope="shared"`` / ``"shared.dyn"``), emits MPU-native
    ``__sramset`` (hardware ``memset.sram.*``) projected onto the cluster MPU
    by ``LowerClusterStaging``; dynamic-length slices are automatically guarded
    with ``elem_count > 0`` to avoid zero-count SRAM faults. For NRAM / global
    buffers, delegates to common ``tilelang.language.fill_op.fill``.
    """
    target = get_let_value(buffer) if isinstance(buffer, tirx.Var) and has_let_value(buffer) else buffer
    buf = target.buffer if isinstance(target, (tirx.BufferRegion, tirx.BufferLoad)) else target
    if isinstance(buf, tirx.Buffer) and str(buf.scope()) in _SHARED_SCOPES:
        call, elem_count = _sram_fill_call(target, value)
        analyzer = arith.Analyzer()
        if analyzer.can_prove(elem_count > 0):
            return call
        import tvm.script.ir_builder.tir as tb_tir

        with tb_tir.If(elem_count > 0):
            with tb_tir.Then():
                tb_tir.evaluate(call)
        return None
    return _common_fill(buffer, value, annotations=annotations)


def clear(
    buffer: BufferLikeType,
    annotations: dict | None = None,
) -> tirx.PrimExpr | None:
    """Clear a buffer or contiguous SRAM slice to zero."""
    target = get_let_value(buffer) if isinstance(buffer, tirx.Var) and has_let_value(buffer) else buffer
    buf = target.buffer if isinstance(target, (tirx.BufferRegion, tirx.BufferLoad)) else target
    if isinstance(buf, tirx.Buffer) and str(buf.scope()) in _SHARED_SCOPES:
        return fill(target, 0, annotations=annotations)
    return _common_clear(buffer, annotations=annotations)
