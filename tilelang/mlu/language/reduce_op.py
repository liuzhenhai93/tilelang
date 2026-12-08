"""MLU dialect of reduce operators with full-tensor ``dim=None`` support.

Extends :mod:`tilelang.language.reduce_op` so ``T.reduce_max``,
``T.reduce_min``, and ``T.reduce_sum`` accept ``dim=None`` to reduce an entire
contiguous NRAM buffer into a 1-element scalar buffer in a single hardware call
(``__tl_mlu_reduce_all_max`` -> ``__bang_argmax``, ``__tl_mlu_reduce_min`` ->
``__bang_minpool``, ``__tl_mlu_reduce_sum`` -> ``__bang_sum``), eliminating
manual 2-stage intermediate buffers such as ``col_max`` / ``col_max2``.
"""

from __future__ import annotations

from tvm import arith, tirx

from tilelang.language.common import address_of, evaluate
from tilelang.language.reduce_op import (
    _legalize_dim,
    reduce as _common_reduce,
)
from tilelang.utils.language import _get_buffer, retrieve_shape

__all__ = ["reduce", "reduce_max", "reduce_min", "reduce_sum"]

_PRIVATE_SCOPES = ("local", "local.fragment")
_ALL_REDUCE_HELPERS: dict[tuple[str, str], str] = {
    ("max", "float32"): "__tl_mlu_reduce_all_max",
    ("max", "bfloat16"): "__tl_mlu_reduce_max_bf16",
    ("max", "float16"): "__tl_mlu_reduce_max_f16",
    ("min", "float32"): "__tl_mlu_reduce_min",
    ("min", "bfloat16"): "__tl_mlu_reduce_min_bf16",
    ("min", "float16"): "__tl_mlu_reduce_min_f16",
    ("sum", "float32"): "__tl_mlu_reduce_sum",
    ("sum", "bfloat16"): "__tl_mlu_reduce_sum_bf16",
    ("sum", "float16"): "__tl_mlu_reduce_sum_f16",
}


def _emit_full_reduce(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    reduce_type: str,
    clear: bool,
) -> None:
    """Emit a single-call full-buffer NRAM reduction into a 1-element NRAM output."""
    src_buf = _get_buffer(buffer)
    dst_buf = _get_buffer(out)
    if str(src_buf.scope()) not in _PRIVATE_SCOPES or str(dst_buf.scope()) not in _PRIVATE_SCOPES:
        raise ValueError(
            f"MLU full-tensor T.reduce_{reduce_type}(dim=None) requires NRAM buffers, "
            f"got src={src_buf.scope()!r}, out={dst_buf.scope()!r}."
        )
    dtype_str = str(src_buf.dtype)
    if str(dst_buf.dtype) != dtype_str:
        raise ValueError(
            f"MLU full-tensor T.reduce_{reduce_type}(dim=None) requires matching dtypes, "
            f"got src={dtype_str!r}, out={dst_buf.dtype!r}."
        )
    helper = _ALL_REDUCE_HELPERS.get((reduce_type, dtype_str))
    if helper is None:
        raise ValueError(
            f"MLU full-tensor T.reduce_{reduce_type}(dim=None) does not support dtype {dtype_str!r}."
        )
    analyzer = arith.Analyzer()
    out_shape = retrieve_shape(out)
    out_elems = 1
    for ext in out_shape:
        if not isinstance(ext, (int, tirx.IntImm)):
            raise ValueError(f"MLU full-tensor reduce output must have static 1-element shape, got {out_shape}.")
        out_elems *= int(ext)
    if out_elems != 1:
        raise ValueError(
            f"MLU full-tensor T.reduce_{reduce_type}(dim=None) expects a 1-element output buffer, got shape {out_shape}."
        )

    if isinstance(buffer, tirx.Buffer):
        src_start = [tirx.IntImm("int32", 0)] * len(src_buf.shape)
        extents = list(src_buf.shape)
    elif isinstance(buffer, tirx.BufferRegion):
        src_start = [r.min for r in buffer.region]
        extents = [r.extent for r in buffer.region]
    else:
        raise TypeError(f"Expected Buffer or BufferRegion for reduce input, got {type(buffer)}.")

    total: tirx.PrimExpr = tirx.IntImm("int32", 1)
    for ext in extents:
        total = analyzer.simplify(total * ext)
    if isinstance(total, tirx.IntImm):
        n = int(total.value)
        if n <= 0 or n % 64 != 0:
            raise ValueError(
                f"MLU full-tensor T.reduce_{reduce_type}(dim=None) requires element count > 0 and % 64 == 0, got {n}."
            )
        if reduce_type == "min" and dtype_str == "float32" and n >= 65536:
            raise ValueError(
                f"MLU full-tensor T.reduce_min(dim=None) on float32 requires count < 65536 (minpool limit), got {n}."
            )

    if isinstance(out, tirx.Buffer):
        dst_start = [tirx.IntImm("int32", 0)] * len(dst_buf.shape)
    elif isinstance(out, tirx.BufferRegion):
        dst_start = [r.min for r in out.region]
    else:
        raise TypeError(f"Expected Buffer or BufferRegion for reduce output, got {type(out)}.")

    src_ptr = address_of(src_buf[tuple(src_start)] if len(src_start) > 1 else src_buf[src_start[0]])
    dst_ptr = address_of(dst_buf[tuple(dst_start)] if len(dst_start) > 1 else dst_buf[dst_start[0]])
    evaluate(
        tirx.call_extern(
            "void",
            helper,
            dst_ptr,
            src_ptr,
            tirx.Cast("int32", total),
            tirx.IntImm("int32", 1 if clear else 0),
        )
    )


def reduce(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    reduce_type: str,
    dim: int | None,
    clear: bool,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """MLU reduce: ``dim=None`` reduces the entire contiguous NRAM buffer into 1 scalar."""
    if dim is None:
        if batch != 1:
            raise ValueError(f"MLU full-tensor reduce(dim=None) requires batch=1, got {batch}.")
        _emit_full_reduce(buffer, out, reduce_type, clear)
        return
    _common_reduce(buffer, out, reduce_type, dim, clear, batch=batch, annotations=annotations)


def reduce_max(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int | None = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Reduce max along ``dim``, or over the entire NRAM buffer when ``dim=None``."""
    if dim is None:
        reduce(buffer, out, "max", None, clear, batch=batch, annotations=annotations)
        return
    reduce(buffer, out, "max", _legalize_dim(buffer, dim), clear, batch=batch, annotations=annotations)


def reduce_min(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int | None = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Reduce min along ``dim``, or over the entire NRAM buffer when ``dim=None``."""
    if dim is None:
        reduce(buffer, out, "min", None, clear, batch=batch, annotations=annotations)
        return
    reduce(buffer, out, "min", _legalize_dim(buffer, dim), clear, batch=batch, annotations=annotations)


def reduce_sum(
    buffer: tirx.Buffer,
    out: tirx.Buffer,
    dim: int | None = -1,
    clear: bool = True,
    batch: int = 1,
    annotations: dict | None = None,
) -> None:
    """Reduce sum along ``dim``, or over the entire NRAM buffer when ``dim=None``."""
    if dim is None:
        reduce(buffer, out, "sum", None, clear, batch=batch, annotations=annotations)
        return
    reduce(buffer, out, "sum", _legalize_dim(buffer, dim), clear, batch=batch, annotations=annotations)
