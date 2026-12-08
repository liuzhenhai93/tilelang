"""MLU dialect ``T.print`` and ``T.device_assert``.

MLU kernels execute one scalar control thread per IPU task (identified by
``taskId``) rather than CUDA warps.  ``T.print`` wraps BANG ``__bang_printf``
with an optional ``task_id`` filter (defaulting to ``0`` so 32-IPU launches do
not flood stdout) and a ``max_elems`` cap for on-chip NRAM / global buffers.
``T.device_assert`` lowers through ``tl.device_assert[_with_msg]`` to BANG C
``assert()`` + diagnostic ``__bang_printf``.
"""

from __future__ import annotations

from typing import Any

from tvm import tirx

__all__ = ["device_assert", "print"]

_BUF_PRINT_HELPERS: dict[str, str] = {
    "float32": "__tl_mlu_print_buf_f32",
    "bfloat16": "__tl_mlu_print_buf_bf16",
    "float16": "__tl_mlu_print_buf_f16",
    "int32": "__tl_mlu_print_buf_i32",
}


def print(  # noqa: A001
    obj: Any = None,
    msg: str = "",
    task_id: int | None = 0,
    max_elems: int = 16,
) -> tirx.PrimExpr:
    """Print a message, scalar expression, or NRAM/global buffer on MLU.

    Args:
        obj: ``tirx.Buffer``, ``tirx.BufferRegion``, ``tirx.PrimExpr``, Python
            number, or ``None`` for a message-only print.
        msg: Optional label printed before the value(s).
        task_id: Only print on the IPU with ``taskId == task_id`` (default ``0``).
            Pass ``None`` (or ``-1``) to print from every IPU task.
        max_elems: Maximum number of elements printed when ``obj`` is a buffer
            (default ``16``; pass ``<= 0`` to print all elements).
    """
    tid = tirx.IntImm("int32", -1 if task_id is None else int(task_id))

    if obj is None:
        return tirx.call_extern("void", "__tl_mlu_print_msg", tid, msg)

    if isinstance(obj, (tirx.Buffer, tirx.BufferRegion)):
        if isinstance(obj, tirx.Buffer):
            buf = obj
            starts = [tirx.IntImm("int32", 0) for _ in buf.shape]
            extents = list(buf.shape)
        else:
            buf = obj.buffer
            starts = [r.min for r in obj.region]
            extents = [r.extent for r in obj.region]

        scope = buf.scope()
        if scope in ("shared", "shared.dyn", "local.wram"):
            raise ValueError(
                f"T.print: unsupported buffer scope '{scope}' on MLU. "
                "Copy the SRAM/WRAM buffer to an NRAM fragment or global tensor before printing."
            )

        dtype_str = str(buf.dtype)
        helper = _BUF_PRINT_HELPERS.get(dtype_str)
        if helper is None:
            raise ValueError(
                f"T.print: unsupported buffer dtype '{dtype_str}' on MLU; "
                f"supported dtypes are {tuple(_BUF_PRINT_HELPERS)}."
            )

        numel: tirx.PrimExpr = tirx.IntImm("int32", 1)
        for ext in extents:
            numel = numel * tirx.Cast("int32", ext)

        label = msg or f"buffer<{buf.name}, {dtype_str}>"
        ptr = tirx.call_intrin(
            "handle", "tirx.address_of", tirx.BufferLoad(buf, starts)
        )
        return tirx.call_extern(
            "void",
            helper,
            tid,
            label,
            ptr,
            numel,
            tirx.IntImm("int32", int(max_elems)),
        )

    if isinstance(obj, bool):
        expr: tirx.PrimExpr = tirx.IntImm("int32", int(obj))
    elif isinstance(obj, int):
        expr = tirx.IntImm("int32", obj)
    elif isinstance(obj, float):
        expr = tirx.FloatImm("float32", obj)
    elif isinstance(obj, tirx.PrimExpr):
        expr = obj
    else:
        raise ValueError(
            f"T.print: unexpected type {type(obj).__name__}. "
            "Supported types are tirx.Buffer, tirx.BufferRegion, tirx.PrimExpr, "
            "int/float/bool, and None."
        )

    label = msg or f"expr<{expr}>"
    dtype_str = str(expr.dtype)
    if dtype_str.startswith(("float", "bfloat")):
        return tirx.call_extern(
            "void", "__tl_mlu_print_f32", tid, label, tirx.Cast("float32", expr)
        )
    if dtype_str in ("int64", "uint64"):
        return tirx.call_extern(
            "void", "__tl_mlu_print_i64", tid, label, tirx.Cast("int64", expr)
        )
    return tirx.call_extern(
        "void", "__tl_mlu_print_i32", tid, label, tirx.Cast("int32", expr)
    )


def device_assert(condition: tirx.PrimExpr, msg: str = "") -> tirx.PrimExpr:
    """Device-side assertion for MLU kernels.

    Lowers through ``tl.device_assert`` / ``tl.device_assert_with_msg`` to
    BANG C ``assert()`` (plus a ``__bang_printf`` diagnostic when ``msg`` is
    provided).
    """
    if msg:
        return tirx.call_intrin(
            "void", tirx.op.Op.get("tl.device_assert_with_msg"), condition, msg
        )
    return tirx.call_intrin("void", tirx.op.Op.get("tl.device_assert"), condition)
