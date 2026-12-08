"""MLU dialect of loop constructs (mirroring ``tilelang/ascend/language/loop.py``)."""

from __future__ import annotations

from typing import Any

from tvm import tirx
from tvm.tirx.script.builder import frame

from tilelang.language.loop import unroll as _common_unroll

__all__ = ["unroll"]


def unroll(
    start: tirx.PrimExpr,
    stop: tirx.PrimExpr | None = None,
    step: tirx.PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Unrolled For loop with optional BANG ``#pragma unroll N`` factor.

    When ``unroll_factor`` is provided, attaches ``"pragma_unroll_factor"`` so
    ``CodeGenBANG`` emits ``#pragma unroll N`` right before the C loop (instead
    of expanding the loop body in TIR).
    """
    if unroll_factor is not None:
        if isinstance(unroll_factor, bool) or not isinstance(unroll_factor, int) or unroll_factor <= 0:
            raise ValueError(f"unroll_factor must be a positive integer, got {unroll_factor!r}")
    ann: dict[str, Any] = dict(annotations) if annotations is not None else {}
    if unroll_factor is not None:
        ann.setdefault("pragma_unroll_factor", unroll_factor)
    return _common_unroll(start, stop, step, explicit=explicit, annotations=ann or None)
