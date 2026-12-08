"""MLU dialect of the atomic_add operator."""

from __future__ import annotations

from tvm import tirx

from tilelang.language.atomic import atomic_add as _common_atomic_add

__all__ = ["atomic_add"]


def atomic_add(
    dst,
    value,
    memory_order: str | None = None,
    return_prev: bool = False,
    *,
    sync: bool = True,
    annotations: dict | None = None,
):
    """Atomically add ``value`` into ``dst``.

    On MLU, ``sync=False`` lowers a float32 NRAM->GDRAM tile reduction to
    asynchronous ``atom.add.3d.reduce.async.gdram.nram.f32`` on the IO
    pipeline so it overlaps with NFU/SIMD compute. The caller must issue
    ``T.sync("io")`` (or ``T.sync_io_move_compute()``) before overwriting
    ``value`` or before returning from the kernel.
    """
    ann: dict = dict(annotations) if annotations is not None else {}
    if not sync and "mlu_sync" not in ann:
        ann["mlu_sync"] = tirx.IntImm("int32", 0)
    return _common_atomic_add(
        dst,
        value,
        memory_order=memory_order,
        return_prev=return_prev,
        annotations=ann or None,
    )
