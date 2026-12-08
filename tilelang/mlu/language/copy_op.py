"""MLU dialect of the copy operator."""

from __future__ import annotations

from typing import Any

from tvm import tirx

from tilelang._typing import BufferLikeType
from tilelang.language.copy_op import copy as _common_copy
from tilelang.language.copy_op import transpose as _common_transpose

__all__ = ["cluster_copy", "copy", "transpose"]


def _region_shape(buf: BufferLikeType) -> list:
    if isinstance(buf, tirx.Buffer):
        return list(buf.shape)
    if isinstance(buf, tirx.BufferRegion):
        return [r.extent for r in buf.region]
    if isinstance(buf, tirx.BufferLoad):
        return list(buf.buffer.shape)
    raise TypeError(f"Expected Buffer, BufferRegion, or BufferLoad, got {type(buf)}")


def _underlying_buffer(buf: BufferLikeType) -> tirx.Buffer:
    if isinstance(buf, tirx.Buffer):
        return buf
    if isinstance(buf, (tirx.BufferRegion, tirx.BufferLoad)):
        return buf.buffer
    raise TypeError(f"Expected Buffer, BufferRegion, or BufferLoad, got {type(buf)}")


def copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    coalesced_width: int | None = None,
    sync: bool = True,
    check_bounds: bool = True,
    pad_value: int | float | tirx.PrimExpr | None = None,
    io_stream: int | None = None,
    annotations: dict | None = None,
    loop_layout: Any | None = None,
):
    """Copy between memory regions.

    ``sync=False`` lowers a contiguous panel to ``__memcpy_async`` and
    returns before the DMA finishes. The caller must ``T.sync("io")``
    before reading a GDRAM load or overwriting its destination.
    ``sync=True`` keeps the current heuristic: a single-slot load stays
    ``__memcpy``, a ring slot stays async.

    ``io_stream`` selects a dedicated async IO queue (``0`` -> ``__memcpy_io0_async``,
    ``1`` -> ``__memcpy_io1_async``) for GDRAM<->NRAM/SRAM or GDRAM->WRAM copies
    (BANG C 101 §5.4.3.4: separate IO0 reads and IO1 writes to avoid read/write
    switch latency on mtp_592). Implies ``sync=False``.

    ``check_bounds=False`` skips the bounds-predicate safety guard in
    ``LowerMLUElementwise`` when the caller guarantees padded/in-bounds
    accesses on dynamic shapes that the symbolic prover cannot verify.

    ``pad_value`` (mirroring Ascend's ``T.copy(..., pad_value=...)``)
    automatically fills an on-chip NRAM or Cluster SRAM destination buffer
    with ``pad_value`` before loading a partial leading-row region (guarded
    by ``region_rows < full_rows`` so full tiles pay zero overhead):

    - NRAM (``local`` / ``local.fragment``): fills ``dst_buf`` via ``T.fill``
      and drains the compute queue before DMA.
    - Cluster SRAM (``shared`` / ``shared.dyn``): emits MPU-native
      ``__sramset`` (``memset.sram.*``) on the tail rows ``[part_ext:full_ext]``
      (or whole buffer if ``part_min != 0``), projected onto the cluster MPU
      alongside the ``GDRAM2SRAM`` load.
    """
    if io_stream not in (None, 0, 1):
        raise ValueError(f"MLU T.copy io_stream must be None, 0, or 1, got {io_stream!r}.")

    if pad_value is not None:
        import tvm.script.ir_builder.tir as tb_tir
        from tilelang.language.fill_op import fill as _common_fill
        from .sync import sync as _sync

        dst_buf = _underlying_buffer(dst)
        dst_scope = str(dst_buf.scope())
        if dst_scope in ("local", "local.fragment"):
            if isinstance(dst, tirx.BufferRegion) and len(dst.region) >= 1:
                part_ext = dst.region[0].extent
                full_ext = dst_buf.shape[0]
                with tb_tir.If(part_ext < full_ext):
                    with tb_tir.Then():
                        tb_tir.evaluate(_common_fill(dst_buf, pad_value))
                        tb_tir.evaluate(_sync("compute"))
            else:
                tb_tir.evaluate(_common_fill(dst_buf, pad_value))
                tb_tir.evaluate(_sync("compute"))
        elif dst_scope in ("shared", "shared.dyn"):
            from tvm import arith
            from .fill_op import _sram_fill_call

            if isinstance(dst, tirx.BufferRegion) and len(dst.region) >= 1:
                part_min = dst.region[0].min
                part_ext = dst.region[0].extent
                full_ext = dst_buf.shape[0]
                analyzer = arith.Analyzer()
                with tb_tir.If(part_ext < full_ext):
                    with tb_tir.Then():
                        if analyzer.can_prove_equal(part_min, 0):
                            tail_ranges = [slice(part_ext, full_ext)] + [
                                slice(None) for _ in range(len(dst_buf.shape) - 1)
                            ]
                            tail_region = (
                                dst_buf[tuple(tail_ranges)]
                                if len(tail_ranges) > 1
                                else dst_buf[tail_ranges[0]]
                            )
                            sram_call, _ = _sram_fill_call(tail_region, pad_value)
                        else:
                            sram_call, _ = _sram_fill_call(dst_buf, pad_value)
                        tb_tir.evaluate(sram_call)
            else:
                sram_call, _ = _sram_fill_call(dst_buf, pad_value)
                tb_tir.evaluate(sram_call)
        else:
            raise ValueError(
                f"MLU T.copy(..., pad_value=...) requires an NRAM or Cluster SRAM "
                f"destination buffer, got scope={dst_scope!r} for {dst_buf.name}."
            )

    ann: dict = dict(annotations) if annotations is not None else {}
    effective_sync = sync and (io_stream is None)
    if "mlu_sync" not in ann and (not effective_sync or not check_bounds or io_stream is not None):
        flags = (1 if effective_sync else 0) | (0 if check_bounds else 2)
        if io_stream is not None:
            flags |= 4 | (8 if io_stream == 1 else 0)
        ann["mlu_sync"] = tirx.IntImm("int32", flags)
    return _common_copy(
        src,
        dst,
        coalesced_width=coalesced_width,
        annotations=ann or None,
        loop_layout=loop_layout,
    )


def cluster_copy(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    cores_per_cluster: int = 4,
    sync: bool = True,
    check_bounds: bool = False,
    annotations: dict | None = None,
):
    """4-IPU partitioned copy between Cluster SRAM and IPU-private NRAM.

    MLU's counterpart to Ascend 950's ``T.dual_copy``: given a cluster-shared
    SRAM buffer of shape ``(4 * M, *rest)`` and an IPU-private NRAM fragment of
    shape ``(M, *rest)`` (in either ``SRAM -> NRAM`` or ``NRAM -> SRAM``
    direction), automatically slices axis 0 by ``[ipu_id * M : (ipu_id + 1) * M]``
    so callers do not manually compute per-IPU SRAM offsets.
    """
    from tvm import arith
    from .task import ipu_id as _ipu_id

    src_buf = _underlying_buffer(src)
    dst_buf = _underlying_buffer(dst)
    src_scope, dst_scope = src_buf.scope(), dst_buf.scope()
    src_shape, dst_shape = _region_shape(src), _region_shape(dst)
    if len(src_shape) != len(dst_shape) or len(src_shape) == 0:
        raise ValueError(
            f"T.cluster_copy requires matching non-empty ranks, got {src_shape} vs {dst_shape}."
        )
    analyzer = arith.Analyzer()
    for d in range(1, len(src_shape)):
        if not analyzer.can_prove_equal(src_shape[d], dst_shape[d]):
            raise ValueError(
                f"T.cluster_copy trailing dim {d} mismatch: {src_shape} vs {dst_shape}."
            )

    def _slice_axis0(buf: tirx.Buffer, start: tirx.PrimExpr, extent: tirx.PrimExpr):
        ranges = [slice(start, start + extent)] + [slice(None)] * (len(buf.shape) - 1)
        return buf[tuple(ranges)] if len(ranges) > 1 else buf[ranges[0]]

    ipu = _ipu_id(cores_per_cluster)
    if src_scope in ("shared", "shared.dyn") and dst_scope in ("local", "local.fragment"):
        if not isinstance(src, tirx.Buffer):
            raise TypeError("T.cluster_copy SRAM source must be a whole Buffer.")
        chunk = dst_shape[0]
        if not analyzer.can_prove_equal(src_shape[0], chunk * cores_per_cluster):
            raise ValueError(
                f"T.cluster_copy requires SRAM dim 0 == {cores_per_cluster} * NRAM dim 0, "
                f"got SRAM={src_shape} vs NRAM={dst_shape}."
            )
        sliced_src = _slice_axis0(src, ipu * chunk, chunk)
        return copy(
            sliced_src,
            dst,
            sync=sync,
            check_bounds=check_bounds,
            annotations=annotations,
        )
    if src_scope in ("local", "local.fragment") and dst_scope in ("shared", "shared.dyn"):
        if not isinstance(dst, tirx.Buffer):
            raise TypeError("T.cluster_copy SRAM destination must be a whole Buffer.")
        chunk = src_shape[0]
        if not analyzer.can_prove_equal(dst_shape[0], chunk * cores_per_cluster):
            raise ValueError(
                f"T.cluster_copy requires SRAM dim 0 == {cores_per_cluster} * NRAM dim 0, "
                f"got NRAM={src_shape} vs SRAM={dst_shape}."
            )
        sliced_dst = _slice_axis0(dst, ipu * chunk, chunk)
        return copy(
            src,
            sliced_dst,
            sync=sync,
            check_bounds=check_bounds,
            annotations=annotations,
        )
    raise ValueError(
        f"T.cluster_copy requires one SRAM ('shared') and one NRAM ('local'/'local.fragment') "
        f"buffer, got src={src_scope!r}, dst={dst_scope!r}."
    )


def transpose(
    src: BufferLikeType,
    dst: BufferLikeType,
    *,
    sync: bool = True,
    annotations: dict | None = None,
):
    """Transpose a 2D buffer: ``dst[j, i] = src[i, j]``.

    ``sync=True`` (default) delegates to the standard ``tl.tileop.transpose``
    lowering (``__bang_transpose`` on NRAM or async MOVE ``trans.tiling`` from
    SRAM). ``sync=False`` lowers a 2D b16 NRAM->NRAM transpose (``M, N % 32 == 0``)
    to asynchronous ``trans.tiling.async.nram.nram.b16`` on the MOVE queue so
    it overlaps with NFU compute; synchronize with ``T.sync("move")`` or
    ``T.sync_io_move_compute`` before reading ``dst``.
    """
    if not sync:
        from tilelang.language import address_of

        src_buf = getattr(src, "buffer", src)
        dst_buf = getattr(dst, "buffer", dst)
        if str(getattr(src_buf, "dtype", "")) not in ("bfloat16", "float16"):
            raise ValueError("T.transpose(..., sync=False) requires bfloat16/float16 src")
        if str(getattr(dst_buf, "dtype", "")) != str(getattr(src_buf, "dtype", "")):
            raise ValueError("T.transpose(..., sync=False) requires matching src/dst dtype")
        shape = getattr(src_buf, "shape", None)
        dshape = getattr(dst_buf, "shape", None)
        if shape is None or dshape is None or len(shape) != 2 or len(dshape) != 2:
            raise ValueError("T.transpose(..., sync=False) requires 2D NRAM buffers")
        m, n = int(shape[0]), int(shape[1])
        if int(dshape[0]) != n or int(dshape[1]) != m or m % 32 != 0 or n % 32 != 0:
            raise ValueError(
                f"T.transpose(..., sync=False) requires dst shape ({n}, {m}) and dims % 32 == 0"
            )
        return tirx.call_extern(
            "void",
            "__tl_mlu_trans_nram_to_nram_b16",
            address_of(dst[0, 0]),
            address_of(src[0, 0]),
            m,
            n,
        )
    return _common_transpose(src, dst, annotations=annotations)
