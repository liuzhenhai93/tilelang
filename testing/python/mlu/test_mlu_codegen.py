"""Hardware-free unit tests for the MLU590 TileLang backend.

Covers target normalization, IR lowering, BANG C codegen assertions (integer
vs float min/max, 10-arg/13-arg NRAM GEMM, global GEMM M<=64 guard, atomics),
and explicit rejection of unsupported launch annotations.
"""

from __future__ import annotations

import pytest
import tilelang
import tilelang.mlu.language as T
from tilelang.backend.target import determine_target


def test_mlu590_target_normalization() -> None:
    """mlu590 and mtp_592 aliases normalize to kind='mlu' with mtp_592 attrs."""
    for alias in ("mlu590", "mtp_592"):
        target = determine_target(alias, return_object=True)
        assert target.kind.name == "mlu"
        assert str(target.attrs["mcpu"]) == "mtp_592"
        assert int(target.attrs["bang_arch"]) == 592
        assert int(target.attrs["core_dim"]) == 4


def test_unsupported_threads_rejected() -> None:
    """Explicit threads= launch annotation must be rejected on MLU."""
    import tilelang.language as TL

    @TL.prim_func
    def bad_kernel(A: TL.Tensor((64,), "float32")):
        with TL.Kernel(1, threads=64) as bx:
            A[bx] = 0.0

    with pytest.raises(Exception):
        tilelang.lower(bad_kernel, target="mlu590")


def test_global_gemm_m_over_64_rejected() -> None:
    """Global-operand T.gemm must reject M > 64 to prevent a_nram[64*64] overflow."""

    @T.prim_func
    def big_m_gemm(
        A: T.Tensor((128, 64), "float32"),
        B: T.Tensor((64, 64), "float32"),
        C: T.Tensor((128, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                T.gemm(A[0:128, :], B, C[0:128, :], clear_accum=True)

    with pytest.raises(ValueError, match="M <= 64"):
        tilelang.lower(big_m_gemm, target="mlu590")


def test_int_and_float_minmax_codegen() -> None:
    """Integer min/max must not emit fmaxf/fminf; float32 min/max uses fmaxf/fminf."""

    @T.prim_func
    def minmax_kernel(
        I_in: T.Tensor((64,), "int32"),
        I_out: T.Tensor((64,), "int32"),
        F_in: T.Tensor((64,), "float32"),
        F_out: T.Tensor((64,), "float32"),
        limit: T.int32,
    ):
        with T.Kernel(1) as bx:
            bound = T.min(T.max(limit, 0), 64)
            for i in T.serial(bound):
                I_out[i] = T.max(I_in[i], 0) + T.min(I_in[i], 100)
                F_out[i] = T.max(F_in[i], 0.0) + T.min(F_in[i], 1.0)

    artifact = tilelang.lower(minmax_kernel, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "fmaxf(" in src
    assert "fminf(" in src
    assert "fmaxf(limit" not in src
    assert "fminf(" in src and "I_in[" in src
    assert "fmaxf(I_in[" not in src


def test_nram_gemm_bf16_lean_and_full_codegen() -> None:
    """10-arg (trans_B=True) and 13-arg (trans_B=False) NRAM GEMM emit matching helpers."""

    @T.prim_func
    def mixed_gemm(
        A: T.Tensor((64, 64), "bfloat16"),
        B1: T.Tensor((64, 64), "bfloat16"),
        B2: T.Tensor((64, 64), "bfloat16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((64, 64), "bfloat16")
                b1 = T.alloc_fragment((64, 64), "bfloat16")
                b2 = T.alloc_fragment((64, 64), "bfloat16")
                c = T.alloc_fragment((64, 64), "float32")
                T.copy(A, a)
                T.copy(B1, b1)
                T.copy(B2, b2)
                T.gemm(a, b1, c, transpose_B=True, clear_accum=True)
                T.gemm(a, b2, c, transpose_B=False, clear_accum=False)
                T.copy(c, C)

    artifact = tilelang.lower(mixed_gemm, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "__tl_mlu_nram_gemm_bf16_task_lean(" in src
    assert "__tl_mlu_nram_gemm_bf16_task(" in src
    assert "(taskIdX / 4)" not in src


def test_nram_gemm_f32_full_13arg_codegen() -> None:
    """f32 trans_B=False NRAM GEMM emits a matching 13-arg helper signature."""

    @T.prim_func
    def f32_nram_gemm(
        A: T.Tensor((64, 64), "float32"),
        B: T.Tensor((64, 64), "float32"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((64, 64), "float32")
                b = T.alloc_fragment((64, 64), "float32")
                c = T.alloc_fragment((64, 64), "float32")
                T.copy(A, a)
                T.copy(B, b)
                T.gemm(a, b, c, transpose_B=False, clear_accum=True)
                T.copy(c, C)

    artifact = tilelang.lower(f32_nram_gemm, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "void __tl_mlu_nram_gemm_task(" in src
    assert "__nram__ float* a_panel" in src
    # Without explicit T.sync("io"), GDRAM->NRAM loads in the kernel body
    # must stay synchronous.
    body = src.split("__mlu_global__ void f32_nram_gemm_kernel")[-1]
    assert "__memcpy_async(" not in body
    assert "__memcpy(" in body


def test_atomic_add_codegen() -> None:
    """GDRAM atomic_add lowers to __bang_atomic_reduce_add."""

    @T.prim_func
    def atomic_kernel(
        Src: T.Tensor((64,), "float32"),
        Dst: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                buf = T.alloc_fragment((64,), "float32")
                T.copy(Src, buf)
                T.atomic_add(Dst[0:64], buf)

    artifact = tilelang.lower(atomic_kernel, target="mlu590", enable_device_compile=False)
    assert "__bang_atomic_reduce_add(" in artifact.kernel_source


def test_mlu_nram_gemm_variadic_arity() -> None:
    """tl.mlu_nram_gemm is registered as variadic (-1) for 10-arg and 13-arg forms."""
    from tvm import ir

    op = ir.Op.get("tl.mlu_nram_gemm")
    assert op.num_inputs == -1


def test_backend_hoist_shared_without_env() -> None:
    """_hoist_shared_to_file_scope always hoists __mlu_shared__ to file scope."""
    from tilelang.mlu.backend import _hoist_shared_to_file_scope

    sample = (
        "#include <mlu.h>\n"
        "__mlu_global__ void k() {\n"
        "  __mlu_shared__ float sbuf[64];\n"
        "}\n"
    )
    hoisted = _hoist_shared_to_file_scope(sample)
    assert hoisted.index("__mlu_shared__ float sbuf[64];") < hoisted.index("__mlu_global__")


def test_transpose_and_reduce_codegen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dense 2D f32 max defaults to fast reduce2d; TL_MLU_REDUCE2D=0 restores row helper."""

    @T.prim_func
    def trans_reduce(
        X: T.Tensor((64, 64), "float32"),
        Y: T.Tensor((64, 64), "float32"),
        RowMax: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "float32")
            b = T.alloc_fragment((64, 64), "float32")
            m = T.alloc_fragment((64,), "float32")
            T.copy(X, a)
            T.transpose(a, b)
            T.reduce_max(b, m, dim=1, clear=True)
            T.copy(b, Y)
            T.copy(m, RowMax)

    monkeypatch.delenv("TL_MLU_REDUCE2D", raising=False)
    src = tilelang.lower(trans_reduce, target="mlu590", enable_device_compile=False).kernel_source
    assert "__bang_transpose(" in src
    assert "__tl_mlu_reduce2d_max(" in src
    assert "__tl_mlu_pool_max(" in src

    monkeypatch.setenv("TL_MLU_REDUCE2D", "0")
    src_off = tilelang.lower(
        trans_reduce, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "__tl_mlu_reduce_max(" in src_off


def test_reduce_row_peel_non_aligned_codegen() -> None:
    """Non-64-aligned rows peel a vector prefix then a scalar tail (extent, not end)."""

    @T.prim_func
    def reduce_peel(
        X: T.Tensor((32, 80), "float32"),
        RowMin: T.Tensor((32,), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((32, 80), "float32")
            m = T.alloc_fragment((32,), "float32")
            T.copy(X, a)
            T.reduce_min(a, m, dim=1, clear=True)
            T.copy(m, RowMin)

    src = tilelang.lower(reduce_peel, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_reduce_min(" in src
    assert ", 64, 1)" in src or ", 64, 1);" in src
    assert "rv < 80" in src


def test_reduce_min_and_lowp_row_codegen() -> None:
    """f32 min and bf16/f16 row reduces lower to typed BANG pool/sum helpers."""

    @T.prim_func
    def reduce_f32_min(
        X: T.Tensor((64, 64), "float32"),
        RowMin: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "float32")
            m = T.alloc_fragment((64,), "float32")
            T.copy(X, a)
            T.reduce_min(a, m, dim=1, clear=True)
            T.copy(m, RowMin)

    @T.prim_func
    def reduce_bf16(
        X: T.Tensor((64, 64), "bfloat16"),
        RowMax: T.Tensor((64,), "bfloat16"),
        RowSum: T.Tensor((64,), "bfloat16"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "bfloat16")
            mx = T.alloc_fragment((64,), "bfloat16")
            sm = T.alloc_fragment((64,), "bfloat16")
            T.copy(X, a)
            T.reduce_max(a, mx, dim=1, clear=True)
            T.reduce_sum(a, sm, dim=1, clear=True)
            T.copy(mx, RowMax)
            T.copy(sm, RowSum)

    @T.prim_func
    def reduce_f16(
        X: T.Tensor((64, 64), "float16"),
        RowMin: T.Tensor((64,), "float16"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "float16")
            m = T.alloc_fragment((64,), "float16")
            T.copy(X, a)
            T.reduce_min(a, m, dim=1, clear=True)
            T.copy(m, RowMin)

    f32 = tilelang.lower(reduce_f32_min, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_reduce_min(" in f32
    assert "__bang_minpool(" in f32

    bf16 = tilelang.lower(reduce_bf16, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_reduce_max_bf16(" in bf16
    assert "__tl_mlu_reduce_sum_bf16(" in bf16

    f16 = tilelang.lower(reduce_f16, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_reduce_min_f16(" in f16
    assert "__bang_minpool(" in f16


def test_reduce2d_lowp_panel_codegen(monkeypatch: pytest.MonkeyPatch) -> None:
    """TL_MLU_REDUCE2D selects typed bf16/f16 panel helpers for dim=1 reduces."""
    monkeypatch.setenv("TL_MLU_REDUCE2D", "1")

    @T.prim_func
    def reduce_bf16_panel(
        X: T.Tensor((32, 64), "bfloat16"),
        RowMax: T.Tensor((32,), "bfloat16"),
        RowMin: T.Tensor((32,), "bfloat16"),
        RowSum: T.Tensor((32,), "bfloat16"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((32, 64), "bfloat16")
            mx = T.alloc_fragment((32,), "bfloat16")
            mn = T.alloc_fragment((32,), "bfloat16")
            sm = T.alloc_fragment((32,), "bfloat16")
            T.copy(X, a)
            T.reduce_max(a, mx, dim=1, clear=True)
            T.reduce_min(a, mn, dim=1, clear=True)
            T.reduce_sum(a, sm, dim=1, clear=True)
            T.copy(mx, RowMax)
            T.copy(mn, RowMin)
            T.copy(sm, RowSum)

    @T.prim_func
    def reduce_f16_panel(
        X: T.Tensor((32, 64), "float16"),
        RowMax: T.Tensor((32,), "float16"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((32, 64), "float16")
            mx = T.alloc_fragment((32,), "float16")
            T.copy(X, a)
            T.reduce_max(a, mx, dim=1, clear=True)
            T.copy(mx, RowMax)

    bf16 = tilelang.lower(reduce_bf16_panel, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_reduce2d_max_bf16(" in bf16
    assert "__tl_mlu_reduce2d_min_bf16(" in bf16
    assert "__tl_mlu_reduce2d_sum_bf16(" in bf16

    f16 = tilelang.lower(reduce_f16_panel, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_reduce2d_max_f16(" in f16


def test_special_float_imms_and_pow_codegen() -> None:
    """bf16 -inf/nan literals and f16 T.pow lower through float32 casts."""

    @T.prim_func
    def special_math(
        A: T.Tensor((64,), "float16"),
        B: T.Tensor((64,), "float16"),
        OutF16: T.Tensor((64,), "float16"),
        OutBf16: T.Tensor((64,), "bfloat16"),
    ):
        with T.Kernel(1) as bx:
            for i in T.serial(64):
                OutF16[i] = T.pow(A[i], B[i])
                OutBf16[i] = T.if_then_else(
                    i == 0,
                    T.bfloat16(-float("inf")),
                    T.bfloat16(float("nan")),
                )

    artifact = tilelang.lower(special_math, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "__float2bfloat16((-1.0f/0.0f))" in src
    assert "__float2bfloat16((0.0f/0.0f))" in src
    assert "__float2half(powf(__half2float(" in src


def test_conv_matmul_1d_wram_and_slice() -> None:
    """T.conv.matmul handles 1D WRAM buffers and f32 BufferRegion slices."""

    @T.prim_func
    def conv_slice(
        A: T.Tensor((64, 64), "float32"),
        W: T.Tensor((64, 64), "bfloat16"),
        C: T.Tensor((32, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "float32")
            w_nram = T.alloc_fragment((64, 64), "bfloat16")
            w_wram = T.alloc_wram((64 * 64,), "bfloat16")
            c = T.alloc_fragment((32, 64), "float32")
            T.copy(A, a)
            T.copy(W, w_nram)
            T.conv.reshape_filter(w_wram, w_nram, 64, 64)
            T.sync("move")
            T.conv.matmul(c, a[0:32, :], w_wram, 64, 32, 64)
            T.sync("io")
            T.copy(c, C)

    artifact = tilelang.lower(conv_slice, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    # Last argument is is_f32=1 for the f32 slice a[0:32, :].
    assert "__tl_mlu_conv_gen(" in src
    assert ", 64, 32, 64, 0, 1);" in src


def test_inplace_floor_round_and_transpose_no_overlap() -> None:
    """__bang_floor, __bang_round, and __bang_transpose must never alias dst == src."""

    @T.prim_func
    def inplace_ops(
        X: T.Tensor((64,), "float32"),
        Y: T.Tensor((64,), "float32"),
        M: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64,), "float32")
            b = T.alloc_fragment((64,), "float32")
            m = T.alloc_fragment((64, 64), "float32")
            T.copy(X, a)
            T.copy(Y, b)
            T.copy(M, m)
            for i in T.Parallel(64):
                a[i] = T.floor(a[i])
            for i in T.Parallel(64):
                b[i] = T.round(b[i])
            T.transpose(m, m)
            T.copy(a, X)
            T.copy(b, Y)
            T.copy(m, M)

    artifact = tilelang.lower(inplace_ops, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    body = src.split("__mlu_global__ void inplace_ops_kernel")[-1]
    assert "__bang_floor(" in body
    assert "__bang_round(" in body
    assert "__bang_move(" in body
    # In-place T.transpose(m, m) must not emit illegal __bang_transpose(m, m, ...).
    assert "__bang_transpose(" not in body
    import re

    for line in body.splitlines():
        m_call = re.search(r"__bang_(?:floor|round)\(([^,]+),\s*([^,]+),", line)
        if m_call is not None:
            assert m_call.group(1).strip() != m_call.group(2).strip(), f"Aliased call: {line}"


def test_select_bitwise_nan_safe_codegen() -> None:
    """Vectorized Select lowers to bitwise select helpers immune to 0 * Inf/NaN."""

    @T.prim_func
    def sel_kernel(
        X: T.Tensor((64,), "float32"),
        Y: T.Tensor((64,), "float32"),
        Z: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64,), "float32")
            b = T.alloc_fragment((64,), "float32")
            c = T.alloc_fragment((64,), "float32")
            T.copy(X, a)
            for i in T.Parallel(64):
                b[i] = T.if_then_else(a[i] > 0.0, a[i], 0.0)
            for i in T.Parallel(64):
                c[i] = T.if_then_else(a[i] > 0.0, a[i], T.float32(-float("inf")))
            T.copy(b, Y)
            T.copy(c, Z)

    artifact = tilelang.lower(sel_kernel, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "__tl_mlu_ew_f32_select_zero(" in src
    assert "__tl_mlu_ew_f32_select(" in src
    assert "__bang_band(" in src
    assert "__bang_bnot(" in src
    assert "__bang_bor(" in src


def test_reduce2d_max_9arg_and_cross_pipeline_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """__tl_mlu_reduce2d_max passes 9 args to __bang_maxpool; preamble uses valid sync/fallbacks."""
    monkeypatch.setenv("TL_MLU_REDUCE2D", "1")

    @T.prim_func
    def red_and_gemm(
        A: T.Tensor((64, 64), "bfloat16"),
        B: T.Tensor((64, 64), "bfloat16"),
        M: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "bfloat16")
            b = T.alloc_fragment((64, 64), "bfloat16")
            c = T.alloc_fragment((64, 64), "float32")
            m = T.alloc_fragment((64,), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_B=False, clear_accum=True)
            T.reduce_max(c, m, dim=1, clear=True)
            T.copy(m, M)

    artifact = tilelang.lower(red_and_gemm, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "__tl_mlu_reduce2d_max(" in src
    assert "1, (uint32_t)cols, (uint32_t)cols, 1);" in src
    assert "__sync_io_move_compute(false, true, true, false, true, true);" in src
    assert "#if __BANG_ARCH__ >= 613" in src
    assert "__bang_load_matrix" not in src


def test_unary_f16_bf16_math_codegen() -> None:
    """f16 log/floor/ceil/round and bf16 sin/cos lower to native mtp_592 BANG intrinsics."""

    @T.prim_func
    def unary_math(
        InF16: T.Tensor((64,), "float16"),
        OutF16: T.Tensor((64,), "float16"),
        InBf16: T.Tensor((64,), "bfloat16"),
        OutBf16: T.Tensor((64,), "bfloat16"),
    ):
        with T.Kernel(1) as bx:
            xf = T.alloc_fragment((64,), "float16")
            yf = T.alloc_fragment((64,), "float16")
            xb = T.alloc_fragment((64,), "bfloat16")
            yb = T.alloc_fragment((64,), "bfloat16")
            T.copy(InF16, xf)
            T.copy(InBf16, xb)
            for i in T.Parallel(64):
                yf[i] = T.floor(T.log(xf[i]))
            for i in T.Parallel(64):
                yb[i] = T.sin(xb[i]) + T.cos(xb[i])
            T.copy(yf, OutF16)
            T.copy(yb, OutBf16)

    artifact = tilelang.lower(unary_math, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    body = src.split("__mlu_global__ void unary_math_kernel")[-1]
    assert "__bang_log(" in body
    assert "__bang_active_log(" not in body
    assert "__bang_floor(" in body
    assert "__bang_sin(" in body
    assert "__bang_cos(" in body


def test_memory_capacity_verifier() -> None:
    """Exceeding MLU590 512 KiB NRAM raises a compile-time ValueError."""

    @T.prim_func
    def oom_nram(X: T.Tensor((163840,), "float32")):
        with T.Kernel(1) as bx:
            # 163840 * 4 = 640 KiB > 512 KiB NRAM limit
            buf = T.alloc_fragment((163840,), "float32")
            T.copy(X, buf)
            T.copy(buf, X)

    with pytest.raises(ValueError, match="MLU590 NRAM capacity exceeded"):
        tilelang.lower(oom_nram, target="mlu590", enable_device_compile=False)


def test_mlu692_target_and_memory_capacity() -> None:
    """mlu692/mtp_617 normalize correctly and honor target memory attrs."""
    from tvm.target import Target

    for alias in ("mlu692", "mtp_617"):
        target = determine_target(alias, return_object=True)
        assert target.kind.name == "mlu"
        assert str(target.attrs["mcpu"]) == "mtp_617"
        assert int(target.attrs["bang_arch"]) == 617
        assert int(target.attrs["nfu_align_bytes"]) == 512

    @T.prim_func
    def oom_nram(X: T.Tensor((163840,), "float32")):
        with T.Kernel(1) as bx:
            buf = T.alloc_fragment((163840,), "float32")  # 640 KiB
            T.copy(X, buf)
            T.copy(buf, X)

    with pytest.raises(ValueError, match="MLU692 NRAM capacity exceeded"):
        tilelang.lower(oom_nram, target="mlu692", enable_device_compile=False)

    # Unified-address style target: 1 MiB NRAM / 0 KiB WRAM.
    unified = Target(
        {
            "kind": "mlu",
            "mcpu": "mtp_617",
            "arch": "mtp_617",
            "bang_arch": 617,
            "core_dim": 4,
            "cluster_dim": 8,
            "nram_bytes": 1024 * 1024,
            "wram_bytes": 0,
            "sram_bytes": 2 * 1024 * 1024,
        }
    )
    artifact = tilelang.lower(oom_nram, target=unified, enable_device_compile=False)
    assert "// tilelang-mlu-arch: mtp_617" in artifact.kernel_source


def test_gemm_compute_count_align_from_target() -> None:
    """N/K alignment follows target.attrs.compute_count_align (64 vs 256)."""

    @T.prim_func
    def frag_bf16_nk64(
        A: T.Tensor((64, 64), "bfloat16"),
        B: T.Tensor((64, 64), "bfloat16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "bfloat16")
            b = T.alloc_fragment((64, 64), "bfloat16")
            c = T.alloc_fragment((64, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_B=True, clear_accum=True)
            T.copy(c, C)

    src = tilelang.lower(frag_bf16_nk64, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_nram_gemm" in src

    with pytest.raises(ValueError, match="multiples of 256"):
        tilelang.lower(frag_bf16_nk64, target="mlu692", enable_device_compile=False)


def test_gemm_fragment_transpose_a_rewrites() -> None:
    """Fragment transpose_A lowers via NRAM __bang_transpose then nram gemm."""

    @T.prim_func
    def frag_ta_tb(
        A: T.Tensor((64, 64), "float32"),
        B: T.Tensor((64, 64), "float32"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            # A stored as [K, M]; B as [N, K] with transpose_B.
            a = T.alloc_fragment((64, 64), "float32")
            b = T.alloc_fragment((64, 64), "float32")
            c = T.alloc_fragment((64, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, transpose_A=True, transpose_B=True, clear_accum=True)
            T.copy(c, C)

    src = tilelang.lower(frag_ta_tb, target="mlu590", enable_device_compile=False).kernel_source
    assert "__bang_transpose(" in src
    assert "__tl_mlu_nram_gemm" in src


def test_gemm_fragment_float16_codegen() -> None:
    """Fragment float16 GEMM lowers to lean/full half helpers with fp32 accum."""

    @T.prim_func
    def frag_f16_both(
        A: T.Tensor((64, 64), "float16"),
        B1: T.Tensor((64, 64), "float16"),
        B2: T.Tensor((64, 64), "float16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "float16")
            b1 = T.alloc_fragment((64, 64), "float16")
            b2 = T.alloc_fragment((64, 64), "float16")
            c = T.alloc_fragment((64, 64), "float32")
            T.copy(A, a)
            T.copy(B1, b1)
            T.copy(B2, b2)
            T.gemm(a, b1, c, transpose_B=True, clear_accum=True)
            T.gemm(a, b2, c, transpose_B=False, clear_accum=False)
            T.copy(c, C)

    src = tilelang.lower(frag_f16_both, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_nram_gemm_f16_task_lean(" in src
    assert "__tl_mlu_nram_gemm_f16_task(" in src
    assert "__mlvm_stream_matmul_muladd_scal_part_f32_f16_f16_f32" in src


def test_gemm_operand_guards() -> None:
    """Global GEMM rejects transpose_B/non-f32; fragment GEMM rejects int8."""

    @T.prim_func
    def global_trans_b(
        A: T.Tensor((64, 64), "float32"),
        B: T.Tensor((64, 64), "float32"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            T.gemm(A, B, C, transpose_B=True, clear_accum=True)

    with pytest.raises(ValueError, match="does not support transpose_A or transpose_B"):
        tilelang.lower(global_trans_b, target="mlu590", enable_device_compile=False)

    @T.prim_func
    def global_bf16(
        A: T.Tensor((64, 64), "bfloat16"),
        B: T.Tensor((64, 64), "bfloat16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            T.gemm(A, B, C, clear_accum=True)

    with pytest.raises(ValueError, match="requires float32 A, B, and C"):
        tilelang.lower(global_bf16, target="mlu590", enable_device_compile=False)

    @T.prim_func
    def frag_int8(
        A: T.Tensor((64, 64), "int8"),
        B: T.Tensor((64, 64), "int8"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "int8")
            b = T.alloc_fragment((64, 64), "int8")
            c = T.alloc_fragment((64, 64), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(c, C)

    # C++ SelectMLUGemm rejects int8 before Python GemmBang.lower.
    with pytest.raises(Exception, match="float32|bfloat16|float16"):
        tilelang.lower(frag_int8, target="mlu590", enable_device_compile=False)


def test_f32_m128_avoids_lean_scratch_overflow() -> None:
    """f32 M=128, N=K=64, transpose_B=True uses full helper with 8192-elem scratch."""

    @T.prim_func
    def f32_m128_tb(
        A: T.Tensor((128, 64), "float32"),
        B: T.Tensor((64, 64), "float32"),
        C: T.Tensor((128, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((128, 64), "float32")
                b = T.alloc_fragment((64, 64), "float32")
                c = T.alloc_fragment((128, 64), "float32")
                T.copy(A, a)
                T.copy(B, b)
                T.gemm(a, b, c, transpose_B=True, clear_accum=True)
                T.copy(c, C)

    artifact = tilelang.lower(f32_m128_tb, target="mlu590", enable_device_compile=False)
    src = artifact.kernel_source
    assert "__tl_mlu_nram_gemm_task(" in src
    assert "__tl_mlu_nram_gemm_task_lean(" not in src
    assert "[8192]" in src


def test_parallel_transpose_no_implicit_sync() -> None:
    """Matched T.Parallel transpose loop emits __bang_transpose without implicit __sync_move."""

    @T.prim_func
    def par_transpose(
        X: T.Tensor((64, 64), "float32"),
        Y: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 64), "float32")
            b = T.alloc_fragment((64, 64), "float32")
            T.copy(X, a)
            for i, j in T.Parallel(64, 64):
                b[j, i] = a[i, j]
            T.copy(b, Y)

    artifact = tilelang.lower(par_transpose, target="mlu590", enable_device_compile=False)
    body = artifact.kernel_source.split("__mlu_global__ void par_transpose_kernel")[-1]
    assert "__bang_transpose(" in body
    assert "__sync_move(" not in body


def test_queue_sync_auto_insert_and_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    """TL_MLU_AUTO_SYNC supports off, warn, and insert for async IO/Compute/Scalar."""
    import warnings

    @T.prim_func
    def async_add_nosync(
        A: T.Tensor((256,), "float32"),
        B: T.Tensor((256,), "float32"),
        C: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((256,), "float32")
                b = T.alloc_fragment((256,), "float32")
                c = T.alloc_fragment((256,), "float32")
                T.bang.memcpy_async(a, A, 256 * 4, "GDRAM2NRAM")
                T.bang.memcpy_async(b, B, 256 * 4, "GDRAM2NRAM")
                T.bang.add(c, a, b, 256)
                T.bang.memcpy_async(C, c, 256 * 4, "NRAM2GDRAM")
                T.sync("io")

    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "off")
    body_off = tilelang.lower(
        async_add_nosync, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void async_add_nosync_kernel")[-1]
    assert "__sync_io_move_compute(" not in body_off

    # Default (unset TL_MLU_AUTO_SYNC) inserts cross-queue syncs automatically.
    monkeypatch.delenv("TL_MLU_AUTO_SYNC", raising=False)
    body_default = tilelang.lower(
        async_add_nosync, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void async_add_nosync_kernel")[-1]
    assert "__sync_io_move_compute(1, 0, 0, 0, 0, 1);" in body_default
    assert "__sync_io_move_compute(0, 0, 1, 1, 0, 0);" in body_default

    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        body_warn = tilelang.lower(
            async_add_nosync, target="mlu590", enable_device_compile=False
        ).kernel_source.split("__mlu_global__ void async_add_nosync_kernel")[-1]
    msgs = [str(w.message) for w in caught if "queue_sync" in str(w.message)]
    assert any("io->compute" in m for m in msgs)
    assert any("compute->io" in m for m in msgs)
    assert "__sync_io_move_compute(" not in body_warn

    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "1")
    body_ins = tilelang.lower(
        async_add_nosync, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void async_add_nosync_kernel")[-1]
    assert "__sync_io_move_compute(1, 0, 0, 0, 0, 1);" in body_ins
    assert "__sync_io_move_compute(0, 0, 1, 1, 0, 0);" in body_ins

    @T.prim_func
    def compute_to_scalar(
        X: T.Tensor((64,), "float32"),
        Out: T.Tensor((64,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((64,), "float32")
                b = T.alloc_fragment((64,), "float32")
                T.copy(X, a)
                T.bang.add(b, a, a, 64)
                for i in T.serial(7):
                    a[i] = b[i] + 1.0
                T.copy(a, Out)

    body_cs = tilelang.lower(
        compute_to_scalar, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void compute_to_scalar_kernel")[-1]
    assert "__sync_compute();" in body_cs


def test_queue_sync_idempotent_and_compute_move_chain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Manual queue-pair syncs are idempotent; transpose->reshape_filter->conv inserts edges."""
    import warnings

    @T.prim_func
    def async_add_manual(
        A: T.Tensor((256,), "float32"),
        B: T.Tensor((256,), "float32"),
        C: T.Tensor((256,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((256,), "float32")
                b = T.alloc_fragment((256,), "float32")
                c = T.alloc_fragment((256,), "float32")
                T.bang.memcpy_async(a, A, 256 * 4, "GDRAM2NRAM")
                T.bang.memcpy_async(b, B, 256 * 4, "GDRAM2NRAM")
                T.sync_queue_pair("compute", "io")
                T.bang.add(c, a, b, 256)
                T.sync_queue_pair("io", "compute")
                T.bang.memcpy_async(C, c, 256 * 4, "NRAM2GDRAM")
                T.sync("io")

    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        tilelang.lower(async_add_manual, target="mlu590", enable_device_compile=False)
    assert not [w for w in caught if "queue_sync" in str(w.message)]

    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "1")
    body_man = tilelang.lower(
        async_add_manual, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void async_add_manual_kernel")[-1]
    assert body_man.count("__sync_io_move_compute(") == 2

    @T.prim_func
    def compute_move_compute(
        A: T.Tensor((64, 64), "bfloat16"),
        B: T.Tensor((64, 64), "bfloat16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((64, 64), "bfloat16")
                b = T.alloc_fragment((64, 64), "bfloat16")
                bt = T.alloc_fragment((64, 64), "bfloat16")
                w = T.alloc_wram((64 * 64,), "bfloat16")
                c = T.alloc_fragment((64, 64), "float32")
                T.copy(A, a)
                T.copy(B, b)
                T.bang.transpose(bt, b, 64, 64)
                T.conv.reshape_filter(w, bt, 64, 64)
                T.conv.matmul(c, a, w, 64, 64, 64)
                T.copy(c, C)

    body_cmc = tilelang.lower(
        compute_move_compute, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void compute_move_compute_kernel")[-1]
    assert "__sync_io_move_compute(0, 0, 1, 0, 1, 0);" in body_cmc
    assert "__sync_io_move_compute(0, 1, 0, 0, 0, 1);" in body_cmc


def test_pipelined_double_buffer_codegen_and_toggle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T.Pipelined(num_stages>=2) lowers to NRAM ping-pong async DMA + queue syncs."""

    @T.prim_func
    def gemm_pipe(
        A: T.Tensor((64, 256), "bfloat16"),
        B: T.Tensor((64, 256), "bfloat16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((64, 64), "bfloat16")
                b = T.alloc_fragment((64, 64), "bfloat16")
                c = T.alloc_fragment((64, 64), "float32")
                T.clear(c)
                for ko in T.Pipelined(4, num_stages=2):
                    T.copy(A[:, ko * 64 : (ko + 1) * 64], a)
                    T.copy(B[:, ko * 64 : (ko + 1) * 64], b)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=False)
                T.copy(c, C)

    monkeypatch.setenv("TL_MLU_PIPELINED", "1")
    body_on = tilelang.lower(
        gemm_pipe, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void gemm_pipe_kernel")[-1]
    assert "a[8192];" in body_on
    assert "b[8192];" in body_on
    assert "__memcpy_async(" in body_on
    assert "__sync_io_move_compute(1, 0, 0, 0, 1, 1);" in body_on
    assert "__sync_io_move_compute(0, 1, 1, 1, 0, 0);" in body_on
    assert "& 1)" in body_on

    monkeypatch.setenv("TL_MLU_PIPELINED", "0")
    body_off = tilelang.lower(
        gemm_pipe, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void gemm_pipe_kernel")[-1]
    assert "a[4096];" in body_off
    assert "__memcpy_async(" not in body_off


def test_pipelined_nram_oom_guard_and_single_iter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """2-stage NRAM expansion is checked by VerifyMLUMemoryCapacity; 1-iter stays valid."""
    monkeypatch.setenv("TL_MLU_PIPELINED", "1")

    @T.prim_func
    def pipe_oom(
        A: T.Tensor((256, 512), "float32"),
        B: T.Tensor((256, 512), "float32"),
        C: T.Tensor((256, 256), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((256, 128), "float32")
                b = T.alloc_fragment((256, 128), "float32")
                c = T.alloc_fragment((256, 256), "float32")
                T.clear(c)
                for ko in T.Pipelined(4, num_stages=2):
                    T.copy(A[:, ko * 128 : (ko + 1) * 128], a)
                    T.copy(B[:, ko * 128 : (ko + 1) * 128], b)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=False)
                T.copy(c, C)

    with pytest.raises(ValueError, match="NRAM capacity exceeded"):
        tilelang.lower(pipe_oom, target="mlu590", enable_device_compile=False)

    @T.prim_func
    def pipe_one_iter(
        A: T.Tensor((64, 64), "bfloat16"),
        B: T.Tensor((64, 64), "bfloat16"),
        C: T.Tensor((64, 64), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((64, 64), "bfloat16")
                b = T.alloc_fragment((64, 64), "bfloat16")
                c = T.alloc_fragment((64, 64), "float32")
                T.clear(c)
                for ko in T.Pipelined(1, num_stages=2):
                    T.copy(A[:, ko * 64 : (ko + 1) * 64], a)
                    T.copy(B[:, ko * 64 : (ko + 1) * 64], b)
                    T.gemm(a, b, c, transpose_B=True, clear_accum=False)
                T.copy(c, C)

    body_one = tilelang.lower(
        pipe_one_iter, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void pipe_one_iter_kernel")[-1]
    assert "__memcpy_async(" in body_one
    assert "__sync_io_move_compute(1, 0, 0, 0, 1, 1);" in body_one


def test_gemm_bf16_conv_and_rowbcast_codegen(monkeypatch: pytest.MonkeyPatch) -> None:
    """BF16 T.gemm emits conv.nram fast path; T.Parallel row-broadcast folds to vector ops."""

    @T.prim_func
    def gemm_rowbcast(
        A: T.Tensor((128, 64), "bfloat16"),
        B: T.Tensor((128, 64), "bfloat16"),
        Scale: T.Tensor((128,), "float32"),
        Out: T.Tensor((128, 128), "float32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((128, 64), "bfloat16")
            b = T.alloc_fragment((128, 64), "bfloat16")
            c = T.alloc_fragment((128, 128), "float32")
            s = T.alloc_fragment((128,), "float32")
            m = T.alloc_fragment((128,), "float32")
            T.copy(A, a)
            T.copy(B, b)
            T.copy(Scale, s)
            T.gemm(a, b, c, transpose_B=True, clear_accum=True)
            T.reduce_max(c, m, dim=1, clear=True)
            for i, j in T.Parallel(128, 128):
                c[i, j] = c[i, j] - m[i]
            for i, j in T.Parallel(128, 128):
                c[i, j] = c[i, j] * s[i]
            T.copy(c, Out)

    monkeypatch.delenv("TL_MLU_ROWBCAST", raising=False)
    src = tilelang.lower(gemm_rowbcast, target="mlu590", enable_device_compile=False).kernel_source
    assert "__tl_mlu_conv_gen(" in src
    assert "__tl_mlu_ew_f32_rowbcast_sub(" in src
    assert "__tl_mlu_ew_f32_rowbcast_mul(" in src

    monkeypatch.setenv("TL_MLU_ROWBCAST", "0")
    body_off = tilelang.lower(
        gemm_rowbcast, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void gemm_rowbcast_kernel")[-1]
    assert "__tl_mlu_ew_f32_rowbcast_sub(" not in body_off
    assert "__tl_mlu_ew_f32_sub_scalar(" in body_off


def test_pipelined_cluster_sram_broadcast_codegen(monkeypatch: pytest.MonkeyPatch) -> None:
    """2-hop GDRAM->SRAM->NRAM inside T.Pipelined synthesizes MPU/IPU double-buffered broadcast."""
    monkeypatch.setenv("TL_MLU_PIPELINED", "1")

    @T.prim_func
    def sram_pipe(
        Q: T.Tensor((512, 64), "bfloat16"),
        K: T.Tensor((512, 64), "bfloat16"),
        O: T.Tensor((512, 128), "float32"),
    ):
        with T.Kernel(4) as bx:
            q = T.alloc_fragment((128, 64), "bfloat16")
            s_k = T.alloc_shared((128, 64), "bfloat16", scope="shared")
            k = T.alloc_fragment((128, 64), "bfloat16")
            c = T.alloc_fragment((128, 128), "float32")
            T.copy(Q[bx * 128 : (bx + 1) * 128, :], q)
            T.clear(c)
            for ko in T.Pipelined(4, num_stages=2):
                T.copy(K[ko * 128 : (ko + 1) * 128, :], s_k)
                T.copy(s_k, k)
                T.gemm(q, k, c, transpose_B=True, clear_accum=False)
            T.copy(c, O[bx * 128 : (bx + 1) * 128, :])

    body = tilelang.lower(
        sram_pipe, target="mlu590", enable_device_compile=False
    ).kernel_source.split("__mlu_global__ void sram_pipe_kernel")[-1]
    assert "__mlu_shared__ bfloat16_t s_k[16384];" in body
    assert "k[8192];" in body
    assert "__is_mpu()" in body
    assert "__tl_mlu_ld_sram_gdram_n(" in body
    assert "SRAM2NRAM" in body
    assert "__sync_cluster_cmv0();" in body
    assert "__sync_cluster_cmv1();" in body
    assert "__sync_cluster_cmv2();" in body


def test_gemm_wram_coalesce_epilogue_fusion_and_f32bf16_codegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coalesce GEMM WRAM scratches, fuse bf16 GEMM + scale/bias, and emit f32xbf16 GEMM."""
    monkeypatch.delenv("TL_MLU_GEMM_OPT", raising=False)

    @T.prim_func
    def qk_pv_fused(
        Q: T.Tensor((256, 128), "bfloat16"),
        K: T.Tensor((128, 128), "bfloat16"),
        V: T.Tensor((128, 128), "bfloat16"),
        Shift: T.Tensor((1,), "float32"),
        Out: T.Tensor((256, 128), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                q = T.alloc_fragment((256, 128), "bfloat16")
                k = T.alloc_fragment((128, 128), "bfloat16")
                v = T.alloc_fragment((128, 128), "bfloat16")
                s = T.alloc_fragment((256, 128), "float32")
                o = T.alloc_fragment((256, 128), "float32")
                sh = T.alloc_fragment((1,), "float32")
                T.copy(Q, q)
                T.copy(K, k)
                T.copy(V, v)
                T.copy(Shift, sh)
                T.clear(o)
                T.gemm(q, k, s, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(256, 128):
                    s[i, j] = s[i, j] * 0.125
                for i, j in T.Parallel(256, 128):
                    s[i, j] = s[i, j] - sh[0]
                T.gemm(s, v, o, transpose_B=True, clear_accum=False)
                T.copy(o, Out)

    src = tilelang.lower(
        qk_pv_fused, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void qk_pv_fused_kernel")[-1]
    assert body.count("__wram__") == 1
    assert "__tl_mlu_nram_gemm_bf16_task_lean_sb(" in body
    assert "__tl_mlu_nram_gemm_f32bf16_task_lean(" in body
    assert "__tl_mlu_ew_f32_mul_scalar(" not in body
    assert "__tl_mlu_ew_f32_sub_scalar(" not in body
    assert "__tl_mlu_conv_gen_b(" in src
    assert "__tl_mlu_scratch_f32" not in src


def test_reduce_all_max_fusion_subregion_transpose_and_strided_ew_codegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fold 2-stage block-max into __bang_argmax, allow sub-region transpose, and vectorize row slices."""
    monkeypatch.delenv("TL_MLU_GEMM_OPT", raising=False)

    @T.prim_func
    def aug_v_block_max(
        V: T.Tensor((128, 64), "bfloat16"),
        S: T.Tensor((128, 128), "float32"),
        Out: T.Tensor((128, 64), "bfloat16"),
        MOut: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                v = T.alloc_fragment((128, 64), "bfloat16")
                v_t = T.alloc_fragment((128, 128), "bfloat16")
                s = T.alloc_fragment((128, 128), "float32")
                o = T.alloc_fragment((128, 128), "float32")
                q = T.alloc_fragment((128, 64), "bfloat16")
                col_max = T.alloc_fragment((128,), "float32")
                col_max2 = T.alloc_fragment((1, 128), "float32")
                blk_max = T.alloc_fragment((1,), "float32")
                inv = T.alloc_fragment((128,), "float32")
                T.copy(V, v)
                T.copy(S, s)
                T.clear(v_t)
                T.fill(v_t[64:65, :], 1.0)
                T.transpose(v, v_t[0:64, :])
                T.reduce_max(s, col_max, dim=0, clear=True)
                for j in T.Parallel(128):
                    col_max2[0, j] = col_max[j]
                T.reduce_max(col_max2, blk_max, dim=1, clear=True)
                T.clear(o)
                T.gemm(s, v_t, o, transpose_B=True, clear_accum=False)
                for i in T.Parallel(128):
                    inv[i] = T.float32(1.0) / o[i, 64]
                for i in T.serial(128):
                    for j in T.Parallel(64):
                        o[i, j] = o[i, j] * inv[i]
                for i in T.serial(128):
                    for j in T.Parallel(64):
                        q[i, j] = T.cast(o[i, j], "bfloat16")
                T.copy(q, Out)
                T.copy(blk_max, MOut)

    src = tilelang.lower(
        aug_v_block_max, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void aug_v_block_max_kernel")[-1]
    assert "__tl_mlu_reduce_all_max(" in body
    assert "__bang_argmax(" in src
    assert "__tl_mlu_reduce2da_max(" not in body
    assert "__tl_mlu_reduce2d_max(" not in body
    assert "col_max[" not in body
    assert "__bang_transpose((&(v_t[0])), (&(v[0])), 128, 64);" in body
    assert "__tl_mlu_ew_f32_mul_scalar(" in body
    assert "__bang_float2bfloat16(" in body
    assert "__tl_mlu_scratch_f32" not in src


def test_async_gemm_dual_wram_and_sram2nram_codegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pipelined QK/PV loops auto-schedule async GEMMs, dual WRAM (<32 KiB), and async SRAM2NRAM."""
    monkeypatch.delenv("TL_MLU_GEMM_OPT", raising=False)
    monkeypatch.setenv("TL_MLU_PIPELINED", "1")

    @T.prim_func
    def fa_loop(
        Q: T.Tensor((512, 64), "bfloat16"),
        K: T.Tensor((512, 64), "bfloat16"),
        V: T.Tensor((512, 64), "bfloat16"),
        O: T.Tensor((512, 128), "float32"),
    ):
        with T.Kernel(4) as bx:
            q = T.alloc_fragment((128, 64), "bfloat16")
            s_k = T.alloc_shared((128, 64), "bfloat16", scope="shared")
            s_v = T.alloc_shared((128, 64), "bfloat16", scope="shared")
            kv = T.alloc_fragment((128, 64), "bfloat16")
            v_t = T.alloc_fragment((128, 128), "bfloat16")
            score = T.alloc_fragment((128, 128), "float32")
            score_bf = T.alloc_fragment((128, 128), "bfloat16")
            output = T.alloc_fragment((128, 128), "float32")
            T.copy(Q[bx * 128 : (bx + 1) * 128, :], q)
            T.clear(v_t)
            T.clear(output)
            for ko in T.Pipelined(4, num_stages=2):
                T.copy(K[ko * 128 : (ko + 1) * 128, :], s_k)
                T.copy(V[ko * 128 : (ko + 1) * 128, :], s_v)
                T.copy(s_k, kv)
                T.gemm(q, kv, score, transpose_B=True, clear_accum=True)
                for i, j in T.Parallel(128, 128):
                    score[i, j] = score[i, j] * 0.125
                for i, j in T.Parallel(128, 128):
                    score[i, j] = T.exp2(score[i, j])
                T.copy(s_v, kv)
                T.transpose(kv, v_t[0:64, :])
                for i, j in T.Parallel(128, 128):
                    score_bf[i, j] = T.cast(score[i, j], "bfloat16")
                T.gemm(score_bf, v_t, output, transpose_B=True, clear_accum=False)
            T.copy(output, O[bx * 128 : (bx + 1) * 128, :])

    src = tilelang.lower(
        fa_loop, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void fa_loop_kernel")[-1]
    assert body.count("__wram__") == 2
    assert "__bang_reshape_filter(" in body
    assert "__sync_move();" in body
    assert "__tl_mlu_conv_gen(" in body
    assert "_task_lean_async(" not in body
    assert "__memcpy_async(" in body and "SRAM2NRAM" in body
    assert "__sync_compute();" in body


def test_sram_to_wram_fused_conv_async_transpose_and_nram2sram_codegen() -> None:
    """Direct SRAM->WRAM filter loads, fused sub_bias/mul_partial conv, async b16 transpose, and NRAM2SRAM."""

    @T.prim_func
    def bwd_primitives(
        Q: T.Tensor((128, 128), "bfloat16"),
        K: T.Tensor((256, 128), "bfloat16"),
        Bias: T.Tensor((128,), "float32"),
        Out: T.Tensor((256, 128), "float32"),
    ):
        with T.Kernel(4) as bx:
            s_q = T.alloc_shared((128, 128), "bfloat16", scope="shared")
            s_out = T.alloc_shared((256, 128), "float32", scope="shared")
            k = T.alloc_fragment((256, 128), "bfloat16")
            bias = T.alloc_fragment((128,), "float32")
            score = T.alloc_fragment((256, 128), "float32")
            ds_bf = T.alloc_fragment((256, 128), "bfloat16")
            dst_bf = T.alloc_fragment((128, 256), "bfloat16")
            w = T.alloc_wram((65536,), "bfloat16")

            T.copy(Q, s_q, check_bounds=False)
            T.sync("cluster")
            T.copy(K, k, check_bounds=False)
            T.copy(Bias, bias, check_bounds=False)
            T.conv.reshape_filter(w[0], s_q[0, 0], 128, 128)
            T.conv.reshape_filter(w[1024], s_q[0, 0], 128, 128, transpose=True)
            T.sync("move")
            T.conv.matmul(
                score, k, w[0], 128, 256, 128, scale=0.125, sub_bias=bias
            )
            T.conv.matmul(
                ds_bf, k, w[1024], 128, 256, 128, sub_bias=bias, mul_partial=score
            )
            T.sync("compute")
            T.transpose(ds_bf, dst_bf, sync=False)
            T.copy(score, s_out, sync=False, check_bounds=False)
            T.sync("move")
            if bx == 0:
                T.copy(s_out, score, check_bounds=False)
                T.copy(score, Out, check_bounds=False)

    src = tilelang.lower(
        bwd_primitives, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void bwd_primitives_kernel")[-1]
    assert "__tl_mlu_reshape_filter_sram_to_wram_b16(" in body
    assert "__tl_mlu_trans_sram_to_wram_b16(" in body
    assert "__tl_mlu_conv_gen_sb(" in body
    assert "__tl_mlu_conv_gen_ds_bf16(" in body
    assert "__tl_mlu_trans_nram_to_nram_b16(" in body
    assert "NRAM2SRAM" in body
    assert "SRAM2WRAM" in src


def test_async_atomic_add_in_sram_pipelined_loop_codegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T.atomic_add(sync=False) emits async atomic and skips redundant per-iter __sync_io before cmv."""
    monkeypatch.setenv("TL_MLU_PIPELINED", "1")

    @T.prim_func
    def async_atomic_pipe(
        Q: T.Tensor((512, 128), "bfloat16"),
        Out: T.Tensor((512, 128), "float32"),
    ):
        with T.Kernel(4) as bx:
            s_q = T.alloc_shared((128, 128), "bfloat16", scope="shared")
            q = T.alloc_fragment((128, 128), "bfloat16")
            dq = T.alloc_fragment((128, 128), "float32")
            T.clear(dq)
            for qo in T.Pipelined(4, num_stages=2):
                T.copy(Q[qo * 128 : (qo + 1) * 128, :], s_q, check_bounds=False)
                T.copy(s_q, q, sync=False, check_bounds=False)
                T.sync("move")
                T.atomic_add(
                    Out[qo * 128 : (qo + 1) * 128, :], dq, sync=False
                )

    src = tilelang.lower(
        async_atomic_pipe, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void async_atomic_pipe_kernel")[-1]
    assert "__tl_mlu_atomic_add_async_f32(" in body
    ipu_loop_and_epilogue = body.split("for (int32_t qo = 0;")[-1]
    ipu_loop_body, epilogue = ipu_loop_and_epilogue.split("__sync_io();\n    __sync_cluster_cmv2();", 1)
    assert "__sync_io();" not in ipu_loop_body
    assert "__sync_cluster_cmv1();" in ipu_loop_body
    assert "__sync_cluster_cmv0();" in ipu_loop_body


def test_mlu_dialect_kernel_and_cluster_copy_codegen() -> None:
    """MLU T.Kernel rejects threads=/cluster_dims= in Python; T.cluster_copy partitions 4:1 SRAM<->NRAM."""
    with pytest.raises(TypeError):
        T.Kernel(4, threads=64)
    with pytest.raises(TypeError):
        T.Kernel(4, cluster_dims=2)

    @T.prim_func
    def cluster_cp(
        In: T.Tensor((512, 64), "bfloat16"),
        Out: T.Tensor((512, 64), "bfloat16"),
    ):
        with T.Kernel(32) as bx:
            s_in = T.alloc_shared((512, 64), "bfloat16", scope="shared")
            s_out = T.alloc_shared((512, 64), "bfloat16", scope="shared")
            frag = T.alloc_fragment((128, 64), "bfloat16")
            _cid = T.cluster_id()
            _iid = T.ipu_id()
            T.copy(In, s_in, check_bounds=False)
            T.sync("cluster")
            T.cluster_copy(s_in, frag)
            T.cluster_copy(frag, s_out, sync=False)
            T.sync("move")
            T.sync("cluster")
            if _cid == 0 and _iid == 0:
                T.copy(s_out[0:128, :], frag, check_bounds=False)
                T.copy(frag, Out[0:128, :], check_bounds=False)

    src = tilelang.lower(
        cluster_cp, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void cluster_cp_kernel")[-1]
    assert "SRAM2NRAM" in body
    assert "NRAM2SRAM" in body
    assert "& 3" in body


def test_mlu_copy_pad_value_and_sram_reserve_capacity(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """T.copy(..., pad_value=...) pads partial NRAM loads; VerifyMLUMemoryCapacity enforces 1984 KiB SRAM."""

    @T.prim_func
    def padded_load(
        A: T.Tensor((128, 64), "float32"),
        Out: T.Tensor((128, 64), "float32"),
        valid_rows: T.int32,
    ):
        with T.Kernel(1) as bx:
            buf = T.alloc_fragment((128, 64), "float32")
            T.copy(
                A[0:valid_rows, :],
                buf[0:valid_rows, :],
                pad_value=0.0,
                check_bounds=False,
            )
            T.copy(buf, Out, check_bounds=False)

    monkeypatch.setenv("TL_MLU_MEM_REPORT", "1")
    src = tilelang.lower(
        padded_load, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void padded_load_kernel")[-1]
    assert "__bang_write_value(" in body
    assert "__sync_compute();" in body
    assert "GDRAM2NRAM" in body
    assert "[MLU mem] padded_load_kernel (MLU590):" in capsys.readouterr().err

    @T.prim_func
    def sram_over_usable(A: T.Tensor((512, 1024), "float32")):
        with T.Kernel(4) as bx:
            # 512 * 1024 * 4B = 2048 KiB > 1984 KiB usable SRAM after 64 KiB CNCC reserve.
            s = T.alloc_shared((512, 1024), "float32", scope="shared")
            f = T.alloc_fragment((64, 64), "float32")
            T.copy(A, s, check_bounds=False)
            T.sync("cluster")
            T.copy(s[0:64, 0:64], f, check_bounds=False)
            T.copy(f, A[0:64, 0:64], check_bounds=False)

    with pytest.raises(ValueError, match="MLU590 SRAM capacity exceeded"):
        tilelang.lower(sram_over_usable, target="mlu590", enable_device_compile=False)


def test_mlu_tile_scheduler_codegen() -> None:
    """T.MluTileScheduler lowers persistent 2D swizzled tile traversal cleanly on MLU590."""

    @T.prim_func
    def sched_copy(
        A: T.Tensor((256, 256), "float32"),
        B: T.Tensor((256, 256), "float32"),
    ):
        with T.Kernel(32) as bx:
            tile_buf = T.alloc_fragment((64, 64), "float32")
            sched = T.MluTileScheduler(
                block_m=64,
                block_n=64,
                shape_m=256,
                shape_n=256,
                num_workers=32,
                swizzle_size=4,
            )
            sched.init(bx)
            while sched.valid():
                m0, n0, actual_m, actual_n = sched.tile()
                T.copy(
                    A[m0 : m0 + actual_m, n0 : n0 + actual_n],
                    tile_buf[0:actual_m, 0:actual_n],
                    check_bounds=False,
                )
                T.copy(
                    tile_buf[0:actual_m, 0:actual_n],
                    B[m0 : m0 + actual_m, n0 : n0 + actual_n],
                    check_bounds=False,
                )
                sched.next_block()

    src = tilelang.lower(
        sched_copy, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void sched_copy_kernel")[-1]
    assert "GDRAM2NRAM" in body
    assert "NRAM2GDRAM" in body


def test_mlu_sram_fill_and_pad_value() -> None:
    """T.fill/T.clear and T.copy(..., pad_value=...) on SRAM emit MPU-only __sramset."""

    @T.prim_func
    def sram_padded_load(
        A: T.Tensor((T.dynamic("m"), 64), "bfloat16"),
        Out: T.Tensor((128, 64), "bfloat16"),
    ):
        m = A.shape[0]
        with T.Kernel(4) as bx:
            s_buf = T.alloc_shared((128, 64), "bfloat16", scope="shared")
            n_buf = T.alloc_fragment((32, 64), "bfloat16")
            valid = T.min(128, m)
            T.copy(A[0:valid, :], s_buf[0:valid, :], pad_value=0.0, check_bounds=False)
            T.sync("cluster")
            T.cluster_copy(s_buf, n_buf)
            T.copy(n_buf, Out[bx * 32 : (bx + 1) * 32, :], check_bounds=False)

    src = tilelang.lower(
        sram_padded_load, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void sram_padded_load_kernel")[-1]
    assert "__sramset(" in body
    assert "__is_mpu()" in body
    mpu_part, ipu_part = body.split("} else {", 1)
    assert "__sramset(" in mpu_part
    assert "__sramset(" not in ipu_part

    @T.prim_func
    def sram_direct_clear(Out: T.Tensor((128, 64), "float32")):
        with T.Kernel(4) as bx:
            s_buf = T.alloc_shared((128, 64), "float32", scope="shared")
            n_buf = T.alloc_fragment((32, 64), "float32")
            T.clear(s_buf)
            T.sync("cluster")
            T.cluster_copy(s_buf, n_buf)
            T.copy(n_buf, Out[bx * 32 : (bx + 1) * 32, :], check_bounds=False)

    src_clr = tilelang.lower(
        sram_direct_clear, target="mlu590", enable_device_compile=False
    ).kernel_source
    body_clr = src_clr.split("__mlu_global__ void sram_direct_clear_kernel")[-1]
    mpu_clr, ipu_clr = body_clr.split("} else {", 1)
    assert "__sramset(" in mpu_clr
    assert "__sramset(" not in ipu_clr

    with pytest.raises(ValueError, match="contiguous SRAM slice"):

        @T.prim_func
        def bad_sram_fill():
            with T.Kernel(4) as bx:
                s_buf = T.alloc_shared((128, 64), "float32", scope="shared")
                T.fill(s_buf[:, 0:32], 0.0)
                T.sync("cluster")


def test_mlu_p0_alloc_shared_topology_and_wave_scheduler() -> None:
    """T.alloc_shared defaults to SRAM, topology queries work, and MluClusterWaveScheduler lowers."""
    assert T.num_clusters() == 8
    assert T.cores_per_cluster() == 4
    assert T.num_ipus() == 32

    @T.prim_func
    def wave_shared_kernel(
        X: T.Tensor((T.dynamic("b"), T.dynamic("h"), 128, 64), "bfloat16"),
        Y: T.Tensor((T.dynamic("b"), T.dynamic("h"), 128, 64), "bfloat16"),
    ):
        batch = X.shape[0]
        heads = X.shape[1]
        with T.Kernel(T.num_ipus()) as bx:
            s_x = T.alloc_shared((128, 64), "bfloat16")
            n_x = T.alloc_fragment((32, 64), "bfloat16")
            ipu_id = T.ipu_id()
            sched = T.MluClusterWaveScheduler(batch=batch, heads=heads, num_tiles=1)
            for wave_idx in T.serial(sched.num_waves):
                if sched.has_tile(wave_idx):
                    b, h, _t = sched.decode(wave_idx)
                    T.copy(X[b, h, 0:128, :], s_x, check_bounds=False)
                    T.sync("cluster")
                    T.cluster_copy(s_x, n_x)
                    T.copy(
                        n_x,
                        Y[b, h, ipu_id * 32 : (ipu_id + 1) * 32, :],
                        check_bounds=False,
                    )

    src = tilelang.lower(
        wave_shared_kernel, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "__mlu_shared__" in src
    assert "__is_mpu()" in src
    assert "__sync_cluster()" in src


def test_mlu_p0_full_tensor_reduce_dim_none() -> None:
    """T.reduce_{max,min,sum}(..., dim=None) lower to direct single-call full-tensor reductions."""

    @T.prim_func
    def full_reduce_kernel(
        A: T.Tensor((128, 128), "float32"),
        B: T.Tensor((128, 128), "float32"),
        OutMax: T.Tensor((1,), "float32"),
        OutMin: T.Tensor((1,), "float32"),
        OutSum: T.Tensor((1,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((128, 128), "float32")
                b = T.alloc_fragment((128, 128), "float32")
                rmax = T.alloc_fragment((1,), "float32")
                rmin = T.alloc_fragment((1,), "float32")
                rsum = T.alloc_fragment((1,), "float32")
                T.copy(A, a)
                T.copy(B, b)
                T.reduce_max(a, rmax, dim=None, clear=True)
                T.reduce_max(b, rmax, dim=None, clear=False)
                T.reduce_min(a, rmin, dim=None, clear=True)
                T.reduce_sum(a, rsum, dim=None, clear=True)
                T.copy(rmax, OutMax)
                T.copy(rmin, OutMin)
                T.copy(rsum, OutSum)

    src = tilelang.lower(
        full_reduce_kernel, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void full_reduce_kernel_kernel")[-1]
    assert "__tl_mlu_reduce_all_max(" in body
    assert "__tl_mlu_reduce_min(" in body
    assert "__tl_mlu_reduce_sum(" in body
    assert "__tl_mlu_reduce2d_" not in body


def test_mlu_p2_unroll_pragma_and_assume_no_conflict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T.unroll emits #pragma unroll [N] and T.assume_no_conflict strips hints & suppresses sync."""

    @T.prim_func
    def unroll_and_noconflict(
        X: T.Tensor((4, 128), "float32"),
        Y: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                a = T.alloc_fragment((128,), "float32")
                acc = T.alloc_fragment((128,), "float32")
                T.assume_no_conflict(a)
                T.clear(acc)
                for k in T.unroll(4, unroll_factor=2):
                    T.copy(X[k, :], a, sync=False)
                    for i in T.Parallel(128):
                        acc[i] = acc[i] + a[i]
                for k2 in T.unroll(2):
                    for i in T.Parallel(128):
                        acc[i] = acc[i] + T.float32(1.0)
                T.copy(acc, Y)

    # Mode 1: auto-sync off -> hint stripped, pragmas present.
    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "off")
    src_off = tilelang.lower(
        unroll_and_noconflict, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "#pragma unroll 2" in src_off
    assert "#pragma unroll\n" in src_off
    assert "__tl_mlu_no_conflict" not in src_off

    # Mode 2: auto-sync on -> exempt buffer `a` gets no auto-inserted __sync_io_compute().
    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "1")
    src_on = tilelang.lower(
        unroll_and_noconflict, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "__tl_mlu_no_conflict" not in src_on
    body_on = src_on.split("__mlu_global__ void unroll_and_noconflict_kernel")[-1]
    assert "__sync_io_compute()" not in body_on


def test_mlu_p1_print_and_device_assert_codegen() -> None:
    """T.print and T.device_assert emit on-demand BANG helpers and reject SRAM/WRAM prints."""

    @T.prim_func
    def debug_kernel(
        A: T.Tensor((64,), "float32"),
        B: T.Tensor((64,), "bfloat16"),
    ):
        with T.Kernel(4) as bx:
            a = T.alloc_fragment((64,), "float32")
            b = T.alloc_fragment((64,), "bfloat16")
            T.copy(A, a)
            T.copy(B, b)
            T.print(msg="hello")
            T.print(bx, msg="bx")
            T.print(a, msg="a_buf", max_elems=4)
            T.print(b[2:6], msg="b_slice", task_id=None, max_elems=4)
            T.device_assert(bx >= 0)
            T.device_assert(bx < 4, "bad bx")

    src = tilelang.lower(
        debug_kernel, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "#include <assert.h>" in src
    assert "__tl_mlu_print_msg(" in src
    assert "__tl_mlu_print_i32(" in src
    assert "__tl_mlu_print_buf_f32(" in src
    assert "__tl_mlu_print_buf_bf16(" in src
    assert "__tl_mlu_device_assert(" in src
    assert "__tl_mlu_device_assert_with_msg(" in src

    with pytest.raises(ValueError, match="SRAM/WRAM"):

        @T.prim_func
        def bad_sram_print():
            with T.Kernel(4) as bx:
                s = T.alloc_shared((64,), "float32")
                T.print(s)


def test_mlu_p1_small_vector_rsqrt_and_mixed_row_col_broadcast_codegen() -> None:
    """Small 1D T.Parallel(4) T.rsqrt and mixed row+col broadcast (RMSNorm/LayerNorm) vectorize."""

    @T.prim_func
    def rms_and_ln(
        X: T.Tensor((4, 256), "float32"),
        W: T.Tensor((256,), "float32"),
        Beta: T.Tensor((256,), "float32"),
        Y: T.Tensor((4, 256), "float32"),
    ):
        with T.Kernel(4) as bx:
            if bx == 0:
                x = T.alloc_fragment((4, 256), "float32")
                sq = T.alloc_fragment((4, 256), "float32")
                mean = T.alloc_fragment((4,), "float32")
                rstd = T.alloc_fragment((4,), "float32")
                w = T.alloc_fragment((256,), "float32")
                beta = T.alloc_fragment((256,), "float32")
                y = T.alloc_fragment((4, 256), "float32")
                T.copy(X, x)
                T.copy(W, w)
                T.copy(Beta, beta)
                for i, j in T.Parallel(4, 256):
                    sq[i, j] = x[i, j] * x[i, j]
                T.reduce_sum(sq, rstd, dim=1, clear=True)
                T.reduce_sum(x, mean, dim=1, clear=True)
                for i in T.Parallel(4):
                    mean[i] = mean[i] * T.float32(1.0 / 256.0)
                    rstd[i] = T.rsqrt(rstd[i] * T.float32(1.0 / 256.0) + T.float32(1e-6))
                for i, j in T.Parallel(4, 256):
                    y[i, j] = (x[i, j] - mean[i]) * rstd[i] * w[j] + beta[j]
                T.copy(y, Y)

    src = tilelang.lower(
        rms_and_ln, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void rms_and_ln_kernel")[-1]
    assert "__bang_rsqrt(" in body
    assert "sqrtf(" not in body
    assert "__tl_mlu_ew_f32_sub_scalar(" in body
    assert "__tl_mlu_ew_f32_mul_scalar(" in body
    assert "__tl_mlu_ew_f32_mul(" in body
    assert "__tl_mlu_ew_f32_add(" in body
    # Ensure column-broadcast vector w/beta is NOT hoisted past its 256-elem length.
    assert "1024);\n" not in body.split("__tl_mlu_ew_f32_sub_scalar(")[-1]


def test_mlu_p1_profiler_mlu_support(monkeypatch: pytest.MonkeyPatch) -> None:
    """Profiler _synchronize_tensor_devices recognizes mlu tensors and bench rejects CUDA-only backends."""
    import tilelang.profiler as profiler_mod
    from tilelang.profiler.bench import _do_bench_impl

    synced: list[object] = []
    monkeypatch.setattr(profiler_mod, "device_synchronize", lambda d: synced.append(d))

    class _FakeMluTensor:
        device = type("_Dev", (), {"type": "mlu"})()

    monkeypatch.setattr(profiler_mod.torch, "Tensor", _FakeMluTensor)
    profiler_mod._synchronize_tensor_devices(_FakeMluTensor())
    assert len(synced) == 1 and synced[0].type == "mlu"

    with pytest.raises(ValueError, match='use "event" or "wall" for MLU'):
        _do_bench_impl(
            lambda: None,
            warmup=1,
            rep=1,
            _n_warmup=1,
            _n_repeat=1,
            quantiles=None,
            fast_flush=True,
            backend="cupti",
            return_mode="mean",
            device_idx=profiler_mod.torch.device("mlu:0"),
            cache_size=1,
        )


def test_mlu_gdram2sram_2d_strided_copy_and_conv_dyn_acc_and_view_codegen() -> None:
    """2D strided GDRAM->SRAM T.copy lowers to a single 2D __memcpy[_async] on MPU;
    T.conv.matmul supports PrimExpr accumulate; T.view reuses fragment NRAM for
    T.Parallel + T.reduce_sum(dim=0) without extra allocation."""

    @T.prim_func
    def strided_sram_conv_view(
        Hidden: T.Tensor((T.dynamic("m"), 512), "bfloat16"),
        Weight: T.Tensor((256, 512), "bfloat16"),
        OutSum: T.Tensor((128,), "float32"),
    ):
        with T.Kernel(4) as bx:
            im = T.ipu_id()
            s_a = T.alloc_shared((512, 256), "bfloat16")
            s_b = T.alloc_shared((256, 256), "bfloat16")
            a = T.alloc_fragment((128, 256), "bfloat16")
            wram = T.alloc_wram((262144,), "bfloat16")
            logits = T.alloc_fragment((128, 256), "float32")
            logits_t = T.alloc_fragment((256, 128), "float32")
            exp_t = T.view(logits, (256, 128))
            row_max = T.alloc_fragment((128,), "float32")
            row_sum = T.alloc_fragment((128,), "float32")

            for ko in T.serial(2):
                k = ko * 256
                T.copy(Hidden[0:512, k : k + 256], s_a, check_bounds=False)
                T.copy(Weight[0:256, k : k + 256], s_b, sync=False, check_bounds=False)
                T.bang.sync_cluster_cmv(0)
                T.copy(s_a[im * 128 : (im + 1) * 128, :], a, check_bounds=False)
                T.conv.reshape_filter(wram, s_b, 256, 256)
                T.sync("move")
                T.conv.matmul(logits, a, wram, 256, 128, 256, accumulate=(ko > 0))
                T.bang.sync_cluster_cmv(1)

            T.sync("io")
            T.transpose(logits, logits_t)
            T.reduce_max(logits_t, row_max, dim=0, clear=True)
            for j, i in T.Parallel(256, 128):
                exp_t[j, i] = T.exp2(logits_t[j, i] - row_max[i])
            T.reduce_sum(exp_t, row_sum, dim=0, clear=True)
            T.copy(row_sum, OutSum, check_bounds=False)

    src = tilelang.lower(
        strided_sram_conv_view, target="mlu590", enable_device_compile=False
    ).kernel_source
    body = src.split("__mlu_global__ void strided_sram_conv_view_kernel")[-1]
    assert "__is_mpu()" in body
    mpu_part, ipu_part = body.split("} else {", 1)
    assert "__memcpy(" in mpu_part and "GDRAM2SRAM, 512, 1024, 511)" in mpu_part
    assert "__memcpy_async(" in mpu_part and "GDRAM2SRAM, 512, 1024, 255)" in mpu_part
    assert "__tl_mlu_ld_sram_gdram_n(" not in mpu_part
    assert "__tl_mlu_conv_gen(" in ipu_part
    assert "__bang_cycle_sub(" in ipu_part
    assert "__tl_mlu_ew_f32_exp2(" in ipu_part
    assert "__tl_mlu_reduce2da_sum(" in ipu_part


def test_mlu_dma_extensions_3d_sram_wram_cast_codegen() -> None:
    """SRAM2GDRAM, 2D SRAM<->NRAM, 3D __memcpy, WRAM T.copy alignment guard,
    dynamic >65536 row chunking, and GDRAM(bf16)->NRAM(f32) cast-on-copy."""

    @T.prim_func
    def sram_and_3d_and_wram(
        A: T.Tensor((16, 32, 64), "bfloat16"),
        B: T.Tensor((16, 32, 64), "bfloat16"),
        BigG: T.Tensor((65540, 8), "int8"),
        OutF32: T.Tensor((64, 64), "float32"),
        InBf16: T.Tensor((64, 128), "bfloat16"),
    ):
        with T.Kernel(4) as bx:
            s0 = T.alloc_shared((32, 64), "bfloat16")
            s1 = T.alloc_shared((32, 64), "bfloat16")
            s_big = T.alloc_shared((65540, 4), "int8")
            f0 = T.alloc_fragment((8, 64), "bfloat16")
            w = T.alloc_wram((32, 64), "bfloat16")
            f_3d = T.alloc_fragment((8, 16, 64), "bfloat16")
            f_f32 = T.alloc_fragment((64, 64), "float32")
            T.copy(A[0, 0:32, 0:64], s0, check_bounds=False)
            T.sync("cluster")
            T.copy(s0, s1, check_bounds=False)
            T.copy(s1[0:8, 0:32], f0[0:8, 0:32], check_bounds=False)
            T.copy(f0[0:8, 0:32], w[0:8, 0:32], check_bounds=False)
            T.copy(BigG[0:65540, 0:4], s_big, check_bounds=False)
            T.sync("cluster")
            T.copy(s1, B[0, 0:32, 0:64], check_bounds=False)
            T.copy(A[0:8, 0:16, 0:32], f_3d[0:8, 0:16, 0:32], check_bounds=False)
            for i, j in T.Parallel(64, 64):
                f_f32[i, j] = T.cast(InBf16[i, j], "float32")
            T.copy(f_f32, OutF32, check_bounds=False)

    src = tilelang.lower(
        sram_and_3d_and_wram, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "SRAM2SRAM" in src
    assert "SRAM2GDRAM" in src
    assert "SRAM2NRAM" in src
    assert "NRAM2WRAM" in src
    assert "__bang_bfloat162float(" in src
    assert "65536" in src and "GDRAM2SRAM" in src  # >65536 row chunking (65536-row chunk loop)

    @T.prim_func
    def bad_wram_1d_align(X: T.Tensor((10,), "bfloat16")):
        with T.Kernel(1) as bx:
            w = T.alloc_wram((16,), "bfloat16")
            T.copy(X[0:10], w[0:10], check_bounds=False)

    with pytest.raises(ValueError, match="16-byte aligned"):
        tilelang.lower(bad_wram_1d_align, target="mlu590", enable_device_compile=False)

    @T.prim_func
    def bad_wram_2d_stride(X: T.Tensor((4, 16), "bfloat16")):
        with T.Kernel(1) as bx:
            w = T.alloc_wram((4, 10), "bfloat16")  # 20B dst_stride not 8B-aligned
            T.copy(X[0:4, 0:8], w[0:4, 0:8], check_bounds=False)

    with pytest.raises(ValueError, match="8-byte aligned"):
        tilelang.lower(bad_wram_2d_stride, target="mlu590", enable_device_compile=False)


def test_mlu_dual_io_streams_and_gather_scatter_and_reserve_codegen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """io0/io1 async DMA + __sync_io0_io1_move_compute, __gather/__scatter, and
    strict 128 KiB stack reserve + mtp_617 shared NRAM+WRAM capacity check."""

    @T.prim_func
    def dual_io_and_gs(
        Src: T.Tensor((64, 128), "bfloat16"),
        Dst: T.Tensor((64, 128), "bfloat16"),
        Idx: T.Tensor((64,), "uint32"),
    ):
        with T.Kernel(1) as bx:
            a = T.alloc_fragment((64, 128), "bfloat16")
            b = T.alloc_fragment((64, 128), "bfloat16")
            idx_n = T.alloc_fragment((64,), "uint32")
            T.copy(Idx, idx_n, check_bounds=False)
            T.copy(Src, a, io_stream=0, check_bounds=False)
            T.sync_queue_pair("compute", "io0")
            for i, j in T.grid(64, 128):
                b[i, j] = Src[idx_n[i], j]
            T.copy(b, Dst, io_stream=1, check_bounds=False)
            T.sync("io1")

    monkeypatch.setenv("TL_MLU_AUTO_SYNC", "insert")
    src = tilelang.lower(
        dual_io_and_gs, target="mlu590", enable_device_compile=False
    ).kernel_source
    assert "__memcpy_io0_async(" in src
    assert "__memcpy_io1_async(" in src
    assert "__sync_io0_io1_move_compute<true, false, false, false, false, false, false, true>();" in src
    assert "__sync_io0_io1_move_compute<false, true, false, false, true, true, true, true>();" in src
    assert "__bang_mul_scalar(" in src
    assert "__gather(" in src

    @T.prim_func
    def nram_400k(X: T.Tensor((102400,), "float32")):
        with T.Kernel(1) as bx:
            buf = T.alloc_fragment((102400,), "float32")  # 400 KiB > 384 KiB
            T.copy(X, buf)
            T.copy(buf, X)

    monkeypatch.setenv("TL_MLU_STRICT_STACK_RESERVE", "1")
    with pytest.raises(ValueError, match="MLU590 NRAM capacity exceeded"):
        tilelang.lower(nram_400k, target="mlu590", enable_device_compile=False)
    monkeypatch.delenv("TL_MLU_STRICT_STACK_RESERVE", raising=False)


def test_mlu_perf_warn_and_unaligned_cast_copy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """TL_MLU_PERF_WARN / TL_MLU_MEM_REPORT reports sub-64B / sub-512B GDRAM writes
    and scalar GDRAM fallback loops; cast-on-copy does not require count % 64 == 0."""

    @T.prim_func
    def unaligned_cast_and_narrow_write(
        A: T.Tensor((4, 10), "float32"),
        B: T.Tensor((4, 10), "bfloat16"),
    ):
        with T.Kernel(1) as bx:
            frag = T.alloc_fragment((4, 10), "float32")
            T.copy(A, frag, check_bounds=False)
            T.copy(frag, B, check_bounds=False)

    monkeypatch.setenv("TL_MLU_MEM_REPORT", "1")
    src = tilelang.lower(
        unaligned_cast_and_narrow_write, target="mlu590", enable_device_compile=False
    ).kernel_source
    err = capsys.readouterr().err
    assert "__bang_float2bfloat16(" in src
    assert "__memcpy(" in src
    assert "[MLU perf] NRAM2GDRAM segment 80B is < 512B or not 512B-aligned" in err

    @T.prim_func
    def sub64_write_and_scalar_gdram(
        Out: T.Tensor((4, 32), "bfloat16"),
        Idx: T.Tensor((16,), "int32"),
    ):
        with T.Kernel(1) as bx:
            frag = T.alloc_fragment((4, 16), "bfloat16")
            T.copy(Out[0:4, 0:16], frag, check_bounds=False)
            T.copy(frag, Out[0:4, 0:16], check_bounds=False)
            for i in T.serial(16):
                Out[0, Idx[i]] = T.bfloat16(1.0)

    monkeypatch.delenv("TL_MLU_MEM_REPORT", raising=False)
    monkeypatch.setenv("TL_MLU_PERF_WARN", "1")
    tilelang.lower(
        sub64_write_and_scalar_gdram, target="mlu590", enable_device_compile=False
    )
    err = capsys.readouterr().err
    assert "[MLU perf] NRAM2GDRAM segment 32B < 64B triggers DRAM Read-Modify-Write" in err
    assert "[MLU perf] scalar GDRAM access in loop" in err















