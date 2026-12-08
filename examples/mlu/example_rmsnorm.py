"""Row-wise RMSNorm on MLU590 -- the MLU counterpart of
``examples/ascend/example_rmsnorm.py``.

Written in 100% high-level TileLang (``T.Parallel`` + ``T.reduce_sum`` +
``T.rsqrt`` + ``tilelang.profiler.do_bench``, zero ``T.bang.*`` calls):

- ``for i, j in T.Parallel(ROWS, d): sq[i, j] = x[i, j] * x[i, j]`` lowers to
  vectorized ``__tl_mlu_ew_f32_mul``.
- ``T.reduce_sum(sq, rstd, dim=1, clear=True)`` lowers to ``__tl_mlu_reduce_sum``.
- ``for i in T.Parallel(ROWS): rstd[i] = T.rsqrt(...)`` auto-stages the small
  vector into 64-lane NFU ``__bang_rsqrt`` (zero scalar-unit tax).
- ``for i, j in T.Parallel(ROWS, d): y[i, j] = x[i, j] * w[j] * rstd[i]``
  auto-lowers the mixed row+column broadcast into a per-row vector chain.

    python examples/mlu/example_rmsnorm.py [--no-bench]
"""

import argparse

import torch

import tilelang
import tilelang.mlu.language as T
from tilelang.profiler import do_bench

N_TASKS = 4  # Union1 launches are cluster-granular: keep a multiple of 4
ROWS = 4  # rows per task per round


@tilelang.jit(target="mlu")
def rms_norm(batch: int, d: int, eps: float = 1e-6):
    """Build Y[batch, d] = X * rsqrt(mean(X^2) + eps) * W."""
    if batch <= 0 or batch % (N_TASKS * ROWS):
        raise ValueError(
            f"batch must be a positive multiple of {N_TASKS * ROWS}, "
            f"got {batch}")
    if d <= 0 or d % 64:
        raise ValueError(f"d must be a positive multiple of 64, got {d}")

    rounds = batch // (N_TASKS * ROWS)

    @T.prim_func
    def kernel(
        A: T.Tensor((batch, d), "float32"),  # X input
        B: T.Tensor((d,), "float32"),  # W weight
        C: T.Tensor((batch, d), "float32"),  # Y output
    ):
        with T.Kernel(N_TASKS) as bx:
            x = T.alloc_fragment((ROWS, d), "float32")
            sq = T.alloc_fragment((ROWS, d), "float32")
            rstd = T.alloc_fragment((ROWS,), "float32")
            w = T.alloc_fragment((d,), "float32")
            y = T.alloc_fragment((ROWS, d), "float32")
            T.copy(B, w)
            for r in T.serial(rounds):
                row0 = (r * N_TASKS + bx) * ROWS
                T.copy(A[row0:row0 + ROWS, :], x)
                for i, j in T.Parallel(ROWS, d):
                    sq[i, j] = x[i, j] * x[i, j]
                T.reduce_sum(sq, rstd, dim=1, clear=True)
                for i in T.Parallel(ROWS):
                    rstd[i] = T.rsqrt(rstd[i] * (1.0 / d) + eps)
                for i, j in T.Parallel(ROWS, d):
                    y[i, j] = x[i, j] * w[j] * rstd[i]
                T.copy(y, C[row0:row0 + ROWS, :])

    return kernel


def ref_program(x: torch.Tensor, weight: torch.Tensor,
                eps: float = 1e-6) -> torch.Tensor:
    """Reference: PyTorch RMSNorm."""
    rstd = torch.rsqrt(x.float().pow(2).mean(-1) + eps)
    return x.float() * rstd.unsqueeze(-1) * weight.float().unsqueeze(0)


def run_regression_perf(batch: int, d: int, eps: float = 1e-6) -> None:
    kernel = rms_norm(batch, d, eps)
    x = torch.randn(batch, d, device="mlu", dtype=torch.float32)
    weight = torch.randn(d, device="mlu", dtype=torch.float32)
    y = torch.empty(batch, d, device="mlu", dtype=torch.float32)
    ms = do_bench(
        lambda: kernel(x, weight, y),
        _n_warmup=5,
        _n_repeat=20,
        return_mode="median",
    )
    num_bytes = (2 * x.numel() + weight.numel()) * x.element_size()
    bandwidth = num_bytes / (ms * 1e-3) / 1e9
    print(f"rmsnorm (batch={batch}, d={d}): {ms * 1000:.2f} us | "
          f"{bandwidth:.2f} GB/s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction,
                        default=True, help="benchmark after correctness")
    args = parser.parse_args()
    batch, d, eps = 128, 4096, 1e-6
    x = torch.randn(batch, d, device="mlu", dtype=torch.float32)
    weight = torch.randn(d, device="mlu", dtype=torch.float32)
    y = torch.empty(batch, d, device="mlu", dtype=torch.float32)
    kernel = rms_norm(batch, d, eps)
    kernel(x, weight, y)
    torch.testing.assert_close(y, ref_program(x, weight, eps),
                               rtol=1e-4, atol=1e-4)
    print(f"PASS rmsnorm batch={batch} d={d}")
    if args.bench:
        run_regression_perf(batch, d, eps)


if __name__ == "__main__":
    main()