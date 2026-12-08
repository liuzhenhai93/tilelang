"""Vector addition on MLU590 -- the MLU counterpart of
``examples/ascend/example_vecadd.py``.

Each of the four tasks owns strided ``tile``-element slices: every
iteration copies its GDRAM slices into NRAM fragments, adds them with
the plain ``T.Parallel`` loop (the compiler lowers the chain to the
vectorized ``__tl_mlu_ew_*`` ops), and copies the result back. The
iteration count spreads the three DMA streams the same way the ascend
demo's ``T.Pipelined`` loop does.

    python examples/mlu/example_vecadd.py [--no-bench]
"""

import argparse

import torch

import tilelang
import tilelang.mlu.language as T
from tilelang.profiler import do_bench

N_TASKS = 4  # Union1 launches are cluster-granular: keep a multiple of 4
TILE = 8192  # f32 NRAM fragments: 3 x 32 KiB, far under the 512 KiB NRAM


@tilelang.jit(target="mlu")
def vector_add(n: int, tile: int = TILE, num_tasks: int = N_TASKS):
    """Build C[n] = A[n] + B[n] as strided per-task tiles."""
    if n <= 0 or n % (tile * num_tasks):
        raise ValueError(
            f"n must be a positive multiple of {tile * num_tasks}, got {n}")

    iterations = n // (tile * num_tasks)

    @T.prim_func
    def kernel(
        A: T.Tensor((n,), "float32"),
        B: T.Tensor((n,), "float32"),
        C: T.Tensor((n,), "float32"),
    ):
        with T.Kernel(num_tasks) as bx:
            a = T.alloc_fragment((tile,), "float32")
            b = T.alloc_fragment((tile,), "float32")
            c = T.alloc_fragment((tile,), "float32")
            for step in T.serial(iterations):
                base = (step * num_tasks + bx) * tile
                T.copy(A[base:base + tile], a)
                T.copy(B[base:base + tile], b)
                for i in T.Parallel(tile):
                    c[i] = a[i] + b[i]
                T.copy(c, C[base:base + tile])

    return kernel


def run_regression_perf(n: int, iters: int = 20) -> None:
    kernel = vector_add(n)
    a = torch.randn(n, device="mlu", dtype=torch.float32)
    b = torch.randn(n, device="mlu", dtype=torch.float32)
    c = torch.empty(n, device="mlu", dtype=torch.float32)
    ms = do_bench(
        lambda: kernel(a, b, c),
        _n_warmup=5,
        _n_repeat=iters,
        return_mode="median",
    )
    num_bytes = 3 * n * a.element_size()  # two reads + one write
    bandwidth = num_bytes / (ms * 1e-3) / 1e9
    print(f"vecadd (N={n}): {ms * 1000:.2f} us | {bandwidth:.2f} GB/s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=2 ** 24)
    parser.add_argument("--bench", action=argparse.BooleanOptionalAction,
                        default=True, help="benchmark after correctness")
    args = parser.parse_args()

    kernel = vector_add(args.n)
    a = torch.randn(args.n, device="mlu", dtype=torch.float32)
    b = torch.randn(args.n, device="mlu", dtype=torch.float32)
    c = torch.empty(args.n, device="mlu", dtype=torch.float32)
    kernel(a, b, c)
    torch.testing.assert_close(c, a + b, rtol=1e-5, atol=1e-5)
    print(f"PASS vecadd n={args.n}")
    if args.bench:
        run_regression_perf(args.n)


if __name__ == "__main__":
    main()