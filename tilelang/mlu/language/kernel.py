"""MLU dialect of ``T.Kernel``.

Mirrors ``tilelang/ascend/language/kernel.py``: MLU launches a grid of IPU
tasks / logical clusters with no SIMT ``threadIdx`` domain or CUDA
``cluster_dims``. Declaring ``Kernel(*blocks, prelude=None)`` in the MLU
dialect rejects ``threads=`` and ``cluster_dims=`` immediately at Python
trace time rather than waiting for ``MaterializeKernelLaunch``.
"""

from __future__ import annotations

from tvm import tirx

from tilelang.language.kernel import (
    KernelLaunchFrame,
    get_block_binding,
    get_block_bindings,
    get_block_extent,
    get_block_extents,
    kernel_launch_factory,
    launch_kernel,
)

__all__ = [
    "Kernel",
    "get_block_binding",
    "get_block_bindings",
    "get_block_extent",
    "get_block_extents",
]


@kernel_launch_factory
def Kernel(
    *blocks: int | tirx.PrimExpr,
    prelude: str | None = None,
) -> KernelLaunchFrame:
    """Construct an MLU kernel launch frame (1-D to 3-D task/cluster grid).

    MLU has no SIMT thread dimension at kernel scope; ``threads=`` and
    ``cluster_dims=`` are intentionally absent from this signature.

    Parameters
    ----------
    *blocks : int | PrimExpr
        Grid extents along ``(x,)``, ``(x, y)``, or ``(x, y, z)``.
    prelude : str, optional
        BANG C prelude injected before the generated kernel.
    """
    if not (1 <= len(blocks) <= 3):
        raise ValueError(
            f"MLU T.Kernel expects 1 to 3 grid dimensions, got {len(blocks)}: {blocks}."
        )
    return launch_kernel(blocks, prelude=prelude)
