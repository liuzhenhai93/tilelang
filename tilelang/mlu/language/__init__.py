"""MLU language dialect: common TileLang plus MLU extensions.

Mirrors ``tilelang/ascend/language``: kernels import the whole dialect as
one namespace -- ``import tilelang.mlu.language as T`` -- and get the
common surface (``T.Tensor``/``T.Kernel``/``T.copy``/``T.gemm``/...)
plus the MLU extensions (``T.conv.*``, ``T.bang.*``, ``T.alloc_wram``,
``T.sync``, ``T.sync_io_move_compute``, ``T.sync_queue_pair``,
``T.task_id``) from a single import.
"""

from __future__ import annotations

from tilelang.language.common import *  # noqa: F401,F403
from tilelang.language.common import __all__ as _COMMON_ALL

from .alloc import alloc_shared, alloc_wram  # noqa: F401 (alloc_shared defaults to scope="shared")
from .atomic_op import atomic_add  # noqa: F401 (shadows the common atomic_add)
from .bang import bang  # noqa: F401 (exposed as T.bang.*)
from .conv import conv  # noqa: F401 (exposed as T.conv.*)
from .copy_op import cluster_copy, copy, transpose  # noqa: F401 (shadows common copy/transpose)
from .fill_op import clear, fill  # noqa: F401 (shadows common fill/clear with MPU __sramset)
from .kernel import (  # noqa: F401 (shadows common Kernel to reject threads=/cluster_dims=)
    Kernel,
    get_block_binding,
    get_block_bindings,
    get_block_extent,
    get_block_extents,
)
from .loop import unroll  # noqa: F401 (supports unroll_factor=N -> #pragma unroll N)
from .print import device_assert, print  # noqa: F401,A004 (MLU __bang_printf & assert)
from .reduce_op import reduce, reduce_max, reduce_min, reduce_sum  # noqa: F401 (supports dim=None)
from .staging import stage_load  # noqa: F401
from .sync import (  # noqa: F401
    assume_no_conflict,
    sync,
    sync_io0_io1_move_compute,
    sync_io_move_compute,
    sync_queue_pair,
)
from .task import (  # noqa: F401
    cluster_id,
    cores_per_cluster,
    ipu_id,
    num_clusters,
    num_ipus,
    task_dim,
    task_id,
)
from .tile_schedule import MluClusterWaveScheduler, MluTileScheduler  # noqa: F401

__tilelang_dialect__ = "mlu"

_MLU_API_ALL = (
    "Kernel",
    "MluClusterWaveScheduler",
    "MluTileScheduler",
    "alloc_shared",
    "alloc_wram",
    "assume_no_conflict",
    "atomic_add",
    "bang",
    "clear",
    "cluster_copy",
    "cluster_id",
    "conv",
    "copy",
    "cores_per_cluster",
    "device_assert",
    "fill",
    "get_block_binding",
    "get_block_bindings",
    "get_block_extent",
    "get_block_extents",
    "ipu_id",
    "num_clusters",
    "num_ipus",
    "print",
    "reduce",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "stage_load",
    "sync",
    "sync_io0_io1_move_compute",
    "sync_io_move_compute",
    "sync_queue_pair",
    "task_dim",
    "task_id",
    "transpose",
    "unroll",
)

__all__ = tuple(dict.fromkeys((*_COMMON_ALL, *_MLU_API_ALL)))