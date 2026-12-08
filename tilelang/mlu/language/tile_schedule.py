"""MLU persistent tile scheduler built on TileLang ``@meta_class``.

Mirrors ``tilelang/ascend/language/tile_schedule.py`` (``AscendTileScheduler``):
distributes a 2D ``(M, N)`` tile grid across MLU persistent workers (IPUs or
clusters) with optional L2 group-M swizzling and emits ``T.assume`` bounds in
``tile()`` so dynamic-shape slices prove in-bounds cleanly.

Example
-------
.. code-block:: python

    with T.Kernel(32) as bx:
        sched = T.MluTileScheduler(
            block_m=128, block_n=128, shape_m=M, shape_n=N, num_workers=32
        )
        sched.init(bx)
        while sched.valid():
            m0, n0, actual_m, actual_n = sched.tile()
            ...
            sched.next_block()
"""

from __future__ import annotations

import tilelang.language as T
from tilelang.language.meta import inline, meta_class
from tilelang.language.tile_schedule import BaseTileScheduler
from .task import cluster_id as _cluster_id
from .task import num_clusters as _num_clusters
from .task import num_ipus as _num_ipus

__all__ = ["MluClusterWaveScheduler", "MluTileScheduler"]

MLU590_NUM_CLUSTERS = 8
MLU590_NUM_IPUS = 32


@meta_class
class MluTileScheduler(BaseTileScheduler):
    """Persistent 2D tile scheduler for MLU IPUs or clusters with L2 swizzle.

    Parameters
    ----------
    block_m, block_n : int
        Tile extents along M and N.
    shape_m, shape_n : int | PrimExpr
        Problem dimensions (may be ``T.dynamic`` symbols).
    num_workers : int | PrimExpr, optional
        Persistent stride (resident workers). Defaults to 8 when
        ``cluster_mode=True`` else 32 (MLU590 IPU count).
    cluster_mode : bool
        Convenience default selector for ``num_workers`` (8 clusters vs 32 IPUs).
    swizzle_size : int
        L2 super-row height along M (default ``4``; ``1`` = plain row-major).
    stateful : bool
        Allocate ``T.alloc_var`` cursor buffers for ``init/valid/next_block``.
    name : str, optional
        Optional prefix for generated state buffer names.
    """

    def __init__(
        self,
        *,
        block_m: int,
        block_n: int,
        shape_m,
        shape_n,
        num_workers=None,
        cluster_mode: bool = False,
        swizzle_size: int = 4,
        stateful: bool = True,
        name: str | None = None,
    ):
        super().__init__(stateful=stateful, name=name)
        if swizzle_size < 1:
            raise ValueError(f"swizzle_size must be >= 1, got {swizzle_size}")
        self._block_m = block_m
        self._block_n = block_n
        self._shape_m = shape_m
        self._shape_n = shape_n
        self._num_workers = (
            num_workers
            if num_workers is not None
            else (_num_clusters() if cluster_mode else _num_ipus())
        )
        self._swizzle_size = swizzle_size
        self._num_m_tiles = T.ceildiv(shape_m, block_m)
        self._num_n_tiles = T.ceildiv(shape_n, block_n)
        self._total_tiles = self._num_m_tiles * self._num_n_tiles

    def coord(self, linear_idx):
        """Decode a linear tile index into ``(m_tile, n_tile)`` (store-free)."""
        if self._swizzle_size <= 1:
            return linear_idx // self._num_n_tiles, linear_idx % self._num_n_tiles
        group_m = self._swizzle_size
        panel_tiles = group_m * self._num_n_tiles
        group_id = linear_idx // panel_tiles
        first_m = group_id * group_m
        group_size_m = T.min(self._num_m_tiles - first_m, group_m)
        in_group = linear_idx % panel_tiles
        m_tile = first_m + in_group % group_size_m
        n_tile = in_group // group_size_m
        return m_tile, n_tile

    def update_current_idx(self, linear_idx):
        m_tile, n_tile = self.coord(linear_idx)
        self._m_idx[0] = m_tile
        self._n_idx[0] = n_tile

    def next_block(self):
        """Advance this worker to its next persistent tile."""
        self.next_tile(self._num_workers)

    @inline
    def tile(self):
        """Return ``(m0, n0, actual_m, actual_n)`` and emit in-bounds ``T.assume``s."""
        m_tile = self._m_idx[0]
        n_tile = self._n_idx[0]
        m0 = m_tile * self._block_m
        n0 = n_tile * self._block_n
        actual_m = T.min(self._block_m, self._shape_m - m0)
        actual_n = T.min(self._block_n, self._shape_n - n0)
        T.assume(m0 >= 0)
        T.assume(n0 >= 0)
        T.assume(actual_m > 0)
        T.assume(actual_n > 0)
        T.assume(m0 + actual_m <= self._shape_m)
        T.assume(n0 + actual_n <= self._shape_n)
        return m0, n0, actual_m, actual_n


@meta_class
class MluClusterWaveScheduler:
    """Stateless persistent cluster-wave scheduler for ``(batch, heads, num_tiles)``.

    Designed for Cluster-SRAM kernels (MHA/GQA forward & backward, MoE) where
    both the cluster MPU and its 4 IPUs must execute identical wave loops and
    guards for ``__sync_cluster`` parity without NRAM cursor state::

        sched = T.MluClusterWaveScheduler(batch=batch, heads=heads, num_tiles=num_k_tiles)
        for wave_idx in T.serial(sched.num_waves):
            if sched.has_tile(wave_idx):
                b, h, k_tile_idx = sched.decode(wave_idx)
    """

    def __init__(
        self,
        *,
        batch,
        heads,
        num_tiles,
        num_clusters: int | None = None,
        cluster_idx=None,
    ):
        self._batch = batch
        self._heads = heads
        self._num_tiles = num_tiles
        self._num_clusters = _num_clusters() if num_clusters is None else num_clusters
        self._cluster_id = _cluster_id() if cluster_idx is None else cluster_idx
        self._total_tiles = batch * heads * num_tiles
        self.num_waves = (self._total_tiles + self._num_clusters - 1) // self._num_clusters

    @inline
    def tile_linear_idx(self, wave_idx):
        return wave_idx * self._num_clusters + self._cluster_id

    @inline
    def has_tile(self, wave_idx):
        return self.tile_linear_idx(wave_idx) < self._total_tiles

    @inline
    def decode(self, wave_idx):
        """Return ``(b, h, tile_idx)`` for ``wave_idx``."""
        idx = self.tile_linear_idx(wave_idx)
        bh = idx // self._num_tiles
        b = bh // self._heads
        h = bh % self._heads
        tile_idx = idx % self._num_tiles
        return b, h, tile_idx

