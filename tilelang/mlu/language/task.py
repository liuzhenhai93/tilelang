"""Task and cluster identifiers exposed to MLU kernels.

A cluster kernel's linear task id is ``cluster * 4 + ipu``; ``ipu_id()``
(``bx % 4``) selects the IPU within the cluster and ``cluster_id()``
(``bx // 4``) selects the cluster. Resolving against the active ``T.Kernel``
block binding preserves the ``[0, grid_x)`` range for TVM's symbolic
analyzer, falling back to ``taskIdX`` outside a kernel frame.
"""

from __future__ import annotations

from tvm import tirx
from tvm.target import Target

from .kernel import get_block_binding

DEFAULT_NUM_CLUSTERS = 8
IPUS_PER_CLUSTER = 4


def _target_int_attr(attr_name: str, default: int) -> int:
    try:
        target = Target.current(allow_none=True)
        if target is not None and getattr(target.kind, "name", None) == "mlu":
            val = target.attrs.get(attr_name, None)
            if val is not None:
                return int(val)
    except Exception:
        pass
    return default


def num_clusters() -> int:
    """Number of clusters on the active MLU target (8 on MLU590)."""
    return _target_int_attr("cluster_dim", DEFAULT_NUM_CLUSTERS)


def cores_per_cluster() -> int:
    """Number of IPU cores per cluster on the active MLU target (4 on MLU590)."""
    return _target_int_attr("core_dim", IPUS_PER_CLUSTER)


def num_ipus() -> int:
    """Total resident IPU count (``num_clusters() * cores_per_cluster()``, 32 on MLU590)."""
    return num_clusters() * cores_per_cluster()


def _active_task_id() -> "tirx.PrimExpr":
    try:
        bx = get_block_binding(0)
        if bx is not None:
            return bx
    except Exception:
        pass
    return task_id()


def task_id() -> "tirx.PrimExpr":
    """The linear task id as an int32 expression."""
    return tirx.call_extern("int32", "taskIdX")


def task_dim() -> "tirx.PrimExpr":
    """The total task count (taskDim) as an int32 expression."""
    return tirx.call_extern("int32", "taskDim")


def cluster_id(cores_per_cluster: int | None = None) -> "tirx.PrimExpr":
    """The cluster index ``task_id // cores_per_cluster`` (default from active MLU target)."""
    c = _target_int_attr("core_dim", IPUS_PER_CLUSTER) if cores_per_cluster is None else cores_per_cluster
    return tirx.floordiv(_active_task_id(), tirx.IntImm("int32", c))


def ipu_id(cores_per_cluster: int | None = None) -> "tirx.PrimExpr":
    """The intra-cluster IPU index ``task_id % cores_per_cluster`` (0..3 on MLU590)."""
    c = _target_int_attr("core_dim", IPUS_PER_CLUSTER) if cores_per_cluster is None else cores_per_cluster
    return tirx.floormod(_active_task_id(), tirx.IntImm("int32", c))
