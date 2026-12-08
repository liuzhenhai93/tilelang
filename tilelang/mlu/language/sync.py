"""MLU queue and cluster synchronization primitives."""

from __future__ import annotations

from tvm import tirx


def sync(scope: str = "cluster"):
    """Queue/barrier synchronization for the MLU backend.

    ``"cluster"``  → ``__sync_cluster()``: cluster-wide barrier (MPU + IPUs).
    ``"io"``       → ``__sync_io()``: drain this IPU's async GDRAM↔NRAM copies.
    ``"io0"``      → drain IO0 (``__sync_io0_io1_move_compute<true, false, ...>``).
    ``"io1"``      → drain IO1 (``__sync_io0_io1_move_compute<false, true, ...>``).
    ``"move"``     → ``__sync_move()``: drain on-chip NRAM↔WRAM moves. Reserved:
                     ``T.gemm`` inserts these internally around its WRAM filter.
    ``"compute"``  → ``__sync_compute()``: drain the compute queues. Reserved:
                     ``T.gemm`` inserts these internally before reusing WRAM.

    ``sync`` only waits. To overlap a DMA with compute, issue the next
    ``T.copy`` early (the MLU lowering emits ``__memcpy_async`` for ring-buffer
    slots) and let a later ``sync("io")`` wait for it. Because ``T.gemm``
    internally drains the compute queues and copies its filter synchronously,
    a ring-buffer slot is safe to overwrite once the consuming ``T.gemm`` has
    returned.
    """
    if scope == "io0":
        return sync_io0_io1_move_compute(
            True, False, False, False, True, True, True, True
        )
    if scope == "io1":
        return sync_io0_io1_move_compute(
            False, True, False, False, True, True, True, True
        )
    if scope not in ("cluster", "io", "move", "compute"):
        raise ValueError(f"unknown sync scope: {scope}")
    return tirx.call_extern("void", "__sync_" + scope)


def sync_io_move_compute(
    ioproducer: bool = True,
    moveproducer: bool = True,
    computeproducer: bool = True,
    ioconsumer: bool = True,
    moveconsumer: bool = True,
    computeconsumer: bool = True,
):
    """``__sync_io_move_compute``: later consumer-queue ops wait for prior producer-queue ops.

    Arguments follow the BANG C order: three producer flags, then three
    consumer flags. Defaults are all true, which is the no-argument form:
    later IO, Move, and Compute wait until all three queues have drained.
    A queue that is both producer and consumer waits for its own prior ops.
    Producer flags cannot all be false, and consumer flags cannot all be false.

    ``T.sync_io_move_compute(True, False, False, False, True, False)`` is
    the MSDA edge: later Move waits for prior IO. Queues that are not
    consumers are not held, so the scalar keeps issuing them.
    """
    producers = (ioproducer, moveproducer, computeproducer)
    consumers = (ioconsumer, moveconsumer, computeconsumer)
    if not any(producers):
        raise ValueError("sync_io_move_compute requires a producer queue")
    if not any(consumers):
        raise ValueError("sync_io_move_compute requires a consumer queue")
    if all(producers) and all(consumers):
        return tirx.call_extern("void", "__sync_io_move_compute")
    return tirx.call_extern(
        "void",
        "__sync_io_move_compute",
        *[tirx.IntImm("int32", int(flag)) for flag in (*producers, *consumers)],
    )


def sync_io0_io1_move_compute(
    io0producer: bool = True,
    io1producer: bool = True,
    moveproducer: bool = True,
    computeproducer: bool = True,
    io0consumer: bool = True,
    io1consumer: bool = True,
    moveconsumer: bool = True,
    computeconsumer: bool = True,
):
    """``__sync_io0_io1_move_compute<...>``: dual-IO queue synchronization.

    BANG C Developer Guide §3.19.9: C++ template taking 4 producer flags
    (IO0, IO1, Move, Compute) followed by 4 consumer flags. Neither producer
    flags nor consumer flags may all be false.
    """
    producers = (io0producer, io1producer, moveproducer, computeproducer)
    consumers = (io0consumer, io1consumer, moveconsumer, computeconsumer)
    if not any(producers):
        raise ValueError("sync_io0_io1_move_compute requires a producer queue")
    if not any(consumers):
        raise ValueError("sync_io0_io1_move_compute requires a consumer queue")
    if all(producers) and all(consumers):
        return tirx.call_extern("void", "__sync_io0_io1_move_compute")
    tmpl = ", ".join("true" if flag else "false" for flag in (*producers, *consumers))
    return tirx.call_extern("void", f"__sync_io0_io1_move_compute<{tmpl}>")


def sync_queue_pair(consumer: str, producer: str):
    """Later ops on the first queue wait for prior ops on the second.

    ``T.sync_queue_pair("compute", "move")`` means Compute waits for Move.
    The queue being waited on is the second argument. Other queues keep
    issuing. Names are ``"io"``, ``"io0"``, ``"io1"``, ``"move"``, and
    ``"compute"``; passing the same name twice makes that queue wait for its
    own prior ops.
    """
    valid = ("io", "io0", "io1", "move", "compute")
    if consumer not in valid or producer not in valid:
        raise ValueError(
            f"sync_queue_pair queues must be in {valid}, got {consumer!r}, {producer!r}"
        )
    if consumer in ("io0", "io1") or producer in ("io0", "io1"):
        p_io0 = producer in ("io", "io0")
        p_io1 = producer in ("io", "io1")
        p_move = producer == "move"
        p_comp = producer == "compute"
        c_io0 = consumer in ("io", "io0")
        c_io1 = consumer in ("io", "io1")
        c_move = consumer == "move"
        c_comp = consumer == "compute"
        return sync_io0_io1_move_compute(
            p_io0, p_io1, p_move, p_comp, c_io0, c_io1, c_move, c_comp
        )
    queues = ("io", "move", "compute")
    return sync_io_move_compute(
        *(name == producer for name in queues),
        *(name == consumer for name in queues),
    )


def assume_no_conflict(*buffers):
    """Declare on-chip buffers conflict-free for MLU auto queue-sync analysis.

    Mirrors Ascend 950's ``T.assume_no_conflict``: tells ``InsertMLUQueueSync``
    to skip conservative cross-queue dependency checks/insertions on the given
    NRAM or WRAM buffers (for example, a flat WRAM arena partitioned into
    disjoint static offsets). Stripped before BANG codegen (zero runtime cost).
    """
    if not buffers:
        raise ValueError("assume_no_conflict requires at least one buffer argument")
    vars_list = []
    for buf in buffers:
        if isinstance(buf, tirx.Buffer):
            vars_list.append(buf.data)
        elif isinstance(buf, (tirx.BufferRegion, tirx.BufferLoad)):
            vars_list.append(buf.buffer.data)
        else:
            raise TypeError(
                f"assume_no_conflict expects Buffer, BufferRegion, or BufferLoad, got {type(buf)}"
            )
    return tirx.call_extern("void", "__tl_mlu_no_conflict", *vars_list)
