"""MLU target selection and architecture registry.

Supports ``mlu590`` / ``mtp_592`` (MLU590) and ``mlu692`` / ``mtp_617``
(MLU692). Plain ``mlu`` resolves to the live ``torch.mlu`` device arch when
available and falls back to ``mtp_592``. Auto-detection requires a live
``torch.mlu`` device so a CNToolkit install alone does not shadow CUDA or
Ascend.
"""

from __future__ import annotations

from tvm.target import Target

from tilelang.backend.target import TargetLike, register_target_detector, register_target_normalizer

_DEFAULT_MLU_ARCH = "mtp_592"

_MLU_ARCH_SPECS: dict[str, dict[str, object]] = {
    "mtp_592": {
        "mcpu": "mtp_592",
        "arch": "mtp_592",
        "bang_arch": 592,
        "core_dim": 4,
        "cluster_dim": 8,
        "nram_bytes": 512 * 1024,
        "wram_bytes": 512 * 1024,
        "sram_bytes": 2 * 1024 * 1024,
        "nram_stack_reserve": 128 * 1024,
        "nfu_align_bytes": 128,
        "wram_align_bytes": 64,
        "compute_count_align": 64,
    },
    "mtp_617": {
        "mcpu": "mtp_617",
        "arch": "mtp_617",
        "bang_arch": 617,
        "core_dim": 4,
        "cluster_dim": 8,
        # Physical 1 MiB NRAM+WRAM pool (512 KiB / 512 KiB default split;
        # unified-address mode configures up to 1024 KiB NRAM / 0 KiB WRAM).
        "nram_bytes": 512 * 1024,
        "wram_bytes": 512 * 1024,
        "sram_bytes": 2 * 1024 * 1024,
        "nram_stack_reserve": 128 * 1024,
        "nfu_align_bytes": 512,
        "wram_align_bytes": 256,
        "compute_count_align": 256,
    },
}

_MLU_TARGET_ALIASES: dict[str, str | None] = {
    "mlu": None,
    "mlu590": "mtp_592",
    "mtp_592": "mtp_592",
    "mlu692": "mtp_617",
    "mtp_617": "mtp_617",
}


def _detect_mlu_arch() -> str:
    """Detect the BANG arch string from the live ``torch.mlu`` device."""
    try:
        import torch

        mlu = getattr(torch, "mlu", None)
        if mlu is None or not bool(mlu.is_available()):
            return _DEFAULT_MLU_ARCH

        get_name = getattr(mlu, "get_device_name", None)
        if callable(get_name):
            name = str(get_name()).lower()
            if "692" in name or "617" in name:
                return "mtp_617"
            if "590" in name or "592" in name:
                return "mtp_592"

        get_cap = getattr(mlu, "get_device_capability", None)
        if callable(get_cap):
            cap = get_cap()
            if isinstance(cap, tuple) and len(cap) >= 1:
                if int(cap[0]) >= 6:
                    return "mtp_617"
                if int(cap[0]) == 5:
                    return "mtp_592"
    except Exception:
        return _DEFAULT_MLU_ARCH
    return _DEFAULT_MLU_ARCH


def _make_mlu_target(arch: str | None = None) -> Target:
    """Build an MLU ``Target`` for ``arch`` (auto-detected when omitted)."""
    resolved = arch if arch is not None else _detect_mlu_arch()
    spec = _MLU_ARCH_SPECS.get(resolved)
    if spec is None:
        raise ValueError(f"Unsupported MLU arch {resolved!r}; expected one of {sorted(_MLU_ARCH_SPECS)}")
    return Target({"kind": "mlu", **spec})


def check_mlu_availability() -> bool:
    """Return whether this process can see an MLU through ``torch.mlu``."""
    try:
        import torch

        mlu = getattr(torch, "mlu", None)
        return mlu is not None and bool(mlu.is_available())
    except Exception:
        return False


def normalize_mlu_target(target: TargetLike) -> Target | None:
    """Normalize MLU target aliases (mlu / mlu590 / mtp_592 / mlu692 / mtp_617)."""
    if not isinstance(target, str):
        return None
    key = target.strip().lower()
    if key not in _MLU_TARGET_ALIASES:
        return None
    try:
        return _make_mlu_target(_MLU_TARGET_ALIASES[key])
    except Exception:
        return None


register_target_detector(
    "mlu",
    lambda: _make_mlu_target() if check_mlu_availability() else None,
    override=True,
)
register_target_normalizer("mlu", normalize_mlu_target, override=True)

from . import backend as backend  # noqa: E402,F401
from .op import gemm as gemm  # noqa: E402,F401
