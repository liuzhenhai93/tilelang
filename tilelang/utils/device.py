import os

import torch

IS_CUDA = torch.cuda.is_available()

IS_NPU = False
try:
    if not hasattr(torch, "npu"):
        import torch_npu  # noqa: F401
    IS_NPU = hasattr(torch, "npu") and torch.npu.is_available()
except ImportError:
    IS_NPU = False
except Exception as e:
    print(f"An unexpected error occurred while checking NPU availability: {e}")

IS_MLU = False
try:
    if not hasattr(torch, "mlu"):
        import torch_mlu  # noqa: F401
    IS_MLU = hasattr(torch, "mlu") and torch.mlu.is_available()
except ImportError:
    IS_MLU = False
except Exception as e:
    print(f"An unexpected error occurred while checking MLU availability: {e}")

IS_MPS = False
try:
    IS_MPS = torch.backends.mps.is_available()
except AttributeError:
    print("MPS backend is not available in this PyTorch build.")
except Exception as e:
    print(f"An unexpected error occurred while checking MPS availability: {e}")


if IS_CUDA:
    Event = torch.cuda.Event
elif IS_NPU:
    Event = torch.npu.Event
elif IS_MLU:
    Event = getattr(torch.mlu, "Event", None)
elif IS_MPS:
    Event = torch.mps.Event
else:
    Event = None


def get_current_device():
    """Return the active accelerator device index or identifier, or ``None``."""
    device = None
    if IS_CUDA:
        device = torch.cuda.current_device()
    elif IS_NPU:
        device = torch.npu.current_device()
    elif IS_MLU:
        device = torch.mlu.current_device()
    elif IS_MPS:
        device = "mps:0"

    return device


def device_synchronize(device: int | torch.device | None = None) -> None:
    """Synchronize CUDA/HIP, NPU, MLU, or MPS, preferring CUDA when no device is given."""
    if device is None:
        if IS_CUDA:
            torch.cuda.synchronize()
        elif IS_NPU:
            torch.npu.synchronize()
        elif IS_MLU:
            torch.mlu.synchronize()
        elif IS_MPS:
            torch.mps.synchronize()
        else:
            raise RuntimeError("No device is available")
        return

    if isinstance(device, int):
        device_type = "cuda" if IS_CUDA else "npu" if IS_NPU else "mlu" if IS_MLU else "cuda"
    else:
        device_type = torch.device(device).type

    if device_type == "cuda":
        torch.cuda.synchronize(device)
    elif device_type == "npu":
        torch.npu.synchronize(device)
    elif device_type == "mlu":
        torch.mlu.synchronize(device)
    elif device_type == "mps":
        torch.mps.synchronize()
    else:
        raise ValueError(f"device_synchronize only supports CUDA/HIP, MPS, NPU, or MLU devices, got {device}")


def get_available_cpu_count() -> int:
    """CPU cores available to this process (cpuset affinity), at least 1.

    Falls back to ``os.cpu_count`` where affinity is unavailable (macOS/Windows).
    """
    try:
        cpu_count = len(os.sched_getaffinity(0))
    except AttributeError:
        cpu_count = os.cpu_count()
    return max(1, cpu_count or 1)
