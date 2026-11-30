"""Explicit resource limits for vision-language training and inference."""

import math
from datetime import datetime
from zoneinfo import ZoneInfo
import json
from contextlib import nullcontext

import torch


def configure_device(device_name: str, max_vram_gib: float = 15.0,
                     reserve_free_gib: float = 2.0, cpu_threads: int = 2) -> tuple[torch.device, dict]:
    """Configure allocator limits before transferring any model or tensor to CUDA.

    Args:
        device_name: Explicit torch device, such as cuda:0 or cpu.
        max_vram_gib: Positive maximum allocator budget in GiB.
        reserve_free_gib: Free-memory margin required in addition to the budget.
        cpu_threads: Maximum PyTorch intra-op CPU threads.

    Returns:
        Selected device and JSON-compatible resource configuration.

    Raises:
        ValueError: Resource limits or the device type are invalid.
        RuntimeError: CUDA is unavailable or free VRAM is insufficient.
    """
    if (not math.isfinite(max_vram_gib) or max_vram_gib <= 0
            or not math.isfinite(reserve_free_gib) or reserve_free_gib < 0 or cpu_threads < 1):
        raise ValueError("Resource limits must be finite and positive (reserve may be zero)")
    torch.set_num_threads(cpu_threads)
    device = torch.device(device_name)
    report = {"device": str(device), "max_vram_gib": max_vram_gib,
              "reserve_free_gib": reserve_free_gib, "cpu_threads": cpu_threads}
    if device.type == "cpu":
        return device, report
    if device.type != "cuda":
        raise ValueError("Only explicitly selected cpu/cuda devices are supported")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no implicit fallback or unrestricted allocation")
    index = device.index if device.index is not None else 0
    device = torch.device("cuda", index)
    total = torch.cuda.get_device_properties(device).total_memory
    budget = int(max_vram_gib * 2**30)
    if budget >= total:
        raise ValueError("VRAM budget must be smaller than total device memory")
    # This limits the caching allocator against TOTAL memory, not currently free memory.
    # Never recover from OOM by retrying without the cap or by increasing the budget.
    fraction = float(budget / total)
    torch.cuda.set_per_process_memory_fraction(fraction, device)
    torch.cuda.set_device(device)
    free, _ = torch.cuda.mem_get_info(device)
    if free < budget + int(reserve_free_gib * 2**30):
        raise RuntimeError("Insufficient free VRAM for the configured budget and reserve")
    torch.cuda.reset_peak_memory_stats(device)
    report.update({"device": str(device), "allocator_limit_bytes": budget,
                   "allocator_fraction": fraction, "total_vram_bytes": total,
                   "free_vram_bytes_at_start": free})
    return device, report


def verify_allocator(device: torch.device, resources: dict) -> None:
    """Check that an over-budget request throws before running a CUDA workload.

    Args:
        device: Device already configured with the memory-fraction limit.
        resources: Resource report receiving the probe's outcome.

    Raises:
        RuntimeError: The expected allocator exception does not occur.
    """
    if device.type != "cuda":
        return
    try:
        # The caching allocator must reject this request before a CUDA allocation.
        tensor = torch.empty(
            resources['allocator_limit_bytes'] + 1,
            device=device,
            dtype=torch.uint8,
        )
    except torch.OutOfMemoryError:
        resources["allocator_limit_probe"] = "torch.OutOfMemoryError (expected)"
    else:
        del tensor
        torch.cuda.empty_cache()
        raise RuntimeError(
            'The configured CUDA allocator limit did not reject an oversized request',
        )


def precision_context(device: torch.device):
    """Use BF16 autocast on supported CUDA devices and FP32 on CPU.

    Args:
        device: Explicitly configured device.

    Returns:
        Autocast or no-op context manager.

    Raises:
        RuntimeError: A selected CUDA device does not support BF16.
    """
    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("This training profile requires CUDA BF16 support")
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def log_event(payload: dict) -> None:
    """Write one timestamped event immediately to the redirected run log.

    Args:
        payload: Progress, validation, checkpoint or completion fields.
    """
    event = {"time": datetime.now(ZoneInfo("Asia/Tokyo")).isoformat(timespec="seconds"), **payload}
    print(json.dumps(event), flush=True)
