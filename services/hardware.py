"""
AeroVision AI - Hardware Detection and Resource Management Service
Inspects host CPU, RAM, GPU, VRAM, disk space and provides execution mode recommendations.
"""

import os
import shutil
import platform
import psutil
from typing import Dict, Any


def get_hardware_profile() -> Dict[str, Any]:
    """Inspect system hardware and PyTorch execution environment."""
    profile = {
        "os": platform.system(),
        "os_version": platform.version(),
        "platform_release": platform.release(),
        "cpu": platform.processor() or "Unknown CPU",
        "cpu_logical_cores": psutil.cpu_count(logical=True),
        "cpu_physical_cores": psutil.cpu_count(logical=False),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "available_ram_gb": round(psutil.virtual_memory().available / (1024 ** 3), 2),
    }

    # Disk Space for project root
    try:
        disk_usage = shutil.disk_usage(".")
        profile["disk_total_gb"] = round(disk_usage.total / (1024 ** 3), 2)
        profile["disk_free_gb"] = round(disk_usage.free / (1024 ** 3), 2)
    except Exception:
        profile["disk_total_gb"] = 0.0
        profile["disk_free_gb"] = 0.0

    # PyTorch and GPU Detection
    try:
        import torch
        profile["pytorch_version"] = torch.__version__
        profile["cuda_available"] = torch.cuda.is_available()

        if torch.cuda.is_available():
            profile["cuda_version"] = torch.version.cuda
            profile["gpu_count"] = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 2)
            profile["gpu_name"] = gpu_name
            profile["vram_gb"] = vram_gb
            profile["compute_capability"] = torch.cuda.get_device_capability(0)
        else:
            profile["cuda_version"] = None
            profile["gpu_count"] = 0
            profile["gpu_name"] = "CPU Only"
            profile["vram_gb"] = 0.0
            profile["compute_capability"] = None
    except Exception as e:
        profile["pytorch_version"] = "Not Available"
        profile["cuda_available"] = False
        profile["error"] = str(e)

    # Concurrency and Safety Policy
    # 3 concurrent deep learning models require at least 10 GB VRAM to avoid OOM
    vram = profile.get("vram_gb", 0.0)
    if profile.get("cuda_available", False) and vram >= 10.0:
        profile["recommended_execution_mode"] = "parallel"
        profile["concurrency_budget"] = 3
        profile["execution_plan_notes"] = f"Parallel mode supported: {vram} GB VRAM detected."
    elif profile.get("cuda_available", False):
        profile["recommended_execution_mode"] = "sequential"
        profile["concurrency_budget"] = 1
        profile["execution_plan_notes"] = (
            f"Sequential mode recommended: {vram} GB VRAM detected on {profile.get('gpu_name')}. "
            "Running models sequentially with cache flushing prevents CUDA Out-Of-Memory (OOM)."
        )
    else:
        profile["recommended_execution_mode"] = "sequential"
        profile["concurrency_budget"] = 1
        profile["execution_plan_notes"] = "CPU-only environment detected. Sequential execution enforced."

    return profile


if __name__ == "__main__":
    import json
    info = get_hardware_profile()
    print(json.dumps(info, indent=2))

