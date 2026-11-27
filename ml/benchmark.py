"""
AeroVision AI - Deployment Intelligence & Computational Benchmarking (Phase B)
Measures model parameters, disk footprint, inference latency, throughput (FPS),
and computes deployment suitability verdicts according to PRD §15.
"""

import time
from typing import Dict, Any, Optional
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from ml.models import count_parameters, estimate_model_size_mb


def benchmark_model_inference(
    model: nn.Module,
    device: str = "cpu",
    input_size: int = 224,
    warmup_runs: int = 15,
    benchmark_runs: int = 50
) -> Dict[str, Any]:
    """
    Measures batch-1 inference latency and throughput.
    Includes proper GPU synchronization when benchmarking on CUDA.
    """
    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(1, 3, input_size, input_size, device=device)

    # Warm-up iterations
    with torch.no_grad():
        for _ in range(warmup_runs):
            _ = model(dummy_input)
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()

    # Benchmark timed iterations
    latencies = []
    with torch.no_grad():
        for _ in range(benchmark_runs):
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            _ = model(dummy_input)

            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.synchronize()
            t1 = time.perf_counter()

            latencies.append((t1 - t0) * 1000.0)  # ms

    latencies_arr = np.array(latencies)
    mean_latency = float(np.mean(latencies_arr))
    p95_latency = float(np.percentile(latencies_arr, 95))
    min_latency = float(np.min(latencies_arr))
    max_latency = float(np.max(latencies_arr))
    throughput_fps = float(1000.0 / mean_latency) if mean_latency > 0 else 0.0

    return {
        "device": device,
        "input_resolution": f"{input_size}x{input_size}",
        "warmup_runs": warmup_runs,
        "measured_runs": benchmark_runs,
        "mean_latency_ms": round(mean_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "min_latency_ms": round(min_latency, 2),
        "max_latency_ms": round(max_latency, 2),
        "throughput_fps": round(throughput_fps, 2)
    }


def generate_deployment_report(
    model: nn.Module,
    architecture: str,
    checkpoint_path: Optional[Path] = None,
    device: str = "cpu"
) -> Dict[str, Any]:
    """
    Produces full deployment profile and feasibility verdict (PRD §15).
    """
    params = count_parameters(model)
    size_mb = estimate_model_size_mb(model)
    file_size_mb = round(checkpoint_path.stat().st_size / (1024 * 1024), 2) if (checkpoint_path and checkpoint_path.exists()) else size_mb

    bench_results = benchmark_model_inference(model, device=device)
    fps = bench_results["throughput_fps"]

    # Indicative verdicts according to PRD §15
    if fps >= 25.0:
        verdict = "Real-Time (>= 25 FPS)"
    elif fps >= 10.0:
        verdict = "Near-Real-Time (10-25 FPS)"
    else:
        verdict = "Offline Processing Only (< 10 FPS)"

    is_edge_candidate = (file_size_mb <= 50.0) and (fps >= 5.0)

    return {
        "architecture": architecture,
        "parameter_counts": params,
        "model_file_size_mb": file_size_mb,
        "estimated_memory_mb": round(file_size_mb * 2.5, 2),  # Estimated working inference memory
        "benchmark": bench_results,
        "deployment_verdict": verdict,
        "edge_uav_candidate": is_edge_candidate,
        "caveat": "Screening threshold measured on host platform; not an onboard UAV hardware certification."
    }

