"""Measurements shared by the ImageNet restoration runners."""

from dataclasses import dataclass
import time

import numpy as np


@dataclass
class Restoration:
    """Restored image and inference cost, before metric and file I/O."""

    estimate: np.ndarray
    seconds: float = 0.0
    steps: int = 0
    network_calls: int = 0
    input_backwards: int = 0
    armijo_trials: int = 0
    peak_cuda_mib: float | None = None
    projection_seconds: float = 0.0
    projection_active: bool | None = None


def measure_cuda(torch, sample):
    """Time a sampler, with GPU synchronization on both sides.

    @param torch PyTorch module used to synchronize and measure CUDA memory.
    @param sample Zero-argument callable that runs one restoration.
    @return Sampler output, elapsed seconds, and peak allocated CUDA memory in MiB.
    """
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = sample()
    torch.cuda.synchronize()
    return result, time.perf_counter() - started, torch.cuda.max_memory_allocated() / 2**20
