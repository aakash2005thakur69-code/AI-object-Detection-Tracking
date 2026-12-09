"""
Unit tests for utils.gpu.GPUManager.

These tests are written to pass on CPU-only CI runners as well as on
CUDA-enabled machines (e.g. the RTX 3050 laptop this project targets).
"""

import torch

from utils.gpu import GPUManager


def test_gpu_manager_selects_a_device():
    gpu = GPUManager()
    assert isinstance(gpu.get_device(), torch.device)


def test_gpu_manager_device_name_is_cached():
    gpu = GPUManager()
    first_call = gpu.get_device_name()
    second_call = gpu.get_device_name()
    assert first_call == second_call


def test_gpu_manager_cpu_fallback_when_no_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    gpu = GPUManager()
    assert gpu.get_device().type == "cpu"
    assert gpu.get_device_name() == "CPU"


def test_gpu_info_has_expected_keys():
    gpu = GPUManager()
    info = gpu.get_gpu_info()
    expected_keys = {
        "device", "gpu_name", "cuda_available", "cuda_version",
        "device_count", "total_memory_gb", "allocated_memory_gb",
        "reserved_memory_gb",
    }
    assert expected_keys.issubset(info.keys())
