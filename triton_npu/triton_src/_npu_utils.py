# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Device capability and tensor checks shared by Triton NPU operators."""

from functools import lru_cache

import torch


@lru_cache(maxsize=None)
def _supported_npu(device_index):
    return torch.npu.get_device_name(device_index) == "Ascend910_9382"


def supports_device(device):
    """Whether the compiled specializations support this torch device."""
    return device.type == "npu" and _supported_npu(
        torch.npu.current_device() if device.index is None else device.index
    )


def _require_tensor(tensor, reference, dtype, name, *, contiguous=True):
    if tensor.device != reference.device or tensor.dtype != dtype:
        raise ValueError(f"{name} must have dtype {dtype} on {reference.device}")
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
