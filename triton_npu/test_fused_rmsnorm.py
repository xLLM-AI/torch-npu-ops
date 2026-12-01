# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Verify the fused RMSNorm interfaces on Ascend."""

import torch
import torch_npu  # noqa: F401

from triton_src import fused_rmsnorm as ops


def test_fused_rmsnorm():
    rows, width = 7, 6144
    x = torch.ones((rows, width), device="npu", dtype=torch.bfloat16)
    residual = torch.full_like(x, 0.5)
    weight = torch.ones_like(x[0])
    table = torch.full((2, width), 0.5, device=x.device, dtype=x.dtype)
    shift = torch.full_like(table, 0.25)
    sample = torch.arange(rows, device=x.device, dtype=torch.int64) % 2
    modulated = ops.indexed_rmsnorm_modulate(x, weight, table, shift, sample)
    gated = ops.indexed_rmsnorm_gate_add(x, weight, table, residual, sample)
    hidden, modulated_next = ops.indexed_rmsnorm_gate_add_rmsnorm_modulate(
        x, weight, table, residual, weight, table, shift, sample,
    )
    plain = ops.rmsnorm_add(x, weight, residual)
    plain_hidden, plain_next = ops.rmsnorm_add_rmsnorm(x, weight, residual, weight)
    for output, expected in ((modulated, 1.75), (gated, 1.0), (hidden, 1.0),
                             (modulated_next, 1.75), (plain, 1.5),
                             (plain_hidden, 1.5), (plain_next, 1.0)):
        assert torch.all(output == expected).item()
