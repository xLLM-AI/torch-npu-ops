# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Verify the fused RMSNorm interfaces on Ascend."""

import torch
import torch_npu  # noqa: F401
from triton_src import fused_rmsnorm as ops


def test_fused_rmsnorm() -> None:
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


def test_indexed_rmsnorm_strided_tables() -> None:
    # Cross both A3 and A5 grid sizes with a partially filled last core.
    rows, width = 131, 6144
    device = torch.device("npu")
    assert ops.supports_device(device)
    x = torch.ones((1, rows, width), dtype=torch.bfloat16, device=device)
    x[..., 1::2] = -1
    residual = torch.full_like(x, 0.5)
    weight = torch.ones_like(x[0, 0])
    next_weight = torch.full_like(weight, 0.5)
    ids = torch.arange(rows, dtype=torch.int64, device=device) % 2
    # JoyOV2 modulation splits a packed [samples, 6 * width] tensor into views.
    table = torch.zeros((2, 6 * width), dtype=x.dtype, device=device)
    gate, scale, shift = table.chunk(6, dim=1)[:3]
    gate[0].fill_(0.25)
    gate[1].fill_(-0.5)
    scale[1, 2048:].fill_(0.5)
    shift[0, 4096:].fill_(0.25)

    def _modulate(value: torch.Tensor) -> torch.Tensor:
        return value * (1 + scale.index_select(0, ids)) + shift.index_select(0, ids)

    expected_h = residual + x * gate.index_select(0, ids)
    expected_next = torch.nn.functional.rms_norm(
        expected_h.float(), (width,), next_weight.float(), eps=1e-6
    ).to(x.dtype)
    # Recheck the first sample read on each core across launches.
    expected_modulated = _modulate(x)
    for _ in range(8):
        modulated = ops.indexed_rmsnorm_modulate(x, weight, scale, shift, ids)
        torch.testing.assert_close(modulated, expected_modulated, rtol=0, atol=0)
    gated = ops.indexed_rmsnorm_gate_add(x, weight, gate, residual, ids)
    hidden, output = ops.indexed_rmsnorm_gate_add_rmsnorm_modulate(
        x, weight, gate, residual, next_weight, scale, shift, ids
    )
    for actual, expected in (
        (gated, expected_h),
        (hidden, expected_h),
        (output, _modulate(expected_next)),
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_a5_indexed_gate_matches_native() -> None:
    """Cover both sides of the A5 crossover and a partial last core."""
    if not torch.npu.get_device_name(torch.npu.current_device()).startswith("Ascend950"):
        import pytest

        pytest.skip("Native gate reference is specific to A5")
    width = 6144
    generator = torch.Generator().manual_seed(12345)

    def _input(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).npu()

    weight = _input(width)
    gate = _input(3, 6 * width)[:, width : 2 * width]
    for rows in (217, 4097):
        value = _input(1, rows, width)
        residual = _input(1, rows, width)
        ids = torch.randint(3, (rows,), generator=generator).npu()
        norm = torch_npu.npu_rms_norm(value, weight, epsilon=1e-6)[0]
        expected = torch.addcmul(residual, norm, gate.index_select(0, ids).unsqueeze(0))
        actual = ops.indexed_rmsnorm_gate_add(value, weight, gate, residual, ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
