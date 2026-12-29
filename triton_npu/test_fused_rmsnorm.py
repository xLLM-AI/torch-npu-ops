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
    """Cover short and long inputs with strided tables and both gated outputs."""
    if not torch.npu.get_device_name(torch.npu.current_device()).startswith("Ascend950"):
        import pytest

        pytest.skip("Native gate reference is specific to A5")
    width = 6144
    generator = torch.Generator().manual_seed(12345)

    def _input(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).npu()

    weight = _input(width)
    gate = _input(3, 6 * width)[:, width : 2 * width]
    next_weight = _input(width)
    scale = _input(3, 3 * width)[:, :width]
    shift = _input(3, 2 * width)[:, width:]
    for rows in (217, 4097):
        value = _input(1, rows, width)
        residual = _input(1, rows, width)
        ids = torch.randint(3, (rows,), generator=generator).npu()
        norm = torch_npu.npu_rms_norm(value, weight, epsilon=1e-6)[0]
        expected = torch.addcmul(residual, norm, gate.index_select(0, ids).unsqueeze(0))
        actual = ops.indexed_rmsnorm_gate_add(value, weight, gate, residual, ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        hidden, output = ops.indexed_rmsnorm_gate_add_rmsnorm_modulate(
            value, weight, gate, residual, next_weight, scale, shift, ids
        )
        expected_output = ops.indexed_rmsnorm_modulate(expected, next_weight, scale, shift, ids)
        torch.testing.assert_close(hidden, expected, rtol=0, atol=0)
        torch.testing.assert_close(output, expected_output, rtol=0, atol=0)


def test_a5_indexed_modulate_matches_ada() -> None:
    """Compare packed tables against the native A5 operator when registered."""
    import pytest

    ada = getattr(torch.ops.xllm_ops, "ada_rms_norm", None)
    if ada is None or not torch.npu.get_device_name(torch.npu.current_device()).startswith("Ascend950"):
        pytest.skip("Requires the A5 xLLM AdaRMSNorm extension")

    width = 6144
    generator = torch.Generator().manual_seed(12345)

    def _input(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator, dtype=torch.bfloat16).npu()

    weight = _input(width)
    scale = _input(3, 6 * width)[:, width : 2 * width]
    shift = _input(3, 2 * width)[:, width:]
    for rows in (217, 4097):
        value = _input(1, rows, width)
        ids = (torch.arange(rows, dtype=torch.int64) // 5 % 3).npu()
        expected = ada(
            value, scale.index_select(0, ids).view_as(value),
            shift.index_select(0, ids).view_as(value), weight, 1e-6,
        )
        actual = ops.indexed_rmsnorm_modulate(value, weight, scale, shift, ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        # An unused row in one table must not change the indexed result.
        padded = torch.cat((shift, shift[:1]), dim=0)
        padded_result = ops.indexed_rmsnorm_modulate(value, weight, scale, padded, ids)
        torch.testing.assert_close(padded_result, expected, rtol=0, atol=0)


def test_a5_halfway_rounding_and_stream_reuse() -> None:
    "Exercise positive and negative BF16 ties across two streams."
    import pytest

    if not torch.npu.get_device_name(torch.npu.current_device()).startswith("Ascend950"):
        pytest.skip("A5 AdaRMSNorm uses CAST_ROUND")
    # RMSNorm(128) is exactly 1 in FP32. A shift of 2**-8 adds half a BF16 ULP.
    for stream in (torch.npu.current_stream(), torch.npu.Stream()):
        with torch.npu.stream(stream):
            x = torch.full((217, 6144), 128.0, dtype=torch.bfloat16, device="npu")
            weight = torch.ones_like(x[0])
            weight[1::2] = -1
            scale = torch.zeros_like(x[:1])
            shift = weight[None, :] * (2 ** -8)
            ids = torch.zeros(x.shape[0], dtype=torch.int64, device=x.device)
            expected = (weight * (1 + 2 ** -7)).expand_as(x)
            actual = ops.indexed_rmsnorm_modulate(x, weight, scale, shift, ids)
            hidden, output = ops.indexed_rmsnorm_gate_add_rmsnorm_modulate(
                x, weight, scale, x, weight, scale, shift, ids
            )
            torch.testing.assert_close(hidden, x, rtol=0, atol=0)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
