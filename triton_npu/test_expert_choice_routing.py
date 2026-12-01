# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Verify the expert-choice routing interfaces on Ascend."""

import pytest
import torch
import torch_npu  # noqa: F401

from triton_src import expert_choice_routing as ops


@pytest.mark.parametrize("owners", [8, 16, 24, 48])
def test_ec_routing(owners):
    rows, local_rows, experts, first, capacity = 32, 16, 48, 3, 8
    local_experts = experts // owners

    values = torch.zeros((experts, rows), device="npu", dtype=torch.float32)
    device = values.device
    indices = torch.arange(rows, device=device, dtype=torch.int64).repeat(experts, 1)
    columns = torch.arange(first, first + capacity, device=device, dtype=torch.int64)
    starts = torch.tensor([0, 16], device=device, dtype=torch.int32)
    ends = torch.tensor([16, rows], device=device, dtype=torch.int32)
    mask, threshold, tie = ops.ec_owner_mask_thresholds(
        values, indices, columns, starts, ends, first, local_rows, owners,
    )
    assert torch.all(mask).item()

    gate = torch.full((rows, experts), 0.25, device=device, dtype=torch.float32)
    sample = torch.zeros(rows, device=device, dtype=torch.int32)
    sums, counts = ops.ec_owner_statistics(
        gate, threshold, tie, sample, first, local_rows, owners,
    )
    assert torch.all(sums == 12.0).item()
    assert torch.all(counts == experts).item()

    positions = torch.nonzero(mask).flatten()
    local_ids, raw, metadata, block_counts = ops.ec_owner_map(
        gate, indices, columns, positions, first, owners,
    )
    assert torch.equal(local_ids, positions % capacity)
    assert torch.equal(metadata[:, 0], positions // capacity % local_experts)
    assert torch.equal(metadata[:, 1], positions % capacity)
    assert torch.all(raw == 0.25).item()
    assert torch.all(block_counts.sum(dim=1) == local_experts * capacity).item()


def test_ec_normalize():
    rows, elements = 13, 129
    ids = torch.arange(elements, device="npu", dtype=torch.int64) % rows
    sums = torch.full((rows,), 2.0, device="npu", dtype=torch.float32)
    counts = torch.full_like(sums, 4.0)
    raw = torch.full((elements,), 0.25, device="npu", dtype=torch.float32)
    sqrt_counts = torch.arange(49, device="npu", dtype=torch.float32).sqrt()
    output = ops.ec_normalize_weights(ids, raw, sums, counts, sqrt_counts)
    assert torch.equal(output, raw)
