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


@pytest.mark.parametrize("owners", [8, 16, 24, 48])
def test_ec_owner_map_flat_slots(owners):
    """``flat_slots=True`` folds (local expert, slot) into one slot inside the kernel.

    The result must be bit-identical to what the host used to compute from the
    ``[n, 2]`` matrix, and the other outputs must not change.
    """
    rows, local_rows, experts, first, capacity = 64, 32, 48, 5, 11
    local_experts = experts // owners
    generator = torch.Generator(device="cpu").manual_seed(owners)

    values = torch.rand((experts, rows), generator=generator).to("npu").float()
    device = values.device
    # Column ``c`` of expert ``e`` keeps token ``(e + c) % rows``: not sorted, not
    # identity, so a wrong index arithmetic cannot pass by coincidence.
    indices = (torch.arange(experts, device=device).unsqueeze(1) + torch.arange(rows, device=device)) % rows
    columns = torch.randperm(rows, generator=generator).sort().values[:capacity].to(device)
    starts = torch.tensor([0, 24], device=device, dtype=torch.int32)
    ends = torch.tensor([24, rows], device=device, dtype=torch.int32)
    mask, _, _ = ops.ec_owner_mask_thresholds(
        values, indices, columns, starts, ends, first, local_rows, owners,
    )
    assert 0 < mask.sum().item() < mask.numel()

    gate = torch.rand((rows, experts), generator=generator).to(device).float()
    positions = torch.nonzero(mask).flatten()
    local_ids, raw, metadata, block_counts = ops.ec_owner_map(
        gate, indices, columns, positions, first, owners,
    )
    assert metadata.shape == (positions.numel(), 2)

    flat_ids, flat_raw, flat_slots, flat_counts = ops.ec_owner_map(
        gate, indices, columns, positions, first, owners, flat_slots=True,
    )

    assert flat_slots.dtype == torch.int64
    assert flat_slots.shape == positions.shape
    assert torch.equal(flat_slots, metadata[:, 0] * capacity + metadata[:, 1])
    # The flat slot is the row of the assignment in the receiver's [local_experts, capacity] layout.
    assert int(flat_slots.max().item()) < local_experts * capacity
    assert torch.equal(flat_ids, local_ids)
    assert torch.equal(flat_raw, raw)
    assert torch.equal(flat_counts, block_counts)
    # ``flat_slots`` defaults to the pre-fusion contract.
    assert ops.ec_owner_map(gate, indices, columns, positions, first, owners)[2].shape == metadata.shape


@pytest.mark.parametrize("owners", [8, 16])
def test_ec_owner_map_flat_slots_multi_block(owners):
    """Every selected position is owned: 48 * capacity > 256 spans several 256-position blocks.

    Block counts must add up per destination rank and the flat slot must stay
    equal to the folded [n, 2] metadata on both sides of each block boundary.
    """
    rows, first, capacity = 1024, 0, 12
    local_experts = 48 // owners
    experts = 48

    indices = torch.arange(rows, device="npu", dtype=torch.int64).repeat(experts, 1)
    columns = torch.arange(first, first + capacity, device="npu", dtype=torch.int64)
    # A descending key keeps the first ``capacity`` columns of every expert, so
    # the whole [48, capacity] mask is owned.
    key = torch.arange(rows, device="npu", dtype=torch.float32).flip(0).unsqueeze(0).expand(experts, rows).contiguous()
    starts = torch.tensor([0, rows // 2], device="npu", dtype=torch.int32)
    ends = torch.tensor([rows // 2, rows], device="npu", dtype=torch.int32)
    mask, _, _ = ops.ec_owner_mask_thresholds(key, indices, columns, starts, ends, first, rows, owners)
    assert mask.numel() == experts * capacity > 256
    assert torch.all(mask).item()

    gate = torch.rand((rows, experts), device="npu", dtype=torch.float32)
    positions = torch.nonzero(mask).flatten()
    assert positions.numel() == experts * capacity

    _, raw, metadata, block_counts = ops.ec_owner_map(gate, indices, columns, positions, first, owners)
    flat_ids, flat_raw, flat_slots, flat_counts = ops.ec_owner_map(
        gate, indices, columns, positions, first, owners, flat_slots=True,
    )
    assert block_counts.shape[1] == flat_counts.shape[1] == (positions.numel() + 255) // 256
    assert torch.equal(flat_counts, block_counts)
    # Each rank owns whole experts, so its share of the mask is a multiple of capacity.
    per_rank = flat_counts.sum(dim=1)
    assert torch.equal(per_rank, torch.full((owners,), local_experts * capacity, device="npu", dtype=torch.int32))
    assert torch.equal(flat_slots, metadata[:, 0] * capacity + metadata[:, 1])
    assert torch.equal(flat_raw, raw)
    assert int(flat_slots.max().item()) == local_experts * capacity - 1


def test_ec_owner_map_empty_positions():
    """No owned token: both layouts return empty tensors without launching the kernel."""
    rows, capacity, first = 16, 4, 0
    gate = torch.zeros((rows, 48), device="npu", dtype=torch.float32)
    indices = torch.arange(rows, device="npu", dtype=torch.int64).repeat(48, 1)
    columns = torch.arange(capacity, device="npu", dtype=torch.int64)
    positions = torch.empty(0, device="npu", dtype=torch.int64)

    for flat in (False, True):
        local_ids, raw, slots, counts = ops.ec_owner_map(
            gate, indices, columns, positions, first, 16, flat_slots=flat,
        )
        assert local_ids.shape == raw.shape == (0,)
        assert slots.shape == ((0,) if flat else (0, 2))
        assert counts.shape[0] == 16 and counts.sum().item() == 0


@pytest.mark.parametrize("rows", [1, 2, 127, 128, 129, 255, 256, 257, 4096])
def test_ec_sortkey(rows):
    """ec_sortkey must reproduce transpose + broadcast-sub + contiguous exactly.

    ``sample_offsets`` uses the [1, T] layout the routing metas cache, and the
    row counts straddle the 128-row block of the kernel.
    """
    generator = torch.Generator().manual_seed(rows)
    gate = torch.rand((rows, 48), generator=generator).to("npu").float()
    offsets = torch.randint(0, 2, (1, rows), generator=generator).float().mul_(2.0).to("npu")
    expected = (gate.transpose(0, 1) - offsets).contiguous()
    key = ops.ec_sortkey(gate, offsets)
    assert key.dtype == gate.dtype
    assert key.shape == expected.shape
    assert key.is_contiguous()
    assert torch.equal(key, expected)


@pytest.mark.parametrize("offset_ndim", [1, 2])
@pytest.mark.parametrize("dtype", [torch.float32, torch.int32])
def test_ec_sortkey_offsets_dtype(dtype, offset_ndim):
    """Offsets are passed straight to the kernel as int32 or as the gate's FP32.

    The routing metas cache them as FP32 [1, T]; an int32 build of the same
    sample ids must give bit-identical keys.
    """
    rows = 300
    generator = torch.Generator().manual_seed(11)
    gate = torch.rand((rows, 48), generator=generator).to("npu").float()
    values = torch.randint(0, 2, (rows,), generator=generator)
    offsets = (values * 2).to("npu").to(dtype)
    if offset_ndim == 2:
        offsets = offsets.view(1, rows)
    expected = (gate.transpose(0, 1) - offsets.reshape(1, rows).float()).contiguous()
    key = ops.ec_sortkey(gate, offsets)
    assert key.dtype == torch.float32
    assert torch.equal(key, expected)


def _sortkey_case():
    rows = 64
    gate = torch.rand((rows, 48), device="npu", dtype=torch.float32)
    offsets = torch.randint(0, 2, (1, rows), device="npu").float() * 2.0
    return gate, offsets


@pytest.mark.parametrize(
    "case",
    [
        pytest.param("non-contiguous rows", id="non-contiguous"),
        pytest.param("wrong length", id="length"),
        pytest.param("scalar", id="scalar"),
        pytest.param("[T, 1] instead of [T] or [1, T]", id="column"),
        pytest.param("bf16 dtype", id="bf16"),
        pytest.param("int64 dtype", id="int64"),
        pytest.param("CPU tensor", id="cpu-device"),
    ],
)
def test_ec_sortkey_rejects_bad_offsets(case):
    """Offsets are read through a 1-D pointer, so a bad layout must fail loudly.

    Without these checks a strided, mis-sized or off-device offset tensor is
    read as if it were contiguous [T], which silently produces a wrong key.
    """
    gate, offsets = _sortkey_case()
    rows = gate.shape[0]
    if case == "non-contiguous rows":
        padded = torch.zeros((rows, 2), device="npu", dtype=torch.float32)
        padded[:, 0] = offsets[0]
        bad = padded[:, 0]
        assert bad.shape == (rows,) and not bad.is_contiguous()
    elif case == "wrong length":
        bad = offsets[:, : rows - 1]
    elif case == "scalar":
        bad = torch.zeros((), device="npu", dtype=torch.float32)
    elif case == "[T, 1] instead of [T] or [1, T]":
        bad = offsets.t()
    elif case == "bf16 dtype":
        bad = offsets.to(torch.bfloat16)
    elif case == "int64 dtype":
        bad = offsets.to(torch.int64)
    else:
        bad = offsets.cpu()
    with pytest.raises(ValueError):
        ops.ec_sortkey(gate, bad)


def test_ec_sortkey_rejects_longer_offsets():
    """An offset buffer longer than T is not a valid input either, although its
    first T entries would be the right ones."""
    gate, offsets = _sortkey_case()
    rows = gate.shape[0]
    longer = torch.cat([offsets.reshape(rows), torch.zeros(1, device="npu")])
    assert longer.shape == (rows + 1,)
    with pytest.raises(ValueError):
        ops.ec_sortkey(gate, longer)


def test_ec_sortkey_empty():
    key = ops.ec_sortkey(
        torch.empty((0, 48), device="npu", dtype=torch.float32),
        torch.empty((0,), device="npu", dtype=torch.float32),
    )
    assert key.shape == (48, 0)


def test_ec_sortkey_matches_fused_routing_sort_key():
    """The fused sort key sorts exactly like the eager one for the same tie-breaking."""
    rows = 2048
    generator = torch.Generator().manual_seed(7)
    gate = torch.rand((rows, 48), generator=generator).to("npu").float()
    # Two samples with different offsets, built the way the routing metas cache them ([1, T]).
    lengths = (800, rows - 800)
    sample_ids = torch.repeat_interleave(
        torch.arange(2, dtype=torch.int64), torch.tensor(lengths),
    ).to("npu")
    offsets = sample_ids.unsqueeze(0).float() * 2.0

    eager = (gate.transpose(0, 1) - offsets).contiguous()
    fused = ops.ec_sortkey(gate, offsets)
    assert torch.equal(fused, eager)
    assert torch.equal(torch.sort(fused, dim=1, descending=True, stable=True)[1],
                       torch.sort(eager, dim=1, descending=True, stable=True)[1])


def test_ec_normalize():
    rows, elements = 13, 129
    ids = torch.arange(elements, device="npu", dtype=torch.int64) % rows
    sums = torch.full((rows,), 2.0, device="npu", dtype=torch.float32)
    counts = torch.full_like(sums, 4.0)
    raw = torch.full((elements,), 0.25, device="npu", dtype=torch.float32)
    sqrt_counts = torch.arange(49, device="npu", dtype=torch.float32).sqrt()
    output = ops.ec_normalize_weights(ids, raw, sums, counts, sqrt_counts)
    assert torch.equal(output, raw)
