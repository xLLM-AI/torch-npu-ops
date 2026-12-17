# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Exercise both AOT signatures, including unaligned contiguous views."""

import random
from itertools import accumulate

import pytest
import torch
import torch_npu
from packed_page_indices import packed_page_indices, prepare, run

_INT_MAX = 2**31 - 1
_INT_MIN = -(2**31)
Inputs = tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def _generated(rows: int, columns: int, layers: int, blocks: int, seed: int = 20261030) -> Inputs:
    rng = random.Random(seed)
    perm = list(range(layers * blocks))
    rng.shuffle(perm)
    mapping = torch.tensor(perm, dtype=torch.int32).view(layers, blocks)
    data = [rng.randrange(blocks) for _ in range(rows * columns)]
    if data:
        data[0], data[-1] = -1, -9
    x = torch.tensor(data, dtype=torch.int32).reshape(rows, columns)
    counts = [rng.randrange(columns + 1) for _ in range(rows)]
    if rows > 1:
        counts[1] = 0
    cu = torch.tensor(list(accumulate(counts, initial=0)), dtype=torch.int32)
    return x, mapping, cu


def _literal(x: list, mapping: list, cu: list[int]) -> Inputs:
    return (
        torch.tensor(x, dtype=torch.int32),
        torch.tensor(mapping, dtype=torch.int32),
        torch.tensor(cu, dtype=torch.int32),
    )


def _cases() -> dict[str, Inputs]:
    table = [[3, 0, 6, 1], [5, 2, 7, 4]]
    skew = [[_INT_MAX] * 9 for _ in range(6)]
    skew[2] = [2, 2, -12, 3, 0, 2, 3, -1, 1]
    skew[4][0] = 0
    x, m, cu = _generated(9, 1025, 1, 67, 33)
    return {
        "literal": _literal([[0, 2, -1], [3, 1, -1], [1, -1, -1]], table, [0, 2, 2, 3]),
        "prefix_padding": _literal([[0, -7, 2], [3, 1, -1]], table, [0, 3, 4]),
        "single": _literal([[3, 1]], table[0], [0, 2]),
        "empty_requests": _generated(0, 3, 2, 31),
        "zero_counts": _literal([[999999, -1], [999999, -2]], table, [0, 0, 0]),
        "empty_columns": _generated(3, 0, 2, 31),
        "offset": _generated(7, 33, 3, 129),
        "boundary257": _generated(3, 257, 1, 257),
        "perf_small": _generated(8, 64, 8, 1024),
        "perf_large": _generated(64, 256, 32, 4096),
        "skew_valid_prefix": _literal(skew, [[4, 0, 8, 2], [40, 10, 80, 20], [1, 3, 5, 7]], [0, 0, 0, 9, 9, 10, 10]),
        "route_32736": _generated(7, 385, 32, 67, 1507),
        "route_32768": _generated(7, 385, 32, 67, 596),
        "single_long_rows": (x, m[0], cu),
    }


_CASES = _cases()


def _reference(x: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor) -> torch.Tensor:
    offsets = cu.tolist()
    pages = [p for i, row in enumerate(x.tolist()) for p in row[: offsets[i + 1] - offsets[i]]]
    tables = mapping.view(-1, mapping.shape[-1]).tolist()
    values = [[-1 if p < 0 else table[p] for p in pages] for table in tables]
    result = torch.tensor(values, dtype=torch.int32)
    return result[0] if mapping.ndim == 1 else result


def _offset_copy(cpu: torch.Tensor) -> torch.Tensor:
    storage = torch.empty(cpu.numel() + 1, device="npu", dtype=cpu.dtype)
    result = storage[1:].view(cpu.shape)
    result.copy_(cpu)
    assert result.storage_offset() == 1
    return result


def _check(actual: torch.Tensor, expected: torch.Tensor, inputs: list[torch.Tensor]) -> None:
    assert actual.device == inputs[0].device and actual.dtype == torch.int32
    assert actual.is_contiguous() and torch_npu.get_npu_format(actual) == torch_npu.Format.ND
    assert torch.equal(actual.cpu(), expected)
    if actual.numel():
        assert all(actual.untyped_storage().data_ptr() != t.untyped_storage().data_ptr() for t in inputs)


@pytest.mark.parametrize("name", _CASES)
def test_packed_page_indices(name: str) -> None:
    cpu = _CASES[name]
    expected = _reference(*cpu)
    inputs = [_offset_copy(t) if name == "offset" else t.to("npu") for t in cpu]
    plan = prepare(inputs, {})
    first = plan.run()
    second = plan.run()
    for output in (first, second, run(inputs, {}), packed_page_indices(*inputs, int(cpu[2][-1]))):
        _check(output, expected, inputs)
    if first.numel():
        assert first.data_ptr() != second.data_ptr()
    for original, current in zip(cpu, inputs, strict=True):
        assert torch.equal(original, current.cpu())


@pytest.mark.parametrize("name", ["perf_small", "perf_large"])
def test_updates_and_rebinding(name: str) -> None:
    cpu = _CASES[name]
    inputs = [t.to("npu") for t in cpu]
    plan = prepare(inputs)
    retained = plan.run()
    original = _reference(*cpu)
    # Move one active page from row zero to the empty second row.
    updated = [cpu[0].flip(1), torch.full_like(cpu[1], _INT_MAX), cpu[2].clone()]
    updated[2][1] -= 1
    current = list(cpu)
    for i, value in enumerate(updated):
        inputs[i].copy_(value)
        current[i] = value
        _check(plan.run(), _reference(*current), inputs)
    for i, value in enumerate(cpu):
        inputs[i].set_(_offset_copy(value))
        current[i] = value
        _check(plan.run(), _reference(*current), inputs)
    _check(retained, original, inputs)


@pytest.mark.parametrize("name", ["perf_small", "perf_large"])
def test_current_stream(name: str) -> None:
    cpu = _CASES[name]
    inputs = [t.to("npu") for t in cpu]
    plan = prepare(inputs)
    expected = _reference(*cpu)
    streams = [torch.npu.Stream(), torch.npu.Stream()]
    outputs = []
    for stream in streams:
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            outputs.extend(plan.run() for _ in range(3))
    for stream in streams:
        stream.synchronize()
    assert len({v.data_ptr() for v in outputs}) == 6
    for output in outputs:
        _check(output, expected, inputs)


@pytest.mark.parametrize("vector", [True, False])
def test_large_single_layer(vector: bool) -> None:
    x = torch.zeros((1, 32768), dtype=torch.int32)
    x[0, -1] = _INT_MIN
    mapping = torch.tensor([_INT_MAX], dtype=torch.int32)
    cpu = (x, mapping if vector else mapping.unsqueeze(0), torch.tensor([0, 32768], dtype=torch.int32))
    inputs = [_offset_copy(t) for t in cpu]
    _check(run(inputs), _reference(*cpu), inputs)


def test_invalid_input_and_recovery() -> None:
    cpu = _CASES["perf_small"]
    inputs = [t.to("npu") for t in cpu]
    x, mapping, cu = inputs
    strided = torch.empty((*x.shape, 2), device=x.device, dtype=x.dtype)[..., 0]
    strided.copy_(x)
    bad_mapping, bad_x, bad_cu = mapping.clone(), x.clone(), cu.clone()
    bad_mapping[0, 0] = -1
    bad_x[0, 0] = _INT_MAX
    bad_cu[1] = -1
    for invalid, attrs in (
        ([x, mapping], {}),
        (inputs, {"unknown": 1}),
        ([cpu[0], mapping, cu], {}),
        ([x.long(), mapping, cu], {}),
        ([strided, mapping, cu], {}),
        ([x, bad_mapping, cu], {}),
        ([bad_x, mapping, cu], {}),
        ([x, mapping, bad_cu], {}),
        ([x, mapping, cu[1:]], {}),
        ([x, mapping[:0], cu], {}),
    ):
        with pytest.raises((TypeError, ValueError)):
            prepare(invalid, attrs)
    for total in (-1, x.numel() + 1, True):
        with pytest.raises((TypeError, ValueError)):
            packed_page_indices(*inputs, total)
    _check(run(inputs), _reference(*cpu), inputs)


def test_output_index_limit() -> None:
    # Each input fits int32. The output would contain 2**31 elements.
    x = torch.zeros((1, 65536), dtype=torch.int32, device="npu")
    mapping = torch.zeros((32768, 1), dtype=torch.int32, device="npu")
    cu = torch.tensor([0, 65536], dtype=torch.int32, device="npu")
    with pytest.raises(ValueError, match="output exceeds"):
        packed_page_indices(x, mapping, cu, 65536)


def test_reject_rebound_layout() -> None:
    inputs = [t.to("npu") for t in _CASES["literal"]]
    plan = prepare(inputs)
    x = inputs[0]
    original = x.detach()
    x.set_(x.t())
    with pytest.raises(ValueError, match="contiguous"):
        plan.run()
    x.set_(original.view(-1))
    with pytest.raises(ValueError, match="shapes"):
        plan.run()


@pytest.mark.skipif(torch.npu.device_count() < 2, reason="requires two visible NPUs")
def test_non_current_device() -> None:
    cpu = _CASES["perf_large"]
    inputs = [t.to("npu:1") for t in cpu]
    with torch.npu.device(0):
        _check(run(inputs), _reference(*cpu), inputs)
        assert torch.npu.current_device() == 0
        with pytest.raises(ValueError, match="same NPU"):
            prepare([inputs[0], inputs[1].to("npu:0"), inputs[2]])
