# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Token-offset tile flags for paged KV cache layout checks (Triton Ascend)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_MAX_TILE_SIZE = 4096
BLOCK_LANE = 256
TILES_PER_PROGRAM = 16


@triton.jit(
    do_not_specialize=[
        "tile_size",
        "max_tiles",
        "offset_count",
        "num_lane_chunks",
    ],
    do_not_specialize_on_alignment=[
        "offsets",
        "indptr",
        "lengths",
        "tileptr",
        "output",
    ],
)
def token_offset_tile_flag_kernel(
    offsets,
    indptr,
    lengths,
    tileptr,
    output,
    tile_size,
    max_tiles,
    offset_count,
    num_lane_chunks,
    BLOCK_LANE: tl.constexpr,
    TILES: tl.constexpr,
):
    """Flag TILES consecutive tiles of one request in a single compiled binary.

    ``tile_size``, ``max_tiles``, ``offset_count``, and ``num_lane_chunks`` stay
    runtime scalars (``do_not_specialize``) so one AOT binary serves every
    supported tile size up to 4096.
    """
    request = tl.program_id(0)
    group = tl.program_id(1)
    tile_ids = group * TILES + tl.arange(0, TILES)
    in_range = tile_ids < max_tiles

    # Clamp metadata on-device so the hot path performs no D2H synchronization.
    start = tl.minimum(tl.maximum(tl.load(indptr + request), 0), offset_count)
    end = tl.minimum(tl.maximum(tl.load(indptr + request + 1), 0), offset_count)
    length = tl.minimum(
        tl.maximum(tl.load(lengths + request), 0), tl.maximum(end - start, 0)
    )
    output_count = tl.num_programs(0).to(tl.int64) * max_tiles
    out_base = tl.minimum(
        tl.maximum(tl.load(tileptr + request).to(tl.int64), 0),
        output_count - max_tiles,
    )

    tile_ids_i64 = tile_ids.to(tl.int64)
    length_i64 = length.to(tl.int64)
    complete = in_range & ((tile_ids_i64 + 1) * tile_size <= length_i64)
    tile_base = start.to(tl.int64) + tile_ids_i64 * tile_size
    first = tl.load(offsets + tile_base, mask=complete, other=0)

    mismatch = tl.zeros((TILES,), dtype=tl.int32)
    lane_offsets = tl.arange(0, BLOCK_LANE)
    for chunk in tl.range(0, num_lane_chunks):
        lane = chunk * BLOCK_LANE + lane_offsets
        lane_valid = lane[None, :] < tile_size
        address = tile_base[:, None] + lane[None, :].to(tl.int64)
        data = tl.load(
            offsets + address,
            mask=complete[:, None] & lane_valid,
            other=0,
        )
        # Compare through the difference: first + lane would wrap at INT32_MAX.
        diff_bad = (data - first[:, None]) != lane[None, :]
        mismatch += tl.sum(
            tl.where(lane_valid, diff_bad.to(tl.int32), 0),
            axis=1,
        )

    # Reduce first % tile_size in 10-bit limbs so every dividend stays below
    # 2^22 (< 2^24) and stays exact up to INT32_MAX for all tile_size <= 4096.
    safe_first = tl.maximum(first, 0)
    p2 = safe_first >> 20
    p1 = (safe_first >> 10) & 1023
    p0 = safe_first & 1023
    r2 = p2 % tile_size
    r1 = ((r2 << 10) + p1) % tile_size
    rem = ((r1 << 10) + p0) % tile_size
    aligned = (first >= 0) & (rem == 0)

    flag = complete & aligned & (mismatch == 0)
    tl.store(output + out_base + tile_ids_i64, flag.to(tl.uint8), mask=in_range)


def _require_nd_format(tensor: torch.Tensor, name: str) -> None:
    """Reject NPU internal storage formats that break linear ND indexing."""
    try:
        import torch_npu
    except ImportError:
        return
    get_format = getattr(torch_npu, "get_npu_format", None)
    nd_format = getattr(getattr(torch_npu, "Format", None), "ND", None)
    if get_format is None or nd_format is None:
        return
    actual_format = get_format(tensor)
    if actual_format != nd_format:
        raise ValueError(
            f"{name} must use ND storage format ({nd_format}), got {actual_format}"
        )


def _validate_structure(
    offsets: torch.Tensor,
    indptr: torch.Tensor,
    lengths: torch.Tensor,
    tileptr: torch.Tensor,
    tile_size: int,
    max_tiles_per_seq: int,
) -> int:
    """Validate shapes, dtypes, device, ND format, and integer bounds."""
    for name, value in (
        ("tile_size", tile_size),
        ("max_tiles_per_seq", max_tiles_per_seq),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if tile_size > _MAX_TILE_SIZE:
        raise ValueError(f"tile_size supported range is [1, {_MAX_TILE_SIZE}]")
    if max_tiles_per_seq > _INT32_MAX:
        raise ValueError("max_tiles_per_seq must fit in INT32")

    tensors = (
        ("offsets", offsets),
        ("indptr", indptr),
        ("lengths", lengths),
        ("tileptr", tileptr),
    )
    for name, tensor in tensors:
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be an int32 tensor")
        if tensor.device.type != "npu":
            raise ValueError(f"{name} must be on NPU")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous; storage offset is supported")
        _require_nd_format(tensor, name)
        if tensor.device != offsets.device:
            raise ValueError(f"{name} must be on the same device as offsets")
        if tensor.dim() != 1:
            raise ValueError(f"{name} must be a 1-D vector")
        if tensor.numel() > _INT32_MAX:
            raise ValueError(f"{name} must be int32-indexable")

    requests = lengths.numel()
    if indptr.numel() != requests + 1 or tileptr.numel() != requests + 1:
        raise ValueError("indptr and tileptr must have R + 1 entries")
    if requests * max_tiles_per_seq > _INT32_MAX:
        raise ValueError("output must not exceed INT32_MAX elements")
    if max_tiles_per_seq * tile_size > _INT32_MAX:
        raise ValueError("max_tiles_per_seq * tile_size must fit in INT32")
    return requests


def _validate_values(
    offsets: torch.Tensor,
    indptr: torch.Tensor,
    lengths: torch.Tensor,
    tileptr: torch.Tensor,
    tile_size: int,
    max_tiles_per_seq: int,
    requests: int,
) -> None:
    """One-time preflight value readback; excluded from Prepared.run timing."""
    boundaries = indptr.cpu().tolist()
    segment_lengths = lengths.cpu().tolist()
    output_offsets = tileptr.cpu().tolist()
    offset_values = offsets.cpu().tolist()
    if boundaries[0] != 0 or boundaries[-1] != offsets.numel():
        raise ValueError("indptr must start at 0 and end at offsets.numel()")
    if output_offsets != [req * max_tiles_per_seq for req in range(requests + 1)]:
        raise ValueError("tileptr must be dense: [0, K, 2K, ..., R*K]")
    for req, length in enumerate(segment_lengths):
        begin = boundaries[req]
        end = boundaries[req + 1]
        if begin > end:
            raise ValueError("indptr must be non-decreasing")
        if not 0 <= length <= end - begin:
            raise ValueError("lengths must not exceed the request segment")
        if -(-length // tile_size) > max_tiles_per_seq:
            raise ValueError(
                "max_tiles_per_seq is smaller than the request length requires"
            )
    if any(value < 0 for value in offset_values):
        raise ValueError("offsets must be non-negative")


def _launch(
    offsets: torch.Tensor,
    indptr: torch.Tensor,
    lengths: torch.Tensor,
    tileptr: torch.Tensor,
    tile_size: int,
    max_tiles_per_seq: int,
    requests: int,
) -> torch.Tensor:
    """Launch the single-binary kernel on the input tensors' NPU device."""
    shape = (requests * max_tiles_per_seq,)
    with torch.npu.device(offsets.device):
        if requests == 0:
            return torch.empty(shape, dtype=torch.uint8, device=offsets.device)
        if offsets.numel() == 0:
            # Empty offsets have no storage; return zeros without launching.
            return torch.zeros(shape, dtype=torch.uint8, device=offsets.device)
        output = torch.empty(shape, dtype=torch.uint8, device=offsets.device)
        grid = (requests, triton.cdiv(max_tiles_per_seq, TILES_PER_PROGRAM))
        num_lane_chunks = triton.cdiv(tile_size, BLOCK_LANE)
        token_offset_tile_flag_kernel[grid](
            offsets,
            indptr,
            lengths,
            tileptr,
            output,
            tile_size,
            max_tiles_per_seq,
            offsets.numel(),
            num_lane_chunks,
            BLOCK_LANE=BLOCK_LANE,
            TILES=TILES_PER_PROGRAM,
        )
        return output


def token_offset_tile_flags(
    offsets: torch.Tensor,
    indptr: torch.Tensor,
    lengths: torch.Tensor,
    tileptr: torch.Tensor,
    tile_size: int,
    max_tiles_per_seq: int,
    *,
    validate: bool = False,
) -> torch.Tensor:
    """Compute per-tile completeness and aligned-contiguity flags on Ascend NPU.

    By default ``validate=False`` keeps the launch async (no D2H sync) and
    graph-capturable while clamping metadata inside the kernel. Pass
    ``validate=True`` to run strict host-side value validation before launch.
    """
    requests = _validate_structure(
        offsets, indptr, lengths, tileptr, tile_size, max_tiles_per_seq
    )
    if validate:
        _validate_values(
            offsets, indptr, lengths, tileptr, tile_size, max_tiles_per_seq, requests
        )
    return _launch(
        offsets, indptr, lengths, tileptr, tile_size, max_tiles_per_seq, requests
    )


class Prepared:
    """Validated fixed-shape call; reads current inputs on their NPU device."""

    def __init__(
        self,
        inputs: Sequence[torch.Tensor],
        attributes: Mapping[str, int],
    ) -> None:
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 4:
            raise ValueError("expected offsets, indptr, lengths and tileptr")
        if not isinstance(attributes, Mapping) or set(attributes) != {
            "tile_size",
            "max_tiles_per_seq",
        }:
            raise ValueError("tile_size and max_tiles_per_seq are required")
        offsets, indptr, lengths, tileptr = inputs
        tile_size = attributes["tile_size"]
        max_tiles = attributes["max_tiles_per_seq"]
        requests = _validate_structure(
            offsets, indptr, lengths, tileptr, tile_size, max_tiles
        )
        _validate_values(
            offsets, indptr, lengths, tileptr, tile_size, max_tiles, requests
        )
        self._inputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] = (
            offsets,
            indptr,
            lengths,
            tileptr,
        )
        self._tile_size: int = tile_size
        self._max_tiles: int = max_tiles
        self._requests: int = requests

    def run(self) -> torch.Tensor:
        offsets, indptr, lengths, tileptr = self._inputs
        return _launch(
            offsets,
            indptr,
            lengths,
            tileptr,
            self._tile_size,
            self._max_tiles,
            self._requests,
        )


def prepare(
    inputs: Sequence[torch.Tensor],
    attributes: Mapping[str, int],
) -> Prepared:
    """Validate inputs once and prepare a fixed-shape async call."""
    return Prepared(inputs, attributes)


def run(
    inputs: Sequence[torch.Tensor],
    attributes: Mapping[str, int],
) -> torch.Tensor:
    """Validate inputs and execute one call."""
    return prepare(inputs, attributes).run()
