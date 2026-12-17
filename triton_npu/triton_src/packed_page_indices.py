# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Pack ragged logical page prefixes and translate them to physical pages.

X[R, C], mapping[B] or mapping[L, B] and cu[R+1] are contiguous ND int32
tensors on one NPU. For each row r, copy only its first cu[r+1] - cu[r]
pages. A negative logical page translates to -1. The output has shape [P]
or [L, P] with P = cu[-1]. A matrix with one layer retains its leading axis.
"""

from collections.abc import Sequence

import torch
import torch_npu
import triton
import triton.language as tl

_INT32_MAX = 2**31 - 1
_GATHER_ELEMENTS = 32768
_FUSED_BLOCK = 64
_PACK_BLOCK = 256


@triton.jit
def _load_prefix(x, cu, columns, num_pages, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    start = tl.load(cu + row)
    end = tl.load(cu + row + 1)
    bounds = (start >= 0) & (end >= start) & (end <= num_pages)
    active = bounds & (col < columns) & (col < end - start)
    # Inactive tails can contain any int32 value. Mask the read itself.
    src = row.to(tl.int64) * columns + col
    logical = tl.load(x + src, mask=active, other=-1)
    return start.to(tl.int64) + col, logical, active


@triton.jit(
    do_not_specialize=["columns", "blocks", "num_pages"],
    do_not_specialize_on_alignment=["x", "mapping", "cu", "output"],
)
def packed_page_translate_kernel(x, mapping, cu, output, columns, blocks, num_pages, BLOCK: tl.constexpr):
    pos, logical, active = _load_prefix(x, cu, columns, num_pages, BLOCK)
    layer = tl.program_id(2).to(tl.int64)
    valid = (logical >= 0) & (logical < blocks)
    index = tl.where(valid, logical, 0)
    page = tl.load(mapping + layer * blocks + index, mask=active & valid, other=-1)
    tl.store(output + layer * num_pages + pos, page, mask=active)


@triton.jit(
    do_not_specialize=["columns", "blocks", "num_pages"],
    do_not_specialize_on_alignment=["x", "cu", "indices", "padding"],
)
def packed_page_indices_kernel(x, cu, indices, padding, columns, blocks, num_pages, BLOCK: tl.constexpr):
    pos, logical, active = _load_prefix(x, cu, columns, num_pages, BLOCK)
    valid = (logical >= 0) & (logical < blocks)
    # All layers share a single int64 index vector and its padding mask.
    tl.store(indices + pos, tl.where(valid, logical, 0).to(tl.int64), mask=active)
    tl.store(padding + pos, ~valid, mask=active)


def _validate_layout(x: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor) -> None:
    for name, tensor in (("X", x), ("mapping", mapping), ("cu", cu)):
        if not isinstance(tensor, torch.Tensor) or tensor.dtype != torch.int32:
            raise TypeError(f"{name} must be an int32 tensor")
        if tensor.device.type != "npu" or tensor.device != x.device:
            raise ValueError("X, mapping and cu must be on the same NPU")
        if not tensor.is_contiguous() or torch_npu.get_npu_format(tensor) != torch_npu.Format.ND:
            raise ValueError(f"{name} must be contiguous in ND format")
        if tensor.numel() > _INT32_MAX:
            raise ValueError(f"{name} exceeds the int32 indexing limit")
    if x.ndim != 2:
        raise ValueError("X must have shape [R, C]")
    if mapping.ndim not in (1, 2) or mapping.numel() == 0:
        raise ValueError("mapping must have shape [B] or [L, B] with positive dimensions")
    if cu.shape != (x.size(0) + 1,):
        raise ValueError("cu must have shape [R+1]")


def _validate_total(x: torch.Tensor, mapping: torch.Tensor, num_pages: int) -> None:
    if type(num_pages) is not int:
        raise TypeError("num_pages must be an integer")
    if not 0 <= num_pages <= x.numel():
        raise ValueError("num_pages must be between zero and X.numel()")
    layers = 1 if mapping.ndim == 1 else mapping.size(0)
    if layers * num_pages > _INT32_MAX:
        raise ValueError("output exceeds the int32 indexing limit")


def _validate_values(x: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor) -> int:
    # Only prepare reads back values. No host copies are kept by the plan.
    offsets = cu.cpu().tolist()
    if offsets[0] != 0:
        raise ValueError("cu must start at zero")
    counts = [end - start for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
    if any(n < 0 or n > x.size(1) for n in counts):
        raise ValueError("cu must be nondecreasing with increments at most C")
    _validate_total(x, mapping, offsets[-1])
    if mapping.amin().item() < 0:
        raise ValueError("mapping must contain nonnegative physical pages")
    if offsets[-1]:
        prefix = torch.cat([x[r, :n] for r, n in enumerate(counts) if n])
        if prefix.amax().item() >= mapping.size(-1):
            raise ValueError("logical page in an active prefix exceeds mapping")
    return offsets[-1]


def packed_page_indices(x: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor, num_pages: int) -> torch.Tensor:
    """Asynchronous entry for valid inputs with a known host-side total.

    Supply num_pages == cu[-1] and nondecreasing counts with increments in
    [0, C]. Use prepare or run for value validation. The fixed block widths
    and runtime scalar arguments match the two C++ AOT launch signatures.
    """
    _validate_layout(x, mapping, cu)
    _validate_total(x, mapping, num_pages)
    rows, columns = x.shape
    blocks = mapping.size(-1)
    layers = 1 if mapping.ndim == 1 else mapping.size(0)
    shape = (*mapping.shape[:-1], num_pages)
    if num_pages == 0:
        return x.new_empty(shape)

    with torch.npu.device(x.device):
        chunks = triton.cdiv(columns, _FUSED_BLOCK)
        # Sparse batches can have a much larger launch grid than output.
        if layers * num_pages < _GATHER_ELEMENTS and rows * chunks * layers <= _INT32_MAX:
            output = x.new_full(shape, -1)
            packed_page_translate_kernel[(rows, chunks, layers)](
                x, mapping, cu, output, columns, blocks, num_pages, BLOCK=_FUSED_BLOCK
            )
            return output

        # Keep Gather indices safe even if malformed offsets leave a hole.
        indices = torch.zeros(num_pages, dtype=torch.int64, device=x.device)
        padding = torch.ones(num_pages, dtype=torch.bool, device=x.device)
        packed_page_indices_kernel[(rows, triton.cdiv(columns, _PACK_BLOCK), 1)](
            x, cu, indices, padding, columns, blocks, num_pages, BLOCK=_PACK_BLOCK
        )
        output = mapping.view(layers, blocks).index_select(1, indices)
        output.masked_fill_(padding.view(1, num_pages), -1)
        return output.view(shape)


class Prepared:
    """Read current inputs on every call. Keep shapes, device and total P fixed."""

    def __init__(self, x: torch.Tensor, mapping: torch.Tensor, cu: torch.Tensor) -> None:
        _validate_layout(x, mapping, cu)
        self._inputs = (x, mapping, cu)
        self._device = x.device
        self._shapes = (x.shape, mapping.shape, cu.shape)
        with torch.npu.device(x.device):
            self._num_pages = _validate_values(x, mapping, cu)

    def run(self) -> torch.Tensor:
        """Accept legal in-place updates and same-shape storage rebinding."""
        x, mapping, cu = self._inputs
        if x.device != self._device or (x.shape, mapping.shape, cu.shape) != self._shapes:
            raise ValueError("input shapes or device changed, call prepare again")
        return packed_page_indices(x, mapping, cu, self._num_pages)


def prepare(inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None) -> Prepared:
    """Check values once, then retain only tensor references and fixed metadata."""
    if not isinstance(inputs, Sequence):
        raise TypeError("inputs must be a sequence")
    if len(inputs) != 3:
        raise ValueError("expected X, mapping and cu")
    if attributes is not None and not isinstance(attributes, dict):
        raise TypeError("attributes must be a dictionary")
    if attributes:
        raise ValueError("packed_page_indices takes no attributes")
    return Prepared(*inputs)


def run(inputs: Sequence[torch.Tensor], attributes: dict[str, int] | None = None) -> torch.Tensor:
    """Validate inputs and return an independent packed page tensor."""
    return prepare(inputs, attributes).run()
