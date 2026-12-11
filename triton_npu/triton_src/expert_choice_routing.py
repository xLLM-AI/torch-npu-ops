# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Triton expert-choice routing for 48 experts on Ascend910_9382."""

from typing import NamedTuple

import torch
import triton
import triton.language as tl

from ._npu_utils import _require_tensor, supports_device


__all__ = [
    "supports_device",
    "ec_owner_mask_thresholds",
    "ec_owner_map",
    "ec_owner_statistics",
    "ec_normalize_weights",
    "ec_sortkey",
]


@triton.jit(do_not_specialize=['first', 'rows', 'local_rows', 'capacity',
                               'owners', 'local_experts'])
def _ec_owner_mask_thresholds_f32_rt_c48(VALUES, IDS, KEPT, START, END, MASK,
                                             TAU, TIE, first, rows, local_rows,
                                             capacity, owners, local_experts):
    expert = tl.program_id(0)
    tile = tl.program_id(1)
    column = tile * 1024 + tl.arange(0, 1024)
    valid = column < capacity
    source = tl.load(KEPT + column, valid, other=0).to(tl.int32)
    token = tl.load(IDS + expert * rows + source, valid, other=-1).to(tl.int32)
    owned = (token >= first) & (token < tl.minimum(first + local_rows, rows))
    tl.store(MASK + expert * capacity + column, owned, valid)
    if tile == 0:
        for segment in range(2):
            start = tl.load(START + segment)
            end = tl.load(END + segment)
            cutoff = tl.load(VALUES + expert * rows + tl.maximum(end - 1, 0))
            next_column = tl.minimum(end, rows - 1)
            next_value = tl.load(VALUES + expert * rows + next_column)
            next_token = tl.load(IDS + expert * rows + next_column).to(tl.int32)
            cutoff_token = tl.where((next_value == cutoff) & (end < rows),
                                    next_token, 2147483647)
            tl.store(TAU + segment * 48 + expert,
                     tl.where(end > start, cutoff, float('inf')))
            tl.store(TIE + segment * 48 + expert,
                     tl.where(end > start, cutoff_token, 0))


@triton.jit(do_not_specialize=['first', 'elements', 'rows', 'capacity', 'BLOCKS',
                               'owners', 'local_experts'])
def _ec_owner_map_flat_f32_b256_rt_c48(GATE, IDS, KEPT, POSITIONS, LOCAL_IDS, RAW,
                                       SLOTS, BLOCK_COUNTS, first, elements, rows,
                                       capacity, BLOCKS, owners, local_experts):
    """Fused path: SLOTS is a flat int64 [n] vector.

    ``SLOTS[p] = (expert % local_experts) * capacity + slot``, i.e. the position
    of the assignment in the receiver's ``[num_local_experts, capacity]`` layout.

    This is a separate entry point rather than a ``FLAT_SLOTS`` branch of one
    kernel: the two layouts compile to different binaries while sharing a kernel
    name, and ``triton_npu/setup.py`` aborts on that with "Multiple binaries
    found for kernel". The body is duplicated on purpose -- keep the two
    variants in sync.
    """
    block = tl.program_id(0)
    position = block * 256 + tl.arange(0, 256)
    active = position < elements
    origin = tl.load(POSITIONS + position, active, other=0).to(tl.int32)
    expert = origin // capacity
    slot = origin % capacity
    column = tl.load(KEPT + slot, active, other=0).to(tl.int32)
    token = tl.load(IDS + expert * rows + column, active, other=0).to(tl.int32)
    raw = tl.load(GATE + token * 48 + expert, active, other=0.0)
    tl.store(LOCAL_IDS + position, (token - first).to(tl.int64), active)
    tl.store(RAW + position, raw, active)
    local_expert = expert % local_experts
    tl.store(SLOTS + position,
             (local_expert * capacity + slot).to(tl.int64), active)
    # ``destination`` is the owning rank, not the local expert id.
    destination = expert // local_experts
    for rank in range(0, owners):
        count = tl.sum((active & (destination == rank)).to(tl.int32), 0)
        tl.store(BLOCK_COUNTS + rank * BLOCKS + block, count)


@triton.jit(do_not_specialize=['first', 'elements', 'rows', 'capacity', 'BLOCKS',
                               'owners', 'local_experts'])
def _ec_owner_map_matrix_f32_b256_rt_c48(GATE, IDS, KEPT, POSITIONS, LOCAL_IDS, RAW,
                                         SLOTS, BLOCK_COUNTS, first, elements, rows,
                                         capacity, BLOCKS, owners, local_experts):
    """Pre-fusion path: SLOTS is an int64 [n, 2] matrix of (local expert, slot).

    The host folds it into the flat slot afterwards. Keep the body in sync with
    ``_ec_owner_map_flat_f32_b256_rt_c48``; only the SLOTS store differs.
    """
    block = tl.program_id(0)
    position = block * 256 + tl.arange(0, 256)
    active = position < elements
    origin = tl.load(POSITIONS + position, active, other=0).to(tl.int32)
    expert = origin // capacity
    slot = origin % capacity
    column = tl.load(KEPT + slot, active, other=0).to(tl.int32)
    token = tl.load(IDS + expert * rows + column, active, other=0).to(tl.int32)
    raw = tl.load(GATE + token * 48 + expert, active, other=0.0)
    tl.store(LOCAL_IDS + position, (token - first).to(tl.int64), active)
    tl.store(RAW + position, raw, active)
    local_expert = expert % local_experts
    tl.store(SLOTS + position * 2, local_expert.to(tl.int64), active)
    tl.store(SLOTS + position * 2 + 1, slot.to(tl.int64), active)
    # ``destination`` is the owning rank, not the local expert id.
    destination = expert // local_experts
    for rank in range(0, owners):
        count = tl.sum((active & (destination == rank)).to(tl.int32), 0)
        tl.store(BLOCK_COUNTS + rank * BLOCKS + block, count)


@triton.jit(do_not_specialize=['rows', 'first', 'valid', 'owners',
                               'local_experts'])
def _ec_owner_statistics_f32_b64_rt_c48(GATE, TAU, TIE, SID, SUMS, COUNTS,
                                            rows, first, valid, owners,
                                            local_experts):
    token = tl.program_id(0) * 64 + tl.arange(0, 64)
    active = (token < rows) & (first + token < valid)
    global_token = first + token
    sample = tl.load(SID + global_token, active, other=0)
    total = tl.full((64,), 0.0, tl.float32)
    count = tl.full((64,), 0.0, tl.float32)
    for expert in range(48):
        gate = tl.load(GATE + global_token * 48 + expert, active, other=0.0)
        tau = tl.load(TAU + sample * 48 + expert, active, other=float('inf'))
        tie = tl.load(TIE + sample * 48 + expert, active, other=0)
        key = gate - sample.to(tl.float32) * 2.0
        selected = (key > tau) | ((key == tau) & (global_token < tie))
        total = total + tl.where(selected & active, gate, 0.0)
        count = count + (selected & active).to(tl.float32)
    tl.store(SUMS + token, total, token < rows)
    tl.store(COUNTS + token, count, token < rows)


@triton.jit(
    do_not_specialize=["elements"],
    do_not_specialize_on_alignment=["IDS", "RAW_WEIGHTS"],
)
def _ec_normalize_f32_b1024_c48(
    IDS: tl.tensor,
    RAW_WEIGHTS: tl.tensor,
    SUMS: tl.tensor,
    COUNTS: tl.tensor,
    SQRT_COUNTS: tl.tensor,
    OUTPUT: tl.tensor,
    elements: tl.tensor,
) -> None:
    per_core = tl.cdiv(elements, 48)
    start = tl.program_id(0) * per_core
    lane = tl.arange(0, 1024)
    for iteration in range(tl.cdiv(per_core, 1024)):
        position = start + iteration * 1024 + lane
        active = (position < elements) & (position < start + per_core)
        token = tl.load(IDS + position, mask=active, other=0).to(tl.int32)
        raw = tl.load(RAW_WEIGHTS + position, mask=active, other=0)
        denominator = tl.load(SUMS + token, mask=active, other=1)
        denominator = tl.maximum(denominator, 1.0e-9)
        count = tl.load(COUNTS + token, mask=active, other=0).to(tl.int32)
        factor = tl.load(SQRT_COUNTS + count)
        # Keep FP32 division and multiplication separate. The factor table is
        # produced once with the same native pow(0.5) as the reference chain.
        normalized = raw / denominator
        normalized = normalized * factor
        tl.store(OUTPUT + position, normalized, mask=active)


class EcOwnerMaskThresholds(NamedTuple):
    owner_mask: torch.Tensor
    thresholds: torch.Tensor
    tie_token_ids: torch.Tensor


class EcOwnerStatistics(NamedTuple):
    weight_sums: torch.Tensor
    assignment_counts: torch.Tensor


class EcOwnerMap(NamedTuple):
    local_token_ids: torch.Tensor
    raw_weights: torch.Tensor
    expert_slots: torch.Tensor
    block_counts: torch.Tensor


def _ec_rows(scores, expert_axis):
    if (not supports_device(scores.device) or scores.dtype != torch.float32
            or scores.ndim != 2 or scores.shape[expert_axis] != 48 or not scores.is_contiguous()):
        raise ValueError("EC routing requires a contiguous FP32 Ascend910_9382 matrix with 48 experts")
    rows = scores.shape[1 - expert_axis]
    if rows > (2**31 - 1) // 48 - 4096:
        raise ValueError("EC token rows exceed the int32 indexing range")
    return rows


def _ec_ep_args(ep_size):
    if ep_size <= 0 or 48 % ep_size:
        raise ValueError("ep_size must be a positive divisor of 48")
    return ep_size, 48 // ep_size


def _ec_check_window(first_token, local_tokens=0):
    if min(first_token, local_tokens) < 0 or first_token + local_tokens > (2**31 - 1) - 64:
        raise ValueError("EC local token window exceeds the int32 indexing range")


def _ec_capacity(kept_columns, reference, rows):
    _require_tensor(kept_columns, reference, torch.int64, "kept_columns")
    if kept_columns.ndim != 1 or kept_columns.numel() > rows:
        raise ValueError("kept_columns must be a vector of at most T sorted column indices")
    return kept_columns.numel()


def ec_owner_mask_thresholds(
    sorted_scores, sorted_token_ids, kept_columns, segment_starts, segment_ends,
    first_token, local_tokens, ep_size,
):
    """Mask owned tokens and find thresholds for two sorted score segments.

    Scores have shape [48, T] and include the -2 * segment_id offset. Sort
    descending with token-order tie breaks. Token IDs and kept column indices
    are int64 in [0, T). Segment bounds are int32 half-open ranges in [0, T].
    """
    rows = _ec_rows(sorted_scores, 0)
    ep_args = _ec_ep_args(ep_size)
    _ec_check_window(first_token, local_tokens)
    capacity = _ec_capacity(kept_columns, sorted_scores, rows)
    _require_tensor(sorted_token_ids, sorted_scores, torch.int64, "sorted_token_ids")
    if sorted_token_ids.shape != sorted_scores.shape:
        raise ValueError("sorted_token_ids must match sorted_scores")
    for bounds in (segment_starts, segment_ends):
        _require_tensor(bounds, sorted_scores, torch.int32, "segment bounds")
        if bounds.shape != (2,):
            raise ValueError("EC routing requires two segment starts and ends")

    mask = sorted_scores.new_empty((48 * capacity,), dtype=torch.bool)
    if rows == 0:
        return EcOwnerMaskThresholds(mask, sorted_scores.new_full((2, 48), float("inf")),
                                     sorted_scores.new_zeros((2, 48), dtype=torch.int32))
    thresholds = sorted_scores.new_empty((2, 48))
    tie = sorted_scores.new_empty((2, 48), dtype=torch.int32)
    _ec_owner_mask_thresholds_f32_rt_c48[(48, max(1, triton.cdiv(capacity, 1024)))](
        sorted_scores, sorted_token_ids, kept_columns, segment_starts, segment_ends,
        mask, thresholds, tie, first_token, rows, local_tokens, capacity, *ep_args,
        enable_fp_fusion=True,
    )
    return EcOwnerMaskThresholds(mask, thresholds, tie)


def ec_owner_map(gate, sorted_token_ids, kept_columns, selected_positions, first_token, ep_size,
                 flat_slots=False):
    """Map flat owned mask indices to local tokens, weights and expert slots.

    Keep the indices in expert-major order. Counts are [ep_size, blocks];
    each block covers 256 selected positions.

    ``expert_slots`` layout depends on ``flat_slots``:
      * ``False`` (default, pre-fusion): int64 [n, 2] of (local expert, slot).
        The host folds it into a flat slot with two slices, a mul and an add.
      * ``True``: flat int64 [n] ``(expert % local_experts) * capacity + slot``,
        i.e. the position in the receiver's [num_local_experts, capacity] layout.
    """
    rows = _ec_rows(gate, 1)
    ep_args = _ec_ep_args(ep_size)
    _ec_check_window(first_token)
    capacity = _ec_capacity(kept_columns, gate, rows)
    _require_tensor(sorted_token_ids, gate, torch.int64, "sorted_token_ids")
    _require_tensor(selected_positions, gate, torch.int64, "selected_positions")
    if sorted_token_ids.shape != (48, rows):
        raise ValueError("sorted_token_ids must have shape [48, T]")
    elements = selected_positions.numel()
    if selected_positions.ndim != 1 or elements > min(48 * capacity, (2**31 - 1) // 2 - 256):
        raise ValueError("selected_positions must be a vector within the routing capacity")
    blocks = triton.cdiv(elements, 256)
    local_ids = torch.empty_like(selected_positions)
    weights = gate.new_empty((elements,))
    slots = selected_positions.new_empty((elements,) if flat_slots else (elements, 2))
    counts = gate.new_empty((ep_size, blocks), dtype=torch.int32)
    if elements:
        kernel = (_ec_owner_map_flat_f32_b256_rt_c48 if flat_slots
                  else _ec_owner_map_matrix_f32_b256_rt_c48)
        kernel[(blocks,)](
            gate, sorted_token_ids, kept_columns, selected_positions, local_ids, weights,
            slots, counts, first_token, elements, rows, capacity, blocks, *ep_args,
            enable_fp_fusion=True,
        )
    return EcOwnerMap(local_ids, weights, slots, counts)


def ec_owner_statistics(gate, thresholds, tie_token_ids, segment_ids, first_token, local_tokens, ep_size):
    """Return local FP32 weight sums and counts, zero-padding rows outside T.

    Gate is unadjusted [T, 48] and segment_ids is a vector of T values in {0, 1}.
    """
    rows = _ec_rows(gate, 1)
    ep_args = _ec_ep_args(ep_size)
    _ec_check_window(first_token, local_tokens)
    _require_tensor(thresholds, gate, torch.float32, "thresholds")
    _require_tensor(tie_token_ids, gate, torch.int32, "tie_token_ids")
    if thresholds.shape != (2, 48) or tie_token_ids.shape != thresholds.shape:
        raise ValueError("thresholds and tie_token_ids must have shape [2, 48]")
    if segment_ids.dtype not in (torch.int32, torch.int64) or segment_ids.shape != (rows,):
        raise ValueError("segment_ids must be an int32 or int64 vector of length T")
    _require_tensor(segment_ids, gate, segment_ids.dtype, "segment_ids")
    if local_tokens == 0 or first_token >= rows:
        return EcOwnerStatistics(gate.new_zeros((local_tokens,)), gate.new_zeros((local_tokens,)))
    sums = gate.new_empty((local_tokens,))
    counts = torch.empty_like(sums)
    _ec_owner_statistics_f32_b64_rt_c48[(triton.cdiv(local_tokens, 64),)](
        gate, thresholds, tie_token_ids, segment_ids.to(torch.int32), sums, counts,
        local_tokens, first_token, rows, *ep_args, enable_fp_fusion=True,
    )
    return EcOwnerStatistics(sums, counts)


def ec_normalize_weights(token_ids, raw_weights, weight_sums, assignment_counts, sqrt_count):
    """Return raw / max(sum, 1e-9) * sqrt_count[count] for each assignment.

    The int64 IDs index the FP32 per-token statistics. Counts must be
    nonnegative integers in the range of the reusable FP32 lookup table.
    """
    if not supports_device(token_ids.device) or token_ids.dtype != torch.int64 or not token_ids.is_contiguous():
        raise ValueError("token_ids must be a contiguous int64 Ascend910_9382 tensor")
    for tensor, name in ((raw_weights, "raw_weights"), (weight_sums, "weight_sums"),
                         (assignment_counts, "assignment_counts"), (sqrt_count, "sqrt_count")):
        _require_tensor(tensor, token_ids, torch.float32, name)
    if raw_weights.shape != token_ids.shape or weight_sums.ndim != 1 or assignment_counts.shape != weight_sums.shape:
        raise ValueError("raw_weights must match token_ids and both statistics must be matching vectors")
    elements = token_ids.numel()
    if sqrt_count.ndim != 1 or not sqrt_count.numel() or (elements and not weight_sums.numel()):
        raise ValueError("EC normalization requires valid statistics and square-root lookup vectors")
    if elements > (2**31 - 1) - 4096 or max(weight_sums.numel(), sqrt_count.numel()) >= 2**31:
        raise ValueError("EC normalization inputs exceed the int32 indexing range")
    output = torch.empty_like(raw_weights)
    if elements:
        _ec_normalize_f32_b1024_c48[(48,)](
            token_ids, raw_weights, weight_sums, assignment_counts, sqrt_count, output, elements,
            enable_fp_fusion=False, multibuffer=False,
        )
    return output


# ── Optimization kernels (2026-12 profile-driven). ──

@triton.jit(do_not_specialize=["rows"])
def _ec_sortkey_f32_c48(GATE, OFFSET, KEY, rows):
    """Fused [rows, 48] gate -> [48, rows] EC sort key, FP32 sample offsets.

    The int32-offset variant is a separate kernel (``_ec_sortkey_i32_c48``):
    ``OFFSET``'s dtype is part of the Triton cache key but not part of the kernel
    name, so one definition compiled once per dtype and tripped the duplicate
    check in ``triton_npu/setup.py``.
    """
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    active = row < rows
    expert = tl.arange(0, 48)
    tile_active = active[:, None]
    gate = tl.load(GATE + row[:, None] * 48 + expert[None, :],
                   mask=tile_active, other=0.0)
    offset = tl.load(OFFSET + row, mask=active, other=0.0)
    key = gate - offset[:, None]
    tl.store(KEY + expert[None, :] * rows + row[:, None], key,
             mask=tile_active)


@triton.jit(do_not_specialize=["rows"])
def _ec_sortkey_i32_c48(GATE, OFFSET, KEY, rows):
    """Fused [rows, 48] gate -> [48, rows] EC sort key, int32 sample offsets.

    Bit-identical to ``_ec_sortkey_f32_c48`` for integer offsets, which are
    exactly representable in FP32 over the supported routing window.
    """
    row = tl.program_id(0) * 128 + tl.arange(0, 128)
    active = row < rows
    expert = tl.arange(0, 48)
    tile_active = active[:, None]
    gate = tl.load(GATE + row[:, None] * 48 + expert[None, :],
                   mask=tile_active, other=0.0)
    offset = tl.load(OFFSET + row, mask=active, other=0).to(tl.float32)
    key = gate - offset[:, None]
    tl.store(KEY + expert[None, :] * rows + row[:, None], key,
             mask=tile_active)


def ec_sortkey(gate, sample_offsets):
    """Materialize the [48, T] expert-major sort key in one kernel.

    ``gate`` is the contiguous FP32 [T, 48] gate matrix and the key is
    ``gate.transpose(0, 1) - sample_offsets``. ``sample_offsets`` holds one
    offset per token row as FP32 or int32 on the gate device, shaped [T] or
    [1, T], and must be contiguous: the kernel reads it through a 1-D pointer.
    """
    rows = _ec_rows(gate, 1)
    if sample_offsets.dtype not in (torch.float32, torch.int32):
        raise ValueError("sample_offsets must have dtype torch.float32 or torch.int32")
    _require_tensor(sample_offsets, gate, sample_offsets.dtype, "sample_offsets")
    if sample_offsets.shape not in ((rows,), (1, rows)):
        raise ValueError("sample_offsets must have shape [T] or [1, T] with one offset per gate row")
    key = gate.new_empty((48, rows))
    if rows:
        kernel = (_ec_sortkey_i32_c48 if sample_offsets.dtype == torch.int32
                  else _ec_sortkey_f32_c48)
        kernel[(triton.cdiv(rows, 128),)](
            gate, sample_offsets, key, rows, enable_fp_fusion=True,
        )
    return key
