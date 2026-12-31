# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Indexed BF16 RMSNorm and residual operations for Ascend A3 and A5."""

from collections.abc import Callable
from functools import cache

import torch
import triton
import triton.language as tl

from ._npu_utils import _require_tensor

__all__ = [
    "supports_device",
    "indexed_rmsnorm_modulate",
    "rmsnorm_add",
    "indexed_rmsnorm_gate_add",
    "rmsnorm_add_rmsnorm",
    "indexed_rmsnorm_gate_add_rmsnorm_modulate",
]


@cache
def _device_config(device_index: int) -> tuple[int, bool]:
    """Return the vector core count and whether to use the A3 implementation."""
    name = torch.npu.get_device_name(device_index)
    if name == "Ascend910_9382":
        return 48, True
    if name.startswith("Ascend950"):
        return torch.npu.get_device_properties(device_index).vector_core_num, False
    return 0, False


def _rms_config(device: torch.device) -> tuple[int, bool]:
    if device.type != "npu":
        return 0, False
    return _device_config(torch.npu.current_device() if device.index is None else device.index)


def supports_device(device: torch.device) -> bool:
    """Report support for this module independently of expert routing."""
    cores, _ = _rms_config(device)
    return cores > 0


@triton.jit
def _inverse(a: tl.tensor, b: tl.tensor, c: tl.tensor) -> tl.tensor:
    total = tl.sum(a * a + c * c + b * b, axis=1)
    return tl.rsqrt(total * (1.0 / 6144) + 1e-06)


@triton.jit
def _normalized(value: tl.tensor, weight: tl.tensor, inverse: tl.tensor) -> tl.tensor:
    return (
        (value * inverse[:, None] * weight[None, :].to(tl.float32))
        .to(tl.bfloat16)
        .to(tl.float32)
    )


@triton.jit
def _affine_chunk(
    value: tl.tensor,
    weight: tl.tensor,
    inverse: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    sample: tl.tensor,
    column: tl.tensor,
    active: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
) -> tl.tensor:
    normalized = _normalized(value, weight, inverse)
    scale = tl.load(
        FIRST + sample[:, None] * first_stride + column[None, :], mask=active, other=0
    ).to(tl.float32)
    shift = tl.load(
        SECOND + sample[:, None] * second_stride + column[None, :], mask=active, other=0
    ).to(tl.float32)
    factor = (1.0 + scale).to(tl.bfloat16).to(tl.float32)
    product = (normalized * factor).to(tl.bfloat16).to(tl.float32)
    return (product + shift).to(tl.bfloat16)


@triton.jit
def _gate_chunk(
    value: tl.tensor,
    weight: tl.tensor,
    inverse: tl.tensor,
    FIRST: tl.tensor,
    RESIDUAL: tl.tensor,
    sample: tl.tensor,
    position: tl.tensor,
    column: tl.tensor,
    active: tl.tensor,
    first_stride: tl.tensor,
) -> tl.tensor:
    normalized = _normalized(value, weight, inverse)
    gate = tl.load(
        FIRST + sample[:, None] * first_stride + column[None, :], mask=active, other=0
    ).to(tl.float32)
    residual = tl.load(RESIDUAL + position, mask=active, other=0).to(tl.float32)
    product = (normalized * gate).to(tl.bfloat16).to(tl.float32)
    return (residual + product).to(tl.bfloat16).to(tl.float32)


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def _rms_indexed_tiled(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
    KIND: tl.constexpr,
    TILE: tl.constexpr,
) -> None:
    column = tl.arange(0, 2048)
    local_rows = tl.arange(0, TILE)
    rows_per_core = tl.cdiv(rows, cores)
    start = tl.program_id(0) * rows_per_core
    w0 = tl.load(W + column)
    w1 = tl.load(W + column + 2048)
    w2 = tl.load(W + column + 4096)
    for iteration in range(tl.cdiv(rows_per_core, TILE)):
        row = start + iteration * TILE + local_rows
        active_row = (row < rows) & (row < start + rows_per_core)
        active = active_row[:, None]
        position = row[:, None] * 6144 + column[None, :]
        sample = tl.load(IDS + row, mask=active_row, other=0)
        a = tl.load(X + position, mask=active, other=0).to(tl.float32)
        b = tl.load(X + position + 2048, mask=active, other=0).to(tl.float32)
        c = tl.load(X + position + 4096, mask=active, other=0).to(tl.float32)
        inverse = _inverse(a, b, c)
        if KIND == 0:
            tl.store(
                Y + position,
                _affine_chunk(
                    a,
                    w0,
                    inverse,
                    FIRST,
                    SECOND,
                    sample,
                    column,
                    active,
                    first_stride,
                    second_stride,
                ),
                mask=active,
            )
            tl.store(
                Y + position + 2048,
                _affine_chunk(
                    b,
                    w1,
                    inverse,
                    FIRST,
                    SECOND,
                    sample,
                    column + 2048,
                    active,
                    first_stride,
                    second_stride,
                ),
                mask=active,
            )
            tl.store(
                Y + position + 4096,
                _affine_chunk(
                    c,
                    w2,
                    inverse,
                    FIRST,
                    SECOND,
                    sample,
                    column + 4096,
                    active,
                    first_stride,
                    second_stride,
                ),
                mask=active,
            )
        else:
            ha = _gate_chunk(
                a,
                w0,
                inverse,
                FIRST,
                RESIDUAL,
                sample,
                position,
                column,
                active,
                first_stride,
            )
            hb = _gate_chunk(
                b,
                w1,
                inverse,
                FIRST,
                RESIDUAL,
                sample,
                position + 2048,
                column + 2048,
                active,
                first_stride,
            )
            hc = _gate_chunk(
                c,
                w2,
                inverse,
                FIRST,
                RESIDUAL,
                sample,
                position + 4096,
                column + 4096,
                active,
                first_stride,
            )
            if KIND == 1:
                tl.store(Y + position, ha, mask=active)
                tl.store(Y + position + 2048, hb, mask=active)
                tl.store(Y + position + 4096, hc, mask=active)
            else:
                tl.store(H + position, ha, mask=active)
                tl.store(H + position + 2048, hb, mask=active)
                tl.store(H + position + 4096, hc, mask=active)
                next_inverse = _inverse(ha, hb, hc)
                n0 = tl.load(NEXT_W + column)
                n1 = tl.load(NEXT_W + column + 2048)
                n2 = tl.load(NEXT_W + column + 4096)
                tl.store(
                    Y + position,
                    _affine_chunk(
                        ha,
                        n0,
                        next_inverse,
                        SECOND,
                        THIRD,
                        sample,
                        column,
                        active,
                        second_stride,
                        third_stride,
                    ),
                    mask=active,
                )
                tl.store(
                    Y + position + 2048,
                    _affine_chunk(
                        hb,
                        n1,
                        next_inverse,
                        SECOND,
                        THIRD,
                        sample,
                        column + 2048,
                        active,
                        second_stride,
                        third_stride,
                    ),
                    mask=active,
                )
                tl.store(
                    Y + position + 4096,
                    _affine_chunk(
                        hc,
                        n2,
                        next_inverse,
                        SECOND,
                        THIRD,
                        sample,
                        column + 4096,
                        active,
                        second_stride,
                        third_stride,
                    ),
                    mask=active,
                )


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def _indexed_rmsnorm_modulate_d6144(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
) -> None:
    _rms_indexed_tiled(
        X,
        RESIDUAL,
        W,
        NEXT_W,
        FIRST,
        SECOND,
        THIRD,
        IDS,
        H,
        Y,
        rows,
        first_stride,
        second_stride,
        third_stride,
        cores,
        0,
        1,
    )


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def _indexed_rmsnorm_gate_add_d6144(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
) -> None:
    _rms_indexed_tiled(
        X,
        RESIDUAL,
        W,
        NEXT_W,
        FIRST,
        SECOND,
        THIRD,
        IDS,
        H,
        Y,
        rows,
        first_stride,
        second_stride,
        third_stride,
        cores,
        1,
        1,
    )


@triton.jit(
    do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"]
)
def _indexed_rmsnorm_gate_add_rmsnorm_modulate_d6144(
    X: tl.tensor,
    RESIDUAL: tl.tensor,
    W: tl.tensor,
    NEXT_W: tl.tensor,
    FIRST: tl.tensor,
    SECOND: tl.tensor,
    THIRD: tl.tensor,
    IDS: tl.tensor,
    H: tl.tensor,
    Y: tl.tensor,
    rows: tl.tensor,
    first_stride: tl.tensor,
    second_stride: tl.tensor,
    third_stride: tl.tensor,
    cores: tl.tensor,
) -> None:
    _rms_indexed_tiled(
        X,
        RESIDUAL,
        W,
        NEXT_W,
        FIRST,
        SECOND,
        THIRD,
        IDS,
        H,
        Y,
        rows,
        first_stride,
        second_stride,
        third_stride,
        cores,
        2,
        1,
    )


@triton.jit(do_not_specialize=["rows", "cores"])
def _rms_plain_tiled(X, RESIDUAL, W, NEXT_W, H, Y, rows, cores,
                     KIND: tl.constexpr):
    # Preserve the qualified 6144-wide FP32 reduction and staged BF16 casts.
    column = tl.arange(0, 2048)
    rows_per_core = tl.cdiv(rows, cores)
    start = tl.program_id(0) * rows_per_core
    w0 = tl.load(W + column)
    w1 = tl.load(W + column + 2048)
    w2 = tl.load(W + column + 4096)
    for offset in range(rows_per_core):
        row = start + offset
        active = row < rows
        position = row.to(tl.int64) * 6144 + column
        a = tl.load(X + position, mask=active, other=0).to(tl.float32)[None, :]
        b = tl.load(X + position + 2048, mask=active, other=0).to(tl.float32)[None, :]
        c = tl.load(X + position + 4096, mask=active, other=0).to(tl.float32)[None, :]
        inverse = _inverse(a, b, c)
        a = _normalized(a, w0, inverse)
        b = _normalized(b, w1, inverse)
        c = _normalized(c, w2, inverse)
        a = (a + tl.load(RESIDUAL + position, mask=active, other=0).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
        b = (b + tl.load(RESIDUAL + position + 2048, mask=active, other=0).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
        c = (c + tl.load(RESIDUAL + position + 4096, mask=active, other=0).to(tl.float32)[None, :]).to(tl.bfloat16).to(tl.float32)
        if KIND == 2:
            tl.store(H + position, tl.reshape(a, (2048,)), mask=active)
            tl.store(H + position + 2048, tl.reshape(b, (2048,)), mask=active)
            tl.store(H + position + 4096, tl.reshape(c, (2048,)), mask=active)
            inverse = _inverse(a, b, c)
            a = _normalized(a, tl.load(NEXT_W + column), inverse)
            b = _normalized(b, tl.load(NEXT_W + column + 2048), inverse)
            c = _normalized(c, tl.load(NEXT_W + column + 4096), inverse)
        tl.store(Y + position, tl.reshape(a, (2048,)), mask=active)
        tl.store(Y + position + 2048, tl.reshape(b, (2048,)), mask=active)
        tl.store(Y + position + 4096, tl.reshape(c, (2048,)), mask=active)


@triton.jit(do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"])
def _rmsnorm_add_d6144(X: tl.tensor, RESIDUAL: tl.tensor, W: tl.tensor, NEXT_W: tl.tensor,
    FIRST: tl.tensor, SECOND: tl.tensor, THIRD: tl.tensor, IDS: tl.tensor,
    H: tl.tensor, Y: tl.tensor, rows: tl.tensor, first_stride: tl.tensor,
    second_stride: tl.tensor, third_stride: tl.tensor, cores: tl.tensor) -> None:
    _rms_plain_tiled(X, RESIDUAL, W, NEXT_W, H, Y, rows, cores, 1)


@triton.jit(do_not_specialize=["rows", "first_stride", "second_stride", "third_stride", "cores"])
def _rmsnorm_add_rmsnorm_d6144(X: tl.tensor, RESIDUAL: tl.tensor, W: tl.tensor, NEXT_W: tl.tensor,
    FIRST: tl.tensor, SECOND: tl.tensor, THIRD: tl.tensor, IDS: tl.tensor,
    H: tl.tensor, Y: tl.tensor, rows: tl.tensor, first_stride: tl.tensor,
    second_stride: tl.tensor, third_stride: tl.tensor, cores: tl.tensor) -> None:
    _rms_plain_tiled(X, RESIDUAL, W, NEXT_W, H, Y, rows, cores, 2)


@triton.jit
def _a5_ada_cast(value: tl.tensor) -> tl.tensor:
    # AscendC CAST_ROUND rounds halfway cases away from zero. The ordinary
    # Triton BF16 cast ties to even. Add half a BF16 ULP before truncation.
    bits = value.to(tl.uint32, bitcast=True)
    upper = (bits + 0x8000) >> 16
    upper = tl.where(value != value, 0x7FC0, upper)
    return upper.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _a5_inverse(a: tl.tensor, b: tl.tensor, c: tl.tensor, GATED: tl.constexpr) -> tl.tensor:
    # The native RMSNorm folds the tail before reducing. AdaRMSNorm
    # independently reduces all 96 groups of 64, then combines 64 + 32.
    first = a * a
    if GATED:
        first = first + c * c
    left = tl.sum(tl.reshape(first, (32, 64)), axis=1)
    right = tl.sum(tl.reshape(b * b, (32, 64)), axis=1)
    # Partial sums are nonnegative. The abs prevents collapsing consecutive
    # reductions into one reduction with a different addition order.
    total = tl.sum(tl.abs(left), axis=0, keep_dims=True) + tl.sum(tl.abs(right), axis=0, keep_dims=True)
    if not GATED:
        tail = tl.sum(tl.reshape(c * c, (32, 64)), axis=1)
        total += tl.sum(tl.abs(tail), axis=0, keep_dims=True)
    var = total * (1.0 / 6144) + 1.0e-6
    inv = tl.rsqrt(var)
    if GATED:
        # Recover the rounding error of the square and refine the reciprocal.
        square = inv * inv
        err = tl.fma(-var, square, tl.full((1,), 1.0, tl.float32))
        err = tl.fma(-var, tl.fma(inv, inv, -square), err)
        inv = tl.where(var == float("inf"), 0.0, tl.fma(inv * 0.5, err, inv))
    return inv


@triton.jit(
    do_not_specialize_on_alignment=["X", "RESIDUAL", "W", "NEXT_W", "GATE", "SCALE", "SHIFT", "IDS", "H", "Y"],
    do_not_specialize=["rows", "gate_stride", "scale_stride", "shift_stride", "samples"]
)
def _indexed_rmsnorm_a5_d6144(
    X: tl.tensor, RESIDUAL: tl.tensor, W: tl.tensor, NEXT_W: tl.tensor,
    GATE: tl.tensor, SCALE: tl.tensor, SHIFT: tl.tensor, IDS: tl.tensor,
    H: tl.tensor, Y: tl.tensor, rows: tl.tensor, gate_stride: tl.tensor,
    scale_stride: tl.tensor, shift_stride: tl.tensor, samples: tl.tensor,
    WITH_GATE: tl.constexpr, MODULATE: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    base = rows // cores
    extra = rows % cores
    start = pid * base + tl.minimum(pid, extra)
    count = base + (pid < extra).to(tl.int32)
    lo = tl.arange(0, 2048)
    mid = 2048 + lo
    hi = 4096 + lo

    if WITH_GATE:
        w0 = tl.load(W + lo).to(tl.float32)
        w1 = tl.load(W + mid).to(tl.float32)
        w2 = tl.load(W + hi).to(tl.float32)
    if MODULATE:
        next0 = tl.load(NEXT_W + lo).to(tl.float32)
        next1 = tl.load(NEXT_W + mid).to(tl.float32)
        next2 = tl.load(NEXT_W + hi).to(tl.float32)
    for offset in range(count):
        row = start + offset
        sample = tl.load(IDS + row)
        valid = (sample >= 0) & (sample < samples)
        tl.device_assert(valid, "sample index outside modulation table")
        if WITH_GATE:
            gate = GATE + sample * gate_stride
            gate0 = tl.load(gate + lo, mask=valid, other=float("nan"))
            gate1 = tl.load(gate + mid, mask=valid, other=float("nan"))
            gate2 = tl.load(gate + hi, mask=valid, other=float("nan"))
        if MODULATE:
            scale = SCALE + sample * scale_stride
            shift = SHIFT + sample * shift_stride
            scale0 = 1.0 + tl.load(scale + lo, mask=valid, other=float("nan")).to(tl.float32)
            scale1 = 1.0 + tl.load(scale + mid, mask=valid, other=float("nan")).to(tl.float32)
            scale2 = 1.0 + tl.load(scale + hi, mask=valid, other=float("nan")).to(tl.float32)
            shift0 = tl.load(shift + lo, mask=valid, other=float("nan"))
            shift1 = tl.load(shift + mid, mask=valid, other=float("nan"))
            shift2 = tl.load(shift + hi, mask=valid, other=float("nan"))
        pos = row * 6144
        a = tl.load(X + pos + lo).to(tl.float32)
        b = tl.load(X + pos + mid).to(tl.float32)
        c = tl.load(X + pos + hi).to(tl.float32)
        if WITH_GATE:
            inv = _a5_inverse(a, b, c, True)
            # Preserve the BF16 boundary between RMSNorm and the gated add.
            norm0 = (a * inv * w0).to(tl.bfloat16).to(tl.float32)
            norm1 = (b * inv * w1).to(tl.bfloat16).to(tl.float32)
            norm2 = (c * inv * w2).to(tl.bfloat16).to(tl.float32)
            r0 = tl.load(RESIDUAL + pos + lo).to(tl.float32)
            r1 = tl.load(RESIDUAL + pos + mid).to(tl.float32)
            r2 = tl.load(RESIDUAL + pos + hi).to(tl.float32)
            h0 = (r0 + norm0 * gate0.to(tl.float32)).to(tl.bfloat16)
            h1 = (r1 + norm1 * gate1.to(tl.float32)).to(tl.bfloat16)
            h2 = (r2 + norm2 * gate2.to(tl.float32)).to(tl.bfloat16)
            tl.store(H + pos + lo, h0)
            tl.store(H + pos + mid, h1)
            tl.store(H + pos + hi, h2)
            # Normalize exactly the returned residual without reloading H.
            a = h0.to(tl.float32)
            b = h1.to(tl.float32)
            c = h2.to(tl.float32)
        if MODULATE:
            inv_next = _a5_inverse(a, b, c, False)
            y0 = a * inv_next * next0 * scale0 + shift0.to(tl.float32)
            y1 = b * inv_next * next1 * scale1 + shift1.to(tl.float32)
            y2 = c * inv_next * next2 * scale2 + shift2.to(tl.float32)
            tl.store(Y + pos + lo, _a5_ada_cast(y0))
            tl.store(Y + pos + mid, _a5_ada_cast(y1))
            tl.store(Y + pos + hi, _a5_ada_cast(y2))


@cache
def _a5_stream_getter() -> Callable[[int], int]:
    import torch_npu

    # Mirror the Ascend backend's stream lookup without capturing a stream
    # in the cached launcher. Older torch_npu versions use the regular getter.
    get_stream = getattr(torch_npu._C, "_npu_getCurrentRawStreamNoWait", None)
    if get_stream is None:
        get_stream = getattr(torch_npu._C, "_npu_getCurrentRawStream", None)
    if get_stream is None:
        return lambda device: torch.npu.current_stream(device).npu_stream
    return get_stream


_A5_LAUNCHERS: dict[tuple[int, int, bool, bool], Callable[..., None]] = {}


def _run_a5(
    kernel: "triton.runtime.JITFunction",
    value: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
    row_ids: torch.Tensor | None,
    cores: int,
    samples: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if tables is None:
        import torch_npu

        hidden = residual + torch_npu.npu_rms_norm(value, weight, epsilon=eps)[0]
        if kernel is _rmsnorm_add_rmsnorm_d6144:
            return hidden, torch_npu.npu_rms_norm(hidden, next_weight, epsilon=eps)[0]
        return hidden, hidden

    assert row_ids is not None
    with_gate = kernel is not _indexed_rmsnorm_modulate_d6144
    modulate = kernel is not _indexed_rmsnorm_gate_add_d6144
    if with_gate:
        gate, scale, shift = tables
    else:
        # The standalone modulation uses the first weight and no gate.
        scale, shift, gate = tables
        next_weight = weight

    rows = row_ids.numel()
    output = torch.empty_like(value)
    hidden = torch.empty_like(value) if with_gate and modulate else output
    # All data tensors have validated dtypes and all size arguments are
    # unspecialized int32. Cache only the launcher, never tensors or streams.
    blocks = min(rows, cores)
    args = (
        value, residual, weight, next_weight, gate, scale, shift, row_ids,
        hidden, output, rows, gate.stride(0), scale.stride(0), shift.stride(0), samples,
    )
    device = value.device.index
    key = (device, blocks, with_gate, modulate)
    launch = _A5_LAUNCHERS.get(key)
    if launch is None:
        with torch.npu.device(device):
            compiled = _indexed_rmsnorm_a5_d6144[(blocks,)](
                *args, WITH_GATE=with_gate, MODULATE=modulate, enable_fp_fusion=False,
            )
        _A5_LAUNCHERS[key] = compiled[(blocks, 1, 1)]
    elif torch.npu.current_device() == device:
        launch(*args, stream=_a5_stream_getter()(device))
    else:
        with torch.npu.device(device):
            launch(*args, stream=_a5_stream_getter()(device))
    return hidden, output


def _run_rms(
    kernel: "triton.runtime.JITFunction",
    value: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    next_weight: torch.Tensor,
    eps: float,
    *,
    tables: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    row_ids: torch.Tensor | None = None,
    two_outputs: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    cores, is_a3 = _rms_config(value.device)
    if cores <= 0 or value.dtype != torch.bfloat16:
        raise ValueError("Fused RMSNorm requires BF16 input on a supported Ascend NPU")
    if value.ndim not in (2, 3) or value.shape[-1] != 6144 or not value.is_contiguous():
        raise ValueError("Fused RMSNorm requires contiguous [T, 6144] or [B, T, 6144] input")
    if eps != 1e-6 or value.numel() > (2**31 - 1) - cores * 6144:
        raise ValueError("Fused RMSNorm requires eps=1e-6 and int32 indexing")
    weights = (("weight", weight), ("next_weight", next_weight))
    if not is_a3 and next_weight is weight:
        weights = weights[:1]
    for name, tensor in weights:
        _require_tensor(tensor, value, torch.bfloat16, name)
        if tensor.shape != (6144,):
            raise ValueError(f"{name} must have shape [6144]")
    if is_a3 or residual is not value:
        _require_tensor(residual, value, torch.bfloat16, "residual")
        if residual.shape != value.shape:
            raise ValueError("residual must match the input shape")

    rows = value.numel() // 6144
    strides = (0, 0, 0)
    samples = 2**31 - 1
    if tables is not None:
        _require_tensor(row_ids, value, torch.int64, "row_ids")
        if row_ids.shape != (rows,):
            raise ValueError("row_ids must have one index per input row")
        # Indexed single-output calls pad unused slots with the first table.
        # Validate each distinct input once, including its row stride.
        used = tables
        if not is_a3 and not two_outputs:
            used = tables[:2] if kernel is _indexed_rmsnorm_modulate_d6144 else tables[:1]
        for table in used:
            _require_tensor(table, value, torch.bfloat16, "modulation table", contiguous=False)
            shape = table.shape
            stride = table.stride()
            if (len(shape) != 2 or shape[0] == 0 or shape[1] != 6144
                    or stride[1] != 1 or not 6144 <= stride[0] < 2**31):
                raise ValueError("modulation table must have shape [N, 6144] and contiguous rows")
            if not is_a3:
                samples = min(samples, shape[0])
        if is_a3:
            strides = tuple(table.stride(0) for table in tables)

    if rows and not is_a3:
        return _run_a5(kernel, value, weight, residual, next_weight, eps, tables, row_ids, cores, samples)

    output = torch.empty_like(value)
    hidden = torch.empty_like(value) if two_outputs else output
    if rows:
        blocks = min(rows, cores)
        kernel[(blocks,)](
            value, residual, weight, next_weight, *(tables or (None, None, None)), row_ids,
            hidden, output, rows, *strides, blocks, enable_fp_fusion=False,
            multibuffer=tables is None,
        )
    return hidden, output


def indexed_rmsnorm_modulate(value, weight, scale, shift, row_ids, eps=1e-6):
    """RMSNorm followed by indexed scale and shift. IDs index the table rows."""
    return _run_rms(_indexed_rmsnorm_modulate_d6144, value, weight, value, weight, eps,
                    tables=(scale, shift, scale), row_ids=row_ids)[1]


def rmsnorm_add(value, weight, residual, eps=1e-6):
    return _run_rms(_rmsnorm_add_d6144, value, weight, residual, weight, eps)[1]


def indexed_rmsnorm_gate_add(value, weight, gate, residual, row_ids, eps=1e-6):
    return _run_rms(_indexed_rmsnorm_gate_add_d6144, value, weight, residual, weight, eps,
                    tables=(gate, gate, gate), row_ids=row_ids)[1]


def rmsnorm_add_rmsnorm(value, weight, residual, next_weight, eps=1e-6):
    """Return the residual sum and its subsequent RMSNorm output."""
    return _run_rms(_rmsnorm_add_rmsnorm_d6144, value, weight, residual, next_weight, eps,
                    two_outputs=True)


def indexed_rmsnorm_gate_add_rmsnorm_modulate(
    value, weight, gate, residual, next_weight, scale, shift, row_ids, eps=1e-6,
):
    """Return the gated residual sum and the next RMSNorm with modulation."""
    return _run_rms(_indexed_rmsnorm_gate_add_rmsnorm_modulate_d6144, value, weight, residual, next_weight, eps,
                    tables=(gate, scale, shift), row_ids=row_ids, two_outputs=True)
