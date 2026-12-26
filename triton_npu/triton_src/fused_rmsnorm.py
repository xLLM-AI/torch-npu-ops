# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Indexed BF16 RMSNorm with native A5 reductions and fused A3 kernels."""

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


@triton.jit(do_not_specialize=["rows", "gate_stride"])
def _indexed_gate_add_d6144(
    NORMALIZED: tl.tensor,
    RESIDUAL: tl.tensor,
    GATE: tl.tensor,
    IDS: tl.tensor,
    OUTPUT: tl.tensor,
    rows: tl.tensor,
    gate_stride: tl.tensor,
) -> None:
    pid = tl.program_id(0)
    cores = tl.num_programs(0)
    base = rows // cores
    extra = rows % cores
    # Disjoint row intervals avoid masks even when rows is not divisible by cores.
    start = pid * base + tl.minimum(pid, extra)
    count = base + (pid < extra).to(tl.int32)
    for offset in range(count):
        row = start + offset
        sample = tl.load(IDS + row)
        for part in tl.static_range(3):
            col = part * 2048 + tl.arange(0, 2048)
            pos = row * 6144 + col
            gate = tl.load(GATE + sample * gate_stride + col).to(tl.float32)
            normalized = tl.load(NORMALIZED + pos).to(tl.float32)
            residual = tl.load(RESIDUAL + pos).to(tl.float32)
            tl.store(OUTPUT + pos, (residual + normalized * gate).to(tl.bfloat16))


def _a5_modulate(
    value: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    row_ids: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    scale = scale.index_select(0, row_ids).view_as(value)
    shift = shift.index_select(0, row_ids).view_as(value)
    # Preserve the native reduction order. BF16 rounding differences before
    # expert selection can change which tokens the experts process.
    ada = getattr(torch.ops.xllm_ops, "ada_rms_norm", None)
    if ada is not None:
        return ada(value, scale, shift, weight, eps)
    # Standalone torch_npu installations do not register the xLLM extension.
    x = value.float()
    norm = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps)
    return torch.addcmul(shift, (norm * weight.float()).to(value.dtype), 1 + scale)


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
) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    if tables is None:
        hidden = residual + torch_npu.npu_rms_norm(value, weight, epsilon=eps)[0]
        if kernel is _rmsnorm_add_rmsnorm_d6144:
            return hidden, torch_npu.npu_rms_norm(hidden, next_weight, epsilon=eps)[0]
        return hidden, hidden

    assert row_ids is not None
    if kernel is _indexed_rmsnorm_modulate_d6144:
        output = _a5_modulate(value, weight, tables[0], tables[1], row_ids, eps)
        return output, output

    gate, scale, shift = tables
    normalized = torch_npu.npu_rms_norm(value, weight, epsilon=eps)[0]
    rows = row_ids.numel()
    # A5 measurements at width 6144 show launch overhead dominates up to
    # 2048 rows. The indexed kernel wins from the 4096-row sample onward.
    if rows < 4096:
        hidden = torch.addcmul(residual, normalized, gate.index_select(0, row_ids).view_as(value))
    else:
        hidden = torch.empty_like(value)
        _indexed_gate_add_d6144[(min(rows, cores),)](
            normalized, residual, gate, row_ids, hidden, rows, gate.stride(0), enable_fp_fusion=False,
        )
    del normalized
    if kernel is _indexed_rmsnorm_gate_add_rmsnorm_modulate_d6144:
        return hidden, _a5_modulate(hidden, next_weight, scale, shift, row_ids, eps)
    return hidden, hidden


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
    for name, tensor in (("weight", weight), ("next_weight", next_weight)):
        _require_tensor(tensor, value, torch.bfloat16, name)
        if tensor.shape != (6144,):
            raise ValueError(f"{name} must have shape [6144]")
    _require_tensor(residual, value, torch.bfloat16, "residual")
    if residual.shape != value.shape:
        raise ValueError("residual must match the input shape")

    rows = value.numel() // 6144
    strides = (0, 0, 0)
    if tables is not None:
        _require_tensor(row_ids, value, torch.int64, "row_ids")
        if row_ids.shape != (rows,):
            raise ValueError("row_ids must have one index per input row")
        for table in tables:
            _require_tensor(table, value, torch.bfloat16, "modulation table", contiguous=False)
            if (table.ndim != 2 or table.shape[0] == 0 or table.shape[1] != 6144
                    or table.stride(1) != 1 or not 6144 <= table.stride(0) < 2**31):
                raise ValueError("modulation table must have shape [N, 6144] and contiguous rows")
        strides = tuple(table.stride(0) for table in tables)

    if rows and not is_a3:
        return _run_a5(kernel, value, weight, residual, next_weight, eps, tables, row_ids, cores)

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
