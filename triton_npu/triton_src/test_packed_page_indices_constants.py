# Copyright 2026 The xLLM Authors.
# SPDX-License-Identifier: Apache-2.0
"""Check the AOT launch contract without importing Triton or torch_npu."""

import re
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent
_PYTHON = _SRC / "packed_page_indices.py"
_CPP = _SRC.parent / "torch_api" / "npu_triton_packed_page_indices.cpp"


@pytest.mark.parametrize(
    ("python_name", "cpp_name"),
    [
        ("_FUSED_BLOCK", "kFusedBlock"),
        ("_PACK_BLOCK", "kPackBlock"),
        ("_GATHER_ELEMENTS", "kGatherElements"),
    ],
)
def test_dispatch_constants_match(python_name: str, cpp_name: str) -> None:
    # The C++ grid must cover the same tiles as the compiled Triton kernel.
    python = re.search(rf"^{python_name}\s*=\s*([0-9_]+)\s*(?:#.*)?$", _PYTHON.read_text(), re.MULTILINE)
    cpp = re.search(rf"^\s*constexpr\s+\w+\s+{cpp_name}\s*=\s*(\d+)\s*;", _CPP.read_text(), re.MULTILINE)
    assert python is not None, f"Missing integer constant {python_name} in {_PYTHON.name}"
    assert cpp is not None, f"Missing integer constant {cpp_name} in {_CPP.name}"
    assert int(python[1]) == int(cpp[1]), f"{python_name}={python[1]} differs from {cpp_name}={cpp[1]}"
