"""Keep raw storage identity and signed-zero normalization for audit tensors."""

import hashlib
import importlib.util
from pathlib import Path

import pytest
import torch


PATH = Path(__file__).resolve().parents[3] / "tests/integration/megatron_fidelity/audit_old_dense_work.py"
SPEC = importlib.util.spec_from_file_location("work_audit", PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_tensor_identity_supports_raw_storage_and_signed_zero(dtype):
    positive = torch.tensor([0.0, 1.0, -2.0], dtype=dtype)
    negative = torch.tensor([-0.0, 1.0, -2.0], dtype=dtype)
    first, second = MODULE.tensor_identity(positive), MODULE.tensor_identity(negative)
    raw = positive.reshape(-1).view(torch.uint8).numpy().tobytes()
    assert first["shape"] == [3] and first["dtype"] == str(dtype)
    assert first["raw_sha256"] == hashlib.sha256(raw).hexdigest()
    assert first["sha256"] == second["sha256"]
    assert first["raw_sha256"] != second["raw_sha256"]


def test_scalar_and_noncontiguous_bfloat16_keep_original_shape():
    scalar = torch.tensor(2.0, dtype=torch.bfloat16)
    values = torch.arange(12, dtype=torch.bfloat16).view(3, 4).t()
    assert MODULE.tensor_identity(scalar)["shape"] == []
    assert MODULE.tensor_identity(values)["shape"] == [4, 3]
    assert MODULE.tensor_identity(values) == MODULE.tensor_identity(values.contiguous())


def test_integer_identity_matches_existing_numpy_bytes():
    values = torch.tensor([2, -3, 0], dtype=torch.long)
    identity = MODULE.tensor_identity(values)
    expected = hashlib.sha256(values.numpy().tobytes()).hexdigest()
    assert identity["sha256"] == identity["raw_sha256"] == expected
